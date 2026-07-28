#!/usr/bin/env python3
"""Prepare first-pass MIMIC-IV datasets for medFactorgen.

The script keeps raw MIMIC-IV tables compressed and builds two compact parquet
files:

1. AHE-like hourly ICU dataset:
   one row per ICU stay/hour, selected vitals from chartevents, plus future
   low-MAP targets.
2. FEAT-like static ICU dataset:
   one row per ICU stay, first-24h vital/lab summaries plus simple outcomes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


VITAL_ITEMS: Dict[int, str] = {
    220045: "heart_rate",
    220210: "resp_rate",
    220277: "spo2",
    223761: "temp_f",
    223762: "temp_c",
    220050: "sbp_invasive",
    220051: "dbp_invasive",
    220052: "map_invasive",
    220179: "sbp_noninvasive",
    220180: "dbp_noninvasive",
    220181: "map_noninvasive",
}


LAB_ITEMS: Dict[int, str] = {
    50813: "lactate",
    50822: "potassium_whole_blood",
    50868: "anion_gap",
    50882: "bicarbonate",
    50893: "calcium_total",
    50902: "chloride",
    50912: "creatinine",
    50931: "glucose",
    50960: "magnesium",
    50970: "phosphate",
    50971: "potassium",
    50983: "sodium",
    51006: "bun",
    51221: "hematocrit",
    51222: "hemoglobin",
    51265: "platelets",
    51301: "wbc",
}


def read_stays(raw_dir: Path) -> pd.DataFrame:
    icu = pd.read_csv(raw_dir / "icu" / "icustays.csv.gz")
    icu["intime"] = pd.to_datetime(icu["intime"])
    icu["outtime"] = pd.to_datetime(icu["outtime"])

    patients = pd.read_csv(
        raw_dir / "hosp" / "patients.csv.gz",
        usecols=["subject_id", "gender", "anchor_age"],
    )
    admissions = pd.read_csv(
        raw_dir / "hosp" / "admissions.csv.gz",
        usecols=[
            "subject_id",
            "hadm_id",
            "admission_type",
            "admission_location",
            "insurance",
            "language",
            "marital_status",
            "race",
            "hospital_expire_flag",
        ],
    )

    stays = icu.merge(patients, on="subject_id", how="left")
    stays = stays.merge(admissions, on=["subject_id", "hadm_id"], how="left")
    stays["los_hours"] = stays["los"] * 24.0
    return stays


def _combine_chunk_aggs(parts: List[pd.DataFrame], group_cols: List[str]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(columns=group_cols + ["sum", "count", "min", "max"])
    combined = pd.concat(parts, ignore_index=True)
    return (
        combined.groupby(group_cols, observed=True)
        .agg({"sum": "sum", "count": "sum", "min": "min", "max": "max"})
        .reset_index()
    )


def _flatten_wide_agg(agg: pd.DataFrame, index_cols: List[str], feature_col: str) -> pd.DataFrame:
    if agg.empty:
        return pd.DataFrame(columns=index_cols)
    agg = agg.copy()
    agg["mean"] = agg["sum"] / agg["count"]
    value_cols = ["mean", "min", "max", "count"]
    wide = agg.pivot_table(index=index_cols, columns=feature_col, values=value_cols, aggfunc="first")
    wide.columns = [f"{feature}_{metric}" for metric, feature in wide.columns]
    return wide.reset_index()


def build_hourly_vitals(raw_dir: Path, out_dir: Path, max_hour: int, chunksize: int) -> pd.DataFrame:
    stays = read_stays(raw_dir)[["stay_id", "subject_id", "hadm_id", "intime", "outtime"]]
    stay_times = stays[["stay_id", "intime", "outtime"]]
    vital_ids = set(VITAL_ITEMS)
    parts: List[pd.DataFrame] = []

    usecols = ["stay_id", "charttime", "itemid", "valuenum"]
    csv_path = raw_dir / "icu" / "chartevents.csv.gz"
    for i, chunk in enumerate(pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize), start=1):
        chunk = chunk[chunk["itemid"].isin(vital_ids) & chunk["valuenum"].notna() & chunk["stay_id"].notna()].copy()
        if chunk.empty:
            continue
        chunk["stay_id"] = chunk["stay_id"].astype(np.int64)
        chunk = chunk.merge(stay_times, on="stay_id", how="inner")
        chunk["charttime"] = pd.to_datetime(chunk["charttime"])
        hour = ((chunk["charttime"] - chunk["intime"]).dt.total_seconds() // 3600).astype("int16")
        chunk = chunk.assign(hour=hour)
        chunk = chunk[(chunk["hour"] >= 0) & (chunk["hour"] <= max_hour)]
        if chunk.empty:
            continue
        chunk["feature"] = chunk["itemid"].map(VITAL_ITEMS)
        grouped = (
            chunk.groupby(["stay_id", "hour", "feature"], observed=True)["valuenum"]
            .agg(["sum", "count", "min", "max"])
            .reset_index()
        )
        parts.append(grouped)
        if i % 25 == 0:
            print(f"[vitals] processed chunk {i}, partial groups={sum(len(p) for p in parts):,}", flush=True)

    agg = _combine_chunk_aggs(parts, ["stay_id", "hour", "feature"])
    print(f"[vitals] combined groups={len(agg):,}", flush=True)
    hourly = _flatten_wide_agg(agg, ["stay_id", "hour"], "feature")
    print(f"[vitals] hourly wide rows={len(hourly):,} cols={len(hourly.columns):,}", flush=True)
    hourly = stays[["stay_id", "subject_id", "hadm_id", "intime", "outtime"]].merge(hourly, on="stay_id", how="right")
    hourly = hourly.sort_values(["stay_id", "hour"]).reset_index(drop=True)

    if "temp_f_mean" in hourly:
        temp_f_as_c = (hourly["temp_f_mean"] - 32.0) * 5.0 / 9.0
        if "temp_c_mean" in hourly:
            hourly["temp_c_combined_mean"] = hourly[["temp_c_mean"]].join(temp_f_as_c.rename("temp_f_as_c")).mean(axis=1)
        else:
            hourly["temp_c_combined_mean"] = temp_f_as_c

    map_min_cols = [c for c in ["map_invasive_min", "map_noninvasive_min"] if c in hourly.columns]
    map_mean_cols = [c for c in ["map_invasive_mean", "map_noninvasive_mean"] if c in hourly.columns]
    if map_min_cols:
        hourly["map_min"] = hourly[map_min_cols].min(axis=1, skipna=True)
        hourly["current_low_map"] = (hourly["map_min"] <= 60).astype(float)
        hourly.loc[hourly["map_min"].isna(), "current_low_map"] = np.nan
    if map_mean_cols:
        hourly["map_mean"] = hourly[map_mean_cols].mean(axis=1, skipna=True)

    hourly = add_future_low_map_targets(hourly, horizons=(6, 12))
    prediction = hourly[hourly["hour"] <= 48].copy()

    out_path = out_dir / "mimiciv_ahe_like_hourly.parquet"
    prediction.to_parquet(out_path, index=False)
    print(f"[write] {out_path} rows={len(prediction):,} cols={len(prediction.columns):,}", flush=True)
    return prediction


def add_future_low_map_targets(hourly: pd.DataFrame, horizons: Iterable[int]) -> pd.DataFrame:
    hourly = hourly.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    if "map_min" not in hourly.columns:
        return hourly

    n_rows = len(hourly)
    target_arrays = {
        horizon: {
            "observed": np.zeros(n_rows, dtype=np.float32),
            "target": np.full(n_rows, np.nan, dtype=np.float32),
            "future_min": np.full(n_rows, np.nan, dtype=np.float32),
        }
        for horizon in horizons
    }

    stay_ids = hourly["stay_id"].to_numpy()
    all_hours = hourly["hour"].to_numpy()
    all_maps = hourly["map_min"].to_numpy(dtype=float)
    boundaries = np.r_[0, np.flatnonzero(stay_ids[1:] != stay_ids[:-1]) + 1, n_rows]

    for group_i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]), start=1):
        hours = all_hours[start:end]
        map_values = all_maps[start:end]
        observed_mask = ~np.isnan(map_values)
        observed_hours = hours[observed_mask]
        observed_maps = map_values[observed_mask]

        for horizon in horizons:
            observed_out = target_arrays[horizon]["observed"]
            target_out = target_arrays[horizon]["target"]
            future_min_out = target_arrays[horizon]["future_min"]
            for j, hour in enumerate(hours):
                left = np.searchsorted(observed_hours, hour, side="right")
                right = np.searchsorted(observed_hours, hour + horizon, side="right")
                if right > left:
                    future_values = observed_maps[left:right]
                    pos = start + j
                    observed_out[pos] = 1.0
                    future_min = float(np.nanmin(future_values))
                    future_min_out[pos] = future_min
                    target_out[pos] = float(future_min <= 60)
        if group_i % 10000 == 0:
            print(f"[targets] processed stays={group_i:,}/{len(boundaries) - 1:,}", flush=True)

    for horizon in horizons:
        hourly[f"future_map_observed_next_{horizon}h"] = target_arrays[horizon]["observed"]
        hourly[f"target_low_map_next_{horizon}h"] = target_arrays[horizon]["target"]
        hourly[f"future_map_min_next_{horizon}h"] = target_arrays[horizon]["future_min"]
    return hourly


def build_lab_first24(raw_dir: Path, stays: pd.DataFrame, chunksize: int) -> pd.DataFrame:
    stay_times = stays[["stay_id", "hadm_id", "intime"]].dropna(subset=["hadm_id"]).copy()
    stay_times["hadm_id"] = stay_times["hadm_id"].astype(np.int64)
    lab_ids = set(LAB_ITEMS)
    parts: List[pd.DataFrame] = []

    usecols = ["hadm_id", "charttime", "itemid", "valuenum"]
    csv_path = raw_dir / "hosp" / "labevents.csv.gz"
    for i, chunk in enumerate(pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize), start=1):
        chunk = chunk[chunk["itemid"].isin(lab_ids) & chunk["valuenum"].notna() & chunk["hadm_id"].notna()].copy()
        if chunk.empty:
            continue
        chunk["hadm_id"] = chunk["hadm_id"].astype(np.int64)
        chunk = chunk.merge(stay_times, on="hadm_id", how="inner")
        chunk["charttime"] = pd.to_datetime(chunk["charttime"])
        hour = ((chunk["charttime"] - chunk["intime"]).dt.total_seconds() / 3600.0)
        chunk = chunk.assign(hour=hour)
        chunk = chunk[(chunk["hour"] >= 0) & (chunk["hour"] < 24)]
        if chunk.empty:
            continue
        chunk["feature"] = chunk["itemid"].map(LAB_ITEMS)
        grouped = (
            chunk.groupby(["stay_id", "feature"], observed=True)["valuenum"]
            .agg(["sum", "count", "min", "max"])
            .reset_index()
        )
        parts.append(grouped)
        if i % 20 == 0:
            print(f"[labs] processed chunk {i}, partial groups={sum(len(p) for p in parts):,}", flush=True)

    agg = _combine_chunk_aggs(parts, ["stay_id", "feature"])
    print(f"[labs] combined groups={len(agg):,}", flush=True)
    wide = _flatten_wide_agg(agg, ["stay_id"], "feature")
    for col in [c for c in wide.columns if c.endswith("_count")]:
        wide[col] = wide[col].astype("float32")
    return wide


def build_diagnosis_flags(raw_dir: Path) -> pd.DataFrame:
    dx = pd.read_csv(raw_dir / "hosp" / "diagnoses_icd.csv.gz", usecols=["hadm_id", "icd_code", "icd_version"])
    dx["icd_code"] = dx["icd_code"].astype(str).str.upper().str.replace(".", "", regex=False)

    def has_prefix(prefixes: Iterable[str]) -> pd.Series:
        mask = pd.Series(False, index=dx.index)
        for prefix in prefixes:
            mask |= dx["icd_code"].str.startswith(prefix)
        return mask

    flags = pd.DataFrame({"hadm_id": sorted(dx["hadm_id"].dropna().unique())})
    flag_defs = {
        "dx_hypertension": ["401", "402", "403", "404", "405", "I10", "I11", "I12", "I13", "I15"],
        "dx_hypokalemia": ["2768", "E876"],
        "dx_heart_failure": ["428", "I50"],
        "dx_ckd": ["585", "N18"],
        "dx_sepsis": ["99591", "99592", "78552", "A40", "A41", "R652"],
    }
    for name, prefixes in flag_defs.items():
        hadms = set(dx.loc[has_prefix(prefixes), "hadm_id"])
        flags[name] = flags["hadm_id"].isin(hadms).astype("int8")
    return flags


def build_static_dataset(raw_dir: Path, out_dir: Path, hourly: pd.DataFrame, chunksize: int) -> pd.DataFrame:
    stays = read_stays(raw_dir)
    base_cols = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "first_careunit",
        "last_careunit",
        "intime",
        "outtime",
        "los",
        "los_hours",
        "gender",
        "anchor_age",
        "admission_type",
        "admission_location",
        "insurance",
        "language",
        "marital_status",
        "race",
        "hospital_expire_flag",
    ]
    static = stays[base_cols].copy()

    h24 = hourly[hourly["hour"] < 24].copy()
    value_cols = [
        c
        for c in h24.columns
        if c.endswith("_mean") or c in ["map_mean", "map_min", "current_low_map"]
    ]
    value_cols = [c for c in value_cols if c not in ["temp_f_mean"]]
    if value_cols:
        vital_aggs = h24.groupby("stay_id")[value_cols].agg(["mean", "min", "max", "std", "count"])
        vital_aggs.columns = [f"vital_first24h_{col}_{stat}" for col, stat in vital_aggs.columns]
        vital_aggs = vital_aggs.reset_index()
        static = static.merge(vital_aggs, on="stay_id", how="left")

    map_obs = h24.groupby("stay_id")["map_min"].agg(["count", "min"]) if "map_min" in h24 else pd.DataFrame()
    if not map_obs.empty:
        map_obs = map_obs.rename(columns={"count": "first24h_map_observation_count", "min": "first24h_map_min"}).reset_index()
        map_obs["target_hypotension_first24h"] = (map_obs["first24h_map_min"] <= 60).astype(float)
        map_obs.loc[map_obs["first24h_map_observation_count"] == 0, "target_hypotension_first24h"] = np.nan
        static = static.merge(map_obs, on="stay_id", how="left")

    labs = build_lab_first24(raw_dir, stays, chunksize=chunksize)
    if not labs.empty:
        labs = labs.rename(columns={c: f"lab_first24h_{c}" for c in labs.columns if c != "stay_id"})
        static = static.merge(labs, on="stay_id", how="left")
        potassium_min_cols = [
            c
            for c in ["lab_first24h_potassium_min", "lab_first24h_potassium_whole_blood_min"]
            if c in static.columns
        ]
        potassium_count_cols = [
            c
            for c in ["lab_first24h_potassium_count", "lab_first24h_potassium_whole_blood_count"]
            if c in static.columns
        ]
        if potassium_min_cols:
            static["first24h_potassium_min"] = static[potassium_min_cols].min(axis=1, skipna=True)
            observed = static[potassium_count_cols].fillna(0).sum(axis=1) > 0 if potassium_count_cols else static["first24h_potassium_min"].notna()
            static["target_hypokalemia_first24h"] = (static["first24h_potassium_min"] < 3.6).astype(float)
            static.loc[~observed, "target_hypokalemia_first24h"] = np.nan

    dx_flags = build_diagnosis_flags(raw_dir)
    static = static.merge(dx_flags, on="hadm_id", how="left")
    for col in [c for c in dx_flags.columns if c != "hadm_id"]:
        static[col] = static[col].fillna(0).astype("int8")

    static["target_hospital_mortality"] = static["hospital_expire_flag"].astype("float")

    out_path = out_dir / "mimiciv_static_icu_first24h.parquet"
    static.to_parquet(out_path, index=False)
    print(f"[write] {out_path} rows={len(static):,} cols={len(static.columns):,}", flush=True)
    return static


def write_readme(out_dir: Path, hourly: pd.DataFrame, static: pd.DataFrame) -> None:
    readme = out_dir / "README.md"
    text = f"""# Derived MIMIC-IV Datasets

Generated by `scripts/prepare_mimiciv_datasets.py`.

## Files

- `mimiciv_ahe_like_hourly.parquet`
  - Rows: {len(hourly):,}
  - Columns: {len(hourly.columns):,}
  - Unit: one ICU stay-hour, limited to hours 0-48 after ICU admission.
  - Source: selected MIMIC-IV `icu/chartevents` vitals from hours 0-72.
  - Targets:
    - `target_low_map_next_6h`: whether an observed invasive/non-invasive MAP <= 60 occurs in the next 6 hours.
    - `target_low_map_next_12h`: same for the next 12 hours.
    - `future_map_observed_next_6h` and `future_map_observed_next_12h` indicate whether the future window has any MAP observation.

- `mimiciv_static_icu_first24h.parquet`
  - Rows: {len(static):,}
  - Columns: {len(static.columns):,}
  - Unit: one ICU stay.
  - Source: first-24h summaries from selected vitals/labs plus demographics/admission fields and simple diagnosis flags.
  - Targets:
    - `target_hospital_mortality`
    - `target_hypotension_first24h`
    - `target_hypokalemia_first24h`

## Notes

- These are first-pass research datasets, not clinical-grade cohorts.
- The AHE-like target is an approximation using charted MIMIC-IV MAP values, not the original PhysioNet 2009/MIMIC-II waveform challenge definition.
- Missing target values usually mean the required future/current measurement window was not observed.
- Raw MIMIC-IV `.csv.gz` files are kept under `datasets/raw/mimic-iv-3.1`.
"""
    readme.write_text(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("datasets/raw/mimic-iv-3.1"))
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/derived"))
    parser.add_argument("--max-hour", type=int, default=72)
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hourly = build_hourly_vitals(args.raw_dir, args.out_dir, max_hour=args.max_hour, chunksize=args.chunksize)
    static = build_static_dataset(args.raw_dir, args.out_dir, hourly=hourly, chunksize=args.chunksize)
    write_readme(args.out_dir, hourly=hourly, static=static)


if __name__ == "__main__":
    main()
