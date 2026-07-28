"""MIMIC-IV CV-ICU MCRD v1 data pipeline.

The implementation is intentionally explicit and table-oriented. It creates a
24-hour landmark cohort, first-24h features, post-landmark outcomes, and a
patient-level split for model development.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from medfactorgen.cvicu.mimic_items import (
    CHARTEVENT_ITEMS,
    DX_PREFIXES,
    INVASIVE_VENT_PROCEDURE_ITEMS,
    LAB_ITEMS,
    NONINVASIVE_VENT_PROCEDURE_ITEMS,
    PROC_PREFIXES,
    RRT_PROCEDURE_ITEMS,
    URINE_OUTPUT_ITEMS,
    VASOPRESSOR_INPUT_ITEMS,
)


@dataclass
class MimicCvicuConfig:
    raw_dir: Path
    out_dir: Path
    chunksize: int = 2_000_000
    seed: int = 20260518
    max_stays: Optional[int] = None
    skip_chartevents: bool = False
    cohort_only: bool = False
    version: str = "v1_strict_a"
    notes: List[str] = field(default_factory=list)


def _clean_icd(code: pd.Series) -> pd.Series:
    return code.astype(str).str.upper().str.replace(".", "", regex=False).str.strip()


def _prefix_mask(code: pd.Series, prefixes: Iterable[str]) -> pd.Series:
    mask = pd.Series(False, index=code.index)
    for prefix in prefixes:
        mask |= code.str.startswith(prefix)
    return mask


def _combine_chunk_aggs(parts: List[pd.DataFrame], group_cols: Sequence[str]) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame(columns=list(group_cols) + ["sum", "count", "min", "max"])
    combined = pd.concat(parts, ignore_index=True)
    return (
        combined.groupby(list(group_cols), observed=True)
        .agg({"sum": "sum", "count": "sum", "min": "min", "max": "max"})
        .reset_index()
    )


def _flatten_window_feature_aggs(agg: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if agg.empty:
        return pd.DataFrame(columns=["stay_id"])
    agg = agg.copy()
    agg["mean"] = agg["sum"] / agg["count"]
    wide = agg.pivot_table(
        index="stay_id",
        columns=["window", "feature"],
        values=["mean", "min", "max", "count"],
        aggfunc="first",
    )
    wide.columns = [
        f"{prefix}_{window}_{feature}_{metric}" for metric, window, feature in wide.columns
    ]
    return wide.reset_index()


def _safe_rate_positive(df: pd.DataFrame) -> pd.Series:
    positive = pd.Series(True, index=df.index)
    value_cols = [c for c in ["rate", "amount", "originalrate", "originalamount"] if c in df.columns]
    if value_cols:
        positive = pd.Series(False, index=df.index)
        for col in value_cols:
            positive |= pd.to_numeric(df[col], errors="coerce").fillna(0) > 0
    return positive


def _status_not_rewritten(df: pd.DataFrame) -> pd.Series:
    if "statusdescription" not in df.columns:
        return pd.Series(True, index=df.index)
    status = df["statusdescription"].fillna("").astype(str)
    return ~status.str.contains("Rewritten|Cancelled|Canceled", case=False, regex=True)


def read_base_stays(raw_dir: Path) -> pd.DataFrame:
    icu = pd.read_csv(raw_dir / "icu" / "icustays.csv.gz")
    icu["intime"] = pd.to_datetime(icu["intime"])
    icu["outtime"] = pd.to_datetime(icu["outtime"])
    icu = icu.sort_values(["subject_id", "intime", "stay_id"]).drop_duplicates("subject_id", keep="first")

    patients = pd.read_csv(
        raw_dir / "hosp" / "patients.csv.gz",
        usecols=["subject_id", "gender", "anchor_age"],
    )
    admissions = pd.read_csv(
        raw_dir / "hosp" / "admissions.csv.gz",
        usecols=[
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "deathtime",
            "admission_type",
            "admission_location",
            "insurance",
            "language",
            "marital_status",
            "race",
            "hospital_expire_flag",
        ],
    )
    for col in ["admittime", "dischtime", "deathtime"]:
        admissions[col] = pd.to_datetime(admissions[col])

    stays = icu.merge(patients, on="subject_id", how="left")
    stays = stays.merge(admissions, on=["subject_id", "hadm_id"], how="left")
    stays["los_hours"] = stays["los"] * 24.0
    stays["landmark_time"] = stays["intime"] + pd.Timedelta(hours=24)
    stays["adult"] = stays["anchor_age"] >= 18
    stays["los_ge_24h"] = stays["los_hours"] >= 24
    stays["alive_at_24h"] = stays["deathtime"].isna() | (stays["deathtime"] > stays["landmark_time"])
    return stays


def build_diagnosis_flags(raw_dir: Path, hadm_ids: Iterable[int], chunksize: int) -> pd.DataFrame:
    hadm_ids = set(int(x) for x in hadm_ids if pd.notna(x))
    matched: Dict[str, set] = {name: set() for name in DX_PREFIXES}
    usecols = ["hadm_id", "icd_code"]
    for chunk in pd.read_csv(raw_dir / "hosp" / "diagnoses_icd.csv.gz", usecols=usecols, chunksize=chunksize):
        chunk = chunk[chunk["hadm_id"].isin(hadm_ids)].copy()
        if chunk.empty:
            continue
        code = _clean_icd(chunk["icd_code"])
        for name, prefixes in DX_PREFIXES.items():
            matched[name].update(chunk.loc[_prefix_mask(code, prefixes), "hadm_id"].astype(int).tolist())

    flags = pd.DataFrame({"hadm_id": sorted(hadm_ids)})
    for name, values in matched.items():
        flags[f"dx_{name}"] = flags["hadm_id"].isin(values).astype("int8")
    return flags


def build_procedure_flags(raw_dir: Path, hadm_ids: Iterable[int]) -> pd.DataFrame:
    hadm_ids = set(int(x) for x in hadm_ids if pd.notna(x))
    proc = pd.read_csv(raw_dir / "hosp" / "procedures_icd.csv.gz", usecols=["hadm_id", "icd_code"])
    proc = proc[proc["hadm_id"].isin(hadm_ids)].copy()
    matched: Dict[str, set] = {name: set() for name in PROC_PREFIXES}
    if not proc.empty:
        code = _clean_icd(proc["icd_code"])
        for name, prefixes in PROC_PREFIXES.items():
            matched[name].update(proc.loc[_prefix_mask(code, prefixes), "hadm_id"].astype(int).tolist())

    flags = pd.DataFrame({"hadm_id": sorted(hadm_ids)})
    for name, values in matched.items():
        flags[f"proc_{name}"] = flags["hadm_id"].isin(values).astype("int8")
    return flags


def build_cohort(config: MimicCvicuConfig) -> Tuple[pd.DataFrame, Dict[str, int]]:
    stays = read_base_stays(config.raw_dir)
    counts: Dict[str, int] = {
        "first_icu_stays_per_subject": int(len(stays)),
    }

    eligible = stays[stays["adult"] & stays["los_ge_24h"] & stays["alive_at_24h"]].copy()
    counts["adult_first_icu_stays_los_ge_24h_alive_at_landmark"] = int(len(eligible))

    dx_flags = build_diagnosis_flags(config.raw_dir, eligible["hadm_id"].dropna(), config.chunksize)
    proc_flags = build_procedure_flags(config.raw_dir, eligible["hadm_id"].dropna())
    cohort = eligible.merge(dx_flags, on="hadm_id", how="left")
    cohort = cohort.merge(proc_flags, on="hadm_id", how="left")
    flag_cols = [c for c in cohort.columns if c.startswith("dx_") or c.startswith("proc_")]
    for col in flag_cols:
        cohort[col] = cohort[col].fillna(0).astype("int8")

    careunit_cv = cohort["first_careunit"].fillna("").str.contains(
        "Cardiac|Cardiovascular|Coronary", case=False, regex=True
    )
    cohort["careunit_cv_flag"] = careunit_cv.astype("int8")
    dx_cv_cols = [
        "dx_cad_ami",
        "dx_heart_failure",
        "dx_cardiogenic_shock",
        "dx_cardiac_arrest",
        "dx_aortic_disease",
    ]
    cohort["cv_icu_dx_flag"] = cohort[[c for c in dx_cv_cols if c in cohort]].sum(axis=1).gt(0).astype("int8")
    cohort["cv_icu_supportive_flag"] = (
        cohort.get("proc_cardiac_great_vessel_procedure", pd.Series(False, index=cohort.index)).astype(bool)
        | cohort["careunit_cv_flag"].astype(bool)
    ).astype("int8")
    cohort["cv_icu_flag"] = cohort["cv_icu_dx_flag"]
    cohort = cohort[cohort["cv_icu_flag"] == 1].copy()
    cohort = cohort.sort_values(["subject_id", "intime", "stay_id"]).reset_index(drop=True)

    counts["cv_icu_stays_before_max_stays"] = int(len(cohort))
    if config.max_stays is not None and len(cohort) > config.max_stays:
        cohort = cohort.head(config.max_stays).copy()
        config.notes.append(f"max_stays={config.max_stays} applied after cohort filtering")

    counts["cv_icu_stays"] = int(len(cohort))
    for col in dx_cv_cols + ["dx_strict_ad", "proc_cardiac_great_vessel_procedure"]:
        if col in cohort:
            counts[col] = int(cohort[col].sum())
    counts["careunit_cv"] = int(cohort["careunit_cv_flag"].sum()) if len(cohort) else 0
    return cohort, counts


def _cohort_time_frame(cohort: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    cols = list(dict.fromkeys(list(keys) + ["stay_id", "hadm_id", "intime", "outtime", "landmark_time", "admittime"]))
    return cohort[[c for c in cols if c in cohort.columns]].copy()


def build_lab_summaries(config: MimicCvicuConfig, cohort: pd.DataFrame) -> pd.DataFrame:
    stay_times = _cohort_time_frame(cohort, ["hadm_id"])
    stay_times = stay_times.dropna(subset=["hadm_id"]).copy()
    stay_times["hadm_id"] = stay_times["hadm_id"].astype(np.int64)
    hadm_ids = set(stay_times["hadm_id"].tolist())
    lab_ids = set(LAB_ITEMS)
    parts: List[pd.DataFrame] = []

    usecols = ["hadm_id", "charttime", "itemid", "valuenum"]
    for i, chunk in enumerate(
        pd.read_csv(config.raw_dir / "hosp" / "labevents.csv.gz", usecols=usecols, chunksize=config.chunksize),
        start=1,
    ):
        chunk = chunk[
            chunk["hadm_id"].isin(hadm_ids)
            & chunk["itemid"].isin(lab_ids)
            & chunk["valuenum"].notna()
        ].copy()
        if chunk.empty:
            continue
        chunk["hadm_id"] = chunk["hadm_id"].astype(np.int64)
        chunk = chunk.merge(stay_times, on="hadm_id", how="inner")
        chunk["charttime"] = pd.to_datetime(chunk["charttime"])
        in_admission = chunk["admittime"].isna() | (chunk["charttime"] >= chunk["admittime"])
        in_icu_or_preicu = (chunk["charttime"] < chunk["outtime"]) & in_admission
        chunk = chunk[in_icu_or_preicu].copy()
        if chunk.empty:
            continue

        chunk["feature"] = chunk["itemid"].map(LAB_ITEMS)
        chunk["window"] = np.select(
            [
                chunk["charttime"] < chunk["intime"],
                (chunk["charttime"] >= chunk["intime"]) & (chunk["charttime"] < chunk["landmark_time"]),
                chunk["charttime"] >= chunk["landmark_time"],
            ],
            ["preicu", "0_24h", "after24h"],
            default="outside",
        )
        chunk = chunk[chunk["window"] != "outside"]
        grouped = (
            chunk.groupby(["stay_id", "window", "feature"], observed=True)["valuenum"]
            .agg(["sum", "count", "min", "max"])
            .reset_index()
        )
        parts.append(grouped)
        if i % 25 == 0:
            print(f"[labs] chunk={i} partial_groups={sum(len(p) for p in parts):,}", flush=True)

    agg = _combine_chunk_aggs(parts, ["stay_id", "window", "feature"])
    return _flatten_window_feature_aggs(agg, "lab")


def _normalize_chart_values(chunk: pd.DataFrame) -> pd.DataFrame:
    chunk = chunk.copy()
    chunk["feature"] = chunk["itemid"].map(CHARTEVENT_ITEMS)

    temp_f = chunk["feature"] == "temperature_f"
    chunk.loc[temp_f, "valuenum"] = (chunk.loc[temp_f, "valuenum"] - 32.0) * 5.0 / 9.0
    chunk.loc[temp_f, "feature"] = "temperature_c"

    fio2 = chunk["feature"] == "fio2"
    chunk.loc[fio2 & (chunk["valuenum"] > 1.0) & (chunk["valuenum"] <= 100.0), "valuenum"] /= 100.0
    chunk.loc[fio2 & ((chunk["valuenum"] < 0.2) | (chunk["valuenum"] > 1.0)), "valuenum"] = np.nan

    weight = chunk["feature"] == "weight_kg"
    chunk.loc[weight & ((chunk["valuenum"] < 20) | (chunk["valuenum"] > 400)), "valuenum"] = np.nan
    return chunk[chunk["valuenum"].notna()].copy()


def build_chartevent_hourly_0_24(config: MimicCvicuConfig, cohort: pd.DataFrame) -> pd.DataFrame:
    stay_times = _cohort_time_frame(cohort, ["stay_id"])
    stay_ids = set(stay_times["stay_id"].astype(int).tolist())
    item_ids = set(CHARTEVENT_ITEMS)
    parts: List[pd.DataFrame] = []
    usecols = ["stay_id", "charttime", "itemid", "valuenum"]

    for i, chunk in enumerate(
        pd.read_csv(config.raw_dir / "icu" / "chartevents.csv.gz", usecols=usecols, chunksize=config.chunksize),
        start=1,
    ):
        chunk = chunk[
            chunk["stay_id"].isin(stay_ids)
            & chunk["itemid"].isin(item_ids)
            & chunk["valuenum"].notna()
        ].copy()
        if chunk.empty:
            continue
        chunk["stay_id"] = chunk["stay_id"].astype(np.int64)
        chunk = chunk.merge(stay_times[["stay_id", "intime", "landmark_time"]], on="stay_id", how="inner")
        chunk["charttime"] = pd.to_datetime(chunk["charttime"])
        chunk = chunk[(chunk["charttime"] >= chunk["intime"]) & (chunk["charttime"] < chunk["landmark_time"])]
        if chunk.empty:
            continue
        chunk = _normalize_chart_values(chunk)
        hour = ((chunk["charttime"] - chunk["intime"]).dt.total_seconds() // 3600).astype("int16")
        chunk = chunk.assign(hour=hour)
        grouped = (
            chunk.groupby(["stay_id", "hour", "feature"], observed=True)["valuenum"]
            .agg(["sum", "count", "min", "max"])
            .reset_index()
        )
        parts.append(grouped)
        if i % 25 == 0:
            print(f"[chartevents] chunk={i} partial_groups={sum(len(p) for p in parts):,}", flush=True)

    agg = _combine_chunk_aggs(parts, ["stay_id", "hour", "feature"])
    if agg.empty:
        return pd.DataFrame(columns=["stay_id", "hour"])
    agg["mean"] = agg["sum"] / agg["count"]
    wide = agg.pivot_table(
        index=["stay_id", "hour"],
        columns="feature",
        values=["mean", "min", "max", "count"],
        aggfunc="first",
    )
    wide.columns = [f"{feature}_{metric}" for metric, feature in wide.columns]
    hourly = wide.reset_index().sort_values(["stay_id", "hour"]).reset_index(drop=True)

    map_cols = [c for c in ["map_invasive_mean", "map_noninvasive_mean"] if c in hourly]
    if map_cols:
        hourly["map_mean"] = hourly[map_cols].mean(axis=1, skipna=True)
    sbp_cols = [c for c in ["sbp_invasive_mean", "sbp_noninvasive_mean"] if c in hourly]
    if sbp_cols:
        hourly["sbp_mean"] = hourly[sbp_cols].mean(axis=1, skipna=True)
    dbp_cols = [c for c in ["dbp_invasive_mean", "dbp_noninvasive_mean"] if c in hourly]
    if dbp_cols:
        hourly["dbp_mean"] = hourly[dbp_cols].mean(axis=1, skipna=True)
    if {"pao2_mean", "fio2_mean"}.issubset(hourly.columns):
        hourly["pf_ratio"] = hourly["pao2_mean"] / hourly["fio2_mean"].replace(0, np.nan)
    return hourly


def summarize_hourly_0_24(hourly: pd.DataFrame) -> pd.DataFrame:
    if hourly.empty:
        return pd.DataFrame(columns=["stay_id"])
    value_cols = [
        c for c in hourly.columns if c not in {"stay_id", "hour"} and pd.api.types.is_numeric_dtype(hourly[c])
    ]
    summary = hourly.groupby("stay_id", observed=True)[value_cols].agg(["mean", "min", "max", "std", "count"])
    summary.columns = [f"chart_0_24h_{col}_{stat}" for col, stat in summary.columns]
    summary = summary.reset_index()

    slope_parts = []
    mean_cols = [c for c in value_cols if c.endswith("_mean") or c in {"map_mean", "sbp_mean", "dbp_mean", "pf_ratio"}]
    for col in mean_cols:
        tmp = hourly[["stay_id", "hour", col]].dropna()
        if tmp.empty:
            continue

        def slope(group: pd.DataFrame) -> float:
            if len(group) < 2:
                return np.nan
            x = group["hour"].to_numpy(dtype=float)
            y = group[col].to_numpy(dtype=float)
            x = x - x.mean()
            denom = float(np.sum(x * x))
            if denom <= 0:
                return np.nan
            return float(np.sum((y - y.mean()) * x) / denom)

        slopes = tmp.groupby("stay_id", observed=True).apply(slope).rename(f"chart_0_24h_{col}_slope")
        slope_parts.append(slopes)

    if slope_parts:
        slopes = pd.concat(slope_parts, axis=1).reset_index()
        summary = summary.merge(slopes, on="stay_id", how="left")
    return summary


def _summarize_interval_rows(rows: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame(columns=["stay_id"])
    rows = rows.copy()
    rows["starttime"] = pd.to_datetime(rows["starttime"])
    rows["endtime"] = pd.to_datetime(rows["endtime"])
    rows["endtime"] = rows["endtime"].fillna(rows["starttime"])

    first_start = rows[["starttime", "intime"]].max(axis=1)
    first_end = rows[["endtime", "landmark_time"]].min(axis=1)
    rows[f"{prefix}_hours_0_24h"] = ((first_end - first_start).dt.total_seconds() / 3600.0).clip(lower=0)

    after_start = rows[["starttime", "landmark_time"]].max(axis=1)
    after_end = rows[["endtime", "outtime"]].min(axis=1)
    rows[f"{prefix}_hours_after24h"] = ((after_end - after_start).dt.total_seconds() / 3600.0).clip(lower=0)
    rows[f"{prefix}_any_after24h"] = (
        (rows["starttime"] < rows["outtime"]) & (rows["endtime"] >= rows["landmark_time"])
    ).astype("int8")

    out = (
        rows.groupby("stay_id", observed=True)
        .agg(
            {
                f"{prefix}_hours_0_24h": "sum",
                f"{prefix}_hours_after24h": "sum",
                f"{prefix}_any_after24h": "max",
            }
        )
        .reset_index()
    )
    return out


def build_procedure_exposure(
    config: MimicCvicuConfig,
    cohort: pd.DataFrame,
    item_map: Dict[int, str],
    prefix: str,
) -> pd.DataFrame:
    stay_times = _cohort_time_frame(cohort, ["stay_id"])
    stay_ids = set(stay_times["stay_id"].astype(int).tolist())
    usecols = ["stay_id", "starttime", "endtime", "itemid", "statusdescription"]
    rows = []
    for chunk in pd.read_csv(config.raw_dir / "icu" / "procedureevents.csv.gz", usecols=usecols, chunksize=config.chunksize):
        chunk = chunk[chunk["stay_id"].isin(stay_ids) & chunk["itemid"].isin(item_map)].copy()
        if chunk.empty:
            continue
        chunk = chunk[_status_not_rewritten(chunk)]
        chunk["stay_id"] = chunk["stay_id"].astype(np.int64)
        chunk = chunk.merge(stay_times[["stay_id", "intime", "outtime", "landmark_time"]], on="stay_id", how="inner")
        rows.append(chunk)
    if not rows:
        return pd.DataFrame(columns=["stay_id"])
    return _summarize_interval_rows(pd.concat(rows, ignore_index=True), prefix)


def build_vasopressor_exposure(config: MimicCvicuConfig, cohort: pd.DataFrame) -> pd.DataFrame:
    stay_times = _cohort_time_frame(cohort, ["stay_id"])
    stay_ids = set(stay_times["stay_id"].astype(int).tolist())
    usecols = [
        "stay_id",
        "starttime",
        "endtime",
        "itemid",
        "rate",
        "amount",
        "originalrate",
        "originalamount",
        "statusdescription",
    ]
    rows = []
    for chunk in pd.read_csv(config.raw_dir / "icu" / "inputevents.csv.gz", usecols=usecols, chunksize=config.chunksize):
        chunk = chunk[chunk["stay_id"].isin(stay_ids) & chunk["itemid"].isin(VASOPRESSOR_INPUT_ITEMS)].copy()
        if chunk.empty:
            continue
        chunk = chunk[_status_not_rewritten(chunk) & _safe_rate_positive(chunk)]
        if chunk.empty:
            continue
        chunk["stay_id"] = chunk["stay_id"].astype(np.int64)
        chunk = chunk.merge(stay_times[["stay_id", "intime", "outtime", "landmark_time"]], on="stay_id", how="inner")
        rows.append(chunk)
    if not rows:
        return pd.DataFrame(columns=["stay_id"])
    return _summarize_interval_rows(pd.concat(rows, ignore_index=True), "vasopressor")


def build_urine_summaries(config: MimicCvicuConfig, cohort: pd.DataFrame) -> pd.DataFrame:
    stay_times = _cohort_time_frame(cohort, ["stay_id"])
    stay_ids = set(stay_times["stay_id"].astype(int).tolist())
    usecols = ["stay_id", "charttime", "itemid", "value"]
    parts = []
    for chunk in pd.read_csv(config.raw_dir / "icu" / "outputevents.csv.gz", usecols=usecols, chunksize=config.chunksize):
        chunk = chunk[
            chunk["stay_id"].isin(stay_ids)
            & chunk["itemid"].isin(URINE_OUTPUT_ITEMS)
            & chunk["value"].notna()
        ].copy()
        if chunk.empty:
            continue
        chunk["stay_id"] = chunk["stay_id"].astype(np.int64)
        chunk = chunk.merge(stay_times[["stay_id", "intime", "outtime", "landmark_time"]], on="stay_id", how="inner")
        chunk["charttime"] = pd.to_datetime(chunk["charttime"])
        chunk = chunk[(chunk["charttime"] >= chunk["intime"]) & (chunk["charttime"] < chunk["outtime"])]
        if chunk.empty:
            continue
        chunk["hour"] = ((chunk["charttime"] - chunk["intime"]).dt.total_seconds() // 3600).astype("int16")
        chunk["window"] = np.where(chunk["charttime"] < chunk["landmark_time"], "0_24h", "after24h")
        chunk["value"] = pd.to_numeric(chunk["value"], errors="coerce")
        chunk = chunk[(chunk["value"] >= 0) & (chunk["value"] < 10000)]
        hourly = (
            chunk.groupby(["stay_id", "window", "hour"], observed=True)["value"]
            .sum()
            .reset_index()
        )
        parts.append(hourly)
    if not parts:
        return pd.DataFrame(columns=["stay_id"])
    hourly_all = pd.concat(parts, ignore_index=True)
    hourly_all = hourly_all.groupby(["stay_id", "window", "hour"], observed=True)["value"].sum().reset_index()
    summary = (
        hourly_all.groupby(["stay_id", "window"], observed=True)
        .agg(urine_ml=("value", "sum"), urine_observed_hours=("hour", "nunique"))
        .reset_index()
    )
    wide = summary.pivot_table(index="stay_id", columns="window", values=["urine_ml", "urine_observed_hours"], aggfunc="first")
    wide.columns = [f"{metric}_{window}" for metric, window in wide.columns]
    return wide.reset_index()


def build_outcomes(
    cohort: pd.DataFrame,
    lab: pd.DataFrame,
    invasive_mv: pd.DataFrame,
    rrt: pd.DataFrame,
    vasopressor: pd.DataFrame,
) -> pd.DataFrame:
    outcomes = cohort[
        [
            "subject_id",
            "hadm_id",
            "stay_id",
            "intime",
            "outtime",
            "landmark_time",
            "deathtime",
            "los_hours",
        ]
    ].copy()
    outcomes["death_after_24h"] = (
        outcomes["deathtime"].notna() & (outcomes["deathtime"] > outcomes["landmark_time"])
    ).astype("int8")
    outcomes["icu_los_ge_7d"] = (outcomes["los_hours"] >= 24 * 7).astype("int8")

    lab_needed = [
        "stay_id",
        "lab_0_24h_creatinine_min",
        "lab_preicu_creatinine_min",
        "lab_after24h_creatinine_max",
    ]
    lab_for_outcomes = lab[[c for c in lab_needed if c in lab.columns]].copy() if not lab.empty else lab

    for frame in [lab_for_outcomes, invasive_mv, rrt, vasopressor]:
        if not frame.empty:
            outcomes = outcomes.merge(frame, on="stay_id", how="left")

    for col in [
        "invasive_mv_hours_0_24h",
        "invasive_mv_hours_after24h",
        "invasive_mv_any_after24h",
        "rrt_hours_0_24h",
        "rrt_hours_after24h",
        "rrt_any_after24h",
        "vasopressor_hours_0_24h",
        "vasopressor_hours_after24h",
        "vasopressor_any_after24h",
    ]:
        if col not in outcomes:
            outcomes[col] = 0.0
        else:
            outcomes[col] = outcomes[col].fillna(0)

    def series_or_zero(col: str) -> pd.Series:
        if col in outcomes:
            return outcomes[col].fillna(0)
        return pd.Series(0.0, index=outcomes.index)

    outcomes["invasive_mv_ge_72h_after24h"] = (
        series_or_zero("invasive_mv_hours_after24h") >= 72
    ).astype("int8")
    outcomes["vasopressor_ge_24h_after24h"] = (
        series_or_zero("vasopressor_hours_after24h") >= 24
    ).astype("int8")
    outcomes["rrt_after_24h"] = (
        series_or_zero("rrt_any_after24h").astype(float) > 0
    ).astype("int8")

    creat_base_0_24 = outcomes.get("lab_0_24h_creatinine_min", pd.Series(np.nan, index=outcomes.index))
    creat_preicu = outcomes.get("lab_preicu_creatinine_min", pd.Series(np.nan, index=outcomes.index))
    creat_after_max = outcomes.get("lab_after24h_creatinine_max", pd.Series(np.nan, index=outcomes.index))
    outcomes["creatinine_baseline_0_24h_min"] = creat_base_0_24
    outcomes["creatinine_baseline_kdigo"] = creat_preicu.combine_first(creat_base_0_24)
    outcomes["creatinine_after24h_max"] = creat_after_max
    outcomes["severe_aki_creatinine_v1"] = (
        creat_base_0_24.notna()
        & creat_after_max.notna()
        & (creat_base_0_24 > 0)
        & (creat_after_max >= 2.0 * creat_base_0_24)
        & (creat_after_max >= 1.5)
    ).astype("int8")

    ratio = creat_after_max / outcomes["creatinine_baseline_kdigo"].replace(0, np.nan)
    kdigo_stage = pd.Series(0, index=outcomes.index, dtype="float")
    kdigo_stage[(ratio >= 1.5) | ((creat_after_max - outcomes["creatinine_baseline_kdigo"]) >= 0.3)] = 1
    kdigo_stage[ratio >= 2.0] = 2
    kdigo_stage[(ratio >= 3.0) | (creat_after_max >= 4.0)] = 3
    kdigo_stage[outcomes["creatinine_baseline_kdigo"].isna() | creat_after_max.isna()] = np.nan
    outcomes["kdigo_creatinine_stage_after24"] = kdigo_stage
    outcomes["severe_aki_kdigo_creatinine_stage2_3"] = (kdigo_stage >= 2).fillna(False).astype("int8")
    outcomes["kdigo_urine_stage_after24"] = np.nan
    outcomes["severe_aki_kdigo_v2"] = (
        (outcomes["severe_aki_kdigo_creatinine_stage2_3"] == 1) | (outcomes["rrt_after_24h"] == 1)
    ).astype("int8")
    outcomes["severe_aki_or_rrt_v1"] = (
        (outcomes["severe_aki_creatinine_v1"] == 1) | (outcomes["rrt_after_24h"] == 1)
    ).astype("int8")

    outcomes["mcrd_strict_a"] = (
        (outcomes["death_after_24h"] == 1)
        | (outcomes["invasive_mv_ge_72h_after24h"] == 1)
        | (outcomes["severe_aki_or_rrt_v1"] == 1)
        | (outcomes["vasopressor_ge_24h_after24h"] == 1)
    ).astype("int8")
    outcomes["mcrd_with_los"] = ((outcomes["mcrd_strict_a"] == 1) | (outcomes["icu_los_ge_7d"] == 1)).astype("int8")
    keep_cols = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "intime",
        "outtime",
        "landmark_time",
        "deathtime",
        "los_hours",
        "death_after_24h",
        "icu_los_ge_7d",
        "invasive_mv_hours_after24h",
        "invasive_mv_any_after24h",
        "invasive_mv_ge_72h_after24h",
        "vasopressor_hours_after24h",
        "vasopressor_any_after24h",
        "vasopressor_ge_24h_after24h",
        "rrt_hours_after24h",
        "rrt_any_after24h",
        "rrt_after_24h",
        "creatinine_baseline_0_24h_min",
        "creatinine_baseline_kdigo",
        "creatinine_after24h_max",
        "severe_aki_creatinine_v1",
        "kdigo_creatinine_stage_after24",
        "severe_aki_kdigo_creatinine_stage2_3",
        "kdigo_urine_stage_after24",
        "severe_aki_kdigo_v2",
        "severe_aki_or_rrt_v1",
        "mcrd_strict_a",
        "mcrd_with_los",
    ]
    return outcomes[[c for c in keep_cols if c in outcomes.columns]].copy()


def build_patient_split(cohort: pd.DataFrame, outcomes: pd.DataFrame, seed: int) -> pd.DataFrame:
    df = cohort[["subject_id", "stay_id"]].merge(outcomes[["stay_id", "mcrd_strict_a"]], on="stay_id", how="left")
    rng = np.random.RandomState(seed)
    split_parts = []
    for label, group in df.groupby("mcrd_strict_a", dropna=False):
        subjects = group["subject_id"].drop_duplicates().to_numpy()
        rng.shuffle(subjects)
        n = len(subjects)
        train = set(subjects[: int(n * 0.70)])
        valid = set(subjects[int(n * 0.70) : int(n * 0.85)])
        part = group[["subject_id", "stay_id"]].copy()
        part["split"] = np.where(
            part["subject_id"].isin(train),
            "train",
            np.where(part["subject_id"].isin(valid), "valid", "test"),
        )
        split_parts.append(part)
    return pd.concat(split_parts, ignore_index=True).sort_values("stay_id").reset_index(drop=True)


def build_model_static(
    cohort: pd.DataFrame,
    outcomes: pd.DataFrame,
    split: pd.DataFrame,
    chart_features: pd.DataFrame,
    lab_features: pd.DataFrame,
    urine: pd.DataFrame,
    invasive_mv: pd.DataFrame,
    noninvasive_mv: pd.DataFrame,
    vasopressor: pd.DataFrame,
) -> pd.DataFrame:
    def input_window_only(frame: pd.DataFrame) -> pd.DataFrame:
        if frame is None or frame.empty:
            return pd.DataFrame(columns=["stay_id"])
        blocked = ("after24h", "after_24h", "after24")
        keep = ["stay_id"] + [
            c for c in frame.columns if c != "stay_id" and not any(token in c for token in blocked)
        ]
        return frame[[c for c in keep if c in frame.columns]].copy()

    keep_cols = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "first_careunit",
        "last_careunit",
        "intime",
        "outtime",
        "landmark_time",
        "los_hours",
        "gender",
        "anchor_age",
        "admission_type",
        "admission_location",
        "insurance",
        "race",
    ]
    flag_cols = [
        c
        for c in cohort.columns
        if c.startswith("dx_")
        or c.startswith("proc_")
        or c in {"cv_icu_flag", "cv_icu_dx_flag", "cv_icu_supportive_flag", "careunit_cv_flag"}
    ]
    model = cohort[[c for c in keep_cols + flag_cols if c in cohort.columns]].copy()
    for frame in [
        split,
        input_window_only(chart_features),
        input_window_only(lab_features),
        input_window_only(urine),
        input_window_only(invasive_mv),
        input_window_only(noninvasive_mv),
        input_window_only(vasopressor),
    ]:
        if frame is not None and not frame.empty:
            model = model.merge(frame, on="stay_id", how="left")
    outcome_cols = [
        c
        for c in outcomes.columns
        if c.startswith(("death_", "invasive_", "vasopressor_", "rrt_", "severe_", "kdigo_", "mcrd_"))
        or c in {"icu_los_ge_7d", "creatinine_baseline_0_24h_min", "creatinine_baseline_kdigo", "creatinine_after24h_max"}
    ]
    model = model.merge(outcomes[["stay_id"] + outcome_cols], on="stay_id", how="left")
    return model


def _event_counts(outcomes: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    event_cols = [
        "death_after_24h",
        "invasive_mv_ge_72h_after24h",
        "severe_aki_creatinine_v1",
        "rrt_after_24h",
        "severe_aki_or_rrt_v1",
        "vasopressor_ge_24h_after24h",
        "icu_los_ge_7d",
        "mcrd_strict_a",
        "mcrd_with_los",
    ]
    out = {}
    n = max(len(outcomes), 1)
    for col in event_cols:
        if col in outcomes:
            count = int(outcomes[col].fillna(0).sum())
            out[col] = {"n": count, "pct": round(100.0 * count / n, 2)}
    return out


def write_quality_report(
    config: MimicCvicuConfig,
    cohort: pd.DataFrame,
    outcomes: Optional[pd.DataFrame],
    counts: Dict[str, int],
) -> None:
    config.out_dir.mkdir(parents=True, exist_ok=True)
    report = ["# CV-ICU MCRD MIMIC-IV Data Quality Report", ""]
    report.append(f"- Version: `{config.version}`")
    report.append(f"- Cohort rows: {len(cohort):,}")
    if config.notes:
        report.append(f"- Notes: {'; '.join(config.notes)}")
    report.extend(["", "## Cohort Counts", ""])
    report.append("| metric | n |")
    report.append("| --- | ---: |")
    for key, value in counts.items():
        report.append(f"| {key} | {value:,} |")
    if outcomes is not None:
        report.extend(["", "## Event Prevalence", ""])
        report.append("| event | n | pct |")
        report.append("| --- | ---: | ---: |")
        for key, value in _event_counts(outcomes).items():
            report.append(f"| {key} | {value['n']:,} | {value['pct']:.2f} |")
        report.extend(["", "## AKI Definition", ""])
        report.append(
            "`severe_aki_creatinine_v1` is post-24h creatinine max >= 2x first-24h "
            "minimum creatinine and >= 1.5 mg/dL. `severe_aki_or_rrt_v1` adds any "
            "RRT/CRRT after 24h. KDIGO creatinine stage is also emitted; urine-output "
            "KDIGO is reserved until hourly urine coverage checks are finalized."
        )
    (config.out_dir / "data_quality_report.md").write_text("\n".join(report) + "\n")


def run_mimic_pipeline(config: MimicCvicuConfig) -> None:
    config.out_dir.mkdir(parents=True, exist_ok=True)
    cohort, counts = build_cohort(config)
    cohort.to_parquet(config.out_dir / "cohort.parquet", index=False)
    (config.out_dir / "cohort_counts.json").write_text(json.dumps(counts, indent=2))
    if config.cohort_only:
        write_quality_report(config, cohort, None, counts)
        print(f"[done] cohort-only output: {config.out_dir}", flush=True)
        return

    lab = build_lab_summaries(config, cohort)
    lab.to_parquet(config.out_dir / "lab_summaries.parquet", index=False)

    if config.skip_chartevents:
        hourly = pd.DataFrame(columns=["stay_id", "hour"])
        chart_features = pd.DataFrame(columns=["stay_id"])
        config.notes.append("skip_chartevents=True")
    else:
        hourly = build_chartevent_hourly_0_24(config, cohort)
        hourly.to_parquet(config.out_dir / "hourly_0_24.parquet", index=False)
        chart_features = summarize_hourly_0_24(hourly)
    chart_features.to_parquet(config.out_dir / "features_chart_0_24.parquet", index=False)

    urine = build_urine_summaries(config, cohort)
    urine.to_parquet(config.out_dir / "urine_summaries.parquet", index=False)

    invasive_mv = build_procedure_exposure(config, cohort, INVASIVE_VENT_PROCEDURE_ITEMS, "invasive_mv")
    invasive_mv.to_parquet(config.out_dir / "invasive_mv_exposure.parquet", index=False)
    noninvasive_mv = build_procedure_exposure(config, cohort, NONINVASIVE_VENT_PROCEDURE_ITEMS, "noninvasive_mv")
    noninvasive_mv.to_parquet(config.out_dir / "noninvasive_mv_exposure.parquet", index=False)
    rrt = build_procedure_exposure(config, cohort, RRT_PROCEDURE_ITEMS, "rrt")
    rrt.to_parquet(config.out_dir / "rrt_exposure.parquet", index=False)
    vasopressor = build_vasopressor_exposure(config, cohort)
    vasopressor.to_parquet(config.out_dir / "vasopressor_exposure.parquet", index=False)

    outcomes = build_outcomes(cohort, lab, invasive_mv, rrt, vasopressor)
    outcomes.to_parquet(config.out_dir / "outcomes_after24.parquet", index=False)
    split = build_patient_split(cohort, outcomes, config.seed)
    split.to_parquet(config.out_dir / "split_patient_level.parquet", index=False)

    model_static = build_model_static(
        cohort=cohort,
        outcomes=outcomes,
        split=split,
        chart_features=chart_features,
        lab_features=lab,
        urine=urine,
        invasive_mv=invasive_mv,
        noninvasive_mv=noninvasive_mv,
        vasopressor=vasopressor,
    )
    outcome_feature_block = [c for c in outcomes.columns if c not in {"subject_id", "hadm_id", "stay_id"}]
    features_0_24 = model_static.drop(columns=[c for c in outcome_feature_block if c in model_static.columns])
    features_0_24.to_parquet(config.out_dir / "features_0_24.parquet", index=False)
    model_static.to_parquet(config.out_dir / "model_static.parquet", index=False)

    write_quality_report(config, cohort, outcomes, counts)
    print(f"[done] MIMIC CV-ICU MCRD output: {config.out_dir}", flush=True)
