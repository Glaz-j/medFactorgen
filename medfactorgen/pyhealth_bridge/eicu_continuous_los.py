"""Continuous first-24h eICU LOS feature construction for AlphaGen."""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from pyhealth.datasets import eICUDataset
from pyhealth.tasks import LengthOfStayPredictioneICU


LANDMARK_MINUTES = 24 * 60
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


VITAL_PERIODIC_COLS = [
    "temperature",
    "sao2",
    "heartrate",
    "respiration",
    "cvp",
    "etco2",
    "systemicsystolic",
    "systemicdiastolic",
    "systemicmean",
    "pasystolic",
    "padiastolic",
    "pamean",
    "icp",
]

VITAL_APERIODIC_COLS = [
    "noninvasivesystolic",
    "noninvasivediastolic",
    "noninvasivemean",
    "paop",
    "cardiacoutput",
    "cardiacinput",
    "svr",
    "svri",
    "pvr",
    "pvri",
]

APACHE_COLS = [
    "intubated",
    "vent",
    "dialysis",
    "eyes",
    "motor",
    "verbal",
    "meds",
    "urine",
    "wbc",
    "temperature",
    "respiratoryrate",
    "sodium",
    "heartrate",
    "meanbp",
    "ph",
    "hematocrit",
    "creatinine",
    "albumin",
    "pao2",
    "pco2",
    "bun",
    "glucose",
    "bilirubin",
    "fio2",
]

LAB_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "lab_sodium": ("sodium",),
    "lab_potassium": ("potassium",),
    "lab_chloride": ("chloride",),
    "lab_bicarbonate": ("bicarbonate", "hco3", "total co2", "tco2"),
    "lab_bun": ("bun", "blood urea nitrogen"),
    "lab_creatinine": ("creatinine",),
    "lab_glucose": ("glucose",),
    "lab_wbc": ("wbc", "white blood"),
    "lab_hematocrit": ("hematocrit",),
    "lab_hemoglobin": ("hemoglobin", "hgb"),
    "lab_platelets": ("platelet",),
    "lab_bilirubin": ("bilirubin",),
    "lab_albumin": ("albumin",),
    "lab_lactate": ("lactate",),
    "lab_ph": ("ph",),
    "lab_pao2": ("pao2", "pa o2", "po2"),
    "lab_paco2": ("paco2", "pa co2", "pco2"),
}

RESP_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "resp_fio2": ("fio2", "fi02"),
    "resp_peep": ("peep",),
    "resp_mean_airway_pressure": ("mean airway", "map"),
    "resp_peak_pressure": ("peak", "pip"),
    "resp_plateau_pressure": ("plateau",),
    "resp_tidal_volume": ("tidal volume", "set vt", "exhaled vt"),
    "resp_vent_rate": ("vent rate", "set rate", "resp rate"),
}

VASO_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "vaso_norepinephrine": ("norepinephrine", "levophed"),
    "vaso_epinephrine": ("epinephrine",),
    "vaso_dopamine": ("dopamine",),
    "vaso_phenylephrine": ("phenylephrine", "neosynephrine", "neo-synephrine"),
    "vaso_vasopressin": ("vasopressin",),
    "vaso_dobutamine": ("dobutamine",),
    "vaso_milrinone": ("milrinone",),
}


def safe_key(value: str, max_len: int = 80) -> str:
    key = re.sub(r"[^0-9a-zA-Z_]+", "_", value).strip("_").lower()
    if not key:
        key = "feature"
    if key[0].isdigit():
        key = f"f_{key}"
    return key[:max_len]


def _read_filtered_csv(
    root: Path,
    table: str,
    usecols: Sequence[str],
    stay_ids: set[str],
    offset_col: str | None = None,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    parts: List[pd.DataFrame] = []
    path = root / f"{table}.csv.gz"
    for chunk in pd.read_csv(path, usecols=list(usecols), chunksize=chunksize, low_memory=False):
        chunk["patientunitstayid"] = chunk["patientunitstayid"].astype(str)
        chunk = chunk[chunk["patientunitstayid"].isin(stay_ids)]
        if offset_col is not None and not chunk.empty:
            chunk[offset_col] = pd.to_numeric(chunk[offset_col], errors="coerce")
            chunk = chunk[(chunk[offset_col] >= 0) & (chunk[offset_col] <= LANDMARK_MINUTES)]
        if not chunk.empty:
            parts.append(chunk)
    if not parts:
        return pd.DataFrame(columns=list(usecols))
    return pd.concat(parts, ignore_index=True)


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _age_to_float(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip().str.replace(">", "", regex=False)
    return pd.to_numeric(text, errors="coerce")


def _add_summary_features(
    features: pd.DataFrame,
    df: pd.DataFrame,
    value_cols: Sequence[str],
    offset_col: str,
    prefix: str,
) -> None:
    if df.empty:
        return
    df = df.copy()
    df[offset_col] = _to_numeric(df[offset_col])
    for col in value_cols:
        if col not in df.columns:
            continue
        sub = df[["patientunitstayid", offset_col, col]].copy()
        sub[col] = _to_numeric(sub[col])
        sub = sub.dropna(subset=[col])
        if sub.empty:
            continue
        sub = sub.sort_values(["patientunitstayid", offset_col])
        grouped = sub.groupby("patientunitstayid", sort=False)
        name = safe_key(f"{prefix}_{col}")
        features[f"{name}_count"] = grouped[col].count()
        features[f"{name}_mean"] = grouped[col].mean()
        features[f"{name}_min"] = grouped[col].min()
        features[f"{name}_max"] = grouped[col].max()
        features[f"{name}_std"] = grouped[col].std()
        features[f"{name}_first"] = grouped[col].first()
        features[f"{name}_last"] = grouped[col].last()

        def slope(group: pd.DataFrame) -> float:
            if len(group) < 2:
                return np.nan
            x = group[offset_col].to_numpy(dtype=float) / 60.0
            y = group[col].to_numpy(dtype=float)
            x = x - x.mean()
            denom = float((x * x).sum())
            if denom < 1e-9:
                return np.nan
            return float((x * (y - y.mean())).sum() / denom)

        try:
            features[f"{name}_slope_per_hour"] = grouped.apply(slope, include_groups=False)
        except TypeError:
            features[f"{name}_slope_per_hour"] = grouped.apply(slope)


def _match_key(value: Any, patterns: Dict[str, Tuple[str, ...]]) -> str | None:
    text = str(value).lower()
    for key, pats in patterns.items():
        if any(pat in text for pat in pats):
            return key
    return None


def _add_lab_features(features: pd.DataFrame, lab_df: pd.DataFrame) -> None:
    if lab_df.empty:
        return
    lab_df = lab_df.copy()
    lab_df["lab_key"] = lab_df["labname"].map(lambda value: _match_key(value, LAB_PATTERNS))
    lab_df = lab_df[lab_df["lab_key"].notna()].copy()
    lab_df["labresult"] = _to_numeric(lab_df["labresult"])
    lab_df = lab_df.dropna(subset=["labresult"])
    if lab_df.empty:
        return
    for key in sorted(lab_df["lab_key"].unique()):
        sub = lab_df[lab_df["lab_key"] == key][["patientunitstayid", "labresultoffset", "labresult"]]
        _add_summary_features(features, sub, ["labresult"], "labresultoffset", key)


def _add_resp_features(features: pd.DataFrame, resp_df: pd.DataFrame) -> None:
    if resp_df.empty:
        return
    resp_df = resp_df.copy()
    resp_df["resp_key"] = resp_df["respchartvaluelabel"].map(lambda value: _match_key(value, RESP_PATTERNS))
    resp_df = resp_df[resp_df["resp_key"].notna()].copy()
    resp_df["respchartvalue"] = _to_numeric(resp_df["respchartvalue"])
    resp_df = resp_df.dropna(subset=["respchartvalue"])
    if resp_df.empty:
        return
    for key in sorted(resp_df["resp_key"].unique()):
        sub = resp_df[resp_df["resp_key"] == key][["patientunitstayid", "respchartoffset", "respchartvalue"]]
        _add_summary_features(features, sub, ["respchartvalue"], "respchartoffset", key)


def _add_infusion_features(features: pd.DataFrame, infusion_df: pd.DataFrame) -> None:
    if infusion_df.empty:
        return
    infusion_df = infusion_df.copy()
    infusion_df["drug_key"] = infusion_df["drugname"].map(lambda value: _match_key(value, VASO_PATTERNS))
    infusion_df = infusion_df[infusion_df["drug_key"].notna()].copy()
    infusion_df["drugrate"] = _to_numeric(infusion_df["drugrate"])
    infusion_df["infusionrate"] = _to_numeric(infusion_df["infusionrate"])
    if infusion_df.empty:
        return
    for key in sorted(infusion_df["drug_key"].unique()):
        sub = infusion_df[infusion_df["drug_key"] == key]
        grouped = sub.groupby("patientunitstayid")
        features[f"{key}_any"] = grouped.size().clip(upper=1)
        features[f"{key}_drugrate_max"] = grouped["drugrate"].max()
        features[f"{key}_infusionrate_max"] = grouped["infusionrate"].max()


def _coalesce(features: pd.DataFrame, *cols: str) -> pd.Series:
    out = pd.Series(np.nan, index=features.index, dtype=float)
    for col in cols:
        if col in features.columns:
            out = out.combine_first(features[col])
    return out


def _safe_div(numer: pd.Series, denom: pd.Series) -> pd.Series:
    denom = denom.mask(denom.abs() < 1e-6)
    return numer / denom


def _fio2_fraction(value: pd.Series) -> pd.Series:
    out = value.astype(float)
    out = out.mask(out <= 0)
    return out.where(out <= 1.5, out / 100.0)


def _score_range(value: pd.Series, bins: List[Tuple[pd.Series, int]]) -> pd.Series:
    score = pd.Series(0.0, index=value.index)
    for mask, points in bins:
        score = score.mask(mask.fillna(False), points)
    return score


def _add_derived_features(features: pd.DataFrame) -> None:
    hr_mean = _coalesce(features, "vp_heartrate_mean", "apache_heartrate")
    hr_max = _coalesce(features, "vp_heartrate_max", "apache_heartrate")
    rr_mean = _coalesce(features, "vp_respiration_mean", "apache_respiratoryrate")
    rr_max = _coalesce(features, "vp_respiration_max", "apache_respiratoryrate")
    temp_mean = _coalesce(features, "vp_temperature_mean", "apache_temperature")
    spo2_mean = _coalesce(features, "vp_sao2_mean")
    spo2_min = _coalesce(features, "vp_sao2_min")
    sbp_mean = _coalesce(features, "va_noninvasivesystolic_mean", "vp_systemicsystolic_mean")
    sbp_min = _coalesce(features, "va_noninvasivesystolic_min", "vp_systemicsystolic_min")
    dbp_mean = _coalesce(features, "va_noninvasivediastolic_mean", "vp_systemicdiastolic_mean")
    map_mean = _coalesce(features, "va_noninvasivemean_mean", "vp_systemicmean_mean", "apache_meanbp")
    map_min = _coalesce(features, "va_noninvasivemean_min", "vp_systemicmean_min", "apache_meanbp")
    fio2 = _fio2_fraction(_coalesce(features, "resp_fio2_respchartvalue_mean", "apache_fio2"))
    pao2 = _coalesce(features, "lab_pao2_labresult_mean", "apache_pao2")
    pco2 = _coalesce(features, "lab_paco2_labresult_mean", "apache_pco2")
    sodium = _coalesce(features, "lab_sodium_labresult_mean", "apache_sodium")
    chloride = _coalesce(features, "lab_chloride_labresult_mean")
    bicarbonate = _coalesce(features, "lab_bicarbonate_labresult_mean")
    bun = _coalesce(features, "lab_bun_labresult_mean", "apache_bun")
    creatinine = _coalesce(features, "lab_creatinine_labresult_mean", "apache_creatinine")
    glucose = _coalesce(features, "lab_glucose_labresult_mean", "apache_glucose")
    wbc = _coalesce(features, "lab_wbc_labresult_mean", "apache_wbc")
    platelets = _coalesce(features, "lab_platelets_labresult_mean")
    bilirubin = _coalesce(features, "lab_bilirubin_labresult_mean", "apache_bilirubin")
    albumin = _coalesce(features, "lab_albumin_labresult_mean", "apache_albumin")
    ph = _coalesce(features, "lab_ph_labresult_mean", "apache_ph")
    urine = _coalesce(features, "io_outputtotal_max", "apache_urine")
    peep = _coalesce(features, "resp_peep_respchartvalue_mean")
    mean_airway_pressure = _coalesce(features, "resp_mean_airway_pressure_respchartvalue_mean")
    gcs = _coalesce(features, "apache_eyes") + _coalesce(features, "apache_motor") + _coalesce(features, "apache_verbal")

    any_vaso = pd.Series(0.0, index=features.index)
    for key in VASO_PATTERNS:
        col = f"{key}_any"
        if col in features.columns:
            any_vaso = any_vaso.combine(features[col].fillna(0), max)

    features["formula_shock_index_hr_over_sbp"] = _safe_div(hr_mean, sbp_mean)
    features["formula_worst_shock_index_hrmax_over_sbpmin"] = _safe_div(hr_max, sbp_min)
    features["formula_pulse_pressure"] = sbp_mean - dbp_mean
    features["formula_calculated_map"] = (sbp_mean + 2 * dbp_mean) / 3.0
    features["formula_pf_ratio"] = _safe_div(pao2, fio2)
    features["formula_rox_index"] = _safe_div(_safe_div(spo2_mean, fio2), rr_mean)
    features["formula_oxygenation_index"] = _safe_div(fio2 * mean_airway_pressure * 100.0, pao2)
    features["formula_peep_fio2_product"] = peep * fio2
    features["formula_anion_gap"] = sodium - chloride - bicarbonate
    features["formula_bun_creatinine_ratio"] = _safe_div(bun, creatinine)
    features["formula_glucose_sodium_ratio"] = _safe_div(glucose, sodium)
    features["formula_map_deficit_below_70"] = (70.0 - map_min).clip(lower=0)
    features["formula_gcs_total"] = gcs
    features["formula_qsofa_like"] = (
        (rr_mean >= 22).astype(float)
        + (sbp_min <= 100).astype(float)
        + (gcs < 15).astype(float)
    )
    features["formula_sirs_like"] = (
        ((temp_mean > 38) | (temp_mean < 36)).astype(float)
        + (hr_mean > 90).astype(float)
        + ((rr_mean > 20) | (pco2 < 32)).astype(float)
        + ((wbc > 12) | (wbc < 4)).astype(float)
    )

    news_rr = _score_range(
        rr_mean,
        [
            (rr_mean <= 8, 3),
            ((rr_mean >= 9) & (rr_mean <= 11), 1),
            ((rr_mean >= 21) & (rr_mean <= 24), 2),
            (rr_mean >= 25, 3),
        ],
    )
    news_spo2 = _score_range(
        spo2_min,
        [
            (spo2_min <= 91, 3),
            ((spo2_min >= 92) & (spo2_min <= 93), 2),
            ((spo2_min >= 94) & (spo2_min <= 95), 1),
        ],
    )
    news_sbp = _score_range(
        sbp_min,
        [
            (sbp_min <= 90, 3),
            ((sbp_min >= 91) & (sbp_min <= 100), 2),
            ((sbp_min >= 101) & (sbp_min <= 110), 1),
            (sbp_min >= 220, 3),
        ],
    )
    news_hr = _score_range(
        hr_mean,
        [
            (hr_mean <= 40, 3),
            ((hr_mean >= 41) & (hr_mean <= 50), 1),
            ((hr_mean >= 91) & (hr_mean <= 110), 1),
            ((hr_mean >= 111) & (hr_mean <= 130), 2),
            (hr_mean >= 131, 3),
        ],
    )
    news_temp = _score_range(
        temp_mean,
        [
            (temp_mean <= 35.0, 3),
            ((temp_mean > 35.0) & (temp_mean <= 36.0), 1),
            ((temp_mean >= 38.1) & (temp_mean <= 39.0), 1),
            (temp_mean >= 39.1, 2),
        ],
    )
    features["formula_news2_vitals_like"] = news_rr + news_spo2 + news_sbp + news_hr + news_temp

    sofa_resp = _score_range(
        _safe_div(pao2, fio2),
        [
            (_safe_div(pao2, fio2) < 400, 1),
            (_safe_div(pao2, fio2) < 300, 2),
            ((_safe_div(pao2, fio2) < 200) & ((features.get("apache_vent", 0) > 0) | (peep > 0)), 3),
            ((_safe_div(pao2, fio2) < 100) & ((features.get("apache_vent", 0) > 0) | (peep > 0)), 4),
        ],
    )
    sofa_coag = _score_range(
        platelets,
        [
            (platelets < 150, 1),
            (platelets < 100, 2),
            (platelets < 50, 3),
            (platelets < 20, 4),
        ],
    )
    sofa_liver = _score_range(
        bilirubin,
        [
            (bilirubin >= 1.2, 1),
            (bilirubin >= 2.0, 2),
            (bilirubin >= 6.0, 3),
            (bilirubin >= 12.0, 4),
        ],
    )
    sofa_cardio = ((map_min < 70) | (any_vaso > 0)).astype(float)
    sofa_cns = _score_range(
        gcs,
        [
            (gcs < 15, 1),
            (gcs <= 12, 2),
            (gcs <= 9, 3),
            (gcs < 6, 4),
        ],
    )
    sofa_renal = _score_range(
        creatinine,
        [
            (creatinine >= 1.2, 1),
            (creatinine >= 2.0, 2),
            ((creatinine >= 3.5) | (urine < 500), 3),
            ((creatinine >= 5.0) | (urine < 200), 4),
        ],
    )
    features["formula_partial_sofa_like"] = sofa_resp + sofa_coag + sofa_liver + sofa_cardio + sofa_cns + sofa_renal


def _finalize_features(features: pd.DataFrame) -> pd.DataFrame:
    features = features.copy()
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.dropna(axis=1, how="all")

    missing_cols = []
    for col in list(features.columns):
        frac_missing = float(features[col].isna().mean())
        if 0.01 <= frac_missing <= 0.99:
            missing_cols.append(col)
    for col in missing_cols:
        features[f"missing_{col}"] = features[col].isna().astype(float)

    for col in features.columns:
        series = pd.to_numeric(features[col], errors="coerce")
        finite = series[np.isfinite(series)]
        if finite.empty:
            features[col] = 0.0
            continue
        lo, hi = finite.quantile([0.005, 0.995])
        series = series.clip(lower=lo, upper=hi)
        features[col] = series.fillna(finite.median())

    nunique = features.nunique(dropna=False)
    features = features.loc[:, nunique > 1]
    features.columns = [safe_key(col, max_len=96) for col in features.columns]
    return features.astype(float)


def build_reference_los_dataset(
    root: Path,
    cache_dir: Path,
    dev: bool = True,
    dataset_workers: int = 2,
    task_workers: int = 2,
):
    base_dataset = eICUDataset(
        root=str(root),
        tables=["diagnosis", "medication", "physicalexam"],
        num_workers=dataset_workers,
        cache_dir=str(cache_dir),
        dev=dev,
    )
    return base_dataset.set_task(LengthOfStayPredictioneICU(), num_workers=task_workers)


def extract_reference_samples(sample_dataset) -> List[Dict[str, Any]]:
    samples = []
    for sample in sample_dataset:
        samples.append(
            {
                "visit_id": str(sample["visit_id"]),
                "patient_id": str(sample["patient_id"]),
                "los": int(sample["los"].item() if hasattr(sample["los"], "item") else sample["los"]),
            }
        )
    return samples


def build_continuous_feature_frame(
    root: Path,
    reference_samples: Sequence[Dict[str, Any]],
    cache_path: Path | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    if use_cache and cache_path is not None and cache_path.exists():
        return pd.read_parquet(cache_path)

    stay_ids = {str(sample["visit_id"]) for sample in reference_samples}
    features = pd.DataFrame(index=sorted(stay_ids))
    features.index.name = "visit_id"

    patient = _read_filtered_csv(
        root,
        "patient",
        ["patientunitstayid", "gender", "age", "admissionheight", "admissionweight", "hospitaladmitoffset", "unitvisitnumber"],
        stay_ids,
    ).set_index("patientunitstayid")
    if not patient.empty:
        features["demo_age"] = _age_to_float(patient["age"])
        features["demo_height_cm"] = _to_numeric(patient["admissionheight"])
        features["demo_weight_kg"] = _to_numeric(patient["admissionweight"])
        features["demo_bmi"] = features["demo_weight_kg"] / ((features["demo_height_cm"] / 100.0) ** 2)
        features["demo_male"] = patient["gender"].astype(str).str.lower().eq("male").astype(float)
        features["demo_female"] = patient["gender"].astype(str).str.lower().eq("female").astype(float)
        features["demo_hospital_admit_offset_hours"] = _to_numeric(patient["hospitaladmitoffset"]) / 60.0
        features["demo_unit_visit_number"] = _to_numeric(patient["unitvisitnumber"])

    vp = _read_filtered_csv(
        root,
        "vitalPeriodic",
        ["patientunitstayid", "observationoffset", *VITAL_PERIODIC_COLS],
        stay_ids,
        "observationoffset",
    )
    _add_summary_features(features, vp, VITAL_PERIODIC_COLS, "observationoffset", "vp")

    va = _read_filtered_csv(
        root,
        "vitalAperiodic",
        ["patientunitstayid", "observationoffset", *VITAL_APERIODIC_COLS],
        stay_ids,
        "observationoffset",
    )
    _add_summary_features(features, va, VITAL_APERIODIC_COLS, "observationoffset", "va")

    lab = _read_filtered_csv(
        root,
        "lab",
        ["patientunitstayid", "labresultoffset", "labname", "labresult"],
        stay_ids,
        "labresultoffset",
    )
    _add_lab_features(features, lab)

    resp = _read_filtered_csv(
        root,
        "respiratoryCharting",
        ["patientunitstayid", "respchartoffset", "respchartvaluelabel", "respchartvalue"],
        stay_ids,
        "respchartoffset",
    )
    _add_resp_features(features, resp)

    io = _read_filtered_csv(
        root,
        "intakeOutput",
        ["patientunitstayid", "intakeoutputoffset", "intaketotal", "outputtotal", "dialysistotal", "nettotal"],
        stay_ids,
        "intakeoutputoffset",
    )
    _add_summary_features(features, io, ["intaketotal", "outputtotal", "dialysistotal", "nettotal"], "intakeoutputoffset", "io")

    apache = _read_filtered_csv(
        root,
        "apacheApsVar",
        ["patientunitstayid", *APACHE_COLS],
        stay_ids,
    ).set_index("patientunitstayid")
    for col in APACHE_COLS:
        if col in apache.columns:
            values = _to_numeric(apache[col]).replace(-1, np.nan)
            features[f"apache_{col}"] = values

    infusion = _read_filtered_csv(
        root,
        "infusionDrug",
        ["patientunitstayid", "infusionoffset", "drugname", "drugrate", "infusionrate"],
        stay_ids,
        "infusionoffset",
    )
    _add_infusion_features(features, infusion)

    _add_derived_features(features)
    features = _finalize_features(features)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        features.to_parquet(cache_path)
    return features


def make_continuous_samples(
    reference_samples: Sequence[Dict[str, Any]],
    features: pd.DataFrame,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    feature_names = list(features.columns)
    samples = []
    for sample in reference_samples:
        visit_id = str(sample["visit_id"])
        if visit_id not in features.index:
            continue
        row = features.loc[visit_id]
        out = {
            "visit_id": visit_id,
            "patient_id": str(sample["patient_id"]),
            "los": int(sample["los"]),
        }
        for feature_name in feature_names:
            out[feature_name] = float(row[feature_name])
        samples.append(out)
    return samples, feature_names


def build_continuous_los_samples(
    root: Path,
    cache_dir: Path,
    feature_cache_path: Path,
    dev: bool = True,
    dataset_workers: int = 2,
    task_workers: int = 2,
    use_cache: bool = True,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    reference_dataset = build_reference_los_dataset(
        root=root,
        cache_dir=cache_dir,
        dev=dev,
        dataset_workers=dataset_workers,
        task_workers=task_workers,
    )
    reference_samples = extract_reference_samples(reference_dataset)
    features = build_continuous_feature_frame(
        root=root,
        reference_samples=reference_samples,
        cache_path=feature_cache_path,
        use_cache=use_cache,
    )
    return make_continuous_samples(reference_samples, features)
