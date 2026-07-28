#!/usr/bin/env python3
"""Export labeled PyHealth eICU task feature tables for TRL reward experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyhealth"))

from pyhealth.datasets import eICUDataset, split_by_patient
from pyhealth.datasets.sample_dataset import SampleDataset
from pyhealth.tasks import LengthOfStayPredictioneICU, MortalityPredictionEICU, ReadmissionPredictionEICU

from medfactorgen.pyhealth_bridge.eicu_continuous_los import build_continuous_feature_frame  # noqa: E402
DEFAULT_LOS_TASK_CACHE = (
    ROOT
    / "datasets"
    / "cache"
    / "pyhealth_eicu_los"
    / "cb058dc5-3eb5-5225-b1dc-24446de0919b"
    / "tasks"
    / "LengthOfStayPredictioneICU_345a1f10-1034-5656-af23-2289094c098b"
)

TASKS = {
    "los": {
        "task_cls": LengthOfStayPredictioneICU,
        "task_name": "LengthOfStayPredictioneICU",
        "label_col": "los",
        "default_feature_cache_dev": ROOT / "datasets" / "cache" / "pyhealth_eicu_los_continuous24" / "features_dev.parquet",
        "default_feature_cache_full": ROOT / "datasets" / "cache" / "pyhealth_eicu_los_continuous24" / "features_full.parquet",
        "default_pyhealth_feature_cache_dev": ROOT / "datasets" / "cache" / "pyhealth_eicu_table_features" / "los_features_dev.parquet",
        "default_pyhealth_feature_cache_full": ROOT / "datasets" / "cache" / "pyhealth_eicu_table_features" / "los_features_full.parquet",
        "default_output": ROOT / "datasets" / "cache" / "trl_pyhealth_los" / "eicu_los_continuous24_labeled.parquet",
    },
    "mortality": {
        "task_cls": MortalityPredictionEICU,
        "task_name": "MortalityPredictionEICU",
        "label_col": "mortality",
        "default_feature_cache_dev": ROOT / "datasets" / "cache" / "trl_pyhealth_eicu_features" / "mortality_features_dev.parquet",
        "default_feature_cache_full": ROOT / "datasets" / "cache" / "trl_pyhealth_eicu_features" / "mortality_features_full.parquet",
        "default_pyhealth_feature_cache_dev": ROOT / "datasets" / "cache" / "pyhealth_eicu_table_features" / "mortality_features_dev.parquet",
        "default_pyhealth_feature_cache_full": ROOT / "datasets" / "cache" / "pyhealth_eicu_table_features" / "mortality_features_full.parquet",
        "default_output": ROOT / "datasets" / "cache" / "trl_pyhealth_eicu" / "mortality_continuous24_labeled.parquet",
    },
    "readmission": {
        "task_cls": ReadmissionPredictionEICU,
        "task_name": "ReadmissionPredictionEICU",
        "label_col": "readmission",
        "default_feature_cache_dev": ROOT / "datasets" / "cache" / "trl_pyhealth_eicu_features" / "readmission_features_dev.parquet",
        "default_feature_cache_full": ROOT / "datasets" / "cache" / "trl_pyhealth_eicu_features" / "readmission_features_full.parquet",
        "default_pyhealth_feature_cache_dev": ROOT / "datasets" / "cache" / "pyhealth_eicu_table_features" / "readmission_features_dev.parquet",
        "default_pyhealth_feature_cache_full": ROOT / "datasets" / "cache" / "pyhealth_eicu_table_features" / "readmission_features_full.parquet",
        "default_output": ROOT / "datasets" / "cache" / "trl_pyhealth_eicu" / "readmission_continuous24_labeled.parquet",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASKS), default="los")
    parser.add_argument("--root", default=str(ROOT.parent / "eicu" / "EICU 2.0"))
    parser.add_argument("--cache-dir", default=str(ROOT / "datasets" / "cache" / "pyhealth_eicu_los"))
    parser.add_argument("--dev", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dataset-workers", type=int, default=2)
    parser.add_argument("--task-workers", type=int, default=2)
    parser.add_argument("--split-seed", type=int, default=7)
    parser.add_argument(
        "--feature-source",
        choices=["pyhealth_tables", "continuous24"],
        default="pyhealth_tables",
        help=(
            "pyhealth_tables uses only PyHealth task samples from diagnosis/medication/physicalexam; "
            "continuous24 uses extra raw numeric ICU tables such as lab/vitals/apache."
        ),
    )
    parser.add_argument(
        "--add-pyhealth-split",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add a split column using PyHealth split_by_patient([0.8,0.1,0.1]).",
    )
    parser.add_argument(
        "--feature-cache",
        default=None,
        help="Continuous first-24h feature parquet. Defaults to a task-specific cache.",
    )
    parser.add_argument(
        "--sample-cache",
        default=None,
        help="Optional PyHealth SampleDataset .ld directory. If omitted, the PyHealth task is built or read from cache.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output parquet path. Defaults to a task-specific labeled cache.",
    )
    parser.add_argument(
        "--feature-map-output",
        default=None,
        help="Optional JSON path for PyHealth encoded feature column to original code/name mapping.",
    )
    parser.add_argument(
        "--semantic-feature-columns",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Rename encoded feature columns into short semantic identifiers, e.g. "
            "conditions_code_10_count -> dx_2768_e876_count. A feature map with "
            "original_column and description is written alongside the parquet."
        ),
    )
    parser.add_argument(
        "--semantic-name-max-chars",
        type=int,
        default=48,
        help="Maximum token-derived slug length used inside semantic feature names.",
    )
    parser.add_argument(
        "--temporal-summary-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For PyHealth table features, add event-sequence first/last/early/late/history summary features.",
    )
    parser.add_argument(
        "--temporal-code-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="For PyHealth table features, add first/last/early/late/history features for frequent code IDs.",
    )
    parser.add_argument(
        "--temporal-code-limit",
        type=int,
        default=256,
        help="Per-modality encoded token limit for temporal code features; 0 keeps all observed IDs.",
    )
    return parser.parse_args()


def resolve_los_sample_cache(path: str | None) -> Path:
    if path:
        sample_cache = Path(path)
    else:
        matches = sorted(DEFAULT_LOS_TASK_CACHE.glob("samples_*.ld"))
        if not matches:
            raise FileNotFoundError(f"No samples_*.ld cache found under {DEFAULT_LOS_TASK_CACHE}")
        sample_cache = matches[0]
    if not sample_cache.exists():
        raise FileNotFoundError(sample_cache)
    return sample_cache


def as_python_int(value) -> int:
    return int(value.item() if hasattr(value, "item") else value)


def resolve_feature_path(args: argparse.Namespace, task_info: dict) -> Path:
    if args.feature_cache:
        return Path(args.feature_cache)
    if args.feature_source == "pyhealth_tables":
        path = task_info["default_pyhealth_feature_cache_dev" if args.dev else "default_pyhealth_feature_cache_full"]
        if args.temporal_summary_features or args.temporal_code_features:
            return path.with_name(f"{path.stem}_temporal{path.suffix}")
        return path
    return task_info["default_feature_cache_dev" if args.dev else "default_feature_cache_full"]


def flatten_codes(value) -> list[int]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().flatten().tolist()
    elif hasattr(value, "flatten") and not isinstance(value, list):
        value = value.flatten().tolist()
    if isinstance(value, (int, float)):
        value = [value]
    codes = []
    for item in value or []:
        code = int(item.item() if hasattr(item, "item") else item)
        if code > 0:
            codes.append(code)
    return codes


def selected_token_ids(sample_dataset, modalities: tuple[str, ...], limit: int) -> dict[str, set[int]]:
    counts = {modality: Counter() for modality in modalities}
    for sample in sample_dataset:
        for modality in modalities:
            counts[modality].update(code for code in flatten_codes(sample.get(modality, [])) if int(code) > 1)
    selected = {}
    for modality in modalities:
        common = counts[modality].most_common(None if limit == 0 else max(0, int(limit)))
        selected[modality] = {int(code) for code, _ in common}
    return selected


def temporal_event_slices(codes: list[int]) -> dict[str, list[int]]:
    if not codes:
        codes = []
    n_items = len(codes)
    if n_items == 0:
        return {"first": [], "last": [], "early": [], "late": [], "history": []}
    edge = max(1, int(math.ceil(0.25 * n_items)))
    midpoint = max(1, (n_items + 1) // 2)
    return {
        "first": codes[:edge],
        "last": codes[-edge:],
        "early": codes[:midpoint],
        "late": codes[midpoint:] if midpoint < n_items else codes[-edge:],
        "history": codes[:-edge],
    }


def temporal_event_shape_features(codes: list[int], offsets: list[float], prefix: str) -> dict[str, int | float]:
    slices = temporal_event_slices(codes)
    history_set = set(slices["history"])
    out: dict[str, int | float] = {
        f"{prefix}_event_count": int(len(codes)),
        f"{prefix}_event_unique_count": int(len(set(codes))),
    }
    finite_offsets = [float(value) for value in offsets if pd.notna(value)]
    if finite_offsets:
        out[f"{prefix}_event_span_hours"] = float(max(finite_offsets) - min(finite_offsets)) / 60.0
    for name, slice_codes in slices.items():
        out[f"{prefix}_{name}_count"] = int(len(slice_codes))
        out[f"{prefix}_{name}_unique_count"] = int(len(set(slice_codes)))
    out[f"{prefix}_late_minus_early_count"] = int(out[f"{prefix}_late_count"] - out[f"{prefix}_early_count"])
    out[f"{prefix}_last_minus_history_count"] = int(out[f"{prefix}_last_count"] - out[f"{prefix}_history_count"])
    out[f"{prefix}_new_last_count"] = int(sum(1 for code in slices["last"] if code not in history_set))
    out[f"{prefix}_repeat_last_count"] = int(sum(1 for code in slices["last"] if code in history_set))
    return out


def add_temporal_event_code_features(
    row: dict[str, int | float | str],
    codes: list[int],
    modality: str,
    keep_ids: set[int],
) -> None:
    slices = temporal_event_slices(codes)
    history_counts = Counter(code for code in slices["history"] if code in keep_ids)
    for slice_name in ("first", "last", "early", "late", "history"):
        counts = Counter(code for code in slices[slice_name] if code in keep_ids)
        for code, count in counts.items():
            row[f"{modality}_code_{code}_{slice_name}_count"] = int(count)
    last_counts = Counter(code for code in slices["last"] if code in keep_ids)
    for code, count in last_counts.items():
        if history_counts.get(code, 0) == 0:
            row[f"{modality}_code_{code}_new_last_count"] = int(count)


def _processor_token_to_id(sample_dataset, modality: str) -> dict[str, int]:
    processor = getattr(sample_dataset, "input_processors", {}).get(modality)
    code_vocab = getattr(processor, "code_vocab", {}) or {}
    return {str(token): int(index) for token, index in code_vocab.items() if int(index) > 1}


def _read_temporal_events(
    *,
    root: Path,
    file_name: str,
    visit_col: str,
    offset_col: str,
    token_col: str,
    expected_visit_ids: set[str],
    token_to_id: dict[str, int],
    chunksize: int = 500_000,
) -> pd.DataFrame:
    path = root / file_name
    if not path.exists():
        return pd.DataFrame(columns=["visit_id", "offset", "code"])
    parts = []
    usecols = [visit_col, offset_col, token_col]
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize, low_memory=False):
        chunk["visit_id"] = chunk[visit_col].astype(str)
        chunk = chunk[chunk["visit_id"].isin(expected_visit_ids)]
        if chunk.empty:
            continue
        token = chunk[token_col].astype(str)
        chunk["code"] = token.map(token_to_id)
        chunk["offset"] = pd.to_numeric(chunk[offset_col], errors="coerce")
        chunk = chunk.dropna(subset=["code", "offset"])
        if chunk.empty:
            continue
        parts.append(chunk[["visit_id", "offset", "code"]])
    if not parts:
        return pd.DataFrame(columns=["visit_id", "offset", "code"])
    out = pd.concat(parts, ignore_index=True)
    out["code"] = out["code"].astype(int)
    out["offset"] = out["offset"].astype(float)
    return out


def build_event_temporal_feature_frame(
    sample_dataset,
    root: Path,
    expected_visit_ids: set[str],
    temporal_code_ids: dict[str, set[int]],
    *,
    temporal_summary_features: bool,
    temporal_code_features: bool,
) -> pd.DataFrame:
    specs = {
        "conditions": ("diagnosis.csv.gz", "patientunitstayid", "diagnosisoffset", "diagnosisstring"),
        "procedures": ("physicalExam.csv.gz", "patientunitstayid", "physicalexamoffset", "physicalexamvalue"),
        "drugs": ("medication.csv.gz", "patientunitstayid", "drugstartoffset", "drugname"),
    }
    by_visit: dict[str, dict[str, dict[str, list]]] = {
        visit_id: {
            modality: {"codes": [], "offsets": []}
            for modality in specs
        }
        for visit_id in expected_visit_ids
    }
    for modality, (file_name, visit_col, offset_col, token_col) in specs.items():
        events = _read_temporal_events(
            root=root,
            file_name=file_name,
            visit_col=visit_col,
            offset_col=offset_col,
            token_col=token_col,
            expected_visit_ids=expected_visit_ids,
            token_to_id=_processor_token_to_id(sample_dataset, modality),
        )
        if events.empty:
            continue
        events = events.sort_values(["visit_id", "offset"])
        for visit_id, group in events.groupby("visit_id", sort=False):
            slot = by_visit[str(visit_id)][modality]
            slot["codes"] = [int(code) for code in group["code"].tolist()]
            slot["offsets"] = [float(value) for value in group["offset"].tolist()]

    rows = []
    for visit_id in sorted(expected_visit_ids):
        row: dict[str, int | float | str] = {"visit_id": visit_id}
        for modality in specs:
            codes = by_visit[visit_id][modality]["codes"]
            offsets = by_visit[visit_id][modality]["offsets"]
            if temporal_summary_features:
                row.update(temporal_event_shape_features(codes, offsets, modality))
            if temporal_code_features:
                add_temporal_event_code_features(row, codes, modality, temporal_code_ids.get(modality, set()))
        rows.append(row)
    frame = pd.DataFrame(rows).fillna(0)
    frame = frame.set_index("visit_id")
    frame.index = frame.index.astype(str)
    frame.index.name = "visit_id"
    return frame


def pyhealth_code_feature_map(
    sample_dataset,
    feature_columns: list[str] | None = None,
    *,
    temporal_summary_features: bool = False,
    temporal_code_ids: dict[str, set[int]] | None = None,
) -> dict:
    """Build a column-level map from encoded PyHealth code features to original tokens."""

    feature_set = set(feature_columns or [])
    modalities = ("conditions", "procedures", "drugs")
    features = {}
    vocabularies = {}
    for modality in modalities:
        aggregate_items = [
            ("count", "total encoded token count"),
            ("unique_count", "number of unique encoded tokens"),
        ]
        if temporal_summary_features:
            aggregate_items.extend(
                [
                    ("event_count", "number of timestamped events"),
                    ("event_unique_count", "number of unique timestamped event tokens"),
                    ("event_span_hours", "time span between first and last event in hours"),
                    ("first_count", "encoded token count in the first event quartile"),
                    ("first_unique_count", "unique encoded tokens in the first event quartile"),
                    ("last_count", "encoded token count in the last event quartile"),
                    ("last_unique_count", "unique encoded tokens in the last event quartile"),
                    ("early_count", "encoded token count in the early half of events"),
                    ("early_unique_count", "unique encoded tokens in the early half of events"),
                    ("late_count", "encoded token count in the late half of events"),
                    ("late_unique_count", "unique encoded tokens in the late half of events"),
                    ("history_count", "encoded token count before the last event quartile"),
                    ("history_unique_count", "unique encoded tokens before the last event quartile"),
                    ("late_minus_early_count", "late-half count minus early-half count"),
                    ("last_minus_history_count", "last quartile count minus prior-history count"),
                    ("new_last_count", "last-quartile token count not seen in prior history"),
                    ("repeat_last_count", "last-quartile token count already seen in prior history"),
                ]
            )
        for suffix, description in aggregate_items:
            column = f"{modality}_{suffix}"
            if not feature_set or column in feature_set:
                features[column] = {
                    "column": column,
                    "modality": modality,
                    "encoded_id": None,
                    "token": description,
                    "description": description,
                    "aggregate": True,
                    "temporal": suffix not in {"count", "unique_count"},
                }
        processor = getattr(sample_dataset, "input_processors", {}).get(modality)
        code_vocab = getattr(processor, "code_vocab", {}) or {}
        inverse_vocab = {int(index): str(token) for token, index in code_vocab.items()}
        vocabularies[modality] = {
            str(index): token for index, token in sorted(inverse_vocab.items()) if int(index) > 1
        }
        for index, token in sorted(inverse_vocab.items()):
            if index <= 1:
                continue
            column = f"{modality}_code_{index}_count"
            if feature_set and column not in feature_set:
                continue
            features[column] = {
                "column": column,
                "modality": modality,
                "encoded_id": int(index),
                "token": token,
            }
        for index in sorted((temporal_code_ids or {}).get(modality, set())):
            token = inverse_vocab.get(index, str(index))
            for suffix, description in (
                ("first_count", "encoded token count in the first event quartile"),
                ("last_count", "encoded token count in the last event quartile"),
                ("early_count", "encoded token count in the early half of events"),
                ("late_count", "encoded token count in the late half of events"),
                ("history_count", "encoded token count before the last event quartile"),
                ("new_last_count", "last-quartile token count not seen in prior history"),
            ):
                column = f"{modality}_code_{index}_{suffix}"
                if feature_set and column not in feature_set:
                    continue
                features[column] = {
                    "column": column,
                    "modality": modality,
                    "encoded_id": int(index),
                    "token": token,
                    "description": f"{description}: {token}",
                    "temporal": True,
                    "temporal_suffix": suffix,
                }

    return {
        "feature_type": "pyhealth_table_code_counts_temporal" if (temporal_summary_features or temporal_code_ids) else "pyhealth_table_code_counts",
        "modalities": list(modalities),
        "features": features,
        "vocabularies": vocabularies,
    }


def _clean_description(value: object, max_chars: int = 120) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 1)].rstrip() + "..."


def _safe_slug(value: object, max_chars: int = 48) -> str:
    text = str(value or "").lower()
    text = text.replace("&&", " and ")
    text = re.sub(r"[^0-9a-zA-Z]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = "unknown"
    if len(text) > max_chars:
        text = text[:max_chars].rstrip("_")
    return text or "unknown"


def _short_hash(value: object) -> str:
    return hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:6]


def _load_eicu_condition_descriptions(root: Path) -> dict[str, str]:
    path = root / "diagnosis.csv.gz"
    if not path.exists():
        return {}
    try:
        frame = pd.read_csv(path, usecols=["icd9code", "diagnosisstring"])
    except Exception:
        return {}
    frame = frame.dropna(subset=["icd9code", "diagnosisstring"])
    descriptions: dict[str, str] = {}
    for code, group in frame.groupby(frame["icd9code"].astype(str)):
        values = group["diagnosisstring"].astype(str)
        if values.empty:
            continue
        descriptions[code] = str(values.value_counts().index[0])
    return descriptions


def enrich_feature_descriptions(feature_map: dict, root: Path) -> dict:
    """Add concise human-readable descriptions to a PyHealth feature map."""

    condition_descriptions = _load_eicu_condition_descriptions(root)
    features = feature_map.get("features", {})
    if not isinstance(features, dict):
        return feature_map
    modality_labels = {
        "conditions": "diagnosis",
        "procedures": "physical exam",
        "drugs": "medication",
    }
    for item in features.values():
        if not isinstance(item, dict):
            continue
        if item.get("aggregate"):
            modality = str(item.get("modality") or "clinical")
            token = str(item.get("token") or "")
            item["description"] = _clean_description(f"{modality} {token}")
            continue
        modality = str(item.get("modality") or "")
        token = str(item.get("token") or "")
        label = modality_labels.get(modality, modality or "feature")
        if modality == "conditions" and token in condition_descriptions:
            item["description"] = _clean_description(f"{label}: {condition_descriptions[token]} [{token}]")
        elif modality == "procedures":
            compact = token.replace("notes/Progress Notes/Physical Exam/Physical Exam/", "")
            item["description"] = _clean_description(f"{label}: {compact}")
        elif modality == "drugs":
            item["description"] = _clean_description(f"{label}: {token}")
        else:
            item["description"] = _clean_description(f"{label}: {token}")
    return feature_map


def semantic_feature_name(item: dict, max_chars: int) -> str:
    modality = str(item.get("modality") or "feature")
    token = str(item.get("token") or item.get("column") or "")
    encoded_id = item.get("encoded_id")
    suffix = str(item.get("temporal_suffix") or "count")
    if item.get("aggregate"):
        return str(item.get("column"))
    if modality == "conditions":
        return f"dx_{_safe_slug(token, max_chars)}_{suffix}"
    if modality == "procedures":
        return f"exam_{encoded_id}_{_safe_slug(token.split('/')[-1] or token, max_chars)}_{suffix}"
    if modality == "drugs":
        return f"drug_{encoded_id}_{_safe_slug(token, max_chars)}_{suffix}"
    return f"{_safe_slug(modality, 16)}_{encoded_id}_{_safe_slug(token, max_chars)}_{suffix}"


def semanticize_labeled_frame(
    labeled: pd.DataFrame,
    feature_map: dict,
    max_chars: int,
) -> tuple[pd.DataFrame, dict]:
    """Rename feature columns and update the feature map to the semantic names."""

    features = feature_map.get("features", {})
    if not isinstance(features, dict):
        return labeled, feature_map

    used = set(labeled.columns)
    renames: dict[str, str] = {}
    semantic_features: dict[str, dict] = {}
    for old_column, raw_item in features.items():
        if not isinstance(raw_item, dict):
            continue
        old_column = str(old_column)
        if old_column not in labeled.columns:
            continue
        new_column = semantic_feature_name(raw_item, max_chars=max_chars)
        if new_column != old_column:
            used.discard(old_column)
            base = new_column
            collision = 2
            while new_column in used:
                suffix = f"_{_short_hash(old_column)}" if collision == 2 else f"_{collision}"
                new_column = f"{base.removesuffix('_count')}{suffix}_count"
                collision += 1
            used.add(new_column)
            renames[old_column] = new_column
        else:
            used.add(new_column)

        item = dict(raw_item)
        item["original_column"] = old_column
        item["column"] = renames.get(old_column, old_column)
        item["semantic_column"] = item["column"]
        semantic_features[str(item["column"])] = item

    if renames:
        labeled = labeled.rename(columns=renames)
    feature_map = dict(feature_map)
    feature_map["features"] = semantic_features
    feature_map["semantic_feature_columns"] = True
    feature_map["semantic_rename_count"] = len(renames)
    return labeled, feature_map


def build_pyhealth_table_feature_frame(
    sample_dataset,
    cache_path: Path,
    expected_visit_ids: set[str] | None = None,
    use_cache: bool = True,
    *,
    root: Path | None = None,
    temporal_summary_features: bool = False,
    temporal_code_features: bool = False,
    temporal_code_limit: int = 256,
) -> pd.DataFrame:
    if use_cache and cache_path.exists():
        cached = pd.read_parquet(cache_path)
        cached.index = cached.index.astype(str)
        if expected_visit_ids is None:
            return cached
        missing = expected_visit_ids.difference(cached.index)
        if not missing:
            return cached
        print(
            f"[export] ignoring stale feature cache {cache_path}: "
            f"missing {len(missing)} of {len(expected_visit_ids)} expected visit_ids",
            flush=True,
        )

    rows = []
    modalities = ("conditions", "procedures", "drugs")
    for sample in sample_dataset:
        visit_id = sample.get("visit_id")
        if visit_id is None:
            continue
        row = {"visit_id": str(visit_id)}
        for modality in modalities:
            codes = flatten_codes(sample.get(modality, []))
            counts = Counter(codes)
            row[f"{modality}_count"] = len(codes)
            row[f"{modality}_unique_count"] = len(counts)
            for code, count in counts.items():
                row[f"{modality}_code_{code}_count"] = count
        rows.append(row)

    if not rows:
        raise RuntimeError("No PyHealth table-derived features were created.")
    features = pd.DataFrame(rows).fillna(0)
    features = features.set_index("visit_id")
    features.index = features.index.astype(str)
    features.index.name = "visit_id"

    if temporal_summary_features or temporal_code_features:
        if root is None:
            raise ValueError("root is required when temporal PyHealth table features are enabled")
        temporal_ids = selected_token_ids(
            sample_dataset,
            modalities,
            limit=int(temporal_code_limit),
        )
        temporal = build_event_temporal_feature_frame(
            sample_dataset,
            root=root,
            expected_visit_ids=expected_visit_ids or set(features.index.astype(str)),
            temporal_code_ids=temporal_ids,
            temporal_summary_features=temporal_summary_features,
            temporal_code_features=temporal_code_features,
        )
        features = features.join(temporal, how="left").fillna(0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(cache_path)
    return features


def build_split_map(sample_dataset, seed: int) -> dict[str, str]:
    train_dataset, val_dataset, test_dataset = split_by_patient(sample_dataset, [0.8, 0.1, 0.1], seed=seed)
    split_map = {}
    for split_name, dataset in (("train", train_dataset), ("val", val_dataset), ("test", test_dataset)):
        for sample in dataset:
            visit_id = sample.get("visit_id")
            if visit_id is not None:
                split_map[str(visit_id)] = split_name
    return split_map


def load_sample_dataset(args: argparse.Namespace, task_info: dict):
    if args.sample_cache:
        return SampleDataset(
            path=str(resolve_los_sample_cache(args.sample_cache)),
            dataset_name="eicu",
            task_name=task_info["task_name"],
        )
    if args.task == "los" and args.dev:
        try:
            return SampleDataset(
                path=str(resolve_los_sample_cache(None)),
                dataset_name="eicu",
                task_name=task_info["task_name"],
            )
        except FileNotFoundError:
            pass

    base_dataset = eICUDataset(
        root=str(Path(args.root).resolve()),
        tables=["diagnosis", "medication", "physicalexam"],
        num_workers=args.dataset_workers,
        cache_dir=str(Path(args.cache_dir).resolve()),
        dev=args.dev,
    )
    return base_dataset.set_task(task_info["task_cls"](), num_workers=args.task_workers)


def main() -> None:
    args = parse_args()
    task_info = TASKS[args.task]
    label_col = task_info["label_col"]
    feature_path = resolve_feature_path(args, task_info)
    output_path = Path(args.output) if args.output else task_info["default_output"]
    if (
        args.output is None
        and args.feature_source == "pyhealth_tables"
        and (args.temporal_summary_features or args.temporal_code_features)
    ):
        output_path = output_path.with_name(f"{output_path.stem}_temporal{output_path.suffix}")
    feature_map_path = Path(args.feature_map_output) if args.feature_map_output else output_path.with_suffix(
        ".feature_map.json"
    )

    sample_dataset = load_sample_dataset(args, task_info)
    split_map = build_split_map(sample_dataset, seed=args.split_seed) if args.add_pyhealth_split else {}
    labels = []
    for sample in sample_dataset:
        visit_id = sample.get("visit_id")
        if visit_id is None:
            continue
        row = {
            "visit_id": str(visit_id),
            "patient_id": str(sample["patient_id"]),
            label_col: as_python_int(sample[label_col]),
        }
        if split_map:
            row["split"] = split_map.get(str(visit_id))
        labels.append(row)
    if not labels:
        raise RuntimeError(f"No labeled samples exported for task={args.task}")

    if args.feature_source == "pyhealth_tables":
        expected_visit_ids = {row["visit_id"] for row in labels}
        features = build_pyhealth_table_feature_frame(
            sample_dataset,
            cache_path=feature_path,
            expected_visit_ids=expected_visit_ids,
            use_cache=True,
            root=Path(args.root).resolve(),
            temporal_summary_features=bool(args.temporal_summary_features),
            temporal_code_features=bool(args.temporal_code_features),
            temporal_code_limit=int(args.temporal_code_limit),
        )
    else:
        reference_samples = [
            {
                "visit_id": row["visit_id"],
                "patient_id": row["patient_id"],
                "los": row.get("los", 0),
            }
            for row in labels
        ]
        features = build_continuous_feature_frame(
            root=Path(args.root).resolve(),
            reference_samples=reference_samples,
            cache_path=feature_path,
            use_cache=True,
        )
        features.index = features.index.astype(str)
        features.index.name = "visit_id"

    label_df = pd.DataFrame(labels).drop_duplicates("visit_id").set_index("visit_id")
    labeled = label_df.join(features, how="inner").reset_index()
    if args.task == "los":
        labeled["long_los"] = (labeled["los"] >= 2).astype(int)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.feature_source == "pyhealth_tables":
        feature_map_path.parent.mkdir(parents=True, exist_ok=True)
        temporal_ids = (
            selected_token_ids(sample_dataset, ("conditions", "procedures", "drugs"), int(args.temporal_code_limit))
            if args.temporal_code_features
            else {}
        )
        feature_map = pyhealth_code_feature_map(
            sample_dataset,
            feature_columns=list(features.columns),
            temporal_summary_features=bool(args.temporal_summary_features),
            temporal_code_ids=temporal_ids,
        )
        feature_map = enrich_feature_descriptions(feature_map, Path(args.root).resolve())
        if args.semantic_feature_columns:
            labeled, feature_map = semanticize_labeled_frame(
                labeled,
                feature_map,
                max_chars=max(8, int(args.semantic_name_max_chars)),
            )
        feature_map.update(
            {
                "task": args.task,
                "output": str(output_path),
                "feature_cache": str(feature_path),
                "feature_count": int(features.shape[1]),
                "temporal_summary_features": bool(args.temporal_summary_features),
                "temporal_code_features": bool(args.temporal_code_features),
                "temporal_code_limit": int(args.temporal_code_limit),
            }
        )
        feature_map_path.write_text(json.dumps(feature_map, indent=2, sort_keys=True) + "\n")
    labeled.to_parquet(output_path, index=False)
    rate_col = "long_los" if args.task == "los" else label_col
    print(
        f"[export] task={args.task} wrote {output_path} rows={len(labeled)} "
        f"feature_source={args.feature_source} features={features.shape[1]} {rate_col}_rate={labeled[rate_col].mean():.3f}",
        flush=True,
    )
    if args.feature_source == "pyhealth_tables":
        print(f"[export] feature_map={feature_map_path}", flush=True)


if __name__ == "__main__":
    main()
