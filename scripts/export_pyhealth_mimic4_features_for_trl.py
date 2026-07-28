#!/usr/bin/env python3
"""Export labeled PyHealth MIMIC-IV EHR task feature tables for TRL runs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pyhealth"))
sys.path.insert(0, str(ROOT))

from pyhealth.datasets import MIMIC4Dataset, split_by_patient  # noqa: E402
from pyhealth.tasks import (  # noqa: E402
    LengthOfStayPredictionMIMIC4,
    MortalityPredictionMIMIC4,
    ReadmissionPredictionMIMIC4,
)


DEFAULT_ROOT = ROOT / "datasets" / "raw" / "mimic-iv-3.1"
DEFAULT_CACHE_DIR = ROOT / "datasets" / "cache" / "pyhealth_mimic4_ehr"
DEFAULT_OUTPUT_DIR = ROOT / "datasets" / "cache" / "trl_pyhealth_mimic4"

TASKS = {
    "mortality": {
        "task_cls": MortalityPredictionMIMIC4,
        "task_name": "MortalityPredictionMIMIC4",
        "label_col": "mortality",
    },
    "readmission": {
        "task_cls": ReadmissionPredictionMIMIC4,
        "task_name": "ReadmissionPredictionMIMIC4",
        "label_col": "readmission",
    },
    "los": {
        "task_cls": LengthOfStayPredictionMIMIC4,
        "task_name": "LengthOfStayPredictionMIMIC4",
        "label_col": "los",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--output", default=None)
    parser.add_argument("--feature-map-output", default=None)
    parser.add_argument("--dev", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dataset-workers", type=int, default=2)
    parser.add_argument("--task-workers", type=int, default=2)
    parser.add_argument("--split-seed", type=int, default=7)
    parser.add_argument(
        "--feature-code-limit",
        type=int,
        default=1024,
        help="Keep the top N token IDs per modality as count features; 0 keeps all observed IDs.",
    )
    parser.add_argument(
        "--temporal-summary-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add visit-sequence summary features such as first/last/early/late counts.",
    )
    parser.add_argument(
        "--temporal-code-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add first/last/early/late count features for selected code IDs.",
    )
    parser.add_argument(
        "--temporal-code-limit",
        type=int,
        default=None,
        help="Per-modality token limit for temporal code features. Defaults to --feature-code-limit.",
    )
    return parser.parse_args()


def tensor_to_list(value: Any) -> list[Any]:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "flatten") and not isinstance(value, list):
        value = value.flatten().tolist()
    if isinstance(value, (str, int, float)):
        return [value]
    out = []
    for item in value or []:
        if isinstance(item, list):
            out.extend(tensor_to_list(item))
        elif hasattr(item, "detach") or hasattr(item, "flatten"):
            out.extend(tensor_to_list(item))
        else:
            out.append(item)
    return out


def positive_codes(value: Any) -> list[int]:
    codes = []
    for item in tensor_to_list(value):
        try:
            code = int(item.item() if hasattr(item, "item") else item)
        except (TypeError, ValueError):
            continue
        if code > 1:
            codes.append(code)
    return codes


def positive_codes_by_visit(value: Any) -> list[list[int]]:
    """Preserve the outer visit axis when PyHealth returns visit-level tensors."""

    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "shape") and not isinstance(value, list):
        import numpy as np

        arr = np.asarray(value)
        if arr.ndim == 0:
            rows = [arr.reshape(-1)]
        elif arr.ndim == 1:
            rows = [arr.reshape(-1)]
        else:
            rows = [row.reshape(-1) for row in arr]
        visits: list[list[int]] = []
        for row in rows:
            codes = []
            for item in row.tolist():
                try:
                    code = int(item)
                except (TypeError, ValueError):
                    continue
                if code > 1:
                    codes.append(code)
            visits.append(codes)
        return visits

    if isinstance(value, list) and value and any(isinstance(item, (list, tuple)) or hasattr(item, "shape") for item in value):
        visits = []
        for item in value:
            visits.extend(positive_codes_by_visit(item))
        return visits
    return [positive_codes(value)]


def flatten_visits(visits: list[list[int]]) -> list[int]:
    return [code for visit in visits for code in visit]


def temporal_slices(visits: list[list[int]]) -> dict[str, list[list[int]]]:
    if not visits:
        visits = [[]]
    n_visits = len(visits)
    midpoint = max(1, (n_visits + 1) // 2)
    return {
        "first": visits[:1],
        "last": visits[-1:],
        "early": visits[:midpoint],
        "late": visits[midpoint:] if midpoint < n_visits else visits[-1:],
        "history": visits[:-1],
    }


def temporal_shape_features(visits: list[list[int]], prefix: str) -> dict[str, int | float]:
    slices = temporal_slices(visits)
    flat_all = flatten_visits(visits)
    flat_last = flatten_visits(slices["last"])
    flat_history = flatten_visits(slices["history"])
    history_set = set(flat_history)
    out: dict[str, int | float] = {
        f"{prefix}_visits": len(visits),
        f"{prefix}_count": len(flat_all),
        f"{prefix}_unique_count": len(set(flat_all)),
        f"{prefix}_count_per_visit": float(len(flat_all)) / max(1, len(visits)),
    }
    for name, slice_visits in slices.items():
        flat = flatten_visits(slice_visits)
        out[f"{prefix}_{name}_count"] = len(flat)
        out[f"{prefix}_{name}_unique_count"] = len(set(flat))
    out[f"{prefix}_late_minus_early_count"] = out[f"{prefix}_late_count"] - out[f"{prefix}_early_count"]
    out[f"{prefix}_last_minus_history_count"] = out[f"{prefix}_last_count"] - out[f"{prefix}_history_count"]
    out[f"{prefix}_new_last_count"] = sum(1 for code in flat_last if code not in history_set)
    out[f"{prefix}_repeat_last_count"] = sum(1 for code in flat_last if code in history_set)
    return out


def add_temporal_code_features(
    row: dict[str, Any],
    visits: list[list[int]],
    modality: str,
    keep_ids: set[int],
) -> None:
    slices = temporal_slices(visits)
    history_counts = Counter(flatten_visits(slices["history"]))
    for slice_name in ("first", "last", "early", "late", "history"):
        counts = Counter(code for code in flatten_visits(slices[slice_name]) if code in keep_ids)
        for code, count in counts.items():
            row[f"{modality}_code_{code}_{slice_name}_count"] = int(count)
    last_counts = Counter(code for code in flatten_visits(slices["last"]) if code in keep_ids)
    for code, count in last_counts.items():
        if history_counts.get(code, 0) == 0:
            row[f"{modality}_code_{code}_new_last_count"] = int(count)


def as_python_int(value: Any) -> int:
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def build_split_map(sample_dataset, seed: int) -> dict[str, str]:
    train_dataset, val_dataset, test_dataset = split_by_patient(sample_dataset, [0.8, 0.1, 0.1], seed=seed)
    split_map: dict[str, str] = {}
    for split_name, dataset in (("train", train_dataset), ("val", val_dataset), ("test", test_dataset)):
        for sample in dataset:
            split_map[str(sample["visit_id"])] = split_name
    return split_map


def selected_token_ids(sample_dataset, modalities: tuple[str, ...], limit: int) -> dict[str, set[int]]:
    counts = {modality: Counter() for modality in modalities}
    for sample in sample_dataset:
        for modality in modalities:
            counts[modality].update(positive_codes(sample.get(modality, [])))
    selected = {}
    for modality in modalities:
        common = counts[modality].most_common(None if limit == 0 else limit)
        selected[modality] = {int(code) for code, _ in common}
    return selected


def code_feature_map(
    sample_dataset,
    selected_ids: dict[str, set[int]],
    *,
    temporal_summary_features: bool = False,
    temporal_code_ids: dict[str, set[int]] | None = None,
) -> dict[str, Any]:
    features = {}
    vocabularies = {}
    for modality, ids in selected_ids.items():
        aggregate_items = [
            ("count", "total encoded token count"),
            ("unique_count", "number of unique encoded tokens"),
        ]
        if temporal_summary_features:
            aggregate_items.extend(
                [
                    ("visits", "number of visits or temporal rows in the sequence"),
                    ("count_per_visit", "encoded token count divided by visit count"),
                    ("first_count", "encoded token count in the first visit"),
                    ("first_unique_count", "unique encoded tokens in the first visit"),
                    ("last_count", "encoded token count in the last visit"),
                    ("last_unique_count", "unique encoded tokens in the last visit"),
                    ("early_count", "encoded token count in the early half of visits"),
                    ("early_unique_count", "unique encoded tokens in the early half of visits"),
                    ("late_count", "encoded token count in the late half of visits"),
                    ("late_unique_count", "unique encoded tokens in the late half of visits"),
                    ("history_count", "encoded token count before the last visit"),
                    ("history_unique_count", "unique encoded tokens before the last visit"),
                    ("late_minus_early_count", "late-half count minus early-half count"),
                    ("last_minus_history_count", "last visit count minus prior-history count"),
                    ("new_last_count", "last-visit token count not seen in prior history"),
                    ("repeat_last_count", "last-visit token count already seen in prior history"),
                ]
            )
        for suffix, description in aggregate_items:
            column = f"{modality}_{suffix}"
            features[column] = {
                "column": column,
                "modality": modality,
                "encoded_id": None,
                "token": description,
                "aggregate": True,
            }

        processor = getattr(sample_dataset, "input_processors", {}).get(modality)
        code_vocab = getattr(processor, "code_vocab", {}) or {}
        inverse_vocab = {int(index): str(token) for token, index in code_vocab.items()}
        vocabularies[modality] = {str(index): inverse_vocab.get(index, str(index)) for index in sorted(ids)}
        for index in sorted(ids):
            column = f"{modality}_code_{index}_count"
            features[column] = {
                "column": column,
                "modality": modality,
                "encoded_id": int(index),
                "token": inverse_vocab.get(index, str(index)),
            }
        for index in sorted((temporal_code_ids or {}).get(modality, set())):
            token = inverse_vocab.get(index, str(index))
            for suffix, description in (
                ("first_count", "encoded token count in the first visit"),
                ("last_count", "encoded token count in the last visit"),
                ("early_count", "encoded token count in the early half of visits"),
                ("late_count", "encoded token count in the late half of visits"),
                ("history_count", "encoded token count before the last visit"),
                ("new_last_count", "last-visit token count not seen in prior history"),
            ):
                column = f"{modality}_code_{index}_{suffix}"
                features[column] = {
                    "column": column,
                    "modality": modality,
                    "encoded_id": int(index),
                    "token": token,
                    "description": f"{description}: {token}",
                    "temporal": True,
                }
    return {
        "feature_type": "pyhealth_mimic4_code_counts",
        "modalities": list(selected_ids),
        "features": features,
        "vocabularies": vocabularies,
    }


def main() -> None:
    args = parse_args()
    task_info = TASKS[args.task]
    label_col = task_info["label_col"]

    output_path = (
        Path(args.output)
        if args.output
        else DEFAULT_OUTPUT_DIR / f"{args.task}_pyhealth_tables_split_{'dev' if args.dev else 'full'}.parquet"
    )
    feature_map_path = (
        Path(args.feature_map_output) if args.feature_map_output else output_path.with_suffix(".feature_map.json")
    )

    dataset = MIMIC4Dataset(
        ehr_root=str(Path(args.root).resolve()),
        ehr_tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
        cache_dir=str(Path(args.cache_dir).resolve()),
        dev=args.dev,
        num_workers=args.dataset_workers,
    )
    sample_dataset = dataset.set_task(task_info["task_cls"](), num_workers=args.task_workers)
    if len(sample_dataset) == 0:
        raise RuntimeError(f"{task_info['task_name']} produced zero samples.")

    modalities = ("conditions", "procedures", "drugs")
    split_map = build_split_map(sample_dataset, args.split_seed)
    keep_ids = selected_token_ids(sample_dataset, modalities, args.feature_code_limit)
    temporal_limit = args.feature_code_limit if args.temporal_code_limit is None else args.temporal_code_limit
    temporal_ids = selected_token_ids(sample_dataset, modalities, temporal_limit) if args.temporal_code_features else {}

    rows = []
    for sample in sample_dataset:
        row: dict[str, Any] = {
            "visit_id": str(sample["visit_id"]),
            "patient_id": str(sample["patient_id"]),
            "split": split_map.get(str(sample["visit_id"])),
            label_col: as_python_int(sample[label_col]),
        }
        for modality in modalities:
            visits = positive_codes_by_visit(sample.get(modality, []))
            tokens = flatten_visits(visits)
            counts = Counter(token for token in tokens if token in keep_ids[modality])
            if args.temporal_summary_features:
                row.update(temporal_shape_features(visits, modality))
            else:
                row[f"{modality}_count"] = len(tokens)
                row[f"{modality}_unique_count"] = len(set(tokens))
            for code, count in counts.items():
                row[f"{modality}_code_{code}_count"] = int(count)
            if args.temporal_code_features:
                add_temporal_code_features(row, visits, modality, temporal_ids[modality])
        rows.append(row)

    frame = pd.DataFrame(rows).fillna(0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)

    feature_map = code_feature_map(
        sample_dataset,
        keep_ids,
        temporal_summary_features=args.temporal_summary_features,
        temporal_code_ids=temporal_ids,
    )
    feature_map.update(
        {
            "task": args.task,
            "pyhealth_task": task_info["task_name"],
            "output": str(output_path),
            "feature_code_limit": args.feature_code_limit,
            "temporal_summary_features": bool(args.temporal_summary_features),
            "temporal_code_features": bool(args.temporal_code_features),
            "temporal_code_limit": int(temporal_limit) if temporal_limit is not None else None,
            "feature_count": int(frame.shape[1] - 4),
        }
    )
    feature_map_path.parent.mkdir(parents=True, exist_ok=True)
    feature_map_path.write_text(json.dumps(feature_map, indent=2, sort_keys=True) + "\n")

    split_counts = frame["split"].value_counts(dropna=False).to_dict()
    print(
        f"[export] task={args.task} pyhealth_task={task_info['task_name']} wrote {output_path} "
        f"rows={len(frame)} features={frame.shape[1] - 4} split={split_counts} "
        f"{label_col}_rate={frame[label_col].mean():.4f} feature_map={feature_map_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
