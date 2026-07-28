#!/usr/bin/env python3
"""Export PyHealth MIMIC-IV drug recommendation samples for TRL formula-zoo runs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pyhealth"))

from pyhealth.datasets import MIMIC4Dataset, split_by_patient  # noqa: E402
from pyhealth.tasks import DrugRecommendationMIMIC4  # noqa: E402

DEFAULT_ROOT = ROOT / "datasets" / "raw" / "mimic-iv-3.1"
DEFAULT_CACHE_DIR = ROOT / "datasets" / "cache" / "pyhealth_mimic4_drug"
DEFAULT_OUTPUT = ROOT / "datasets" / "cache" / "trl_pyhealth_mimic4" / "drug_recommendation_split_full.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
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
        "--label-limit",
        type=int,
        default=128,
        help="Keep the top N ATC-3 drug labels by prevalence; 0 keeps all labels.",
    )
    parser.add_argument("--label-map-output", default=None)
    parser.add_argument("--feature-map-output", default=None)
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


def tensor_to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def positive_token_ids(value: Any) -> list[int]:
    arr = tensor_to_numpy(value).reshape(-1)
    return [int(item) for item in arr.tolist() if int(item) > 1]


def positive_token_ids_by_visit(value: Any) -> list[list[int]]:
    arr = tensor_to_numpy(value)
    if arr.ndim == 0:
        rows = [arr.reshape(-1)]
    elif arr.ndim == 1:
        rows = [arr.reshape(-1)]
    else:
        rows = [row.reshape(-1) for row in arr]
    visits: list[list[int]] = []
    for row in rows:
        visits.append([int(item) for item in row.tolist() if int(item) > 1])
    return visits


def flatten_visits(visits: list[list[int]]) -> list[int]:
    return [code for visit in visits for code in visit]


def label_vector(value: Any) -> np.ndarray:
    arr = tensor_to_numpy(value).astype(float).reshape(-1)
    return (arr > 0.5).astype(np.uint8)


def safe_label_text(value: Any) -> str:
    text = re.sub(r"[^0-9A-Za-z]+", "_", str(value)).strip("_").lower()
    return text or "unknown"


def label_columns(sample_dataset, label_counts: np.ndarray, label_limit: int) -> tuple[list[int], list[dict[str, Any]]]:
    processor = sample_dataset.output_processors.get("drugs")
    label_vocab = getattr(processor, "label_vocab", {})
    inverse_vocab = {int(index): label for label, index in label_vocab.items()}
    indices = np.arange(len(label_counts))
    if label_limit and label_limit > 0 and label_limit < len(indices):
        indices = np.argsort(-label_counts)[:label_limit]
        indices = np.sort(indices)
    mapping = []
    for index in indices:
        label = inverse_vocab.get(int(index), str(index))
        mapping.append(
            {
                "index": int(index),
                "label": str(label),
                "column": f"drug_label_{int(index):03d}_{safe_label_text(label)}",
                "count": int(label_counts[int(index)]),
            }
        )
    return [item["index"] for item in mapping], mapping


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


def shape_feature(value: Any, prefix: str, temporal: bool = False) -> dict[str, int | float]:
    visits = positive_token_ids_by_visit(value)
    slices = temporal_slices(visits)
    flat_all = flatten_visits(visits)
    out: dict[str, int | float] = {
        f"{prefix}_count": len(flat_all),
        f"{prefix}_unique_count": len(set(flat_all)),
        f"{prefix}_visits": len(visits),
    }
    if not temporal:
        flat_last = flatten_visits(slices["last"])
        out[f"{prefix}_last_count"] = len(flat_last)
        out[f"{prefix}_last_unique_count"] = len(set(flat_last))
        return out
    out[f"{prefix}_count_per_visit"] = float(len(flat_all)) / max(1, len(visits))
    for name, slice_visits in slices.items():
        flat = flatten_visits(slice_visits)
        out[f"{prefix}_{name}_count"] = len(flat)
        out[f"{prefix}_{name}_unique_count"] = len(set(flat))
    flat_last = flatten_visits(slices["last"])
    flat_history = flatten_visits(slices["history"])
    history_set = set(flat_history)
    out[f"{prefix}_late_minus_early_count"] = out[f"{prefix}_late_count"] - out[f"{prefix}_early_count"]
    out[f"{prefix}_last_minus_history_count"] = out[f"{prefix}_last_count"] - out[f"{prefix}_history_count"]
    out[f"{prefix}_new_last_count"] = sum(1 for code in flat_last if code not in history_set)
    out[f"{prefix}_repeat_last_count"] = sum(1 for code in flat_last if code in history_set)
    return out


def add_temporal_code_features(row: dict[str, Any], visits: list[list[int]], modality: str, keep_ids: set[int]) -> None:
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


def code_feature_map(sample_dataset, selected_ids: dict[str, set[int]], temporal_summary: bool, temporal_ids: dict[str, set[int]]) -> dict[str, Any]:
    features: dict[str, dict[str, Any]] = {}
    vocabularies: dict[str, dict[str, str]] = {}
    for modality, ids in selected_ids.items():
        aggregate_items = [
            ("count", "total encoded token count"),
            ("unique_count", "number of unique encoded tokens"),
            ("visits", "number of visits or temporal rows in the sequence"),
            ("last_count", "encoded token count in the last visit"),
            ("last_unique_count", "unique encoded tokens in the last visit"),
        ]
        if temporal_summary:
            aggregate_items.extend(
                [
                    ("count_per_visit", "encoded token count divided by visit count"),
                    ("first_count", "encoded token count in the first visit"),
                    ("first_unique_count", "unique encoded tokens in the first visit"),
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
                "description": description,
                "aggregate": True,
            }
        processor = getattr(sample_dataset, "input_processors", {}).get(modality)
        code_vocab = getattr(processor, "code_vocab", {}) or {}
        inverse_vocab = {int(index): str(token) for token, index in code_vocab.items()}
        vocabularies[modality] = {str(index): inverse_vocab.get(index, str(index)) for index in sorted(ids)}
        for index in sorted(ids):
            token = inverse_vocab.get(index, str(index))
            column = f"{modality}_code_{index}_count"
            features[column] = {"column": column, "modality": modality, "encoded_id": int(index), "token": token}
        for index in sorted(temporal_ids.get(modality, set())):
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
        "feature_type": "pyhealth_mimic4_drug_code_counts",
        "modalities": list(selected_ids),
        "features": features,
        "vocabularies": vocabularies,
    }


def build_split_map(sample_dataset, seed: int) -> dict[str, str]:
    train_dataset, val_dataset, test_dataset = split_by_patient(sample_dataset, [0.8, 0.1, 0.1], seed=seed)
    split_map: dict[str, str] = {}
    for split_name, dataset in (("train", train_dataset), ("val", val_dataset), ("test", test_dataset)):
        for sample in dataset:
            split_map[str(sample["visit_id"])] = split_name
    return split_map


def main() -> None:
    args = parse_args()
    dataset = MIMIC4Dataset(
        ehr_root=str(Path(args.root).resolve()),
        ehr_tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
        cache_dir=str(Path(args.cache_dir).resolve()),
        dev=args.dev,
        num_workers=args.dataset_workers,
    )
    sample_dataset = dataset.set_task(DrugRecommendationMIMIC4(), num_workers=args.task_workers)
    if len(sample_dataset) == 0:
        raise RuntimeError("DrugRecommendationMIMIC4 produced zero samples.")

    modalities = ("conditions", "procedures", "drugs_hist")
    token_counts = {name: Counter() for name in modalities}
    label_counts: np.ndarray | None = None
    for sample in sample_dataset:
        for modality in modalities:
            token_counts[modality].update(positive_token_ids(sample[modality]))
        labels = label_vector(sample["drugs"])
        label_counts = labels.astype(np.int64) if label_counts is None else label_counts + labels
    if label_counts is None:
        raise RuntimeError("No multilabel drug targets were found.")

    selected_label_indices, label_mapping = label_columns(sample_dataset, label_counts, args.label_limit)
    selected_token_ids = {}
    for modality in modalities:
        common = token_counts[modality].most_common(None if args.feature_code_limit == 0 else args.feature_code_limit)
        selected_token_ids[modality] = {int(code) for code, _ in common}
    temporal_limit = args.feature_code_limit if args.temporal_code_limit is None else args.temporal_code_limit
    temporal_token_ids = {}
    for modality in modalities:
        if args.temporal_code_features:
            common = token_counts[modality].most_common(None if temporal_limit == 0 else temporal_limit)
            temporal_token_ids[modality] = {int(code) for code, _ in common}
        else:
            temporal_token_ids[modality] = set()

    split_map = build_split_map(sample_dataset, args.split_seed)
    rows = []
    for sample in sample_dataset:
        row: dict[str, Any] = {
            "visit_id": str(sample["visit_id"]),
            "patient_id": str(sample["patient_id"]),
            "split": split_map.get(str(sample["visit_id"])),
        }
        labels = label_vector(sample["drugs"])
        for item in label_mapping:
            row[item["column"]] = int(labels[int(item["index"])])

        for modality in modalities:
            visits = positive_token_ids_by_visit(sample[modality])
            tokens = flatten_visits(visits)
            counts = Counter(token for token in tokens if token in selected_token_ids[modality])
            row.update(shape_feature(sample[modality], modality, temporal=args.temporal_summary_features))
            for code, count in counts.items():
                row[f"{modality}_code_{code}_count"] = int(count)
            if args.temporal_code_features:
                add_temporal_code_features(row, visits, modality, temporal_token_ids[modality])
        rows.append(row)

    frame = pd.DataFrame(rows).fillna(0)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)

    label_map_path = Path(args.label_map_output) if args.label_map_output else output_path.with_suffix(".label_map.json")
    label_map_path.parent.mkdir(parents=True, exist_ok=True)
    label_map_path.write_text(
        json.dumps(
            {
                "task": "DrugRecommendationMIMIC4",
                "label_prefix": "drug_label_",
                "label_limit": args.label_limit,
                "labels": label_mapping,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    feature_map_path = Path(args.feature_map_output) if args.feature_map_output else output_path.with_suffix(".feature_map.json")
    feature_map_path.parent.mkdir(parents=True, exist_ok=True)
    feature_map = code_feature_map(
        sample_dataset,
        selected_token_ids,
        temporal_summary=args.temporal_summary_features,
        temporal_ids=temporal_token_ids,
    )
    feature_map.update(
        {
            "task": "DrugRecommendationMIMIC4",
            "output": str(output_path),
            "feature_code_limit": args.feature_code_limit,
            "temporal_summary_features": bool(args.temporal_summary_features),
            "temporal_code_features": bool(args.temporal_code_features),
            "temporal_code_limit": int(temporal_limit) if temporal_limit is not None else None,
            "feature_count": int(frame.shape[1] - len(label_mapping) - 3),
        }
    )
    feature_map_path.write_text(json.dumps(feature_map, indent=2, sort_keys=True) + "\n")
    label_cols = [item["column"] for item in label_mapping]
    split_counts = frame["split"].value_counts(dropna=False).to_dict()
    print(
        f"[export] wrote {output_path} rows={len(frame)} labels={len(label_cols)} "
        f"features={frame.shape[1] - len(label_cols) - 3} split={split_counts} "
        f"positive_labels_per_sample={frame[label_cols].sum(axis=1).mean():.3f} "
        f"label_map={label_map_path} feature_map={feature_map_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
