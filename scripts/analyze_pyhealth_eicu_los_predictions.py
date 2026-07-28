#!/usr/bin/env python3
"""Analyze prediction collapse for an AlphaGen PyHealth eICU LOS run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "alphagen"))

from alphagen.data import parser as parser_module  # noqa: E402
from alphagen.data.parser import ExpressionParser  # noqa: E402
from medfactorgen.pyhealth_bridge.alphagen_model import (  # noqa: E402
    STATIC_OPERATORS,
    AlphaGenSymbolicModel,
    PyHealthAlphaTensorizer,
)
from pyhealth.datasets import eICUDataset, get_dataloader, split_by_patient  # noqa: E402
from pyhealth.tasks import LengthOfStayPredictioneICU  # noqa: E402


def parse_args() -> argparse.Namespace:
    default_run_dir = (
        ROOT
        / "results"
        / "pyhealth_eicu_los"
        / "alphagen"
        / "alphagen_pyhealth_LengthOfStayPredictioneICU_7_20260520075855"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=default_run_dir)
    parser.add_argument("--root", default=str(ROOT.parent / "eicu" / "EICU 2.0"))
    parser.add_argument("--cache-dir", default=str(ROOT / "datasets" / "cache" / "pyhealth_eicu_los"))
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--dev", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dataset-workers", type=int, default=2)
    parser.add_argument("--task-workers", type=int, default=2)
    return parser.parse_args()


def build_dataloaders(args: argparse.Namespace):
    base_dataset = eICUDataset(
        root=args.root,
        tables=["diagnosis", "medication", "physicalexam"],
        num_workers=args.dataset_workers,
        cache_dir=args.cache_dir,
        dev=args.dev,
    )
    sample_dataset = base_dataset.set_task(
        LengthOfStayPredictioneICU(),
        num_workers=args.task_workers,
    )
    train_dataset, val_dataset, test_dataset = split_by_patient(
        sample_dataset,
        [0.8, 0.1, 0.1],
        seed=args.seed,
    )
    train_loader = get_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = get_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = get_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False)
    return sample_dataset, train_loader, val_loader, test_loader


def count_dict(values: np.ndarray, n_classes: int) -> dict[str, int]:
    return {str(cls): int((values == cls).sum()) for cls in range(n_classes)}


def fraction_dict(counts: dict[str, int]) -> dict[str, float]:
    total = max(sum(counts.values()), 1)
    return {key: value / total for key, value in counts.items()}


def top_class(counts: dict[str, int]) -> tuple[int, int, float]:
    label, count = max(counts.items(), key=lambda item: item[1])
    total = max(sum(counts.values()), 1)
    return int(label), int(count), int(count) / total


def load_best_pool(model: AlphaGenSymbolicModel, run_dir: Path) -> None:
    if model.tensorizer is None:
        raise RuntimeError("Tensorizer must be initialized before parsing expressions.")
    state = json.loads((run_dir / "best_pool.json").read_text())
    pool = state["pool"]

    # The saved expression strings use the dynamically generated medical feature
    # enum names. Point the parser at the same enum before parsing.
    previous_feature_type = parser_module.FeatureType
    parser_module.FeatureType = model.tensorizer.feature_enum
    try:
        expr_parser = ExpressionParser(STATIC_OPERATORS)
        model.best_exprs = [expr_parser.parse(expr) for expr in pool["exprs"]]
    finally:
        parser_module.FeatureType = previous_feature_type
    model.best_weights = np.asarray(pool["weights"], dtype=np.float64)


def analyze_split(
    model: AlphaGenSymbolicModel,
    tensorizer: PyHealthAlphaTensorizer,
    loader,
    split_name: str,
) -> dict[str, Any]:
    x, y, ids = tensorizer.collect_matrix_and_labels(loader, label_key=model.label_key)
    scores = model._score_matrix(x).detach().cpu().numpy().reshape(-1, 1)
    logits, y_prob = model._predict_from_scores(scores)
    pred = y_prob.detach().cpu().numpy().argmax(axis=1)
    true = y.detach().cpu().numpy().astype(int).reshape(-1)

    labels = list(range(model.output_size))
    cm = confusion_matrix(true, pred, labels=labels)
    report = classification_report(
        true,
        pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    true_counts = count_dict(true, model.output_size)
    pred_counts = count_dict(pred, model.output_size)
    true_major = top_class(true_counts)
    pred_major = top_class(pred_counts)
    accuracy = float((true == pred).mean()) if len(true) else 0.0
    observed_labels = sorted(set(true.tolist()) | set(pred.tolist()))
    f1_macro_observed = float(f1_score(true, pred, average="macro", zero_division=0))
    f1_macro_all = float(f1_score(true, pred, labels=labels, average="macro", zero_division=0))

    head_mask = np.isin(true, [0, 1])
    tail_mask = ~head_mask
    head_accuracy = float((true[head_mask] == pred[head_mask]).mean()) if head_mask.any() else 0.0
    tail_accuracy = float((true[tail_mask] == pred[tail_mask]).mean()) if tail_mask.any() else 0.0

    return {
        "split": split_name,
        "n": int(len(true)),
        "accuracy": accuracy,
        "f1_macro_observed_labels": f1_macro_observed,
        "f1_macro_all_classes": f1_macro_all,
        "observed_labels": [int(x) for x in observed_labels],
        "predicted_labels": [int(x) for x in sorted(set(pred.tolist()))],
        "head_0_1_accuracy": head_accuracy,
        "tail_not_0_1_accuracy": tail_accuracy,
        "true_counts": true_counts,
        "true_fractions": fraction_dict(true_counts),
        "pred_counts": pred_counts,
        "pred_fractions": fraction_dict(pred_counts),
        "true_majority_class": {
            "class": true_major[0],
            "count": true_major[1],
            "fraction": true_major[2],
        },
        "pred_majority_class": {
            "class": pred_major[0],
            "count": pred_major[1],
            "fraction": pred_major[2],
        },
        "majority_true_baseline_accuracy": true_major[2],
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "score_summary": {
            "min": float(scores.min()) if len(scores) else 0.0,
            "p25": float(np.percentile(scores, 25)) if len(scores) else 0.0,
            "median": float(np.percentile(scores, 50)) if len(scores) else 0.0,
            "p75": float(np.percentile(scores, 75)) if len(scores) else 0.0,
            "max": float(scores.max()) if len(scores) else 0.0,
        },
        "sample_ids": ids,
    }


def main() -> None:
    args = parse_args()
    sample_dataset, train_loader, val_loader, test_loader = build_dataloaders(args)

    model = AlphaGenSymbolicModel(
        dataset=sample_dataset,
        seed=args.seed,
        device=args.device,
        output_dir=args.run_dir.parent,
    )
    model.tensorizer = PyHealthAlphaTensorizer.from_dataloader(sample_dataset, train_loader)
    load_best_pool(model, args.run_dir)

    train_x, train_y, _ = model.tensorizer.collect_matrix_and_labels(
        train_loader,
        label_key=model.label_key,
    )
    train_scores = model._score_matrix(train_x, update_stats=True).detach().cpu().numpy().reshape(-1, 1)
    model._fit_calibrator(train_scores, train_y.detach().cpu().numpy().reshape(-1))
    model.is_fitted = True

    result = {
        "run_dir": str(args.run_dir),
        "best_pool": json.loads((args.run_dir / "best_pool.json").read_text()),
        "score_mean": model.score_mean,
        "score_std": model.score_std,
        "classes": list(range(model.output_size)),
        "train": analyze_split(model, model.tensorizer, train_loader, "train"),
        "val": analyze_split(model, model.tensorizer, val_loader, "val"),
        "test": analyze_split(model, model.tensorizer, test_loader, "test"),
    }

    out_path = args.run_dir / "prediction_diagnostics.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")

    test = result["test"]
    print(json.dumps({
        "test_accuracy": test["accuracy"],
        "test_f1_macro_observed_labels": test["f1_macro_observed_labels"],
        "test_f1_macro_all_classes": test["f1_macro_all_classes"],
        "test_predicted_labels": test["predicted_labels"],
        "test_head_0_1_accuracy": test["head_0_1_accuracy"],
        "test_tail_not_0_1_accuracy": test["tail_not_0_1_accuracy"],
        "test_true_counts": test["true_counts"],
        "test_pred_counts": test["pred_counts"],
        "test_true_majority_class": test["true_majority_class"],
        "test_pred_majority_class": test["pred_majority_class"],
        "output": str(out_path),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
