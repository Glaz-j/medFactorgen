#!/usr/bin/env python
"""Evaluate a validation-selected logit ensemble for sequence classifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


KEY_COLS = ["visit_id", "patient_id", "label"]
LOGIT_COL = "logit_readmission"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-a-dir", type=Path, required=True)
    parser.add_argument("--model-b-dir", type=Path, required=True)
    parser.add_argument("--model-a-name", default="model_a")
    parser.add_argument("--model-b-name", default="model_b")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--test-split", default="test")
    parser.add_argument(
        "--select-by",
        choices=["loss", "auroc", "prauc", "f1"],
        default="loss",
        help="Validation metric used to select the fusion weight.",
    )
    parser.add_argument("--weight-min", type=float, default=-1.0)
    parser.add_argument("--weight-max", type=float, default=2.0)
    parser.add_argument("--weight-steps", type=int, default=601)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def load_split(model_a_dir: Path, model_b_dir: Path, split: str) -> pd.DataFrame:
    path_a = model_a_dir / f"{split}_predictions.parquet"
    path_b = model_b_dir / f"{split}_predictions.parquet"
    if not path_a.exists():
        raise FileNotFoundError(path_a)
    if not path_b.exists():
        raise FileNotFoundError(path_b)
    pred_a = pd.read_parquet(path_a)
    pred_b = pd.read_parquet(path_b)
    missing_a = [col for col in KEY_COLS + [LOGIT_COL] if col not in pred_a.columns]
    missing_b = [col for col in KEY_COLS + [LOGIT_COL] if col not in pred_b.columns]
    if missing_a:
        raise RuntimeError(f"{path_a} missing columns: {missing_a}")
    if missing_b:
        raise RuntimeError(f"{path_b} missing columns: {missing_b}")
    merged = pred_a[KEY_COLS + [LOGIT_COL]].merge(
        pred_b[KEY_COLS + [LOGIT_COL]],
        on=KEY_COLS,
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    if len(merged) != len(pred_a) or len(merged) != len(pred_b):
        raise RuntimeError(
            f"Prediction row mismatch for split={split}: "
            f"a={len(pred_a)} b={len(pred_b)} merged={len(merged)}"
        )
    return merged


def binary_metrics(labels: np.ndarray, logits: np.ndarray, threshold: float) -> dict[str, float]:
    probs = sigmoid(logits)
    preds = (probs >= threshold).astype(int)
    return {
        "rows": int(len(labels)),
        "loss": float(log_loss(labels, probs, labels=[0, 1])),
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "positive_rate_true": float(np.mean(labels)),
        "positive_rate_pred": float(np.mean(preds)),
        "auroc": float(roc_auc_score(labels, probs)),
        "prauc": float(average_precision_score(labels, probs)),
    }


def best_bias_for_loss(labels: np.ndarray, logits: np.ndarray) -> float:
    """Find the intercept minimizing log loss for fixed logits."""

    target = float(np.mean(labels))
    lo, hi = -20.0, 20.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if float(np.mean(sigmoid(logits + mid))) < target:
            lo = mid
        else:
            hi = mid
    return float((lo + hi) / 2.0)


def main() -> None:
    args = parse_args()
    if args.weight_steps <= 1:
        raise ValueError("--weight-steps must be greater than 1.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    val = load_split(args.model_a_dir, args.model_b_dir, args.val_split)
    test = load_split(args.model_a_dir, args.model_b_dir, args.test_split)
    y_val = val["label"].to_numpy(dtype=int)
    y_test = test["label"].to_numpy(dtype=int)
    a_val = val[f"{LOGIT_COL}_a"].to_numpy(dtype=float)
    b_val = val[f"{LOGIT_COL}_b"].to_numpy(dtype=float)
    a_test = test[f"{LOGIT_COL}_a"].to_numpy(dtype=float)
    b_test = test[f"{LOGIT_COL}_b"].to_numpy(dtype=float)

    candidates = []
    for weight_a in np.linspace(args.weight_min, args.weight_max, args.weight_steps):
        val_logits = weight_a * a_val + (1.0 - weight_a) * b_val
        bias = best_bias_for_loss(y_val, val_logits)
        val_metrics = binary_metrics(y_val, val_logits + bias, args.threshold)
        test_logits = weight_a * a_test + (1.0 - weight_a) * b_test + bias
        test_metrics = binary_metrics(y_test, test_logits, args.threshold)
        candidates.append(
            {
                "weight_a": float(weight_a),
                "weight_b": float(1.0 - weight_a),
                "bias": float(bias),
                "val": val_metrics,
                "test": test_metrics,
            }
        )

    reverse = args.select_by != "loss"
    best = sorted(candidates, key=lambda row: row["val"][args.select_by], reverse=reverse)[0]
    fused_logits = best["weight_a"] * a_test + best["weight_b"] * b_test + best["bias"]
    fused_probs = sigmoid(fused_logits)
    fused_preds = (fused_probs >= args.threshold).astype(int)
    pred_out = test[KEY_COLS].copy()
    pred_out["logit_readmission"] = fused_logits
    pred_out["prob_readmission"] = fused_probs
    pred_out["pred"] = fused_preds
    pred_out.to_parquet(args.output_dir / f"{args.test_split}_predictions.parquet", index=False)

    summary = {
        "model_a_dir": str(args.model_a_dir),
        "model_b_dir": str(args.model_b_dir),
        "model_a_name": args.model_a_name,
        "model_b_name": args.model_b_name,
        "select_by": args.select_by,
        "threshold": float(args.threshold),
        "weight_min": float(args.weight_min),
        "weight_max": float(args.weight_max),
        "weight_steps": int(args.weight_steps),
        "best": best,
        "top_by_val_loss": sorted(candidates, key=lambda row: row["val"]["loss"])[:20],
    }
    (args.output_dir / "ensemble_config.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "metrics_val.json").write_text(
        json.dumps(best["val"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "metrics_test.json").write_text(
        json.dumps(best["test"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
