#!/usr/bin/env python
"""Add val-fitted affine logit calibration metrics to sequence-LLM runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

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


ROOT = Path(__file__).resolve().parents[1]


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def find_logit_column(df: pd.DataFrame) -> str:
    preferred = [col for col in df.columns if col.startswith("logit_")]
    if preferred:
        return preferred[0]
    if "logits" in df.columns:
        return "logits"
    raise ValueError("Could not find a logit column. Expected logit_* or logits.")


def log_loss_from_affine_logits(
    y_true: np.ndarray,
    y_logit: np.ndarray,
    scale: float = 1.0,
    bias: float = 0.0,
) -> float:
    y = np.asarray(y_true, dtype=float)
    x = float(scale) * np.asarray(y_logit, dtype=float) + float(bias)
    return float(np.mean(np.logaddexp(0.0, x) - y * x))


def fit_logit_affine(y_true: np.ndarray, y_logit: np.ndarray) -> tuple[float, float, float]:
    y = np.asarray(y_true, dtype=float)
    x = np.asarray(y_logit, dtype=float)
    design = np.column_stack([x, np.ones_like(x)])
    params = np.array([1.0, 0.0], dtype=float)
    best = params.copy()
    best_loss = log_loss_from_affine_logits(y, x, best[0], best[1])
    damping = 1e-4
    for _ in range(100):
        z = design @ params
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
        grad = design.T @ (p - y) / len(y)
        w = p * (1.0 - p)
        hess = (design.T * w) @ design / len(y)
        hess = hess + np.eye(2) * damping
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        current_loss = log_loss_from_affine_logits(y, x, params[0], params[1])
        accepted = False
        for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = params - factor * step
            if not np.all(np.isfinite(candidate)):
                continue
            candidate_loss = log_loss_from_affine_logits(y, x, candidate[0], candidate[1])
            if candidate_loss <= current_loss + 1e-12:
                params = candidate
                accepted = True
                if candidate_loss < best_loss:
                    best = candidate.copy()
                    best_loss = candidate_loss
                break
        if not accepted or np.linalg.norm(step) < 1e-8:
            break
    return float(best[0]), float(best[1]), float(best_loss)


def binary_metrics_from_logits(
    y_true: np.ndarray,
    y_logit: np.ndarray,
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_logit = np.asarray(y_logit, dtype=float)
    y_prob = 1.0 / (1.0 + np.exp(-np.clip(y_logit, -50.0, 50.0)))
    y_pred = (y_prob >= 0.5).astype(int)
    eps = 1e-12
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "loss": float(log_loss(y_true, np.clip(y_prob, eps, 1.0 - eps), labels=[0, 1])),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "positive_rate_true": float(y_true.mean()) if len(y_true) else math.nan,
        "positive_rate_pred": float(y_pred.mean()) if len(y_pred) else math.nan,
    }
    if len(np.unique(y_true)) == 2:
        metrics["auroc"] = float(roc_auc_score(y_true, y_prob))
        metrics["prauc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["auroc"] = math.nan
        metrics["prauc"] = math.nan
    return metrics


def resolve_run(run: str) -> Path:
    path = Path(run)
    if not path.is_absolute():
        path = ROOT / run
    if path.is_dir():
        return path
    path = ROOT / "results" / run
    if path.is_dir():
        return path
    raise FileNotFoundError(f"Could not find run directory for {run!r}.")


def add_affine(run_dir: Path) -> dict[str, Any]:
    val_path = run_dir / "val_predictions.parquet"
    test_path = run_dir / "test_predictions.parquet"
    if not val_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"{run_dir} is missing val/test prediction parquet files.")
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)
    val_logit_col = find_logit_column(val_df)
    test_logit_col = find_logit_column(test_df)
    y_val = val_df["label"].to_numpy(dtype=int)
    x_val = val_df[val_logit_col].to_numpy(dtype=float)
    y_test = test_df["label"].to_numpy(dtype=int)
    x_test = test_df[test_logit_col].to_numpy(dtype=float)

    scale, bias, val_loss = fit_logit_affine(y_val, x_val)
    val_logits = scale * x_val + bias
    test_logits = scale * x_test + bias

    val_metrics_path = run_dir / "metrics_val.json"
    test_metrics_path = run_dir / "metrics_test.json"
    val_metrics = read_json(val_metrics_path)
    test_metrics = read_json(test_metrics_path)
    val_metrics["val_logit_affine_calibrated"] = {
        "scale": scale,
        "bias": bias,
        **binary_metrics_from_logits(y_val, val_logits),
    }
    val_metrics["val_logit_affine_calibrated"]["loss_fit"] = val_loss
    test_metrics["val_logit_affine_calibrated"] = {
        "scale_from_val": scale,
        "bias_from_val": bias,
        **binary_metrics_from_logits(y_test, test_logits),
    }
    write_json(val_metrics_path, val_metrics)
    write_json(test_metrics_path, test_metrics)
    return {
        "run": run_dir.name,
        "scale": scale,
        "bias": bias,
        "val_loss": val_metrics["val_logit_affine_calibrated"]["loss"],
        "test_loss": test_metrics["val_logit_affine_calibrated"]["loss"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Result directory or basename under results/.")
    args = parser.parse_args()
    summaries = [add_affine(resolve_run(run)) for run in args.runs]
    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
