#!/usr/bin/env python
"""Train lightweight dual-view logit gates on validation predictions."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn


KEY_COLS = ["visit_id", "patient_id", "label"]
LOGIT_COL = "logit_readmission"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-a-dir", type=Path, required=True)
    parser.add_argument("--model-b-dir", type=Path, required=True)
    parser.add_argument("--model-a-name", default="model_a")
    parser.add_argument("--model-b-name", default="model_b")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--modes",
        default="affine,gate_linear,gate_mlp",
        help="Comma-separated modes: affine, gate_linear, gate_mlp.",
    )
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--torch-steps", type=int, default=4000)
    parser.add_argument("--torch-lr", type=float, default=0.02)
    parser.add_argument("--torch-weight-decays", default="0,1e-5,1e-4,1e-3,1e-2")
    parser.add_argument("--gate-hidden-dim", type=int, default=16)
    parser.add_argument("--gate-entropy-weight", type=float, default=0.0)
    parser.add_argument(
        "--gate-center-weight",
        type=float,
        default=0.0,
        help="Optional penalty keeping gate near 0.5 to reduce val overfit.",
    )
    return parser.parse_args()


def sigmoid_np(x: np.ndarray) -> np.ndarray:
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
    probs = sigmoid_np(logits)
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


def make_features(df: pd.DataFrame) -> np.ndarray:
    a = df[f"{LOGIT_COL}_a"].to_numpy(dtype=np.float64)
    b = df[f"{LOGIT_COL}_b"].to_numpy(dtype=np.float64)
    pa = sigmoid_np(a)
    pb = sigmoid_np(b)
    return np.stack(
        [
            a,
            b,
            a - b,
            np.abs(a - b),
            pa,
            pb,
            np.abs(pa - 0.5),
            np.abs(pb - 0.5),
            np.maximum(np.abs(pa - 0.5), np.abs(pb - 0.5)),
            np.minimum(np.abs(pa - 0.5), np.abs(pb - 0.5)),
        ],
        axis=1,
    )


def write_predictions(path: Path, df: pd.DataFrame, logits: np.ndarray, threshold: float) -> None:
    probs = sigmoid_np(logits)
    out = df[KEY_COLS].copy()
    out[LOGIT_COL] = logits
    out["prob_readmission"] = probs
    out["pred"] = (probs >= threshold).astype(int)
    out.to_parquet(path, index=False)


class GateModel(nn.Module):
    def __init__(self, feature_dim: int, hidden_dim: int | None = None):
        super().__init__()
        if hidden_dim is None:
            self.gate = nn.Linear(feature_dim, 1)
        else:
            self.gate = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, features: torch.Tensor, logits_a: torch.Tensor, logits_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate = torch.sigmoid(self.gate(features).squeeze(-1))
        logits = gate * logits_a + (1.0 - gate) * logits_b + self.bias
        return logits, gate


def fit_torch_gate(
    mode: str,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    threshold: float,
    seed: int,
    steps: int,
    lr: float,
    weight_decays: list[float],
    hidden_dim: int,
    entropy_weight: float,
    center_weight: float,
) -> dict[str, object]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    x_val_np = make_features(val_df)
    x_test_np = make_features(test_df)
    mean = x_val_np.mean(axis=0, keepdims=True)
    std = x_val_np.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    x_val_np = (x_val_np - mean) / std
    x_test_np = (x_test_np - mean) / std

    y_val = val_df["label"].to_numpy(dtype=np.float32)
    y_test = test_df["label"].to_numpy(dtype=np.int64)
    a_val = val_df[f"{LOGIT_COL}_a"].to_numpy(dtype=np.float32)
    b_val = val_df[f"{LOGIT_COL}_b"].to_numpy(dtype=np.float32)
    a_test = test_df[f"{LOGIT_COL}_a"].to_numpy(dtype=np.float32)
    b_test = test_df[f"{LOGIT_COL}_b"].to_numpy(dtype=np.float32)

    x_val = torch.tensor(x_val_np, dtype=torch.float32)
    label_val = torch.tensor(y_val, dtype=torch.float32)
    logit_a_val = torch.tensor(a_val, dtype=torch.float32)
    logit_b_val = torch.tensor(b_val, dtype=torch.float32)
    x_test = torch.tensor(x_test_np, dtype=torch.float32)
    logit_a_test = torch.tensor(a_test, dtype=torch.float32)
    logit_b_test = torch.tensor(b_test, dtype=torch.float32)

    candidates = []
    for weight_decay in weight_decays:
        torch.manual_seed(seed)
        model = GateModel(
            feature_dim=x_val.shape[1],
            hidden_dim=hidden_dim if mode == "gate_mlp" else None,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            logits, gate = model(x_val, logit_a_val, logit_b_val)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, label_val)
            if entropy_weight:
                entropy = -(gate * torch.log(gate.clamp_min(1e-6)) + (1 - gate) * torch.log((1 - gate).clamp_min(1e-6))).mean()
                loss = loss - float(entropy_weight) * entropy
            if center_weight:
                loss = loss + float(center_weight) * torch.mean((gate - 0.5) ** 2)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val_logits, val_gate = model(x_val, logit_a_val, logit_b_val)
            test_logits, test_gate = model(x_test, logit_a_test, logit_b_test)
        val_logits_np = val_logits.detach().numpy()
        test_logits_np = test_logits.detach().numpy()
        candidates.append(
            {
                "weight_decay": float(weight_decay),
                "val": binary_metrics(y_val.astype(np.int64), val_logits_np, threshold),
                "test": binary_metrics(y_test, test_logits_np, threshold),
                "val_gate_mean": float(val_gate.mean().item()),
                "val_gate_std": float(val_gate.std(unbiased=False).item()),
                "test_gate_mean": float(test_gate.mean().item()),
                "test_gate_std": float(test_gate.std(unbiased=False).item()),
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "test_logits": test_logits_np,
            }
        )
    best = sorted(candidates, key=lambda row: row["val"]["loss"])[0]
    return best


def fit_affine(val_df: pd.DataFrame, test_df: pd.DataFrame, threshold: float, seed: int) -> dict[str, object]:
    x_val = val_df[[f"{LOGIT_COL}_a", f"{LOGIT_COL}_b"]].to_numpy(dtype=np.float64)
    x_test = test_df[[f"{LOGIT_COL}_a", f"{LOGIT_COL}_b"]].to_numpy(dtype=np.float64)
    y_val = val_df["label"].to_numpy(dtype=np.int64)
    y_test = test_df["label"].to_numpy(dtype=np.int64)
    candidates = []
    for c_value in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]:
        model = LogisticRegression(
            C=c_value,
            penalty="l2",
            solver="lbfgs",
            max_iter=1000,
            random_state=seed,
        )
        model.fit(x_val, y_val)
        val_logits = model.decision_function(x_val)
        test_logits = model.decision_function(x_test)
        candidates.append(
            {
                "c": float(c_value),
                "coef": [float(v) for v in model.coef_[0].tolist()],
                "intercept": float(model.intercept_[0]),
                "val": binary_metrics(y_val, val_logits, threshold),
                "test": binary_metrics(y_test, test_logits, threshold),
                "test_logits": test_logits,
            }
        )
    return sorted(candidates, key=lambda row: row["val"]["loss"])[0]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    val_df = load_split(args.model_a_dir, args.model_b_dir, args.val_split)
    test_df = load_split(args.model_a_dir, args.model_b_dir, args.test_split)
    weight_decays = [float(item) for item in args.torch_weight_decays.split(",") if item.strip()]
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    valid_modes = {"affine", "gate_linear", "gate_mlp"}
    unknown = sorted(set(modes) - valid_modes)
    if unknown:
        raise ValueError(f"Unsupported modes: {unknown}")

    all_results: dict[str, object] = {
        "model_a_dir": str(args.model_a_dir),
        "model_b_dir": str(args.model_b_dir),
        "model_a_name": args.model_a_name,
        "model_b_name": args.model_b_name,
        "threshold": float(args.threshold),
        "seed": int(args.seed),
        "modes": modes,
    }
    best_rows = []
    for mode in modes:
        if mode == "affine":
            result = fit_affine(val_df, test_df, args.threshold, args.seed)
        else:
            result = fit_torch_gate(
                mode,
                val_df,
                test_df,
                args.threshold,
                args.seed,
                args.torch_steps,
                args.torch_lr,
                weight_decays,
                args.gate_hidden_dim,
                args.gate_entropy_weight,
                args.gate_center_weight,
            )
        logits = result.pop("test_logits")
        if "state_dict" in result:
            state_dict = result.pop("state_dict")
            torch.save(state_dict, args.output_dir / f"{mode}_state.pt")
        write_predictions(args.output_dir / f"{mode}_test_predictions.parquet", test_df, logits, args.threshold)
        all_results[mode] = result
        best_rows.append((mode, result))

    best_mode, best_result = sorted(best_rows, key=lambda row: row[1]["val"]["loss"])[0]
    all_results["best_mode_by_val_loss"] = best_mode
    all_results["best"] = best_result
    (args.output_dir / "gate_results.json").write_text(
        json.dumps(all_results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "metrics_val.json").write_text(
        json.dumps(best_result["val"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "metrics_test.json").write_text(
        json.dumps(best_result["test"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(all_results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
