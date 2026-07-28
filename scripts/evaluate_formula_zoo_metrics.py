#!/usr/bin/env python3
"""Evaluate a generated formula zoo with PyHealth-style task metrics."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_trl_pyhealth_factor_zoo import split_by_patient  # noqa: E402
from scripts.run_trl_pyhealth_factor_zoo import (  # noqa: E402
    pyhealth_batch_mean_loss,
    split_by_existing_column,
    split_by_patient_three_way_pyhealth,
)
from scripts.run_trl_pyhealth_formula_zoo import FormulaParser  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled-cache", required=True)
    parser.add_argument("--formula-zoo", required=True)
    parser.add_argument("--target-col", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--split-mode",
        choices=["legacy_80_20", "pyhealth_80_10_10", "split_column"],
        default="legacy_80_20",
    )
    parser.add_argument("--eval-split", choices=["val", "test"], default="val")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def load_formula_features(train: pd.DataFrame, val: pd.DataFrame, formula_zoo: Path) -> tuple[list[str], dict]:
    payload = json.loads(formula_zoo.read_text())
    formulas = payload.get("formulas", [])
    variables = sorted({variable for item in formulas for variable in item.get("variables", [])})
    parser = FormulaParser(variables=variables)
    feature_names = []
    for item in formulas:
        name = str(item["name"])
        parsed = parser.parse(str(item["formula"]))
        train[name] = parser.evaluate(parsed, train)
        val[name] = parser.evaluate(parsed, val, min_finite_count=0)
        feature_names.append(name)
    return feature_names, payload


def align_probabilities(prob: np.ndarray, model_classes: np.ndarray, task_classes: list[int]) -> np.ndarray:
    aligned = np.zeros((prob.shape[0], len(task_classes)), dtype=float)
    class_to_idx = {klass: idx for idx, klass in enumerate(task_classes)}
    for prob_idx, klass in enumerate(model_classes):
        if int(klass) in class_to_idx:
            aligned[:, class_to_idx[int(klass)]] = prob[:, prob_idx]
    row_sum = aligned.sum(axis=1, keepdims=True)
    return np.divide(
        aligned,
        row_sum,
        out=np.full_like(aligned, 1.0 / len(task_classes)),
        where=row_sum > 0,
    )


def fit_predict(
    train: pd.DataFrame,
    eval_df: pd.DataFrame,
    target_col: str,
    features: list[str],
    task_classes: list[int],
) -> np.ndarray:
    y_train = train[target_col].to_numpy(dtype=int)
    if not features:
        model = DummyClassifier(strategy="prior")
        model.fit(np.zeros((len(y_train), 1)), y_train)
        prob = model.predict_proba(np.zeros((len(eval_df), 1)))
        return align_probabilities(prob, model.classes_, task_classes)

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=500, class_weight=None, solver="lbfgs")),
        ]
    )
    model.fit(train[features].to_numpy(dtype=float), y_train)
    prob = model.predict_proba(eval_df[features].to_numpy(dtype=float))
    return align_probabilities(prob, model.named_steps["clf"].classes_, task_classes)


def binary_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float, eval_batch_size: int) -> dict:
    positive_prob = prob[:, 1]
    pred = (positive_prob >= threshold).astype(int)
    return {
        "loss": pyhealth_batch_mean_loss(y_true, prob, classes=[0, 1], batch_size=eval_batch_size),
        "loss_sample_mean": float(log_loss(y_true, prob, labels=[0, 1])),
        "loss_pyhealth_batch_mean": pyhealth_batch_mean_loss(
            y_true, prob, classes=[0, 1], batch_size=eval_batch_size
        ),
        "auroc": float(roc_auc_score(y_true, positive_prob)) if len(np.unique(y_true)) == 2 else None,
        "prauc": float(average_precision_score(y_true, positive_prob)) if len(np.unique(y_true)) == 2 else None,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "positive_rate_true": float(y_true.mean()),
        "positive_rate_pred": float(pred.mean()),
    }


def multiclass_metrics(y_true: np.ndarray, prob: np.ndarray, classes: list[int], eval_batch_size: int) -> dict:
    pred_idx = np.argmax(prob, axis=1)
    classes_array = np.asarray(classes, dtype=int)
    pred = classes_array[pred_idx]
    result = {
        "loss": pyhealth_batch_mean_loss(y_true, prob, classes=classes, batch_size=eval_batch_size),
        "loss_sample_mean": float(log_loss(y_true, prob, labels=classes)),
        "loss_pyhealth_batch_mean": pyhealth_batch_mean_loss(
            y_true, prob, classes=classes, batch_size=eval_batch_size
        ),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, pred, average="micro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
    }
    try:
        roc_auc_macro_ovr = float(
            roc_auc_score(y_true, prob, labels=classes, average="macro", multi_class="ovr")
        )
        result["roc_auc_macro_ovr"] = roc_auc_macro_ovr if math.isfinite(roc_auc_macro_ovr) else None
    except ValueError:
        result["roc_auc_macro_ovr"] = None
    return result


def task_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
    classes: list[int],
    threshold: float,
    eval_batch_size: int,
) -> dict:
    if len(classes) == 2:
        return binary_metrics(y_true, prob, threshold, eval_batch_size)
    return multiclass_metrics(y_true, prob, classes, eval_batch_size)


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.labeled_cache)
    if args.split_mode == "split_column":
        train, val, test = split_by_existing_column(df)
        eval_df = val if args.eval_split == "val" else test
    elif args.split_mode == "pyhealth_80_10_10":
        train, val, test = split_by_patient_three_way_pyhealth(df, seed=args.seed)
        eval_df = val if args.eval_split == "val" else test
    else:
        train, val = split_by_patient(df, seed=args.seed)
        test = None
        if args.eval_split == "test":
            raise ValueError("legacy_80_20 split has no test split")
        eval_df = val
    features, zoo_payload = load_formula_features(train, eval_df, Path(args.formula_zoo))
    y_eval = eval_df[args.target_col].to_numpy(dtype=int)
    classes = [int(value) for value in sorted(pd.Series(df[args.target_col]).dropna().unique())]

    result = {
        "target_col": args.target_col,
        "task_kind": "binary" if len(classes) == 2 else "multiclass",
        "classes": classes,
        "threshold": args.threshold,
        "split_mode": args.split_mode,
        "eval_split": args.eval_split,
        "eval_batch_size": args.eval_batch_size,
        "train_rows": len(train),
        "val_rows": len(val),
        "test_rows": 0 if test is None else len(test),
        "eval_rows": len(eval_df),
        "zoo_size": len(features),
        "zoo_loss_recorded": zoo_payload.get("loss"),
        "baseline": task_metrics(
            y_eval,
            fit_predict(train, eval_df, args.target_col, [], classes),
            classes,
            args.threshold,
            args.eval_batch_size,
        ),
        "formula_zoo": task_metrics(
            y_eval,
            fit_predict(train, eval_df, args.target_col, features, classes),
            classes,
            args.threshold,
            args.eval_batch_size,
        ),
    }
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    print(text, end="")
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text)


if __name__ == "__main__":
    main()
