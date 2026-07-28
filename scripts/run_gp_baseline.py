#!/usr/bin/env python3
"""Run a GP symbolic-classifier baseline on medFactorgen derived datasets."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
ALPHAGEN_ROOT = ROOT / "alphagen"
sys.path.insert(0, str(ALPHAGEN_ROOT))

from gplearn.genetic import SymbolicClassifier  # noqa: E402


DATASETS = {
    "ahe": {
        "path": ROOT / "datasets" / "derived" / "mimiciv_ahe_like_hourly.parquet",
        "default_target": "target_low_map_next_6h",
        "group_col": "stay_id",
    },
    "static": {
        "path": ROOT / "datasets" / "derived" / "mimiciv_static_icu_first24h.parquet",
        "default_target": "target_hospital_mortality",
        "group_col": "stay_id",
    },
}


ID_COLS = {
    "subject_id",
    "hadm_id",
    "stay_id",
}

TIME_COLS = {
    "intime",
    "outtime",
}


@dataclass
class SplitArrays:
    train_idx: np.ndarray
    valid_idx: np.ndarray
    test_idx: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--target", default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "gp_baseline")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-size", type=int, default=50000)
    parser.add_argument("--eval-size", type=int, default=200000)
    parser.add_argument("--max-features", type=int, default=30)
    parser.add_argument("--population-size", type=int, default=250)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--tournament-size", type=int, default=30)
    parser.add_argument("--n-models", type=int, default=1)
    parser.add_argument("--parsimony", type=float, default=0.002)
    parser.add_argument("--max-samples", type=float, default=0.85)
    parser.add_argument("--incident-only", action="store_true", help="For AHE, drop rows already low MAP at the current hour.")
    parser.add_argument("--include-dx", action="store_true", help="Keep diagnosis flags as features for the static dataset.")
    parser.add_argument("--top-category-levels", type=int, default=12)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--verbose", type=int, default=1)
    return parser.parse_args()


def sanitize_feature_names(names: Sequence[str]) -> List[str]:
    seen: Dict[str, int] = {}
    clean: List[str] = []
    for name in names:
        base = re.sub(r"[^0-9a-zA-Z_]+", "_", str(name)).strip("_")
        if not base:
            base = "feature"
        if base[0].isdigit():
            base = f"f_{base}"
        base = base[:80]
        count = seen.get(base, 0)
        seen[base] = count + 1
        clean.append(base if count == 0 else f"{base}_{count}")
    return clean


def group_split(df: pd.DataFrame, group_col: str, seed: int) -> SplitArrays:
    rng = np.random.RandomState(seed)
    groups = df[group_col].dropna().unique()
    rng.shuffle(groups)
    n = len(groups)
    train_groups = set(groups[: int(n * 0.6)])
    valid_groups = set(groups[int(n * 0.6) : int(n * 0.8)])
    group_values = df[group_col].to_numpy()
    train_idx = np.flatnonzero(np.array([g in train_groups for g in group_values]))
    valid_idx = np.flatnonzero(np.array([g in valid_groups for g in group_values]))
    test_idx = np.flatnonzero(~np.array([(g in train_groups) or (g in valid_groups) for g in group_values]))
    return SplitArrays(train_idx=train_idx, valid_idx=valid_idx, test_idx=test_idx)


def sample_indices(indices: np.ndarray, size: int, rng: np.random.RandomState, replace: bool = False) -> np.ndarray:
    if size <= 0 or len(indices) <= size and not replace:
        return indices.copy()
    return rng.choice(indices, size=size, replace=replace)


def load_dataset(args: argparse.Namespace) -> Tuple[pd.DataFrame, str, str]:
    cfg = DATASETS[args.dataset]
    target = args.target or cfg["default_target"]
    path = Path(cfg["path"])
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path)
    if target not in df.columns:
        raise ValueError(f"Target {target!r} is not in {path}")

    before = len(df)
    df = df[df[target].notna()].copy()
    if args.dataset == "ahe":
        horizon = "6h" if target.endswith("_6h") else "12h" if target.endswith("_12h") else None
        if horizon and f"future_map_observed_next_{horizon}" in df:
            df = df[df[f"future_map_observed_next_{horizon}"] == 1].copy()
        if args.incident_only and "current_low_map" in df:
            df = df[(df["current_low_map"].isna()) | (df["current_low_map"] != 1)].copy()
    print(f"[data] {path} rows={before:,} -> usable={len(df):,}, target={target}")
    return df, target, cfg["group_col"]


def candidate_feature_frame(df: pd.DataFrame, target: str, args: argparse.Namespace) -> pd.DataFrame:
    excluded = set(ID_COLS) | set(TIME_COLS)
    excluded.update(c for c in df.columns if c.startswith("target_"))
    excluded.update(c for c in df.columns if c.startswith("future_"))
    excluded.update({"hospital_expire_flag"})
    if args.dataset == "ahe":
        excluded.update({"current_low_map"})
    if args.dataset == "static" and not args.include_dx:
        excluded.update(c for c in df.columns if c.startswith("dx_"))

    cols = [c for c in df.columns if c not in excluded and c != target]
    raw = df[cols].copy()

    datetime_cols = [c for c in raw.columns if np.issubdtype(raw[c].dtype, np.datetime64)]
    raw = raw.drop(columns=datetime_cols)

    numeric = raw.select_dtypes(include=[np.number, "bool"]).copy()
    categorical = raw.select_dtypes(include=["object", "category"]).copy()
    for col in categorical.columns:
        counts = categorical[col].fillna("MISSING").astype(str).value_counts()
        keep = set(counts.head(args.top_category_levels).index)
        categorical[col] = categorical[col].fillna("MISSING").astype(str).where(
            categorical[col].fillna("MISSING").astype(str).isin(keep),
            other="OTHER",
        )
    if not categorical.empty:
        categorical = pd.get_dummies(categorical, prefix=categorical.columns, dummy_na=False)
        features = pd.concat([numeric, categorical], axis=1)
    else:
        features = numeric
    features = features.replace([np.inf, -np.inf], np.nan)
    return features


def select_and_transform(
    features: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    max_features: int,
) -> Tuple[np.ndarray, List[str], SimpleImputer, StandardScaler]:
    clean_names = sanitize_feature_names(list(features.columns))
    features = features.copy()
    features.columns = clean_names

    # Drop columns that are entirely missing in the training split.
    train_non_null = features.iloc[train_idx].notna().sum(axis=0)
    keep_cols = train_non_null[train_non_null > 0].index.tolist()
    features = features[keep_cols]

    screening_imputer = SimpleImputer(strategy="median")
    X_train_imp = screening_imputer.fit_transform(features.iloc[train_idx])
    variances = np.nanvar(X_train_imp, axis=0)
    non_constant = variances > 1e-12
    features = features.loc[:, non_constant]
    X_train_imp = X_train_imp[:, non_constant]
    selected_names = list(features.columns)

    if X_train_imp.shape[1] > max_features:
        scores, _ = f_classif(X_train_imp, y[train_idx])
        scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
        selected_pos = np.argsort(scores)[-max_features:][::-1]
        selected_names = [selected_names[i] for i in selected_pos]
        features = features[selected_names]

    imputer = SimpleImputer(strategy="median")
    imputer.fit(features.iloc[train_idx])
    X_imp = imputer.transform(features)
    scaler = StandardScaler()
    scaler.fit(X_imp[train_idx])
    X_scaled = scaler.transform(X_imp)
    return X_scaled.astype(np.float32), selected_names, imputer, scaler


def metrics_for(y_true: np.ndarray, prob: np.ndarray) -> Dict[str, float]:
    prob = np.clip(prob, 1e-6, 1 - 1e-6)
    pred = (prob >= 0.5).astype(int)
    out: Dict[str, float] = {
        "n": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
        "log_loss": float(log_loss(y_true, prob, labels=[0, 1])),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "average_precision": float(average_precision_score(y_true, prob)),
    }
    if len(np.unique(y_true)) == 2:
        out["auroc"] = float(roc_auc_score(y_true, prob))
    else:
        out["auroc"] = math.nan
    return out


def predict_average(models: Sequence[SymbolicClassifier], X: np.ndarray) -> np.ndarray:
    probs = [model.predict_proba(X)[:, 1] for model in models]
    return np.mean(np.vstack(probs), axis=0)


def fit_models(args: argparse.Namespace, X: np.ndarray, y: np.ndarray, train_idx: np.ndarray) -> List[SymbolicClassifier]:
    rng = np.random.RandomState(args.seed)
    models: List[SymbolicClassifier] = []
    function_set = ("add", "sub", "mul", "div", "sqrt", "log", "abs", "max", "min")
    for model_i in range(args.n_models):
        fit_idx = sample_indices(train_idx, args.train_size, rng, replace=args.n_models > 1)
        model = SymbolicClassifier(
            population_size=args.population_size,
            generations=args.generations,
            tournament_size=args.tournament_size,
            stopping_criteria=0.01,
            const_range=(-2.0, 2.0),
            init_depth=(2, 5),
            function_set=function_set,
            metric="log loss",
            class_weight="balanced",
            parsimony_coefficient=args.parsimony,
            p_crossover=0.75,
            p_subtree_mutation=0.08,
            p_hoist_mutation=0.04,
            p_point_mutation=0.08,
            p_point_replace=0.2,
            max_samples=args.max_samples,
            feature_names=None,
            low_memory=True,
            n_jobs=args.n_jobs,
            verbose=args.verbose,
            random_state=args.seed + model_i,
        )
        print(f"[fit] model={model_i + 1}/{args.n_models}, rows={len(fit_idx):,}, features={X.shape[1]}")
        model.fit(X[fit_idx], y[fit_idx])
        models.append(model)
    return models


def evaluate(
    models: Sequence[SymbolicClassifier],
    X: np.ndarray,
    y: np.ndarray,
    splits: SplitArrays,
    train_fit_idx: np.ndarray,
    eval_size: int,
    seed: int,
) -> Dict[str, Dict[str, float]]:
    rng = np.random.RandomState(seed + 1000)
    eval_sets = {
        "train_fit": train_fit_idx,
        "valid": sample_indices(splits.valid_idx, eval_size, rng, replace=False),
        "test": sample_indices(splits.test_idx, eval_size, rng, replace=False),
    }
    metrics: Dict[str, Dict[str, float]] = {}
    for split_name, idx in eval_sets.items():
        prob = predict_average(models, X[idx])
        metrics[split_name] = metrics_for(y[idx], prob)
        print(f"[eval] {split_name}: {metrics[split_name]}")
    return metrics


def formula_text(model: SymbolicClassifier, feature_names: Sequence[str]) -> str:
    program = str(model._program)
    for i, name in sorted(enumerate(feature_names), key=lambda x: -len(f"X{x[0]}")):
        program = re.sub(rf"\bX{i}\b", name, program)
    return program


def main() -> None:
    args = parse_args()
    rng = np.random.RandomState(args.seed)
    df, target, group_col = load_dataset(args)
    y = df[target].astype(int).to_numpy()
    splits = group_split(df, group_col, args.seed)
    train_fit_idx = sample_indices(splits.train_idx, args.train_size, rng, replace=False)

    features = candidate_feature_frame(df, target, args)
    print(f"[features] candidate_cols={features.shape[1]:,}")
    X, selected_names, _, _ = select_and_transform(features, y, train_fit_idx, args.max_features)
    print(f"[features] selected={len(selected_names)}")

    models = fit_models(args, X, y, splits.train_idx)
    metrics = evaluate(models, X, y, splits, train_fit_idx, args.eval_size, args.seed)

    run_name = (
        f"{args.dataset}_{target}_seed{args.seed}_"
        f"{datetime.now().strftime('%Y%m%d%H%M%S')}"
    )
    out_dir = args.output_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    formulas = [formula_text(model, selected_names) for model in models]
    args_json = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    result = {
        "dataset": args.dataset,
        "target": target,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "args": args_json,
        "n_rows_usable": int(len(df)),
        "split_sizes": {
            "train": int(len(splits.train_idx)),
            "valid": int(len(splits.valid_idx)),
            "test": int(len(splits.test_idx)),
            "train_fit": int(len(train_fit_idx)),
        },
        "selected_features": selected_names,
        "formulas": formulas,
        "metrics": metrics,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    (out_dir / "formulas.txt").write_text("\n\n".join(formulas) + "\n")
    pd.DataFrame({"feature": selected_names}).to_csv(out_dir / "selected_features.csv", index=False)
    print(f"[write] {out_dir}")


if __name__ == "__main__":
    main()
