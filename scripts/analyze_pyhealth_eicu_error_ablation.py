#!/usr/bin/env python
"""Error-set and input-ablation analysis for PyHealth eICU baselines."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from pandas.errors import PerformanceWarning

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PYHEALTH_ROOT = ROOT / "pyhealth"
if str(PYHEALTH_ROOT) not in sys.path:
    sys.path.insert(0, str(PYHEALTH_ROOT))

from pyhealth.datasets import eICUDataset, get_dataloader  # noqa: E402
from pyhealth.trainer import get_metrics_fn  # noqa: E402

from scripts.evaluate_formula_zoo_metrics import (  # noqa: E402
    fit_predict,
    split_by_existing_column,
    task_metrics,
)
from scripts.evaluate_formula_zoo_metrics import load_formula_features  # noqa: E402
from scripts.run_pyhealth_eicu_baselines import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_EICU_ROOT,
    DEFAULT_OUTPUT_DIR,
    TASK_SPECS,
    make_model,
    make_split_from_cache,
    resolve_task,
    set_seed,
)

warnings.filterwarnings("ignore", category=PerformanceWarning)


DEFAULT_FORMULA_ZOOS = {
    # Chosen for threshold/argmax error comparison, not necessarily lowest loss.
    "table13": ROOT
    / "results/table13_mortality_qwen3_8b_formula_zoo_residualaware_random128_top3_reward10k_zoo128_900step_bs4g4_eval100test/formula_zoo.json",
    "table14": ROOT
    / "results/table14_los_qwen3_8b_formula_zoo_prevalence_mixture128_top3_reward10k_zoo128_900step_bs4g4_eval100test/formula_zoo.json",
    "table15": ROOT
    / "results/table15_readmission_qwen3_8b_formula_zoo_residualaware_random128_top3_reward10k_zoo128_900step_bs4g4_eval100test/formula_zoo.json",
}

TASK_TO_CACHE = {
    "table13": ROOT / "datasets/cache/trl_pyhealth_eicu/mortality_pyhealth_tables_split_full.parquet",
    "table14": ROOT / "datasets/cache/trl_pyhealth_eicu/los_pyhealth_tables_split_full.parquet",
    "table15": ROOT / "datasets/cache/trl_pyhealth_eicu/readmission_pyhealth_tables_split_full.parquet",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["table13", "table14", "table15"])
    parser.add_argument("--models", nargs="+", choices=["rnn", "retain"], default=["rnn", "retain"])
    parser.add_argument("--root", type=Path, default=DEFAULT_EICU_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/pyhealth_eicu_baselines/analysis",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dataset-workers", type=int, default=4)
    parser.add_argument("--task-workers", type=int, default=8)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--rnn-type", choices=["RNN", "GRU", "LSTM"], default="GRU")
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--bidirectional", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--skip-error-analysis", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    return parser.parse_args()


def json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=json_default))


def model_exp_name(table: str, target_name: str, model_name: str, seed: int, rnn_type: str) -> str:
    if model_name == "rnn":
        return f"{table}_{target_name}_rnn_{rnn_type.lower()}_seed{seed}"
    return f"{table}_{target_name}_retain_seed{seed}"


def prediction_path(args: argparse.Namespace, table: str, target_name: str, model_name: str) -> Path:
    exp_name = model_exp_name(table, target_name, model_name, args.seed, args.rnn_type)
    return args.baseline_dir / table / exp_name / "test_predictions.npz"


def checkpoint_path(args: argparse.Namespace, table: str, target_name: str, model_name: str) -> Path:
    exp_name = model_exp_name(table, target_name, model_name, args.seed, args.rnn_type)
    return args.baseline_dir / table / exp_name / "best.ckpt"


def get_split_dataset(args: argparse.Namespace, task_arg: str):
    task_spec = resolve_task(task_arg)
    cache_dir = args.cache_dir / task_spec.name
    base_dataset = eICUDataset(
        root=str(args.root),
        tables=["diagnosis", "medication", "physicalexam"],
        num_workers=args.dataset_workers,
        cache_dir=str(cache_dir / "base"),
        dev=False,
    )
    sample_dataset = base_dataset.set_task(task_spec.task_cls(), num_workers=args.task_workers)
    (_, _, test_dataset), split_summary = make_split_from_cache(sample_dataset, task_spec.split_cache)
    visit_ids = [str(test_dataset[i].get("visit_id", "")) for i in range(len(test_dataset))]
    return task_spec, sample_dataset, test_dataset, visit_ids, split_summary


def as_pred(prob: np.ndarray, classes: list[int], threshold: float = 0.5) -> np.ndarray:
    prob = np.asarray(prob)
    if len(classes) == 2:
        if prob.ndim == 1:
            positive = prob
        elif prob.shape[1] == 1:
            positive = prob[:, 0]
        else:
            positive = prob[:, 1]
        return (positive >= threshold).astype(int)
    return np.asarray(classes, dtype=int)[np.argmax(prob, axis=1)]


def load_formula_prob(
    table: str,
    target_col: str,
    formula_zoo: Path,
    visit_ids: list[str],
    eval_batch_size: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    df = pd.read_parquet(TASK_TO_CACHE[table])
    train, val, test = split_by_existing_column(df)
    test_by_visit = test.set_index(test["visit_id"].astype(str), drop=False)
    missing = [visit_id for visit_id in visit_ids if visit_id not in test_by_visit.index]
    if missing:
        raise RuntimeError(f"{table}: {len(missing)} PyHealth test visits missing from formula cache")
    eval_df = test_by_visit.loc[visit_ids].reset_index(drop=True).copy()
    train = train.copy()
    features, zoo_payload = load_formula_features(train, eval_df, formula_zoo)
    classes = [int(value) for value in sorted(pd.Series(df[target_col]).dropna().unique())]
    prob = fit_predict(train, eval_df, target_col, features, classes)
    metrics = task_metrics(eval_df[target_col].to_numpy(dtype=int), prob, classes, 0.5, eval_batch_size)
    info = {
        "formula_zoo": formula_zoo,
        "zoo_size": len(features),
        "zoo_loss_recorded": zoo_payload.get("loss"),
        "classes": classes,
        "metrics": metrics,
    }
    return prob, eval_df[target_col].to_numpy(dtype=int), eval_df, info


def feature_columns(eval_df: pd.DataFrame) -> dict[str, list[str]]:
    groups = {}
    for domain in ["conditions", "procedures", "drugs"]:
        groups[domain] = [
            col
            for col in eval_df.columns
            if col.startswith(f"{domain}_code_") and col.endswith("_count")
        ]
    return groups


def summarize_groups(
    eval_df: pd.DataFrame,
    y_true: np.ndarray,
    py_pred: np.ndarray,
    formula_pred: np.ndarray,
    target_col: str,
    classes: list[int],
) -> pd.DataFrame:
    y_true = np.asarray(y_true).reshape(-1)
    py_pred = np.asarray(py_pred).reshape(-1)
    formula_pred = np.asarray(formula_pred).reshape(-1)
    py_correct = py_pred == y_true
    formula_correct = formula_pred == y_true
    groups = {
        "both_correct": py_correct & formula_correct,
        "pyhealth_only_correct": py_correct & ~formula_correct,
        "formula_only_correct": ~py_correct & formula_correct,
        "both_wrong": ~py_correct & ~formula_correct,
    }
    rows = []
    for name, mask in groups.items():
        sub = eval_df.loc[mask]
        row = {
            "group": name,
            "n": int(mask.sum()),
            "frac": float(mask.mean()),
            "pyhealth_accuracy": float(py_correct[mask].mean()) if mask.any() else None,
            "formula_accuracy": float(formula_correct[mask].mean()) if mask.any() else None,
        }
        if len(classes) == 2:
            row["positive_rate_true"] = float(np.asarray(y_true)[mask].mean()) if mask.any() else None
            row["positive_rate_pyhealth_pred"] = float(np.asarray(py_pred)[mask].mean()) if mask.any() else None
            row["positive_rate_formula_pred"] = float(np.asarray(formula_pred)[mask].mean()) if mask.any() else None
        else:
            row["mean_true_class"] = float(np.asarray(y_true)[mask].mean()) if mask.any() else None
            row["mean_pyhealth_pred_class"] = float(np.asarray(py_pred)[mask].mean()) if mask.any() else None
            row["mean_formula_pred_class"] = float(np.asarray(formula_pred)[mask].mean()) if mask.any() else None
        for domain in ["conditions", "procedures", "drugs"]:
            for suffix in ["count", "unique_count"]:
                col = f"{domain}_{suffix}"
                if col in sub.columns:
                    row[f"{col}_mean"] = float(sub[col].mean()) if len(sub) else None
                    row[f"{col}_median"] = float(sub[col].median()) if len(sub) else None
        row["total_count_mean"] = float(
            sub[[c for c in ["conditions_count", "procedures_count", "drugs_count"] if c in sub]].sum(axis=1).mean()
        ) if len(sub) else None
        rows.append(row)
    return pd.DataFrame(rows)


def top_code_diffs(
    eval_df: pd.DataFrame,
    py_pred: np.ndarray,
    formula_pred: np.ndarray,
    y_true: np.ndarray,
    top_k: int = 25,
) -> pd.DataFrame:
    y_true = np.asarray(y_true).reshape(-1)
    py_pred = np.asarray(py_pred).reshape(-1)
    formula_pred = np.asarray(formula_pred).reshape(-1)
    py_correct = py_pred == y_true
    formula_correct = formula_pred == y_true
    masks = {
        "pyhealth_only_minus_formula_only": (
            py_correct & ~formula_correct,
            ~py_correct & formula_correct,
        ),
        "formula_only_minus_pyhealth_only": (
            ~py_correct & formula_correct,
            py_correct & ~formula_correct,
        ),
    }
    cols_by_domain = feature_columns(eval_df)
    rows = []
    for contrast, (left_mask, right_mask) in masks.items():
        if left_mask.sum() == 0 or right_mask.sum() == 0:
            continue
        for domain, cols in cols_by_domain.items():
            if not cols:
                continue
            left_prev = eval_df.loc[left_mask, cols].gt(0).mean(axis=0)
            right_prev = eval_df.loc[right_mask, cols].gt(0).mean(axis=0)
            diff = (left_prev - right_prev).sort_values(ascending=False).head(top_k)
            for code, value in diff.items():
                rows.append(
                    {
                        "contrast": contrast,
                        "domain": domain,
                        "code": code,
                        "prevalence_diff": float(value),
                        "left_prevalence": float(left_prev[code]),
                        "right_prevalence": float(right_prev[code]),
                    }
                )
    return pd.DataFrame(rows)


def run_error_analysis(
    args: argparse.Namespace,
    table: str,
    task_spec,
    sample_dataset,
    test_dataset,
    visit_ids: list[str],
    output_dir: Path,
) -> dict[str, Any]:
    formula_zoo = DEFAULT_FORMULA_ZOOS[table]
    formula_prob, y_formula, eval_df, formula_info = load_formula_prob(
        table=table,
        target_col=task_spec.target_col,
        formula_zoo=formula_zoo,
        visit_ids=visit_ids,
        eval_batch_size=args.eval_batch_size,
    )
    classes = [int(value) for value in formula_info["classes"]]
    formula_pred = as_pred(formula_prob, classes)
    summary: dict[str, Any] = {
        "table": table,
        "target_col": task_spec.target_col,
        "formula": formula_info,
        "models": {},
    }

    for model_name in args.models:
        y_true, py_prob = collect_model_predictions(
            args, table, task_spec, sample_dataset, test_dataset, model_name
        )
        y_formula = np.asarray(y_formula).reshape(-1).astype(int)
        if len(y_true) != len(y_formula) or not np.array_equal(y_true, y_formula):
            mismatch = int(np.sum(y_true[: min(len(y_true), len(y_formula))] != y_formula[: min(len(y_true), len(y_formula))]))
            print(f"[warn] {table} {model_name}: y_true mismatch count={mismatch}")
        py_pred = as_pred(py_prob, classes)
        label_agree = y_true == y_formula
        analysis_df = eval_df.loc[label_agree].reset_index(drop=True)
        analysis_y = y_true[label_agree]
        analysis_py_pred = py_pred[label_agree]
        analysis_formula_pred = formula_pred[label_agree]
        group_df = summarize_groups(
            analysis_df,
            analysis_y,
            analysis_py_pred,
            analysis_formula_pred,
            task_spec.target_col,
            classes,
        )
        diff_df = top_code_diffs(analysis_df, analysis_py_pred, analysis_formula_pred, analysis_y)
        group_path = output_dir / f"{table}_{model_name}_vs_formula_error_groups.csv"
        diff_path = output_dir / f"{table}_{model_name}_vs_formula_top_code_diffs.csv"
        group_df.to_csv(group_path, index=False)
        diff_df.to_csv(diff_path, index=False)
        summary["models"][model_name] = {
            "prediction_file": prediction_path(args, table, task_spec.name, model_name),
            "checkpoint": checkpoint_path(args, table, task_spec.name, model_name),
            "label_mismatch_count": int((~label_agree).sum()),
            "analysis_rows": int(label_agree.sum()),
            "excluded_label_mismatch_rows": int((~label_agree).sum()),
            "pyhealth_accuracy_on_agreed_labels": float(accuracy_score(analysis_y, analysis_py_pred)),
            "formula_accuracy_on_agreed_labels": float(accuracy_score(analysis_y, analysis_formula_pred)),
            "pyhealth_accuracy_if_using_pyhealth_labels_all_rows": float(accuracy_score(y_true, py_pred)),
            "formula_accuracy_if_using_pyhealth_labels_all_rows": float(accuracy_score(y_true, formula_pred)),
            "error_groups_csv": group_path,
            "top_code_diffs_csv": diff_path,
            "groups": group_df.to_dict(orient="records"),
        }
    write_json(output_dir / f"{table}_error_analysis_summary.json", summary)
    return summary


def collect_model_predictions(
    args: argparse.Namespace,
    table: str,
    task_spec,
    sample_dataset,
    test_dataset,
    model_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    dataloader = get_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    model = make_model(model_name, sample_dataset, args)
    ckpt = checkpoint_path(args, table, task_spec.name, model_name)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    y_true_all = []
    y_prob_all = []
    for batch in dataloader:
        with torch.no_grad():
            out = model(**batch)
        y_true_all.append(out["y_true"].detach().cpu().numpy())
        y_prob_all.append(out["y_prob"].detach().cpu().numpy())
    return (
        np.concatenate(y_true_all, axis=0).reshape(-1).astype(int),
        np.concatenate(y_prob_all, axis=0),
    )


def zero_like_feature(value):
    if isinstance(value, torch.Tensor):
        return torch.zeros_like(value)
    if isinstance(value, tuple):
        return tuple(zero_like_feature(item) for item in value)
    if isinstance(value, list):
        return [zero_like_feature(item) for item in value]
    return value


def ablate_batch(batch: dict[str, Any], drop_features: set[str]) -> dict[str, Any]:
    new_batch = dict(batch)
    for feature in drop_features:
        if feature in new_batch:
            new_batch[feature] = zero_like_feature(new_batch[feature])
    return new_batch


def evaluate_model(model, dataloader, metrics: list[str], drop_features: set[str] | None = None) -> dict[str, Any]:
    drop_features = drop_features or set()
    loss_all = []
    y_true_all = []
    y_prob_all = []
    model.eval()
    for batch in dataloader:
        batch = ablate_batch(batch, drop_features)
        with torch.no_grad():
            out = model(**batch)
        loss_all.append(float(out["loss"].detach().cpu().item()))
        y_true_all.append(out["y_true"].detach().cpu().numpy())
        y_prob_all.append(out["y_prob"].detach().cpu().numpy())
    y_true = np.concatenate(y_true_all, axis=0)
    y_prob = np.concatenate(y_prob_all, axis=0)
    scores = get_metrics_fn(model.mode)(y_true, y_prob, metrics=metrics)
    scores["loss"] = float(np.mean(loss_all))
    return scores


def run_ablation(
    args: argparse.Namespace,
    table: str,
    task_spec,
    sample_dataset,
    test_dataset,
    output_dir: Path,
) -> dict[str, Any]:
    dataloader = get_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    feature_set = {"conditions", "procedures", "drugs"}
    ablations = {
        "full": set(),
        "drop_conditions": {"conditions"},
        "drop_procedures": {"procedures"},
        "drop_drugs": {"drugs"},
        "keep_conditions_only": {"procedures", "drugs"},
        "keep_procedures_only": {"conditions", "drugs"},
        "keep_drugs_only": {"conditions", "procedures"},
        "drop_all_three": feature_set,
    }
    all_results = {}
    for model_name in args.models:
        set_seed(args.seed)
        model = make_model(model_name, sample_dataset, args)
        ckpt = checkpoint_path(args, table, task_spec.name, model_name)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        model.to(device)
        rows = []
        full_scores = None
        for ablation_name, drop_features in ablations.items():
            scores = evaluate_model(model, dataloader, task_spec.metrics, drop_features)
            if ablation_name == "full":
                full_scores = scores
            row = {"ablation": ablation_name, "dropped": ",".join(sorted(drop_features))}
            row.update(scores)
            if full_scores is not None and ablation_name != "full":
                for key, value in scores.items():
                    if isinstance(value, (float, int)) and isinstance(full_scores.get(key), (float, int)):
                        row[f"delta_{key}"] = float(value - full_scores[key])
            rows.append(row)
            print(f"[ablation] {table} {model_name} {ablation_name} {scores}")
        result_df = pd.DataFrame(rows)
        result_path = output_dir / f"{table}_{model_name}_input_ablation.csv"
        result_df.to_csv(result_path, index=False)
        all_results[model_name] = {
            "checkpoint": ckpt,
            "csv": result_path,
            "rows": rows,
        }
    write_json(output_dir / f"{table}_input_ablation_summary.json", all_results)
    return all_results


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    final_summary: dict[str, Any] = {}
    for task_arg in args.tasks:
        task_spec, sample_dataset, test_dataset, visit_ids, split_summary = get_split_dataset(args, task_arg)
        table = task_spec.table
        print(f"[task] {table} test={len(test_dataset)} split={split_summary}")
        task_summary: dict[str, Any] = {"split": split_summary}
        if not args.skip_error_analysis:
            task_summary["error_analysis"] = run_error_analysis(
                args, table, task_spec, sample_dataset, test_dataset, visit_ids, output_dir
            )
        if not args.skip_ablation:
            task_summary["input_ablation"] = run_ablation(
                args, table, task_spec, sample_dataset, test_dataset, output_dir
            )
        final_summary[table] = task_summary
    write_json(output_dir / "error_ablation_summary.json", final_summary)
    print(f"[ok] wrote {output_dir}")


if __name__ == "__main__":
    main()
