#!/usr/bin/env python
"""Targeted top-code ablation and formula-zoo coverage analysis for eICU RNNs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PYHEALTH_ROOT = ROOT / "pyhealth"
if str(PYHEALTH_ROOT) not in sys.path:
    sys.path.insert(0, str(PYHEALTH_ROOT))

from pyhealth.datasets import eICUDataset, get_dataloader  # noqa: E402
from pyhealth.trainer import get_metrics_fn  # noqa: E402

from scripts.run_pyhealth_eicu_baselines import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_EICU_ROOT,
    DEFAULT_OUTPUT_DIR,
    make_model,
    make_split_from_cache,
    resolve_task,
    set_seed,
)


DEFAULT_ATTR_DIR = ROOT / "results/pyhealth_eicu_baselines/attribution"
DEFAULT_OUT_DIR = ROOT / "results/pyhealth_eicu_baselines/targeted_ablation"

DEFAULT_FORMULA_ZOOS = {
    "table13": ROOT
    / "results/table13_mortality_qwen3_8b_formula_zoo_residualaware_random128_top3_reward10k_zoo128_900step_bs4g4_eval100test/formula_zoo.json",
    "table14": ROOT
    / "results/table14_los_qwen3_8b_formula_zoo_prevalence_mixture128_top3_reward10k_zoo128_900step_bs4g4_eval100test/formula_zoo.json",
    "table15": ROOT
    / "results/table15_readmission_qwen3_8b_formula_zoo_residualaware_random128_top3_reward10k_zoo128_900step_bs4g4_eval100test/formula_zoo.json",
}

DEFAULT_FEATURE_MAPS = {
    "table13": ROOT / "datasets/cache/trl_pyhealth_eicu/mortality_pyhealth_tables_split_full_semantic.feature_map.json",
    "table14": ROOT / "datasets/cache/trl_pyhealth_eicu/los_pyhealth_tables_split_full_semantic.feature_map.json",
    "table15": ROOT / "datasets/cache/trl_pyhealth_eicu/readmission_pyhealth_tables_split_full.feature_map.json",
}

VARIABLE_RE = re.compile(
    r"\b(?:conditions|procedures|drugs)_(?:code_\d+_count|count|unique_count)\b"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["table13", "table14", "table15"])
    parser.add_argument("--model", choices=["rnn"], default="rnn")
    parser.add_argument("--root", type=Path, default=DEFAULT_EICU_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--attribution-dir", type=Path, default=DEFAULT_ATTR_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dataset-workers", type=int, default=4)
    parser.add_argument("--task-workers", type=int, default=8)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--rnn-type", choices=["RNN", "GRU", "LSTM"], default="GRU")
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--bidirectional", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--top-ks", nargs="+", type=int, default=[10, 25, 50])
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-coverage", action="store_true")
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
    raise ValueError(f"Unsupported model for targeted ablation: {model_name}")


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
    return task_spec, sample_dataset, test_dataset, split_summary


def attribution_path(args: argparse.Namespace, table: str, model_name: str) -> Path:
    return args.attribution_dir / f"{table}_{model_name}_gradxembed_top_codes.csv"


def load_attribution(args: argparse.Namespace, table: str, model_name: str) -> pd.DataFrame:
    path = attribution_path(args, table, model_name)
    if not path.exists():
        raise FileNotFoundError(f"Attribution CSV not found: {path}")
    return pd.read_csv(path).sort_values("abs_attr_sum", ascending=False).reset_index(drop=True)


def code_id_maps(sample_dataset) -> dict[str, dict[str, int]]:
    maps: dict[str, dict[str, int]] = {}
    for feature_key, processor in sample_dataset.input_processors.items():
        vocab = getattr(processor, "code_vocab", None)
        if isinstance(vocab, dict):
            maps[feature_key] = {str(code): int(idx) for code, idx in vocab.items()}
    return maps


def selected_code_ids(
    attr_df: pd.DataFrame,
    sample_dataset,
    mode: str,
    top_k: int,
) -> dict[str, set[int]]:
    if mode == "overall":
        selected = attr_df.head(top_k)
    elif mode.startswith("feature:"):
        feature = mode.split(":", 1)[1]
        selected = attr_df[attr_df["feature"] == feature].head(top_k)
    elif mode == "each_feature":
        selected = (
            attr_df.sort_values(["feature", "abs_attr_sum"], ascending=[True, False])
            .groupby("feature", sort=False)
            .head(top_k)
        )
    else:
        raise ValueError(f"Unknown selection mode: {mode}")

    vocab_by_feature = code_id_maps(sample_dataset)
    selected_ids: dict[str, set[int]] = {feature: set() for feature in vocab_by_feature}
    for row in selected.itertuples(index=False):
        feature = str(row.feature)
        code = str(row.code)
        code_id = vocab_by_feature.get(feature, {}).get(code)
        if code_id is not None and code_id != 0:
            selected_ids[feature].add(code_id)
    return {feature: ids for feature, ids in selected_ids.items() if ids}


def ablate_feature_value(value: Any, ids: set[int]) -> Any:
    if not ids:
        return value
    if isinstance(value, torch.Tensor):
        ids_tensor = torch.tensor(sorted(ids), dtype=value.dtype, device=value.device)
        mask = torch.isin(value, ids_tensor)
        if not bool(mask.any()):
            return value
        out = value.clone()
        out[mask] = 0
        return out
    if isinstance(value, tuple):
        if not value:
            return value
        items = list(value)
        items[0] = ablate_feature_value(items[0], ids)
        return tuple(items)
    if isinstance(value, list):
        if not value:
            return value
        items = list(value)
        items[0] = ablate_feature_value(items[0], ids)
        return items
    return value


def ablate_batch(batch: dict[str, Any], selected_ids: dict[str, set[int]]) -> dict[str, Any]:
    if not selected_ids:
        return batch
    new_batch = dict(batch)
    for feature, ids in selected_ids.items():
        if feature in new_batch:
            new_batch[feature] = ablate_feature_value(new_batch[feature], ids)
    return new_batch


def evaluate_model(
    model,
    dataloader,
    metrics: list[str],
    selected_ids: dict[str, set[int]] | None = None,
) -> dict[str, Any]:
    selected_ids = selected_ids or {}
    loss_all = []
    y_true_all = []
    y_prob_all = []
    model.eval()
    for batch in dataloader:
        batch = ablate_batch(batch, selected_ids)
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
    attr_df: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Any]:
    dataloader = get_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    model = make_model(args.model, sample_dataset, args)
    ckpt = checkpoint_path(args, table, task_spec.name, args.model)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.to(device)

    scenarios: list[tuple[str, dict[str, set[int]]]] = [("full", {})]
    for top_k in args.top_ks:
        scenarios.append((f"drop_overall_top{top_k}", selected_code_ids(attr_df, sample_dataset, "overall", top_k)))
        scenarios.append((f"drop_each_feature_top{top_k}", selected_code_ids(attr_df, sample_dataset, "each_feature", top_k)))
        for feature in ["conditions", "procedures", "drugs"]:
            scenarios.append(
                (
                    f"drop_{feature}_top{top_k}",
                    selected_code_ids(attr_df, sample_dataset, f"feature:{feature}", top_k),
                )
            )

    rows = []
    full_scores = None
    for scenario, ids in scenarios:
        scores = evaluate_model(model, dataloader, task_spec.metrics, ids)
        if scenario == "full":
            full_scores = scores
        row: dict[str, Any] = {
            "table": table,
            "task": task_spec.name,
            "model": args.model,
            "scenario": scenario,
            "ablated_code_count": int(sum(len(v) for v in ids.values())),
            "ablated_conditions": int(len(ids.get("conditions", set()))),
            "ablated_procedures": int(len(ids.get("procedures", set()))),
            "ablated_drugs": int(len(ids.get("drugs", set()))),
        }
        row.update(scores)
        if full_scores is not None and scenario != "full":
            for key, value in scores.items():
                if isinstance(value, (float, int)) and isinstance(full_scores.get(key), (float, int)):
                    row[f"delta_{key}"] = float(value - full_scores[key])
        rows.append(row)
        print(f"[ablation] {table} {scenario} {scores}")

    frame = pd.DataFrame(rows)
    path = output_dir / f"{table}_{args.model}_targeted_top_code_ablation.csv"
    frame.to_csv(path, index=False)
    return {"csv": path, "rows": rows, "checkpoint": ckpt}


def load_feature_map(path: Path) -> dict[tuple[str, str], set[str]]:
    payload = json.loads(path.read_text())
    features = payload.get("features", {})
    token_to_columns: dict[tuple[str, str], set[str]] = {}
    for key, meta in features.items():
        if not isinstance(meta, dict):
            continue
        modality = str(meta.get("modality", ""))
        token = meta.get("token")
        original = meta.get("original_column") or meta.get("column") or key
        if not modality or token is None or not original:
            continue
        token_to_columns.setdefault((modality, str(token)), set()).add(str(original))
    return token_to_columns


def formula_variables(path: Path) -> set[str]:
    payload = json.loads(path.read_text())
    formulas = payload.get("formulas", [])
    variables: set[str] = set()
    for item in formulas:
        if isinstance(item, dict):
            for variable in item.get("variables", []) or []:
                variables.add(str(variable))
            formula = str(item.get("formula", ""))
        else:
            formula = str(item)
        variables.update(VARIABLE_RE.findall(formula))
    return variables


def coverage_rows_for_table(
    table: str,
    attr_df: pd.DataFrame,
    feature_map_path: Path,
    formula_zoo_path: Path,
    top_ks: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    token_to_columns = load_feature_map(feature_map_path)
    variables = formula_variables(formula_zoo_path)
    attr_df = attr_df.sort_values("abs_attr_sum", ascending=False).reset_index(drop=True).copy()

    mapped_columns = []
    hit_flags = []
    for row in attr_df.itertuples(index=False):
        columns = token_to_columns.get((str(row.feature), str(row.code)), set())
        mapped_columns.append(",".join(sorted(columns)))
        hit_flags.append(any(col in variables for col in columns))
    attr_df["formula_columns"] = mapped_columns
    attr_df["covered_by_formula_zoo"] = hit_flags

    rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []
    selections: list[tuple[str, pd.DataFrame]] = []
    for top_k in top_ks:
        selections.append((f"overall_top{top_k}", attr_df.head(top_k)))
        selections.append(
            (
                f"each_feature_top{top_k}",
                attr_df.sort_values(["feature", "abs_attr_sum"], ascending=[True, False])
                .groupby("feature", sort=False)
                .head(top_k),
            )
        )
        for feature in ["conditions", "procedures", "drugs"]:
            selections.append((f"{feature}_top{top_k}", attr_df[attr_df["feature"] == feature].head(top_k)))

    for selection, sub in selections:
        if len(sub) == 0:
            continue
        covered = sub["covered_by_formula_zoo"].astype(bool).to_numpy()
        attr = sub["abs_attr_sum"].astype(float).to_numpy()
        rows.append(
            {
                "table": table,
                "selection": selection,
                "top_code_rows": int(len(sub)),
                "covered_rows": int(covered.sum()),
                "coverage_rate": float(covered.mean()),
                "attr_sum": float(attr.sum()),
                "covered_attr_sum": float(attr[covered].sum()),
                "covered_attr_share": float(attr[covered].sum() / attr.sum()) if attr.sum() else 0.0,
                "formula_variable_count": int(len(variables)),
                "formula_zoo": str(formula_zoo_path),
                "feature_map": str(feature_map_path),
            }
        )
        for row in sub[~sub["covered_by_formula_zoo"]].head(10).itertuples(index=False):
            missing_rows.append(
                {
                    "table": table,
                    "selection": selection,
                    "feature": row.feature,
                    "code": row.code,
                    "abs_attr_sum": row.abs_attr_sum,
                    "prevalence": row.prevalence,
                    "formula_columns": row.formula_columns,
                }
            )
    return rows, missing_rows


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    coverage_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []

    for task_arg in args.tasks:
        task_spec, sample_dataset, test_dataset, split_summary = get_split_dataset(args, task_arg)
        table = task_spec.table
        attr_df = load_attribution(args, table, args.model)
        print(f"[task] {table} test={len(test_dataset)} attr_rows={len(attr_df)}")
        summary[table] = {"split": split_summary, "attribution_csv": attribution_path(args, table, args.model)}
        if not args.skip_ablation:
            summary[table]["ablation"] = run_ablation(
                args, table, task_spec, sample_dataset, test_dataset, attr_df, output_dir
            )
        if not args.skip_coverage:
            rows, missing = coverage_rows_for_table(
                table=table,
                attr_df=attr_df,
                feature_map_path=DEFAULT_FEATURE_MAPS[table],
                formula_zoo_path=DEFAULT_FORMULA_ZOOS[table],
                top_ks=args.top_ks,
            )
            coverage_rows.extend(rows)
            missing_rows.extend(missing)

    if coverage_rows:
        coverage_path = output_dir / f"{args.model}_formula_zoo_top_code_coverage.csv"
        pd.DataFrame(coverage_rows).to_csv(coverage_path, index=False)
        summary["formula_coverage_csv"] = coverage_path
    if missing_rows:
        missing_path = output_dir / f"{args.model}_formula_zoo_top_code_missing_examples.csv"
        pd.DataFrame(missing_rows).to_csv(missing_path, index=False)
        summary["formula_missing_examples_csv"] = missing_path
    write_json(output_dir / f"{args.model}_targeted_top_code_ablation_summary.json", summary)
    print(f"[ok] wrote {output_dir}")


if __name__ == "__main__":
    main()
