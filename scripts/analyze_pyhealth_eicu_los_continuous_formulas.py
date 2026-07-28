#!/usr/bin/env python3
"""Summarize learned AlphaGen formulas for continuous first-24h eICU LOS runs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "alphagen"))

from alphagen.data import parser as parser_module  # noqa: E402
from alphagen.data.parser import ExpressionParser  # noqa: E402
from medfactorgen.pyhealth_bridge.alphagen_model import (  # noqa: E402
    STATIC_OPERATORS,
    PyHealthAlphaTensorizer,
)
from medfactorgen.pyhealth_bridge.eicu_continuous_los import build_continuous_los_samples  # noqa: E402
from pyhealth.datasets import create_sample_dataset, get_dataloader, split_by_patient  # noqa: E402


ID_KEYS = {"patient_id", "visit_id", "record_id", "los"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--root", default=str(ROOT.parent / "eicu" / "EICU 2.0"))
    parser.add_argument("--cache-dir", default=str(ROOT / "datasets" / "cache" / "pyhealth_eicu_los"))
    parser.add_argument(
        "--feature-cache",
        default=str(ROOT / "datasets" / "cache" / "pyhealth_eicu_los_continuous24" / "features_dev.parquet"),
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "pyhealth_eicu_los_continuous24")
    parser.add_argument("--dev", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dataset-workers", type=int, default=2)
    parser.add_argument("--task-workers", type=int, default=2)
    return parser.parse_args()


def latest_run(results_dir: Path) -> Path:
    candidates = sorted((results_dir / "alphagen").glob("alphagen_pyhealth_*"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No AlphaGen run directories under {results_dir / 'alphagen'}")
    return candidates[-1]


def build_dataloaders(args: argparse.Namespace, feature_names: list[str]):
    samples, available_features = build_continuous_los_samples(
        root=Path(args.root),
        cache_dir=Path(args.cache_dir),
        feature_cache_path=Path(args.feature_cache),
        dev=args.dev,
        dataset_workers=args.dataset_workers,
        task_workers=args.task_workers,
        use_cache=True,
    )
    missing = sorted(set(feature_names) - set(available_features))
    if missing:
        raise ValueError(f"Run metadata references missing continuous features: {missing[:10]}")
    keep_keys = set(feature_names) | ID_KEYS
    samples = [{key: value for key, value in sample.items() if key in keep_keys} for sample in samples]
    sample_dataset = create_sample_dataset(
        samples=samples,
        input_schema={name: "tensor" for name in feature_names},
        output_schema={"los": "multiclass"},
        dataset_name="eicu",
        task_name="LengthOfStayPredictioneICUContinuous24h",
        in_memory=True,
    )
    train_dataset, val_dataset, test_dataset = split_by_patient(
        sample_dataset,
        [0.8, 0.1, 0.1],
        seed=args.seed,
    )
    return sample_dataset, {
        "train": get_dataloader(train_dataset, batch_size=args.batch_size, shuffle=False),
        "val": get_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False),
        "test": get_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False),
    }


def feature_tokens(expr: str) -> list[str]:
    return re.findall(r"\$[A-Za-z_][A-Za-z0-9_]*", expr)


def feature_kind(token: str) -> str:
    name = token.removeprefix("$")
    if name.startswith("missing_"):
        return "missingness"
    if name.endswith("_count"):
        return "measurement_count"
    if name.startswith("formula_"):
        return "clinical_formula"
    if name.startswith("lab_"):
        return "lab"
    if name.startswith("vp_") or name.startswith("va_"):
        return "vital"
    if name.startswith("resp_"):
        return "respiratory"
    if name.startswith("apache_"):
        return "apache"
    if name.startswith("demo_"):
        return "demographic"
    if name.startswith("vaso_"):
        return "vasopressor"
    if name.startswith("io_"):
        return "intake_output"
    return "other"


def pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or np.nanstd(x) < 1e-9 or np.nanstd(y) < 1e-9:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def summarize_values(values: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=int)
    by_class_mean = {}
    for cls in range(10):
        mask = labels == cls
        by_class_mean[str(cls)] = float(values[mask].mean()) if mask.any() else None
    positive = values > 0
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "max": float(values.max()),
        "positive_fraction": float(positive.mean()),
        "pearson_los": pearson(values, labels),
        "mean_los_if_positive": float(labels[positive].mean()) if positive.any() else None,
        "mean_los_if_nonpositive": float(labels[~positive].mean()) if (~positive).any() else None,
        "by_class_mean": by_class_mean,
    }


def collect_normalized_values(
    tensorizer: PyHealthAlphaTensorizer,
    loaders: dict[str, Any],
    exprs: list[Any],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    raw_train, _, _ = tensorizer.collect_matrix_and_labels(loaders["train"], label_key="los")
    raw_train = torch.nan_to_num(raw_train.float(), nan=0.0, posinf=0.0, neginf=0.0)
    mean = raw_train.mean(dim=0, keepdim=True)
    std = raw_train.std(dim=0, keepdim=True, unbiased=False)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)

    split_values: dict[str, np.ndarray] = {}
    split_labels: dict[str, np.ndarray] = {}
    for split, loader in loaders.items():
        matrix, labels, _ = tensorizer.collect_matrix_and_labels(loader, label_key="los")
        matrix = torch.nan_to_num(matrix.float(), nan=0.0, posinf=0.0, neginf=0.0)
        matrix = (matrix - mean) / std
        data = tensorizer.matrix_to_data(matrix, torch.device("cpu"))
        values = []
        for expr in exprs:
            value = expr.evaluate(data).reshape(-1).float()
            value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
            values.append(value.detach().cpu().numpy())
        split_values[split] = np.stack(values, axis=1)
        split_labels[split] = labels.detach().cpu().numpy().astype(int).reshape(-1)
    return split_values, split_labels


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir or latest_run(args.results_dir)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    state = json.loads((run_dir / "best_pool.json").read_text())
    feature_names = list(metadata["feature_names"])
    expr_strings = state["pool"]["exprs"]
    weights = state["pool"]["weights"]

    sample_dataset, loaders = build_dataloaders(args, feature_names)
    tensorizer = PyHealthAlphaTensorizer.from_dataloader(sample_dataset, loaders["train"])
    previous_feature_type = parser_module.FeatureType
    parser_module.FeatureType = tensorizer.feature_enum
    try:
        expr_parser = ExpressionParser(STATIC_OPERATORS)
        exprs = [expr_parser.parse(expr) for expr in expr_strings]
    finally:
        parser_module.FeatureType = previous_feature_type

    split_values, split_labels = collect_normalized_values(tensorizer, loaders, exprs)
    all_values = np.concatenate(list(split_values.values()), axis=0)
    all_labels = np.concatenate(list(split_labels.values()), axis=0)
    weights_np = np.asarray(weights, dtype=float)
    ensemble_score = all_values @ weights_np

    formulas = []
    for idx, (expr, weight) in enumerate(zip(expr_strings, weights), start=1):
        tokens = feature_tokens(expr)
        kinds = [feature_kind(token) for token in tokens]
        formulas.append(
            {
                "index": idx,
                "weight": float(weight),
                "expression": expr,
                "tokens": tokens,
                "kinds": kinds,
                "dominant_kind": kinds[0] if len(set(kinds)) == 1 and kinds else "composite",
                "all": summarize_values(all_values[:, idx - 1], all_labels),
                "train": summarize_values(split_values["train"][:, idx - 1], split_labels["train"]),
                "val": summarize_values(split_values["val"][:, idx - 1], split_labels["val"]),
                "test": summarize_values(split_values["test"][:, idx - 1], split_labels["test"]),
            }
        )

    result = {
        "run_dir": str(run_dir),
        "best_ic_ret": state["best_ic_ret"],
        "best_obj": state["best_obj"],
        "feature_count": len(feature_names),
        "formulas": formulas,
        "ensemble": summarize_values(ensemble_score, all_labels),
    }
    json_path = run_dir / "formula_diagnostics.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n")

    lines = [
        "# Continuous AlphaGen Formula Diagnostics",
        "",
        f"Run: `{run_dir.name}`",
        "",
        f"Features: `{len(feature_names)}`",
        f"Best IC: `{state['best_ic_ret']:.6f}`",
        "",
        "Formula values are evaluated on the same z-scored inputs used by AlphaGen search.",
        "",
        "| # | Weight | Kind | Pearson LOS | Positive | Expression |",
        "| ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for formula in formulas:
        corr = formula["all"]["pearson_los"]
        corr_text = "NA" if corr is None else f"{corr:.3f}"
        expr = formula["expression"].replace("|", "\\|")
        if len(expr) > 72:
            expr = expr[:69] + "..."
        lines.append(
            "| {index} | {weight:.4f} | {kind} | {corr} | {pos:.3f} | `{expr}` |".format(
                index=formula["index"],
                weight=formula["weight"],
                kind=formula["dominant_kind"],
                corr=corr_text,
                pos=formula["all"]["positive_fraction"],
                expr=expr,
            )
        )
    lines.extend(["", "## Tokens", ""])
    for formula in formulas:
        token_lines = ", ".join(f"`{token}` ({kind})" for token, kind in zip(formula["tokens"], formula["kinds"]))
        lines.extend(
            [
                f"### Formula {formula['index']}",
                "",
                token_lines or "No feature tokens.",
                "",
                "```text",
                formula["expression"],
                "```",
                "",
            ]
        )
    md_path = run_dir / "formula_diagnostics.md"
    md_path.write_text("\n".join(lines) + "\n")

    print(
        json.dumps(
            {
                "json": str(json_path),
                "markdown": str(md_path),
                "formula_count": len(formulas),
                "ensemble_pearson_los": result["ensemble"]["pearson_los"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
