#!/usr/bin/env python3
"""Summarize learned AlphaGen formulas for PyHealth eICU LOS."""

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
    return sample_dataset, {
        "train": get_dataloader(train_dataset, batch_size=args.batch_size, shuffle=False),
        "val": get_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False),
        "test": get_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False),
    }


def readable_feature(token: str) -> str:
    token = token.removeprefix("$")
    if "__" in token:
        field, value = token.split("__", 1)
    else:
        field, value = "feature", token
    return f"{field}: {value.replace('_', ' ')}"


def feature_tokens(expr: str) -> list[str]:
    return re.findall(r"\$[A-Za-z0-9_]+__[A-Za-z0-9_]+", expr)


def collect_values(tensorizer: PyHealthAlphaTensorizer, loader, exprs) -> tuple[np.ndarray, np.ndarray]:
    x, y, _ = tensorizer.collect_matrix_and_labels(loader, label_key="los")
    data = tensorizer.matrix_to_data(x, torch.device("cpu"))
    values = []
    for expr in exprs:
        value = expr.evaluate(data).reshape(-1).float()
        value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        values.append(value.detach().cpu().numpy())
    return np.stack(values, axis=1), y.detach().cpu().numpy().astype(int).reshape(-1)


def summarize_formula(values: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    present = values > 0
    by_class_mean = {}
    by_class_present_fraction = {}
    for cls in range(10):
        mask = labels == cls
        if mask.any():
            by_class_mean[str(cls)] = float(values[mask].mean())
            by_class_present_fraction[str(cls)] = float((values[mask] > 0).mean())
        else:
            by_class_mean[str(cls)] = None
            by_class_present_fraction[str(cls)] = None
    return {
        "nonzero_fraction": float(present.mean()),
        "nonzero_count": int(present.sum()),
        "mean_value": float(values.mean()),
        "mean_los_if_present": float(labels[present].mean()) if present.any() else None,
        "mean_los_if_absent": float(labels[~present].mean()) if (~present).any() else None,
        "by_class_mean_value": by_class_mean,
        "by_class_present_fraction": by_class_present_fraction,
    }


def main() -> None:
    args = parse_args()
    sample_dataset, loaders = build_dataloaders(args)
    state = json.loads((args.run_dir / "best_pool.json").read_text())
    expr_strings = state["pool"]["exprs"]
    weights = state["pool"]["weights"]

    tensorizer = PyHealthAlphaTensorizer.from_dataloader(sample_dataset, loaders["train"])
    previous_feature_type = parser_module.FeatureType
    parser_module.FeatureType = tensorizer.feature_enum
    try:
        expr_parser = ExpressionParser(STATIC_OPERATORS)
        exprs = [expr_parser.parse(expr) for expr in expr_strings]
    finally:
        parser_module.FeatureType = previous_feature_type

    split_values = {}
    split_labels = {}
    for split, loader in loaders.items():
        values, labels = collect_values(tensorizer, loader, exprs)
        split_values[split] = values
        split_labels[split] = labels

    all_values = np.concatenate(list(split_values.values()), axis=0)
    all_labels = np.concatenate(list(split_labels.values()), axis=0)

    formulas = []
    for idx, (expr, weight) in enumerate(zip(expr_strings, weights), start=1):
        tokens = feature_tokens(expr)
        formula = {
            "index": idx,
            "weight": float(weight),
            "expression": expr,
            "tokens": tokens,
            "readable_tokens": [readable_feature(token) for token in tokens],
            "all": summarize_formula(all_values[:, idx - 1], all_labels),
            "train": summarize_formula(split_values["train"][:, idx - 1], split_labels["train"]),
            "val": summarize_formula(split_values["val"][:, idx - 1], split_labels["val"]),
            "test": summarize_formula(split_values["test"][:, idx - 1], split_labels["test"]),
        }
        formulas.append(formula)

    result = {
        "run_dir": str(args.run_dir),
        "best_ic_ret": state["best_ic_ret"],
        "best_obj": state["best_obj"],
        "formulas": formulas,
    }
    json_path = args.run_dir / "formula_diagnostics.json"
    json_path.write_text(json.dumps(result, indent=2) + "\n")

    lines = [
        "# AlphaGen Formula Diagnostics",
        "",
        f"Run: `{args.run_dir.name}`",
        "",
        "All formula weights are positive in this run, so nonzero formula values push the AlphaGen LOS score upward.",
        "",
        "| # | Weight | Meaning | All nonzero | Test nonzero | Mean LOS present | Mean LOS absent |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for formula in formulas:
        meaning = "<br>".join(formula["readable_tokens"])
        all_summary = formula["all"]
        test_summary = formula["test"]
        present = all_summary["mean_los_if_present"]
        absent = all_summary["mean_los_if_absent"]
        lines.append(
            "| {index} | {weight:.4f} | {meaning} | {all_nz:.3f} | {test_nz:.3f} | {present} | {absent} |".format(
                index=formula["index"],
                weight=formula["weight"],
                meaning=meaning,
                all_nz=all_summary["nonzero_fraction"],
                test_nz=test_summary["nonzero_fraction"],
                present="NA" if present is None else f"{present:.3f}",
                absent="NA" if absent is None else f"{absent:.3f}",
            )
        )
    lines.extend([
        "",
        "## Raw Expressions",
        "",
    ])
    for formula in formulas:
        lines.extend([
            f"### Formula {formula['index']}",
            "",
            f"Weight: `{formula['weight']:.6f}`",
            "",
            "```text",
            formula["expression"],
            "```",
            "",
        ])
    md_path = args.run_dir / "formula_diagnostics.md"
    md_path.write_text("\n".join(lines) + "\n")

    print(json.dumps({
        "json": str(json_path),
        "markdown": str(md_path),
        "formula_count": len(formulas),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
