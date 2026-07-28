#!/usr/bin/env python
"""Run PyHealth eICU RNN/RETAIN baselines for Tables 13/14/15.

The runner keeps the original PyHealth task/model/trainer path, but can align
train/val/test splits with the parquet caches used by the formula-zoo runs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
PYHEALTH_ROOT = ROOT / "pyhealth"
if str(PYHEALTH_ROOT) not in sys.path:
    sys.path.insert(0, str(PYHEALTH_ROOT))

from pyhealth.datasets import eICUDataset, get_dataloader, split_by_patient
from pyhealth.models import RETAIN, RNN
from pyhealth.tasks import (
    LengthOfStayPredictioneICU,
    MortalityPredictionEICU,
    ReadmissionPredictionEICU,
)
from pyhealth.trainer import Trainer


DEFAULT_EICU_ROOT = ROOT.parent / "eicu" / "EICU 2.0"
DEFAULT_CACHE_DIR = ROOT / "datasets" / "cache" / "pyhealth_eicu_baselines"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "pyhealth_eicu_baselines"
DEFAULT_SPLIT_DIR = ROOT / "datasets" / "cache" / "trl_pyhealth_eicu"


@dataclass(frozen=True)
class TaskSpec:
    name: str
    table: str
    target_col: str
    task_cls: type
    split_cache: Path
    metrics: list[str]
    monitor: str


TASK_SPECS: dict[str, TaskSpec] = {
    "mortality": TaskSpec(
        name="mortality",
        table="table13",
        target_col="mortality",
        task_cls=MortalityPredictionEICU,
        split_cache=DEFAULT_SPLIT_DIR / "mortality_pyhealth_tables_split_full.parquet",
        metrics=[
            "pr_auc",
            "roc_auc",
            "accuracy",
            "balanced_accuracy",
            "f1",
            "precision",
            "recall",
        ],
        monitor="roc_auc",
    ),
    "los": TaskSpec(
        name="los",
        table="table14",
        target_col="los",
        task_cls=LengthOfStayPredictioneICU,
        split_cache=DEFAULT_SPLIT_DIR / "los_pyhealth_tables_split_full.parquet",
        metrics=[
            "accuracy",
            "balanced_accuracy",
            "f1_macro",
            "f1_micro",
            "f1_weighted",
            "roc_auc_macro_ovr",
        ],
        monitor="f1_macro",
    ),
    "readmission": TaskSpec(
        name="readmission",
        table="table15",
        target_col="readmission",
        task_cls=ReadmissionPredictionEICU,
        split_cache=DEFAULT_SPLIT_DIR / "readmission_pyhealth_tables_split_full.parquet",
        metrics=[
            "pr_auc",
            "roc_auc",
            "accuracy",
            "balanced_accuracy",
            "f1",
            "precision",
            "recall",
        ],
        monitor="roc_auc",
    ),
}

TASK_ALIASES = {
    "table13": "mortality",
    "table14": "los",
    "table15": "readmission",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PyHealth eICU RNN/RETAIN baselines for Tables 13/14/15."
    )
    parser.add_argument(
        "--task",
        choices=sorted(list(TASK_SPECS.keys()) + list(TASK_ALIASES.keys())),
        required=True,
    )
    parser.add_argument("--model", choices=["rnn", "retain", "both"], default="both")
    parser.add_argument("--root", type=Path, default=DEFAULT_EICU_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split-cache", type=Path, default=None)
    parser.add_argument("--fixed-split", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dev", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dataset-workers", type=int, default=4)
    parser.add_argument("--task-workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default=None)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--rnn-type", choices=["RNN", "GRU", "LSTM"], default="GRU")
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--bidirectional", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=None)
    parser.add_argument("--monitor", default=None)
    parser.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def resolve_task(task_arg: str) -> TaskSpec:
    task_name = TASK_ALIASES.get(task_arg, task_arg)
    return TASK_SPECS[task_name]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=json_default)


def make_split_from_cache(sample_dataset, split_cache: Path):
    split_df = pd.read_parquet(split_cache, columns=["visit_id", "split"])
    split_map = {
        str(visit_id): str(split)
        for visit_id, split in zip(split_df["visit_id"], split_df["split"])
    }
    split_indices: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    unmatched = 0
    other_split = 0

    for idx in range(len(sample_dataset)):
        sample = sample_dataset[idx]
        visit_id = str(sample.get("visit_id", ""))
        split = split_map.get(visit_id)
        if split in split_indices:
            split_indices[split].append(idx)
        elif split is None:
            unmatched += 1
        else:
            other_split += 1

    if not all(split_indices[name] for name in ("train", "val", "test")):
        counts = {key: len(value) for key, value in split_indices.items()}
        raise RuntimeError(
            f"Fixed split from {split_cache} is incomplete: {counts}, "
            f"unmatched={unmatched}, other_split={other_split}"
        )

    datasets = (
        sample_dataset.subset(split_indices["train"]),
        sample_dataset.subset(split_indices["val"]),
        sample_dataset.subset(split_indices["test"]),
    )
    summary = {
        "mode": "fixed_split_cache",
        "split_cache": split_cache,
        "train_rows": len(split_indices["train"]),
        "val_rows": len(split_indices["val"]),
        "test_rows": len(split_indices["test"]),
        "unmatched_rows": unmatched,
        "other_split_rows": other_split,
    }
    return datasets, summary


def make_model(model_name: str, sample_dataset, args: argparse.Namespace):
    if model_name == "rnn":
        return RNN(
            dataset=sample_dataset,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            rnn_type=args.rnn_type,
            num_layers=args.num_layers,
            dropout=args.dropout,
            bidirectional=args.bidirectional,
        )
    if model_name == "retain":
        return RETAIN(
            dataset=sample_dataset,
            embedding_dim=args.embedding_dim,
            dropout=args.dropout,
        )
    raise ValueError(f"Unknown model: {model_name}")


def save_predictions(trainer: Trainer, test_loader, exp_dir: Path) -> None:
    y_true, y_prob, loss_mean, patient_ids = trainer.inference(
        test_loader, return_patient_ids=True
    )
    exp_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        exp_dir / "test_predictions.npz",
        y_true=y_true,
        y_prob=y_prob,
        loss_mean=np.asarray(loss_mean),
        patient_id=np.asarray(patient_ids),
    )


def main() -> None:
    args = parse_args()
    task_spec = resolve_task(args.task)
    set_seed(args.seed)

    split_cache = args.split_cache or task_spec.split_cache
    cache_dir = args.cache_dir / task_spec.name
    output_dir = args.output_dir / task_spec.table
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[task] {task_spec.table} {task_spec.name} target={task_spec.target_col}")
    print(f"[data] root={args.root} cache_dir={cache_dir} dev={args.dev}")
    base_dataset = eICUDataset(
        root=str(args.root),
        tables=["diagnosis", "medication", "physicalexam"],
        num_workers=args.dataset_workers,
        cache_dir=str(cache_dir / "base"),
        dev=args.dev,
    )
    sample_dataset = base_dataset.set_task(
        task_spec.task_cls(), num_workers=args.task_workers
    )
    print(f"[data] samples={len(sample_dataset)}")

    if args.fixed_split and split_cache.exists():
        (train_dataset, val_dataset, test_dataset), split_summary = make_split_from_cache(
            sample_dataset, split_cache
        )
    else:
        train_dataset, val_dataset, test_dataset = split_by_patient(
            sample_dataset, [0.8, 0.1, 0.1], seed=args.seed
        )
        split_summary = {
            "mode": "split_by_patient",
            "seed": args.seed,
            "train_rows": len(train_dataset),
            "val_rows": len(val_dataset),
            "test_rows": len(test_dataset),
        }
        if args.fixed_split:
            split_summary["missing_split_cache"] = split_cache

    print(
        "[split] mode={mode} train={train_rows} val={val_rows} test={test_rows}".format(
            **split_summary
        )
    )
    write_json(output_dir / f"{task_spec.name}_split_summary.json", split_summary)

    train_loader = get_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = get_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = get_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model_names = ["rnn", "retain"] if args.model == "both" else [args.model]
    all_results = {}
    monitor = args.monitor or task_spec.monitor
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    for model_name in model_names:
        set_seed(args.seed)
        model = make_model(model_name, sample_dataset, args)
        suffix = f"{model_name}_{args.rnn_type.lower()}" if model_name == "rnn" else model_name
        exp_name = f"{task_spec.table}_{task_spec.name}_{suffix}_seed{args.seed}"
        print(f"[train] model={model_name} exp={exp_name} monitor={monitor} device={device}")
        trainer = Trainer(
            model=model,
            metrics=task_spec.metrics,
            device=device,
            output_path=str(output_dir),
            exp_name=exp_name,
        )
        trainer.train(
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            epochs=args.epochs,
            optimizer_params={"lr": args.lr},
            weight_decay=args.weight_decay,
            max_grad_norm=args.max_grad_norm,
            monitor=monitor,
            monitor_criterion="max",
            patience=args.patience,
            load_best_model_at_last=True,
            steps_per_epoch=args.steps_per_epoch,
        )
        scores = trainer.evaluate(test_loader)
        exp_dir = output_dir / exp_name
        result = {
            "task": task_spec.name,
            "table": task_spec.table,
            "target_col": task_spec.target_col,
            "model": model_name,
            "scores": scores,
            "split": split_summary,
            "config": vars(args),
        }
        write_json(exp_dir / "test_metrics.json", result)
        if args.save_predictions:
            save_predictions(trainer, test_loader, exp_dir)
        all_results[model_name] = scores
        print(f"[test] {exp_name} {json.dumps(scores, sort_keys=True, default=json_default)}")

    write_json(output_dir / f"{task_spec.name}_all_results.json", all_results)
    print("PYHEALTH_EICU_BASELINES_OK")


if __name__ == "__main__":
    main()
