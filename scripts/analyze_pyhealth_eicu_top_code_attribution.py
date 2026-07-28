#!/usr/bin/env python
"""Gradient x embedding top-code attribution for PyHealth eICU baselines."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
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

from scripts.run_pyhealth_eicu_baselines import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_EICU_ROOT,
    DEFAULT_OUTPUT_DIR,
    make_model,
    make_split_from_cache,
    resolve_task,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["table13", "table14", "table15"])
    parser.add_argument("--models", nargs="+", choices=["rnn", "retain"], default=["rnn"])
    parser.add_argument("--root", type=Path, default=DEFAULT_EICU_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/pyhealth_eicu_baselines/attribution",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--dataset-workers", type=int, default=4)
    parser.add_argument("--task-workers", type=int, default=8)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--rnn-type", choices=["RNN", "GRU", "LSTM"], default="GRU")
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--bidirectional", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--target-mode",
        choices=["auto", "positive", "true", "predicted"],
        default="auto",
        help=(
            "Attribution target. auto uses positive logit for binary tasks and "
            "true-class logit for multiclass."
        ),
    )
    parser.add_argument("--top-k", type=int, default=30)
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


def subset_dataset(dataset, max_samples: int, seed: int):
    if max_samples <= 0 or len(dataset) <= max_samples:
        indices = list(range(len(dataset)))
    else:
        rng = np.random.default_rng(seed)
        indices = sorted(rng.choice(len(dataset), size=max_samples, replace=False).tolist())
    return dataset.subset(indices), indices


def code_id_maps(sample_dataset) -> dict[str, dict[int, str]]:
    maps: dict[str, dict[int, str]] = {}
    for feature_key, processor in sample_dataset.input_processors.items():
        vocab = getattr(processor, "code_vocab", None)
        if not isinstance(vocab, dict):
            continue
        maps[feature_key] = {int(idx): str(code) for code, idx in vocab.items()}
    return maps


def feature_value_and_mask(sample_dataset, batch: dict[str, Any], feature_key: str):
    value = batch[feature_key]
    if isinstance(value, torch.Tensor):
        feature = (value,)
    else:
        feature = value

    schema = sample_dataset.input_processors[feature_key].schema()
    value = feature[schema.index("value")] if "value" in schema else None
    mask = feature[schema.index("mask")] if "mask" in schema else None
    if value is None:
        raise ValueError(f"Feature '{feature_key}' has no value tensor")

    if mask is None:
        pad_idx = getattr(sample_dataset.input_processors[feature_key], "code_vocab", {}).get("<pad>", 0)
        mask = value != int(pad_idx)
    return value, mask


def objective_from_output(out: dict[str, torch.Tensor], mode: str, target_mode: str) -> torch.Tensor:
    logits = out["logit"]
    y_true = out["y_true"]
    if target_mode == "auto":
        target_mode = "positive" if mode == "binary" else "true"

    if mode == "binary":
        logit = logits.reshape(-1)
        if target_mode == "positive":
            return logit
        y_flat = y_true.reshape(-1).to(logit.device)
        if target_mode == "true":
            return torch.where(y_flat > 0.5, logit, -logit)
        if target_mode == "predicted":
            pred_positive = logit.detach() >= 0
            return torch.where(pred_positive, logit, -logit)
        raise ValueError(f"Unsupported binary target mode: {target_mode}")

    if logits.ndim != 2:
        raise ValueError(f"Expected multiclass logits with shape [B, C], got {tuple(logits.shape)}")
    if target_mode == "predicted":
        target_idx = logits.detach().argmax(dim=1)
    elif target_mode in {"true", "positive"}:
        target_idx = y_true.reshape(-1).long().to(logits.device)
    else:
        raise ValueError(f"Unsupported multiclass target mode: {target_mode}")
    return logits.gather(1, target_idx.unsqueeze(1)).squeeze(1)


def update_feature_stats(
    stats: dict[tuple[str, str], dict[str, float]],
    feature_totals: dict[str, dict[str, float]],
    id_to_code: dict[int, str],
    feature_key: str,
    value: torch.Tensor,
    mask: torch.Tensor,
    attribution: torch.Tensor,
) -> None:
    values_np = value.detach().cpu().numpy()
    masks_np = mask.detach().cpu().numpy().astype(bool)
    attrs_np = attribution.detach().cpu().numpy()

    values_np = values_np.reshape(values_np.shape[0], -1)
    masks_np = masks_np.reshape(masks_np.shape[0], -1)
    attrs_np = attrs_np.reshape(attrs_np.shape[0], -1)

    feature_totals[feature_key]["sample_count"] += values_np.shape[0]
    for row_ids, row_mask, row_attrs in zip(values_np, masks_np, attrs_np):
        valid = row_mask & (row_ids != 0)
        if not np.any(valid):
            continue
        ids = row_ids[valid].astype(int)
        attrs = row_attrs[valid].astype(float)
        feature_totals[feature_key]["token_count"] += int(len(ids))
        feature_totals[feature_key]["abs_attr_sum"] += float(np.abs(attrs).sum())
        feature_totals[feature_key]["signed_attr_sum"] += float(attrs.sum())
        seen_codes: set[str] = set()
        for code_id, attr in zip(ids, attrs):
            code = id_to_code.get(int(code_id), f"<id:{int(code_id)}>")
            key = (feature_key, code)
            row = stats[key]
            row["token_count"] += 1
            row["abs_attr_sum"] += abs(float(attr))
            row["signed_attr_sum"] += float(attr)
            seen_codes.add(code)
        for code in seen_codes:
            stats[(feature_key, code)]["sample_count"] += 1


def stats_to_frame(
    stats: dict[tuple[str, str], dict[str, float]],
    sample_count: int,
    table: str,
    model_name: str,
    target_mode: str,
) -> pd.DataFrame:
    rows = []
    for (feature_key, code), values in stats.items():
        token_count = max(int(values["token_count"]), 1)
        present_count = max(int(values["sample_count"]), 1)
        rows.append(
            {
                "table": table,
                "model": model_name,
                "target_mode": target_mode,
                "feature": feature_key,
                "code": code,
                "token_count": int(values["token_count"]),
                "sample_count": int(values["sample_count"]),
                "prevalence": float(values["sample_count"] / max(sample_count, 1)),
                "abs_attr_sum": float(values["abs_attr_sum"]),
                "signed_attr_sum": float(values["signed_attr_sum"]),
                "mean_abs_attr_per_token": float(values["abs_attr_sum"] / token_count),
                "mean_signed_attr_per_token": float(values["signed_attr_sum"] / token_count),
                "mean_abs_attr_per_present_sample": float(values["abs_attr_sum"] / present_count),
            }
        )
    return pd.DataFrame(rows).sort_values(["feature", "abs_attr_sum"], ascending=[True, False])


def run_attribution(
    args: argparse.Namespace,
    task_arg: str,
    model_name: str,
    output_dir: Path,
) -> dict[str, Any]:
    task_spec, sample_dataset, test_dataset, split_summary = get_split_dataset(args, task_arg)
    table = task_spec.table
    set_seed(args.seed)
    sampled_dataset, sampled_indices = subset_dataset(test_dataset, args.max_samples, args.seed)
    dataloader = get_dataloader(sampled_dataset, batch_size=args.batch_size, shuffle=False)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(model_name, sample_dataset, args)
    ckpt = checkpoint_path(args, table, task_spec.name, model_name)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    id_maps = code_id_maps(sample_dataset)
    stats = defaultdict(lambda: defaultdict(float))
    feature_totals = defaultdict(lambda: defaultdict(float))
    batches = 0
    captured: dict[str, torch.Tensor] = {}

    def capture_embedding_output(_module, _inputs, output):
        captured.clear()
        for feature_key, tensor in output.items():
            if torch.is_tensor(tensor) and tensor.requires_grad:
                tensor.retain_grad()
                captured[feature_key] = tensor

    hook = model.embedding_model.register_forward_hook(capture_embedding_output)
    try:
        for batch in dataloader:
            batches += 1
            model.zero_grad(set_to_none=True)
            # cuDNN RNN backward requires training mode. Keeping the model in eval
            # mode is preferable for attribution, so use the non-cuDNN path here.
            with torch.backends.cudnn.flags(enabled=False):
                out = model(**batch)
                objective = objective_from_output(out, model.mode, args.target_mode).sum()
                objective.backward()

            for feature_key, embedding in captured.items():
                if feature_key not in id_maps or embedding.grad is None:
                    continue
                value, mask = feature_value_and_mask(sample_dataset, batch, feature_key)
                attribution = (embedding * embedding.grad).sum(dim=-1)
                update_feature_stats(
                    stats=stats,
                    feature_totals=feature_totals,
                    id_to_code=id_maps[feature_key],
                    feature_key=feature_key,
                    value=value,
                    mask=mask,
                    attribution=attribution,
                )
    finally:
        hook.remove()

    sample_count = len(sampled_dataset)
    frame = stats_to_frame(stats, sample_count, table, model_name, args.target_mode)
    csv_path = output_dir / f"{table}_{model_name}_gradxembed_top_codes.csv"
    frame.to_csv(csv_path, index=False)

    top_rows = []
    for feature_key in sorted(frame["feature"].unique()) if len(frame) else []:
        sub = frame[frame["feature"] == feature_key]
        for rank, row in enumerate(sub.sort_values("abs_attr_sum", ascending=False).head(args.top_k).itertuples(index=False), 1):
            rec = row._asdict()
            rec["rank"] = rank
            top_rows.append(rec)
    top_frame = pd.DataFrame(top_rows)
    top_csv_path = output_dir / f"{table}_{model_name}_gradxembed_top{args.top_k}.csv"
    top_frame.to_csv(top_csv_path, index=False)

    total_abs = sum(v["abs_attr_sum"] for v in feature_totals.values())
    feature_summary = []
    for feature_key, values in sorted(feature_totals.items()):
        feature_summary.append(
            {
                "feature": feature_key,
                "sample_count": int(values["sample_count"]),
                "token_count": int(values["token_count"]),
                "abs_attr_sum": float(values["abs_attr_sum"]),
                "signed_attr_sum": float(values["signed_attr_sum"]),
                "abs_attr_share": float(values["abs_attr_sum"] / total_abs) if total_abs else 0.0,
                "mean_abs_attr_per_token": float(values["abs_attr_sum"] / max(values["token_count"], 1)),
            }
        )
    feature_summary_path = output_dir / f"{table}_{model_name}_gradxembed_feature_summary.csv"
    pd.DataFrame(feature_summary).to_csv(feature_summary_path, index=False)

    print(
        f"[attr] {table} {model_name} samples={sample_count} batches={batches} "
        f"codes={len(frame)} wrote={csv_path}"
    )
    for feature_key in sorted(frame["feature"].unique()) if len(frame) else []:
        sub = frame[frame["feature"] == feature_key].sort_values("abs_attr_sum", ascending=False).head(5)
        compact = [
            f"{row.code} ({row.abs_attr_sum:.4g}, prev={row.prevalence:.3f})"
            for row in sub.itertuples(index=False)
        ]
        print(f"[top] {table} {model_name} {feature_key}: " + " | ".join(compact))

    return {
        "table": table,
        "task": task_spec.name,
        "target_col": task_spec.target_col,
        "model": model_name,
        "mode": model.mode,
        "target_mode": args.target_mode,
        "checkpoint": ckpt,
        "split": split_summary,
        "sampled_test_rows": sample_count,
        "sampled_indices": sampled_indices[:20],
        "total_test_rows": len(test_dataset),
        "csv": csv_path,
        "top_csv": top_csv_path,
        "feature_summary_csv": feature_summary_path,
        "feature_summary": feature_summary,
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for task_arg in args.tasks:
        task_spec = resolve_task(task_arg)
        table = task_spec.table
        summary[table] = {}
        for model_name in args.models:
            summary[table][model_name] = run_attribution(args, task_arg, model_name, output_dir)
    write_json(output_dir / "gradxembed_attribution_summary.json", summary)
    print(f"[ok] wrote {output_dir}")


if __name__ == "__main__":
    main()
