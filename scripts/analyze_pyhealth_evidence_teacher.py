#!/usr/bin/env python
"""Mine simple label-aware evidence items from PyHealth sequence prompts.

This is a diagnostic teacher, not the final model. It uses the same task splits
and evidence candidates as run_pyhealth_eicu_sequence_llm.py, then estimates
per-item class association from the training split. The goal is to check whether
sparse EHR items contain enough stable label signal to supervise or constrain an
LLM evidence selector.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    roc_auc_score,
)

from run_pyhealth_eicu_sequence_llm import (
    DEFAULT_OUTPUT_DIR,
    DiagnosisSemanticMapper,
    MIMIC4Dataset,
    PromptBuilder,
    SequencePromptDataset,
    TASK_SPECS,
    eICUDataset,
    collect_visit_ids,
    make_pyhealth_split,
    make_split_from_cache,
    set_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze sparse evidence candidates with a log-odds teacher.")
    parser.add_argument("--task", choices=sorted(TASK_SPECS), default="table15")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--split-cache", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR / "evidence_teacher")
    parser.add_argument("--fixed-split", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dev", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dataset-workers", type=int, default=0)
    parser.add_argument("--task-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--representation",
        choices=["ids", "raw", "compact", "semantic_compact"],
        default="semantic_compact",
    )
    parser.add_argument("--max-items-per-field", type=int, default=64)
    parser.add_argument("--prompt-style", default="concise")
    parser.add_argument("--sample-order", choices=["dataset", "prompt_length_desc"], default="dataset")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--evidence-top-k", type=int, default=8)
    parser.add_argument("--min-train-count", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--examples-per-split", type=int, default=12)
    return parser.parse_args()


def item_key(item: dict[str, str]) -> str:
    text = " ".join(str(item.get("text", "")).strip().lower().split())
    field = str(item.get("field", "")).strip().lower()
    return f"{field}\t{text}"


def item_display(item: dict[str, str]) -> str:
    return f"{item.get('field', '')}: {item.get('text', '')}"


def unique_candidate_keys(row: dict[str, Any]) -> list[tuple[str, dict[str, str]]]:
    seen: set[str] = set()
    pairs: list[tuple[str, dict[str, str]]] = []
    for item in row["evidence_candidates"]:
        key = item_key(item)
        if not key or key in seen:
            continue
        seen.add(key)
        pairs.append((key, item))
    return pairs


def build_datasets(args: argparse.Namespace):
    task = TASK_SPECS[args.task]
    root = args.root or task.root
    cache_dir = args.cache_dir or task.cache_dir
    split_cache = args.split_cache or task.split_cache

    print(f"[task] {task.table} {task.task_name} target={task.target_col}")
    if task.dataset_name == "eicu":
        task_cache_dir = cache_dir / task.task_name / "base"
        print(f"[data] dataset=eicu root={root} cache={task_cache_dir}")
        base_dataset = eICUDataset(
            root=str(root),
            tables=list(task.tables),
            num_workers=args.dataset_workers,
            cache_dir=str(task_cache_dir),
            dev=args.dev,
        )
    elif task.dataset_name == "mimic4":
        print(f"[data] dataset=mimic4 ehr_root={root} cache={cache_dir}")
        base_dataset = MIMIC4Dataset(
            ehr_root=str(root),
            ehr_tables=list(task.tables),
            num_workers=args.dataset_workers,
            cache_dir=str(cache_dir),
            dev=args.dev,
        )
    else:
        raise RuntimeError(f"Unsupported dataset_name: {task.dataset_name}")

    sample_dataset = base_dataset.set_task(task.task_cls(), num_workers=args.task_workers)
    print(f"[data] samples={len(sample_dataset)}")

    subset_datasets = None
    if args.fixed_split and split_cache.exists():
        split_indices, split_summary = make_split_from_cache(sample_dataset, split_cache)
    else:
        split_indices, split_summary, subset_datasets = make_pyhealth_split(sample_dataset, args.seed)
    print(
        "[split] {mode} train={train_rows} val={val_rows} test={test_rows}".format(
            **split_summary
        )
    )

    diagnosis_mapper = None
    if args.representation == "semantic_compact" and task.dataset_name == "eicu":
        if subset_datasets is None:
            visit_ids = (
                collect_visit_ids(sample_dataset, split_indices["train"], args.max_train_samples)
                + collect_visit_ids(sample_dataset, split_indices["val"], args.max_val_samples)
                + collect_visit_ids(sample_dataset, split_indices["test"], args.max_test_samples)
            )
        else:
            train_sub, val_sub, test_sub = subset_datasets
            visit_ids = (
                collect_visit_ids(train_sub, split_indices["train"], args.max_train_samples)
                + collect_visit_ids(val_sub, split_indices["val"], args.max_val_samples)
                + collect_visit_ids(test_sub, split_indices["test"], args.max_test_samples)
            )
        unique_visit_ids = sorted(set(visit_ids))
        diagnosis_mapper = DiagnosisSemanticMapper.from_eicu_root(root, unique_visit_ids)
        print(f"[semantic] condition_text_stays={len(diagnosis_mapper.conditions_by_stay)}/{len(unique_visit_ids)}")
    elif args.representation == "semantic_compact":
        print("[semantic] dataset-specific condition text mapper unavailable; using compact decoded code tokens.")

    builder_source = sample_dataset if subset_datasets is None else subset_datasets[0]
    builder = PromptBuilder(
        builder_source,
        representation=args.representation,
        max_items_per_field=args.max_items_per_field,
        prompt_style=args.prompt_style,
        diagnosis_mapper=diagnosis_mapper,
    )

    def make_prompt_ds(split: str, max_samples: int | None) -> SequencePromptDataset:
        source = sample_dataset if subset_datasets is None else subset_datasets[{"train": 0, "val": 1, "test": 2}[split]]
        return SequencePromptDataset(
            source,
            split_indices[split],
            builder,
            task.task_description,
            task.label_instruction,
            task.target_col,
            max_samples=max_samples,
            sample_order=args.sample_order,
            evidence_max_items=args.evidence_top_k,
        )

    train_ds = make_prompt_ds("train", args.max_train_samples)
    val_ds = make_prompt_ds("val", args.max_val_samples)
    test_ds = make_prompt_ds("test", args.max_test_samples)
    print(f"[rows] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    return task, split_summary, train_ds, val_ds, test_ds


def fit_item_teacher(train_rows: list[dict[str, Any]], num_labels: int, alpha: float) -> dict[str, Any]:
    class_counts = np.zeros(num_labels, dtype=np.float64)
    item_counts: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(num_labels, dtype=np.float64))
    displays: dict[str, str] = {}
    fields: dict[str, str] = {}
    total_seen = Counter()

    for row in train_rows:
        label = int(row["label"])
        class_counts[label] += 1.0
        for key, item in unique_candidate_keys(row):
            item_counts[key][label] += 1.0
            total_seen[key] += 1
            displays.setdefault(key, item_display(item))
            fields.setdefault(key, str(item.get("field", "")))

    if np.any(class_counts == 0):
        raise RuntimeError(f"At least one class is absent in train split: {class_counts.tolist()}")

    scores: dict[str, np.ndarray] = {}
    for key, counts in item_counts.items():
        per_class = np.zeros(num_labels, dtype=np.float64)
        for cls in range(num_labels):
            cls_count = counts[cls]
            rest_count = counts.sum() - cls_count
            cls_total = class_counts[cls]
            rest_total = class_counts.sum() - cls_total
            p_cls = (cls_count + alpha) / (cls_total + 2.0 * alpha)
            p_rest = (rest_count + alpha) / (rest_total + 2.0 * alpha)
            per_class[cls] = math.log(p_cls) - math.log(p_rest)
        scores[key] = per_class

    return {
        "class_counts": class_counts,
        "item_counts": item_counts,
        "scores": scores,
        "displays": displays,
        "fields": fields,
        "total_seen": total_seen,
    }


def score_rows(
    rows: list[dict[str, Any]],
    teacher: dict[str, Any],
    num_labels: int,
    min_count: int,
    top_k: int | None = None,
) -> np.ndarray:
    class_counts = teacher["class_counts"]
    log_priors = np.log(class_counts / class_counts.sum())
    row_scores = np.zeros((len(rows), num_labels), dtype=np.float64)
    for row_idx, row in enumerate(rows):
        scores = log_priors.copy()
        item_scores: list[np.ndarray] = []
        for key, _item in unique_candidate_keys(row):
            if teacher["total_seen"].get(key, 0) < min_count:
                continue
            item_score = teacher["scores"].get(key)
            if item_score is not None:
                item_scores.append(item_score)
        if top_k is not None and top_k > 0:
            item_scores.sort(key=lambda value: float(np.max(np.abs(value))), reverse=True)
            item_scores = item_scores[:top_k]
        for item_score in item_scores:
            scores += item_score
        row_scores[row_idx] = scores
    return row_scores


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.clip(exp.sum(axis=1, keepdims=True), 1e-12, None)


def evaluate_split(
    rows: list[dict[str, Any]],
    teacher: dict[str, Any],
    num_labels: int,
    min_count: int,
    top_k: int | None = None,
) -> dict[str, Any]:
    labels = np.asarray([int(row["label"]) for row in rows], dtype=int)
    logits = score_rows(rows, teacher, num_labels, min_count, top_k=top_k)
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    metrics: dict[str, Any] = {
        "rows": int(len(rows)),
        "loss": float(log_loss(labels, probs, labels=list(range(num_labels)))),
        "accuracy": float(accuracy_score(labels, pred)),
        "f1_macro": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(labels, pred, average="weighted", zero_division=0)),
    }
    if num_labels == 2:
        pos = probs[:, 1]
        metrics.update(
            {
                "auroc": float(roc_auc_score(labels, pos)),
                "prauc": float(average_precision_score(labels, pos)),
                "positive_rate_true": float(labels.mean()),
                "positive_rate_pred": float(pred.mean()),
            }
        )
    else:
        metrics["roc_auc_macro_ovr"] = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    return metrics


def selected_evidence_for_row(
    row: dict[str, Any],
    teacher: dict[str, Any],
    num_labels: int,
    min_count: int,
    top_k: int,
) -> list[dict[str, Any]]:
    label = int(row["label"])
    selected: list[dict[str, Any]] = []
    for key, item in unique_candidate_keys(row):
        if teacher["total_seen"].get(key, 0) < min_count:
            continue
        item_score = teacher["scores"].get(key)
        if item_score is None:
            continue
        selected.append(
            {
                "candidate_id": item.get("id", ""),
                "field": item.get("field", ""),
                "text": item.get("text", ""),
                "train_count": int(teacher["total_seen"].get(key, 0)),
                "score_for_true_label": float(item_score[label]),
                "scores": item_score.tolist(),
            }
        )
    selected.sort(key=lambda item: item["score_for_true_label"], reverse=True)
    return selected[:top_k]


def write_top_items(path: Path, teacher: dict[str, Any], num_labels: int, min_count: int, top_n: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for key, score in teacher["scores"].items():
        count = int(teacher["total_seen"].get(key, 0))
        if count < min_count:
            continue
        for cls in range(num_labels):
            rows.append(
                {
                    "class": cls,
                    "score": float(score[cls]),
                    "abs_score": float(abs(score[cls])),
                    "train_count": count,
                    "field": teacher["fields"].get(key, ""),
                    "item": teacher["displays"].get(key, key),
                    "key": key,
                }
            )
    rows.sort(key=lambda row: (row["class"], -row["score"], -row["train_count"]))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "score", "abs_score", "train_count", "field", "item", "key"])
        writer.writeheader()
        for cls in range(num_labels):
            cls_rows = [row for row in rows if row["class"] == cls]
            for row in cls_rows[:top_n]:
                writer.writerow(row)
            for row in sorted(cls_rows, key=lambda item: (item["score"], -item["train_count"]))[:top_n]:
                writer.writerow(row)


def write_examples(
    path: Path,
    datasets: dict[str, SequencePromptDataset],
    teacher: dict[str, Any],
    num_labels: int,
    min_count: int,
    top_k: int,
    examples_per_split: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for split, ds in datasets.items():
            logits = score_rows(ds.rows, teacher, num_labels, min_count)
            probs = softmax(logits)
            for idx, row in enumerate(ds.rows[:examples_per_split]):
                record = {
                    "split": split,
                    "row_idx": int(row["row_idx"]),
                    "visit_id": row["visit_id"],
                    "patient_id": row["patient_id"],
                    "label": int(row["label"]),
                    "pred": int(probs[idx].argmax()),
                    "probs": probs[idx].tolist(),
                    "selected_evidence": selected_evidence_for_row(row, teacher, num_labels, min_count, top_k),
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def summarize_evidence_coverage(
    rows: list[dict[str, Any]],
    teacher: dict[str, Any],
    min_count: int,
    top_k: int,
) -> dict[str, Any]:
    candidate_counts = []
    usable_counts = []
    selected_counts = []
    field_counts = Counter()
    for row in rows:
        pairs = unique_candidate_keys(row)
        candidate_counts.append(len(pairs))
        usable = [key for key, _item in pairs if teacher["total_seen"].get(key, 0) >= min_count]
        usable_counts.append(len(usable))
        selected = selected_evidence_for_row(row, teacher, len(teacher["class_counts"]), min_count, top_k)
        selected_counts.append(len(selected))
        for item in selected:
            field_counts[item["field"]] += 1
    return {
        "candidate_mean": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
        "candidate_p50": float(np.percentile(candidate_counts, 50)) if candidate_counts else 0.0,
        "usable_mean": float(np.mean(usable_counts)) if usable_counts else 0.0,
        "selected_mean": float(np.mean(selected_counts)) if selected_counts else 0.0,
        "selected_empty_rate": float(np.mean([count == 0 for count in selected_counts])) if selected_counts else 0.0,
        "selected_field_counts": dict(field_counts),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    task, split_summary, train_ds, val_ds, test_ds = build_datasets(args)
    teacher = fit_item_teacher(train_ds.rows, task.num_labels, args.alpha)
    print(
        "[teacher] "
        f"classes={task.num_labels} train_class_counts={teacher['class_counts'].astype(int).tolist()} "
        f"unique_items={len(teacher['scores'])} min_count={args.min_train_count}"
    )

    metrics = {
        "task": task.table,
        "task_name": task.task_name,
        "target_col": task.target_col,
        "num_labels": task.num_labels,
        "args": vars(args),
        "split": split_summary,
        "teacher": {
            "class_counts": teacher["class_counts"].astype(int).tolist(),
            "unique_items": int(len(teacher["scores"])),
            "min_train_count": int(args.min_train_count),
            "alpha": float(args.alpha),
        },
        "coverage": {
            "train": summarize_evidence_coverage(train_ds.rows, teacher, args.min_train_count, args.evidence_top_k),
            "val": summarize_evidence_coverage(val_ds.rows, teacher, args.min_train_count, args.evidence_top_k),
            "test": summarize_evidence_coverage(test_ds.rows, teacher, args.min_train_count, args.evidence_top_k),
        },
        "train": evaluate_split(train_ds.rows, teacher, task.num_labels, args.min_train_count),
        "val": evaluate_split(val_ds.rows, teacher, task.num_labels, args.min_train_count),
        "test": evaluate_split(test_ds.rows, teacher, task.num_labels, args.min_train_count),
        "train_topk": evaluate_split(
            train_ds.rows,
            teacher,
            task.num_labels,
            args.min_train_count,
            top_k=args.evidence_top_k,
        ),
        "val_topk": evaluate_split(
            val_ds.rows,
            teacher,
            task.num_labels,
            args.min_train_count,
            top_k=args.evidence_top_k,
        ),
        "test_topk": evaluate_split(
            test_ds.rows,
            teacher,
            task.num_labels,
            args.min_train_count,
            top_k=args.evidence_top_k,
        ),
    }
    write_json(args.output_dir / "metrics.json", metrics)
    write_top_items(args.output_dir / "top_items.csv", teacher, task.num_labels, args.min_train_count)
    write_examples(
        args.output_dir / "evidence_examples.jsonl",
        {"train": train_ds, "val": val_ds, "test": test_ds},
        teacher,
        task.num_labels,
        args.min_train_count,
        args.evidence_top_k,
        args.examples_per_split,
    )
    print(
        "[metrics] "
        + json.dumps(
            {
                "val": metrics["val"],
                "test": metrics["test"],
                "val_topk": metrics["val_topk"],
                "test_topk": metrics["test_topk"],
            },
            ensure_ascii=False,
        )
    )
    print(f"[output] {args.output_dir}")


if __name__ == "__main__":
    main()
