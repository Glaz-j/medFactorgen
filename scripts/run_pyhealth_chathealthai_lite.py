#!/usr/bin/env python
"""ChatHealthAI-lite supervised reproduction on PyHealth sequence tasks.

This runner is intentionally a lightweight reproduction of the ChatHealthAI
interface rather than a full architectural clone.  The original system uses an
EHR foundation model plus a task-aware resampler and refined clinical-event
evidence.  Here we keep the local PyHealth table15 data path and replace those
heavy pieces with the train-split log-odds evidence teacher already used in the
project:

    selected patient evidence + full structured EHR -> Evidence/Reasoning/Conclusion

The goal is to test the ChatHealthAI-style supervised evidence/grounding target
with Qwen3-1.7B on the same table15 split.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset as HFDataset
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PYHEALTH_ROOT = ROOT / "pyhealth"
if str(PYHEALTH_ROOT) not in sys.path:
    sys.path.insert(0, str(PYHEALTH_ROOT))

from pyhealth.datasets import MIMIC4Dataset, eICUDataset  # noqa: E402

from scripts.run_pyhealth_ehrmind_rlvr import (  # noqa: E402
    build_model_args,
    extract_answer_json,
    label_distribution,
    metrics_from_scores,
    prediction_consistent,
    sample_label,
    truncate_prompt_text,
)
from scripts.run_pyhealth_eicu_sequence_llm import (  # noqa: E402
    DiagnosisSemanticMapper,
    PromptBuilder,
    SequencePromptDataset,
    TASK_SPECS,
    apply_supervised_evidence_teacher,
    collect_visit_ids,
    cuda_memory_report,
    format_teacher_evidence_lines,
    make_pyhealth_split,
    make_split_from_cache,
    parse_token_thresholds,
    prompt_token_stats,
    set_seed,
    strip_answer_prompt,
    truncate_token_ids,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASK_SPECS), default="table15")
    parser.add_argument("--model-id", default="models/Qwen3-1.7B")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--split-cache", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "table15_chathealthai_lite",
    )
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
    parser.add_argument(
        "--prompt-style",
        choices=["concise", "cpllm_binary", "cpllm_readmission", "cpllm_los"],
        default="cpllm_readmission",
    )
    parser.add_argument("--max-items-per-field", type=int, default=64)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--truncation-strategy", choices=["head", "tail", "head_tail"], default="head_tail")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--sample-order", choices=["dataset", "prompt_length_desc"], default="dataset")
    parser.add_argument("--prompt-token-stats-rows", type=int, default=1024)
    parser.add_argument("--prompt-token-thresholds", default="")

    parser.add_argument("--evidence-max-items", type=int, default=8)
    parser.add_argument("--supervised-evidence-min-count", type=int, default=5)
    parser.add_argument("--supervised-evidence-alpha", type=float, default=1.0)
    parser.add_argument(
        "--completion-evidence-items",
        type=int,
        default=4,
        help="Number of teacher evidence items copied into the supervised rationale target.",
    )
    parser.add_argument(
        "--completion-evidence-max-chars",
        type=int,
        default=120,
        help="Maximum characters per evidence item in the supervised rationale target.",
    )

    parser.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--qwen-enable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--assistant-think-prefill", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-strategy", choices=["no", "steps"], default="no")
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--save-total-limit", type=int, default=1)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--eval-after-train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--eval-max-new-tokens", type=int, default=192)
    parser.add_argument("--eval-generate-samples", type=int, default=128)
    parser.add_argument("--save-generations", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-peft", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def chathealthai_instruction(task_description: str) -> str:
    return (
        "\nYou are a careful clinical prediction assistant.\n"
        "You are given automatically selected patient-specific clinical evidence and the full structured EHR.\n"
        "Use the selected evidence as grounding, but check it against the full EHR before predicting.\n"
        "Write exactly one <think>...</think> block followed by exactly one <answer>...</answer> block.\n"
        "Inside <think>, use this compact format:\n"
        "Evidence:\n"
        "- key evidence item\n"
        "Reasoning:\n"
        "one concise sentence\n"
        "Conclusion:\n"
        "readmission or no readmission\n"
        "The answer block must be valid JSON with keys prediction and label.\n"
        'For no readmission use: {"prediction": "no readmission", "label": 0}\n'
        'For readmission use: {"prediction": "readmission", "label": 1}\n'
        "Do not write anything after </answer>.\n"
        f"Task: {task_description}.\n"
    )


def build_chathealthai_prompt(
    base_prompt: str,
    task_description: str,
    tokenizer: AutoTokenizer,
    use_chat_template: bool,
    qwen_enable_thinking: bool,
    assistant_think_prefill: bool,
) -> str:
    text = strip_answer_prompt(str(base_prompt)).rstrip()
    user_content = text + "\n" + chathealthai_instruction(task_description)
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a clinical prediction assistant. Follow the requested output format exactly."
                ),
            },
            {"role": "user", "content": user_content},
        ]
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=qwen_enable_thinking,
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    else:
        rendered = user_content + "\nResponse:"
    if assistant_think_prefill:
        rendered = rendered.rstrip() + "\n<think>\n"
    return rendered


def compact_completion_evidence(row: dict[str, Any], max_items: int, max_chars: int) -> str:
    evidence = list(row.get("teacher_evidence", []))[: max(0, max_items)]
    if not evidence:
        return "- no teacher-selected evidence available"
    lines = []
    for item in evidence:
        text = str(item.get("text", "")).strip()
        if max_chars > 0 and len(text) > max_chars:
            text = text[: max_chars - 3].rstrip() + "..."
        lines.append(f"- {item.get('id', '')} [{item.get('field', '')}]: {text}")
    return "\n".join(lines)


def completion_for_row(
    row: dict[str, Any],
    assistant_think_prefill: bool,
    evidence_items: int,
    evidence_max_chars: int,
) -> str:
    label = int(row["label"])
    prediction = "readmission" if label == 1 else "no readmission"
    evidence_lines = compact_completion_evidence(row, evidence_items, evidence_max_chars)
    if label == 1:
        reasoning = "The selected evidence and full EHR indicate elevated readmission risk."
        conclusion = "readmission"
    else:
        reasoning = "The selected evidence and full EHR do not indicate strong readmission risk."
        conclusion = "no readmission"
    body = (
        "Evidence:\n"
        f"{evidence_lines}\n"
        "Reasoning:\n"
        f"{reasoning}\n"
        "Conclusion:\n"
        f"{conclusion}\n"
        "</think>\n"
        "<answer>\n"
        f'{{"prediction": "{prediction}", "label": {label}}}\n'
        "</answer>"
    )
    if assistant_think_prefill:
        return body
    return "<think>\n" + body


def candidate_completion(label: int, assistant_think_prefill: bool) -> str:
    label = int(label)
    prediction = "readmission" if label == 1 else "no readmission"
    if label == 1:
        reasoning = "The grounded evidence and full EHR support readmission risk."
        conclusion = "readmission"
    else:
        reasoning = "The grounded evidence and full EHR support no readmission."
        conclusion = "no readmission"
    body = (
        "Evidence:\n"
        "- the selected clinical evidence was considered\n"
        "Reasoning:\n"
        f"{reasoning}\n"
        "Conclusion:\n"
        f"{conclusion}\n"
        "</think>\n"
        "<answer>\n"
        f'{{"prediction": "{prediction}", "label": {label}}}\n'
        "</answer>"
    )
    if assistant_think_prefill:
        return body
    return "<think>\n" + body


def balanced_binary_indices(sample_dataset, indices: list[int], target_col: str, n: int, seed: int) -> list[int]:
    buckets = {0: [], 1: []}
    for idx in indices:
        label = int(sample_label(sample_dataset[idx], target_col))
        if label in buckets:
            buckets[label].append(idx)
    rng = np.random.default_rng(seed)
    for values in buckets.values():
        rng.shuffle(values)
    target_each = n // 2
    selected = buckets[0][:target_each] + buckets[1][:target_each]
    leftovers = buckets[0][target_each:] + buckets[1][target_each:]
    rng.shuffle(leftovers)
    selected.extend(leftovers[: max(0, n - len(selected))])
    rng.shuffle(selected)
    return selected[:n]


def build_prompt_datasets(args: argparse.Namespace, tokenizer: AutoTokenizer):
    task = TASK_SPECS[args.task]
    if task.num_labels != 2:
        raise RuntimeError("ChatHealthAI-lite runner currently supports binary tasks only.")
    args.root = args.root or task.root
    args.cache_dir = args.cache_dir or task.cache_dir
    split_cache = args.split_cache or task.split_cache
    print(f"[task] {task.table} {task.task_name} target={task.target_col}")
    if task.dataset_name == "eicu":
        task_cache_dir = args.cache_dir / task.task_name / "base"
        print(f"[data] dataset=eicu root={args.root} cache={task_cache_dir}")
        base_dataset = eICUDataset(
            root=str(args.root),
            tables=list(task.tables),
            num_workers=args.dataset_workers,
            cache_dir=str(task_cache_dir),
            dev=args.dev,
        )
    elif task.dataset_name == "mimic4":
        print(f"[data] dataset=mimic4 ehr_root={args.root} cache={args.cache_dir}")
        base_dataset = MIMIC4Dataset(
            ehr_root=str(args.root),
            ehr_tables=list(task.tables),
            num_workers=args.dataset_workers,
            cache_dir=str(args.cache_dir),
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
    print("[split] " + json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in split_summary.items()}, sort_keys=True))

    effective_split_indices = {key: list(value) for key, value in split_indices.items()}

    diagnosis_mapper = None
    if args.representation == "semantic_compact" and task.dataset_name == "eicu":
        if subset_datasets is None:
            visit_ids = (
                collect_visit_ids(sample_dataset, effective_split_indices["train"], args.max_train_samples)
                + collect_visit_ids(sample_dataset, effective_split_indices["val"], args.max_val_samples)
                + collect_visit_ids(sample_dataset, effective_split_indices["test"], args.max_test_samples)
            )
        else:
            train_sub, val_sub, test_sub = subset_datasets
            visit_ids = (
                collect_visit_ids(train_sub, effective_split_indices["train"], args.max_train_samples)
                + collect_visit_ids(val_sub, effective_split_indices["val"], args.max_val_samples)
                + collect_visit_ids(test_sub, effective_split_indices["test"], args.max_test_samples)
            )
        unique_visit_ids = sorted(set(visit_ids))
        diagnosis_mapper = DiagnosisSemanticMapper.from_eicu_root(args.root, unique_visit_ids)
        print(f"[semantic] condition_text_stays={len(diagnosis_mapper.conditions_by_stay)}/{len(unique_visit_ids)}")

    builder_source = sample_dataset if subset_datasets is None else subset_datasets[0]
    builder = PromptBuilder(
        builder_source,
        representation=args.representation,
        max_items_per_field=args.max_items_per_field,
        prompt_style=args.prompt_style,
        diagnosis_mapper=diagnosis_mapper,
    )

    def make(split: str, max_samples: int | None) -> SequencePromptDataset:
        source = sample_dataset
        indices = effective_split_indices[split]
        if subset_datasets is not None:
            source = {"train": subset_datasets[0], "val": subset_datasets[1], "test": subset_datasets[2]}[split]
        return SequencePromptDataset(
            source,
            indices,
            builder,
            task.task_description,
            task.label_instruction,
            task.target_col,
            max_samples=max_samples,
            sample_order=args.sample_order,
            evidence_max_items=args.evidence_max_items,
        )

    train_ds = make("train", args.max_train_samples)
    val_ds = make("val", args.max_val_samples)
    test_ds = make("test", args.max_test_samples)
    evidence_summary = apply_supervised_evidence_teacher(
        {"train": train_ds, "val": val_ds, "test": test_ds},
        task.num_labels,
        "prefix",
        args.evidence_max_items,
        args.supervised_evidence_min_count,
        args.supervised_evidence_alpha,
        task.task_description,
        task.label_instruction,
    )

    prompt_token_budget = max(128, args.max_seq_length - args.max_completion_length)
    for ds in (train_ds, val_ds, test_ds):
        for row in ds.rows:
            row["chathealthai_source_prompt"] = row["prompt"]
            row["prompt"] = build_chathealthai_prompt(
                row["prompt"],
                task.task_description,
                tokenizer,
                args.use_chat_template,
                args.qwen_enable_thinking,
                args.assistant_think_prefill,
            )
            row["prompt"] = truncate_prompt_text(
                tokenizer,
                row["prompt"],
                prompt_token_budget,
                args.truncation_strategy,
            )
            row["completion"] = completion_for_row(
                row,
                args.assistant_think_prefill,
                args.completion_evidence_items,
                args.completion_evidence_max_chars,
            )

    print(
        f"[prompts] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
        f"representation={args.representation} prompt_token_budget={prompt_token_budget} "
        f"total_max_seq_length={args.max_seq_length}"
    )
    print("[label_distribution] " + json.dumps({
        "train": label_distribution(train_ds.rows),
        "val": label_distribution(val_ds.rows),
        "test": label_distribution(test_ds.rows),
    }, sort_keys=True))
    return task, split_summary, evidence_summary, train_ds, val_ds, test_ds


def to_sft_dataset(ds: SequencePromptDataset) -> HFDataset:
    return HFDataset.from_list(
        [
            {
                "prompt": row["prompt"],
                "completion": row["completion"],
                "label": int(row["label"]),
                "visit_id": row.get("visit_id", ""),
                "patient_id": row.get("patient_id", ""),
            }
            for row in ds.rows
        ]
    )


@torch.inference_mode()
def candidate_logit_scores_chathealthai(
    model,
    tokenizer,
    rows: list[dict[str, Any]],
    max_seq_length: int,
    max_completion_length: int,
    truncation_strategy: str,
    batch_size: int,
    assistant_think_prefill: bool,
) -> np.ndarray:
    device = next(model.parameters()).device
    candidates = [
        candidate_completion(0, assistant_think_prefill),
        candidate_completion(1, assistant_think_prefill),
    ]
    candidate_ids = [tokenizer(cand, add_special_tokens=False)["input_ids"] for cand in candidates]
    max_cand_len = min(max(len(ids) for ids in candidate_ids), max_completion_length)
    scores: list[float] = []
    model.eval()
    for start in tqdm(range(0, len(rows), batch_size), desc="candidate_eval"):
        batch_rows = rows[start : start + batch_size]
        batch_scores: list[np.ndarray] = []
        for cand_ids_raw in candidate_ids:
            cand_ids = cand_ids_raw[:max_cand_len]
            sequences: list[list[int]] = []
            prompt_lengths: list[int] = []
            for row in batch_rows:
                prompt_ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
                prompt_ids = truncate_token_ids(
                    prompt_ids,
                    max(1, max_seq_length - len(cand_ids)),
                    truncation_strategy,
                )
                prompt_lengths.append(len(prompt_ids))
                sequences.append(prompt_ids + cand_ids)
            max_len = max(len(seq) for seq in sequences)
            input_ids = torch.full((len(sequences), max_len), tokenizer.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.long)
            labels = torch.full((len(sequences), max_len), -100, dtype=torch.long)
            for i, seq in enumerate(sequences):
                offset = max_len - len(seq)
                input_ids[i, offset:] = torch.tensor(seq, dtype=torch.long)
                attention_mask[i, offset:] = 1
                cand_start = offset + prompt_lengths[i]
                labels[i, cand_start:] = torch.tensor(seq[prompt_lengths[i] :], dtype=torch.long)
            input_ids_device = input_ids.to(device)
            attention_mask_device = attention_mask.to(device)
            try:
                outputs = model(
                    input_ids=input_ids_device,
                    attention_mask=attention_mask_device,
                    logits_to_keep=len(cand_ids) + 1,
                )
                # The candidate completion is right-aligned at the sequence end.
                # Keeping len(candidate)+1 logits gives us the position before
                # the first candidate token through the final candidate token.
                # The first len(candidate) logits score the candidate tokens.
                logits = outputs.logits[:, : len(cand_ids), :].float().cpu()
                target_ids = torch.tensor(cand_ids, dtype=torch.long).view(1, -1).expand(len(sequences), -1)
                log_probs = torch.log_softmax(logits, dim=-1)
                token_log_probs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                mean_log_prob = token_log_probs.mean(dim=1)
            except TypeError:
                outputs = model(input_ids=input_ids_device, attention_mask=attention_mask_device)
                logits = outputs.logits[:, :-1, :].float().cpu()
                shifted_labels = labels[:, 1:]
                token_mask = shifted_labels.ne(-100)
                safe_labels = shifted_labels.masked_fill(~token_mask, 0)
                log_probs = torch.log_softmax(logits, dim=-1)
                token_log_probs = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
                mean_log_prob = (token_log_probs * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp_min(1)
            batch_scores.append(mean_log_prob.numpy())
        score0, score1 = batch_scores
        scores.extend((score1 - score0).tolist())
    return np.asarray(scores, dtype=float)


@torch.inference_mode()
def generate_predictions_chathealthai(
    model,
    tokenizer,
    rows: list[dict[str, Any]],
    max_seq_length: int,
    truncation_strategy: str,
    batch_size: int,
    max_new_tokens: int,
    assistant_think_prefill: bool,
) -> tuple[list[int | None], list[str]]:
    device = next(model.parameters()).device
    preds: list[int | None] = []
    texts: list[str] = []
    model.eval()
    for start in tqdm(range(0, len(rows), batch_size), desc="generate_eval"):
        batch_rows = rows[start : start + batch_size]
        prompt_ids = [
            truncate_token_ids(
                tokenizer(row["prompt"], add_special_tokens=False)["input_ids"],
                max_seq_length,
                truncation_strategy,
            )
            for row in batch_rows
        ]
        max_len = max(len(ids) for ids in prompt_ids)
        input_ids = torch.full((len(prompt_ids), max_len), tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(prompt_ids), max_len), dtype=torch.long)
        for i, ids in enumerate(prompt_ids):
            input_ids[i, max_len - len(ids) :] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, max_len - len(ids) :] = 1
        generated = model.generate(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        completions = generated[:, max_len:]
        for completion in tokenizer.batch_decode(completions, skip_special_tokens=True):
            texts.append(completion)
            parse_text = ("<think>\n" + completion) if assistant_think_prefill else completion
            data, _ = extract_answer_json(parse_text)
            if data is not None and prediction_consistent(data):
                preds.append(int(data["label"]))
            else:
                preds.append(None)
    return preds, texts


def evaluate_chathealthai(model, tokenizer, dataset: SequencePromptDataset, args: argparse.Namespace, output_prefix: Path) -> dict[str, Any]:
    labels = np.asarray([int(row["label"]) for row in dataset.rows], dtype=int)
    logits = candidate_logit_scores_chathealthai(
        model,
        tokenizer,
        dataset.rows,
        max_seq_length=args.max_seq_length,
        max_completion_length=args.max_completion_length,
        truncation_strategy=args.truncation_strategy,
        batch_size=args.eval_batch_size,
        assistant_think_prefill=args.assistant_think_prefill,
    )
    metrics = metrics_from_scores(labels, logits)
    if args.eval_generate_samples > 0:
        gen_rows = dataset.rows[: args.eval_generate_samples]
        gen_labels = labels[: len(gen_rows)]
        preds, texts = generate_predictions_chathealthai(
            model,
            tokenizer,
            gen_rows,
            max_seq_length=args.max_seq_length,
            truncation_strategy=args.truncation_strategy,
            batch_size=args.eval_batch_size,
            max_new_tokens=args.eval_max_new_tokens,
            assistant_think_prefill=args.assistant_think_prefill,
        )
        valid = np.asarray([pred is not None for pred in preds], dtype=bool)
        pred_arr = np.asarray([0 if pred is None else int(pred) for pred in preds], dtype=int)
        metrics["generation"] = {
            "rows": int(len(gen_rows)),
            "valid_rate": float(valid.mean()) if len(valid) else 0.0,
            "accuracy_valid_fallback0": float((pred_arr == gen_labels).mean()) if len(gen_rows) else None,
            "positive_rate_pred": float(pred_arr.mean()) if len(gen_rows) else 0.0,
        }
        if args.save_generations:
            records = []
            for row, label, pred, text in zip(gen_rows, gen_labels, preds, texts, strict=True):
                records.append(
                    {
                        "visit_id": row.get("visit_id", ""),
                        "patient_id": row.get("patient_id", ""),
                        "label": int(label),
                        "pred": None if pred is None else int(pred),
                        "completion": text,
                    }
                )
            pd.DataFrame(records).to_parquet(output_prefix.with_suffix(".generations.parquet"))
    return metrics


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_id, tokenizer, peft_config, model_init_kwargs = build_model_args(args)
    task, split_summary, evidence_summary, train_ds, val_ds, test_ds = build_prompt_datasets(args, tokenizer)
    prompt_token_budget = max(128, args.max_seq_length - args.max_completion_length)
    token_thresholds = parse_token_thresholds(args.prompt_token_thresholds)
    token_stats = {
        "max_seq_length": args.max_seq_length,
        "prompt_token_budget": prompt_token_budget,
        "max_completion_length": args.max_completion_length,
        "stats_rows": "all" if args.prompt_token_stats_rows <= 0 else args.prompt_token_stats_rows,
        "thresholds": token_thresholds,
        "train": prompt_token_stats(tokenizer, train_ds, args.prompt_token_stats_rows, prompt_token_budget, token_thresholds),
        "val": prompt_token_stats(tokenizer, val_ds, args.prompt_token_stats_rows, prompt_token_budget, token_thresholds),
        "test": prompt_token_stats(tokenizer, test_ds, args.prompt_token_stats_rows, prompt_token_budget, token_thresholds),
    }
    write_json(
        args.output_dir / "run_config.json",
        {"args": vars(args), "split": split_summary, "supervised_evidence": evidence_summary},
    )
    write_json(args.output_dir / "prompt_token_stats.json", token_stats)
    write_json(args.output_dir / "supervised_evidence_summary.json", evidence_summary)
    with (args.output_dir / "prompt_preview.txt").open("w", encoding="utf-8") as f:
        for i, row in enumerate(train_ds.rows[:3]):
            f.write(f"--- example {i} label={row['label']} ---\n")
            f.write("[PROMPT]\n" + row["prompt"] + "\n")
            f.write("[COMPLETION]\n" + row["completion"] + "\n\n")
    print("[prompt_tokens] " + json.dumps(token_stats, sort_keys=True))

    sft_train = to_sft_dataset(train_ds)
    max_steps = args.max_steps if args.max_steps and args.max_steps > 0 else -1
    sft_args = SFTConfig(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=max_steps,
        num_train_epochs=args.num_train_epochs,
        max_length=args.max_seq_length,
        completion_only_loss=True,
        report_to="none",
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        optim="paged_adamw_8bit",
        model_init_kwargs=model_init_kwargs,
    )
    print(f"[sft] rows={len(sft_train)} max_steps={max_steps} epochs={args.num_train_epochs}")
    trainer = SFTTrainer(
        model=model_id,
        args=sft_args,
        train_dataset=sft_train,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    cuda_memory_report("after_trainer_init")
    result = trainer.train()
    trainer.save_model(str(args.output_dir / "final_adapter"))
    tokenizer.save_pretrained(str(args.output_dir / "final_adapter"))
    train_metrics = {
        key: (float(value) if isinstance(value, (int, float)) and math.isfinite(value) else value)
        for key, value in result.metrics.items()
    }
    write_json(args.output_dir / "train_metrics.json", train_metrics)
    print("[train_metrics] " + json.dumps(train_metrics, sort_keys=True))
    cuda_memory_report("after_train")

    if args.eval_after_train:
        model = trainer.model
        model.eval()
        val_metrics = evaluate_chathealthai(model, tokenizer, val_ds, args, args.output_dir / "val_predictions")
        write_json(args.output_dir / "metrics_val.json", val_metrics)
        print("[val] " + json.dumps(val_metrics, sort_keys=True))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        test_metrics = evaluate_chathealthai(model, tokenizer, test_ds, args, args.output_dir / "test_predictions")
        write_json(args.output_dir / "metrics_test.json", test_metrics)
        print("[test] " + json.dumps(test_metrics, sort_keys=True))
    print("PYHEALTH_CHATHEALTHAI_LITE_OK")


if __name__ == "__main__":
    main()
