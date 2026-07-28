#!/usr/bin/env python
"""EHRMind-style RLVR/GRPO training for PyHealth sequence tasks.

This runner keeps the data path identical to run_pyhealth_eicu_sequence_llm.py
but changes the target into an EHRMind-like verifiable generation task:
the model must emit <think>...</think><answer>{...}</answer>, and the reward
is based on answer format plus final-label correctness.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset as HFDataset
from peft import LoraConfig
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm.auto import tqdm
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_pyhealth_eicu_sequence_llm import (  # noqa: E402
    DiagnosisSemanticMapper,
    PromptBuilder,
    SequencePromptDataset,
    TASK_SPECS,
    collect_visit_ids,
    cuda_memory_report,
    make_pyhealth_split,
    make_split_from_cache,
    parse_token_thresholds,
    prompt_token_stats,
    set_seed,
    truncate_token_ids,
    write_json,
)
from pyhealth.datasets import MIMIC4Dataset, eICUDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASK_SPECS), default="table15")
    parser.add_argument("--model-id", default="models/Qwen3-1.7B")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--split-cache", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "table15_ehrmind_rlvr")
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
    parser.add_argument("--prompt-style", choices=["concise", "cpllm_binary", "cpllm_readmission", "cpllm_los"], default="cpllm_readmission")
    parser.add_argument("--use-chat-template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--assistant-think-prefill",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Append '<think>\\n' to the prompt so Qwen3 continues inside the reasoning block. "
            "Reward/eval then prepend the same prefix before parsing generated completions."
        ),
    )
    parser.add_argument(
        "--qwen-enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Passed to Qwen3 chat templates when supported. True leaves the assistant turn open so "
            "the model can emit explicit <think>...</think>; False injects an empty thinking block."
        ),
    )
    parser.add_argument("--max-items-per-field", type=int, default=0)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--truncation-strategy", choices=["head", "tail", "head_tail"], default="head_tail")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument(
        "--balanced-train-samples",
        type=int,
        default=None,
        help="If set, select this many train rows with an approximately balanced 0/1 label mix.",
    )
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--sample-order", choices=["dataset", "prompt_length_desc"], default="dataset")
    parser.add_argument("--prompt-token-stats-rows", type=int, default=1024)
    parser.add_argument("--prompt-token-thresholds", default="")

    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--logging-steps", type=int, default=1)

    parser.add_argument(
        "--sft-warmup-steps",
        type=int,
        default=0,
        help="Optional EHRMind-style warm-up SFT steps before GRPO/RLVR.",
    )
    parser.add_argument("--sft-learning-rate", type=float, default=2e-5)
    parser.add_argument("--sft-per-device-train-batch-size", type=int, default=None)
    parser.add_argument("--sft-gradient-accumulation-steps", type=int, default=1)

    parser.add_argument("--format-reward", type=float, default=0.1)
    parser.add_argument("--invalid-reward", type=float, default=-2.0)
    parser.add_argument("--wrong-reward", type=float, default=0.0)
    parser.add_argument("--correct-reward", type=float, default=1.0)
    parser.add_argument("--require-nonempty-think", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--eval-after-train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--eval-max-new-tokens", type=int, default=192)
    parser.add_argument("--eval-generate-samples", type=int, default=128)
    parser.add_argument("--save-generations", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-peft", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def build_model_args(args: argparse.Namespace) -> tuple[str, Any, LoraConfig | None, dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model_init_kwargs: dict[str, Any] = {"trust_remote_code": True}
    if args.bf16:
        model_init_kwargs["torch_dtype"] = torch.bfloat16
    if args.load_in_4bit:
        model_init_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    peft_config = None
    if args.use_peft:
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
    return args.model_id, tokenizer, peft_config, model_init_kwargs


def ehrmind_instruction(task_description: str) -> str:
    return (
        "\nYou are a careful clinical reasoning assistant. First write a concise clinical reasoning trace "
        "inside exactly one <think>...</think> block. Then write exactly one <answer>...</answer> block.\n"
        "Keep the <think> block under 40 words; mention only the strongest clinical signals.\n"
        "After </think>, immediately output the <answer> block.\n"
        "If the assistant message has already started with <think>, continue the rationale without "
        "opening another <think> tag.\n"
        "The answer block must be valid JSON with keys prediction and label.\n"
        'For no readmission use: {"prediction": "no readmission", "label": 0}\n'
        'For readmission use: {"prediction": "readmission", "label": 1}\n'
        "Examples:\n"
        "<think>\n"
        "Brief clinical rationale supporting no readmission.\n"
        "</think>\n"
        "<answer>\n"
        '{"prediction": "no readmission", "label": 0}\n'
        "</answer>\n"
        "<think>\n"
        "Brief clinical rationale supporting readmission.\n"
        "</think>\n"
        "<answer>\n"
        '{"prediction": "readmission", "label": 1}\n'
        "</answer>\n"
        "Do not copy the examples; choose the label supported by the patient record.\n"
        "Start your assistant message exactly with <think> unless it is already started. Do not use any other JSON keys.\n"
        "Do not write anything after </answer>.\n"
        f"Task: {task_description}.\n"
    )


def build_ehrmind_prompt(
    base_prompt: str,
    task_description: str,
    tokenizer=None,
    use_chat_template: bool = True,
    qwen_enable_thinking: bool = True,
    assistant_think_prefill: bool = True,
) -> str:
    text = str(base_prompt).rstrip()
    if text.endswith("Answer:"):
        text = text[: -len("Answer:")].rstrip()
    user_content = text + ehrmind_instruction(task_description)
    if use_chat_template and tokenizer is not None and getattr(tokenizer, "chat_template", None):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a clinical prediction assistant. Follow the user's output format exactly."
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
        if assistant_think_prefill:
            rendered = rendered.rstrip() + "\n<think>\n"
        return rendered
    rendered = user_content + "\nResponse:"
    if assistant_think_prefill:
        rendered += "\n<think>\n"
    return rendered


def truncate_prompt_text(tokenizer, text: str, max_seq_length: int, strategy: str) -> str:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    ids = truncate_token_ids(ids, max_seq_length, strategy)
    return tokenizer.decode(ids, skip_special_tokens=False)


def answer_text(label: int, empty_think: bool = True, include_start_think: bool = True) -> str:
    pred = "readmission" if int(label) == 1 else "no readmission"
    think = "" if empty_think else "The prediction is based on the structured EHR history."
    body = f"{think}\n</think>\n<answer>\n{{\"prediction\": \"{pred}\", \"label\": {int(label)}}}\n</answer>"
    if include_start_think:
        return "<think>\n" + body
    return body


def sft_completion_text(label: int, include_start_think: bool) -> str:
    pred = "readmission" if int(label) == 1 else "no readmission"
    rationale = (
        "The structured EHR contains signals consistent with readmission risk."
        if int(label) == 1
        else "The structured EHR does not show strong readmission risk signals."
    )
    body = (
        f"{rationale}\n"
        "</think>\n"
        "<answer>\n"
        f'{{"prediction": "{pred}", "label": {int(label)}}}\n'
        "</answer>"
    )
    if include_start_think:
        return "<think>\n" + body
    return body


ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", flags=re.DOTALL | re.IGNORECASE)
THINK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", flags=re.DOTALL | re.IGNORECASE)
EXTRA_THINK_END_RE = re.compile(r"(</think>\s*){2,}", flags=re.IGNORECASE)


def canonicalize_qwen_think(text: str) -> str:
    """Collapse Qwen3's common duplicate closing-think tag into one tag."""
    return EXTRA_THINK_END_RE.sub("</think>\n", str(text))


def extract_answer_json(text: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    raw = canonicalize_qwen_think(str(text))
    answer_matches = list(ANSWER_RE.finditer(raw))
    think_matches = list(THINK_RE.finditer(raw))
    info: dict[str, Any] = {
        "answer_tag_count": len(answer_matches),
        "think_tag_count": len(think_matches),
        "raw_think_start_count": raw.count("<think>"),
        "raw_think_end_count": raw.count("</think>"),
        "raw_answer_start_count": raw.count("<answer>"),
        "raw_answer_end_count": raw.count("</answer>"),
        "tag_order_ok": False,
        "tail_clean": False,
        "json_ok": False,
    }
    if (
        len(answer_matches) != 1
        or len(think_matches) != 1
        or info["raw_think_start_count"] != 1
        or info["raw_think_end_count"] != 1
        or info["raw_answer_start_count"] != 1
        or info["raw_answer_end_count"] != 1
    ):
        return None, info
    think_match = think_matches[0]
    answer_match = answer_matches[0]
    info["tag_order_ok"] = think_match.start() < think_match.end() <= answer_match.start() < answer_match.end()
    tail = raw[answer_match.end() :].strip()
    info["tail_clean"] = tail in {"", "<|eot_id|>"}
    try:
        data = json.loads(answer_match.group(1).strip())
    except Exception:
        return None, info
    info["json_ok"] = isinstance(data, dict)
    return data if isinstance(data, dict) else None, info


def prediction_consistent(data: dict[str, Any]) -> bool:
    if "prediction" not in data or "label" not in data:
        return False
    try:
        label = int(data["label"])
    except Exception:
        return False
    pred = str(data["prediction"]).strip().lower()
    return (label == 1 and pred == "readmission") or (label == 0 and pred == "no readmission")


def sample_label(sample: dict[str, Any], target_col: str) -> int:
    return PromptBuilder.get_label(sample, target_col)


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
    selected0 = buckets[0][:target_each]
    selected1 = buckets[1][:target_each]
    remainder = n - len(selected0) - len(selected1)
    leftovers = buckets[0][len(selected0) :] + buckets[1][len(selected1) :]
    rng.shuffle(leftovers)
    selected = selected0 + selected1 + leftovers[:remainder]
    rng.shuffle(selected)
    return selected[:n]


def label_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    labels = [int(row["label"]) for row in rows]
    if not labels:
        return {"rows": 0}
    counts = {str(label): int(labels.count(label)) for label in sorted(set(labels))}
    return {"rows": len(labels), "counts": counts, "positive_rate": float(np.mean(labels))}


class EHRMindReadmissionReward:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.calls = 0
        self.__name__ = "ehrmind_readmission_reward"

    def __call__(self, completions: list[str], label: list[int], **kwargs: Any) -> list[float]:
        rewards: list[float] = []
        valid_count = 0
        correct_count = 0
        nonempty_think_count = 0
        for completion, target in zip(completions, label, strict=True):
            parse_text = ("<think>\n" + completion) if self.args.assistant_think_prefill else completion
            data, info = extract_answer_json(parse_text)
            format_ok = bool(
                data is not None
                and info.get("tag_order_ok")
                and info.get("tail_clean")
                and prediction_consistent(data)
            )
            if self.args.require_nonempty_think:
                think_match = THINK_RE.search(str(completion))
                format_ok = format_ok and bool(think_match and think_match.group(1).strip())
            if not format_ok:
                rewards.append(float(self.args.invalid_reward))
                continue
            valid_count += 1
            think_match = THINK_RE.search(str(completion))
            if think_match and think_match.group(1).strip():
                nonempty_think_count += 1
            pred_label = int(data["label"])
            if pred_label == int(target):
                correct_count += 1
                rewards.append(float(self.args.format_reward + self.args.correct_reward))
            else:
                rewards.append(float(self.args.wrong_reward))
        self.calls += 1
        if self.calls <= 5 or self.calls % 20 == 0:
            sample_prefix = "<think>\n" if self.args.assistant_think_prefill else ""
            sample_text = (sample_prefix + completions[0]).strip()[:240] if completions else ""
            print(
                "[ehrmind_reward] "
                f"call={self.calls} valid={valid_count}/{len(completions)} "
                f"correct={correct_count}/{len(completions)} "
                f"nonempty_think={nonempty_think_count}/{len(completions)} "
                f"mean={float(np.mean(rewards)) if rewards else 0.0:.4g} "
                f"sample={sample_text}",
                flush=True,
            )
        log_metric = kwargs.get("log_metric")
        if callable(log_metric) and completions:
            log_metric("ehrmind/format_valid", valid_count / len(completions))
            log_metric("ehrmind/correct", correct_count / len(completions))
        return rewards


def build_prompt_datasets(args: argparse.Namespace, tokenizer=None):
    task = TASK_SPECS[args.task]
    args.root = args.root or task.root
    args.cache_dir = args.cache_dir or task.cache_dir
    split_cache = args.split_cache or task.split_cache
    print(f"[task] {task.table} {task.task_name} target={task.target_col}")
    if task.num_labels != 2:
        raise RuntimeError("This EHRMind RLVR runner currently supports binary tasks only.")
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
    if args.balanced_train_samples:
        train_source = sample_dataset if subset_datasets is None else subset_datasets[0]
        effective_split_indices["train"] = balanced_binary_indices(
            train_source,
            effective_split_indices["train"],
            task.target_col,
            args.balanced_train_samples,
            args.seed,
        )
        print(f"[balanced_train] requested={args.balanced_train_samples} selected={len(effective_split_indices['train'])}")

    diagnosis_mapper = None
    if args.representation == "semantic_compact" and task.dataset_name == "eicu":
        train_limit = None if args.balanced_train_samples else (args.max_train_samples if args.sample_order == "dataset" else None)
        val_limit = args.max_val_samples if args.sample_order == "dataset" else None
        test_limit = args.max_test_samples if args.sample_order == "dataset" else None
        if subset_datasets is None:
            visit_ids = (
                collect_visit_ids(sample_dataset, effective_split_indices["train"], train_limit)
                + collect_visit_ids(sample_dataset, effective_split_indices["val"], val_limit)
                + collect_visit_ids(sample_dataset, effective_split_indices["test"], test_limit)
            )
        else:
            train_sub, val_sub, test_sub = subset_datasets
            visit_ids = (
                collect_visit_ids(train_sub, effective_split_indices["train"], train_limit)
                + collect_visit_ids(val_sub, effective_split_indices["val"], val_limit)
                + collect_visit_ids(test_sub, effective_split_indices["test"], test_limit)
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

    def make(split: str, max_samples: int | None):
        source = sample_dataset
        indices = effective_split_indices[split]
        if subset_datasets is not None:
            source = {"train": subset_datasets[0], "val": subset_datasets[1], "test": subset_datasets[2]}[split]
        if split == "train" and args.balanced_train_samples:
            max_samples = None
        return SequencePromptDataset(
            source,
            indices,
            builder,
            task.task_description,
            task.label_instruction,
            task.target_col,
            max_samples=max_samples,
            sample_order=args.sample_order,
        )

    train_ds = make("train", args.max_train_samples)
    val_ds = make("val", args.max_val_samples)
    test_ds = make("test", args.max_test_samples)

    for ds in (train_ds, val_ds, test_ds):
        for row in ds.rows:
            prompt = build_ehrmind_prompt(
                row["prompt"],
                task.task_description,
                tokenizer=tokenizer,
                use_chat_template=args.use_chat_template,
                qwen_enable_thinking=args.qwen_enable_thinking,
                assistant_think_prefill=args.assistant_think_prefill,
            )
            if tokenizer is not None:
                prompt = truncate_prompt_text(tokenizer, prompt, args.max_seq_length, args.truncation_strategy)
            row["prompt"] = prompt

    print(f"[prompts] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} representation={args.representation}")
    print("[label_distribution] " + json.dumps({
        "train": label_distribution(train_ds.rows),
        "val": label_distribution(val_ds.rows),
        "test": label_distribution(test_ds.rows),
    }, sort_keys=True))
    return task, split_summary, train_ds, val_ds, test_ds


def to_hf_dataset(ds: SequencePromptDataset) -> HFDataset:
    rows = [
        {
            "prompt": row["prompt"],
            "label": int(row["label"]),
            "visit_id": row.get("visit_id", ""),
            "patient_id": row.get("patient_id", ""),
        }
        for row in ds.rows
    ]
    return HFDataset.from_list(rows)


def to_sft_dataset(ds: SequencePromptDataset, assistant_think_prefill: bool) -> HFDataset:
    rows = [
        {
            "prompt": row["prompt"],
            "completion": sft_completion_text(
                int(row["label"]),
                include_start_think=not assistant_think_prefill,
            ),
        }
        for row in ds.rows
    ]
    return HFDataset.from_list(rows)


@torch.inference_mode()
def candidate_logit_scores(
    model,
    tokenizer,
    rows: list[dict[str, Any]],
    max_seq_length: int,
    truncation_strategy: str,
    batch_size: int,
    assistant_think_prefill: bool,
) -> np.ndarray:
    device = next(model.parameters()).device
    scores: list[float] = []
    candidates = [
        answer_text(0, include_start_think=not assistant_think_prefill),
        answer_text(1, include_start_think=not assistant_think_prefill),
    ]
    candidate_ids = [tokenizer(cand, add_special_tokens=False)["input_ids"] for cand in candidates]
    for start in tqdm(range(0, len(rows), batch_size), desc="candidate_eval"):
        batch_rows = rows[start : start + batch_size]
        batch_scores = []
        for cand_ids in candidate_ids:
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
            max_len = max(len(x) for x in sequences)
            input_ids = torch.full((len(sequences), max_len), tokenizer.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.long)
            labels = torch.full((len(sequences), max_len), -100, dtype=torch.long)
            for i, seq in enumerate(sequences):
                offset = max_len - len(seq)
                input_ids[i, offset:] = torch.tensor(seq, dtype=torch.long)
                attention_mask[i, offset:] = 1
                cand_start = offset + prompt_lengths[i]
                labels[i, cand_start:] = torch.tensor(seq[prompt_lengths[i] :], dtype=torch.long)
            outputs = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device))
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
def generate_predictions(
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


def metrics_from_scores(labels: np.ndarray, logits: np.ndarray) -> dict[str, Any]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))
    preds = (probs >= 0.5).astype(int)
    metrics: dict[str, Any] = {
        "rows": int(len(labels)),
        "loss": float(log_loss(labels, probs, labels=[0, 1])),
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "positive_rate_true": float(labels.mean()),
        "positive_rate_pred": float(preds.mean()),
        "score_mean": float(logits.mean()),
        "score_std": float(logits.std()),
    }
    try:
        metrics["auroc"] = float(roc_auc_score(labels, logits))
    except ValueError:
        metrics["auroc"] = None
    try:
        metrics["prauc"] = float(average_precision_score(labels, logits))
    except ValueError:
        metrics["prauc"] = None
    return metrics


def evaluate_ehrmind(model, tokenizer, dataset: SequencePromptDataset, args: argparse.Namespace, output_prefix: Path) -> dict[str, Any]:
    labels = np.asarray([int(row["label"]) for row in dataset.rows], dtype=int)
    logits = candidate_logit_scores(
        model,
        tokenizer,
        dataset.rows,
        max_seq_length=args.max_seq_length,
        truncation_strategy=args.truncation_strategy,
        batch_size=args.eval_batch_size,
        assistant_think_prefill=args.assistant_think_prefill,
    )
    metrics = metrics_from_scores(labels, logits)
    if args.eval_generate_samples > 0:
        gen_rows = dataset.rows[: args.eval_generate_samples]
        gen_labels = labels[: len(gen_rows)]
        preds, texts = generate_predictions(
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
            "accuracy_valid_fallback0": float(accuracy_score(gen_labels, pred_arr)) if len(gen_rows) else None,
            "positive_rate_pred": float(pred_arr.mean()) if len(gen_rows) else 0.0,
        }
        if args.save_generations:
            records = []
            for row, label, pred, text in zip(gen_rows, gen_labels, preds, texts, strict=True):
                records.append(
                    {
                        "visit_id": row.get("visit_id", ""),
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
    task, split_summary, train_ds, val_ds, test_ds = build_prompt_datasets(args, tokenizer)
    token_thresholds = parse_token_thresholds(args.prompt_token_thresholds)
    token_stats = {
        "max_seq_length": args.max_seq_length,
        "stats_rows": "all" if args.prompt_token_stats_rows <= 0 else args.prompt_token_stats_rows,
        "thresholds": token_thresholds,
        "train": prompt_token_stats(tokenizer, train_ds, args.prompt_token_stats_rows, args.max_seq_length, token_thresholds),
        "val": prompt_token_stats(tokenizer, val_ds, args.prompt_token_stats_rows, args.max_seq_length, token_thresholds),
        "test": prompt_token_stats(tokenizer, test_ds, args.prompt_token_stats_rows, args.max_seq_length, token_thresholds),
    }
    write_json(args.output_dir / "run_config.json", {"args": vars(args), "split": split_summary})
    write_json(args.output_dir / "prompt_token_stats.json", token_stats)
    with (args.output_dir / "prompt_preview.txt").open("w", encoding="utf-8") as f:
        for i, row in enumerate(train_ds.rows[:3]):
            f.write(f"--- example {i} label={row['label']} ---\n{row['prompt']}\n\n")
    print("[prompt_tokens] " + json.dumps(token_stats, sort_keys=True))

    hf_train = to_hf_dataset(train_ds)
    reward_func = EHRMindReadmissionReward(args)
    model_for_grpo: str | torch.nn.Module = model_id
    peft_for_grpo = peft_config
    model_init_for_grpo = model_init_kwargs
    if args.sft_warmup_steps > 0:
        sft_train = to_sft_dataset(train_ds, args.assistant_think_prefill)
        sft_args = SFTConfig(
            output_dir=str(args.output_dir / "sft_warmup"),
            learning_rate=args.sft_learning_rate,
            per_device_train_batch_size=args.sft_per_device_train_batch_size or args.per_device_train_batch_size,
            gradient_accumulation_steps=args.sft_gradient_accumulation_steps,
            max_steps=args.sft_warmup_steps,
            max_length=args.max_seq_length + args.max_completion_length,
            completion_only_loss=True,
            report_to="none",
            logging_steps=args.logging_steps,
            save_strategy="no",
            bf16=args.bf16,
            gradient_checkpointing=args.gradient_checkpointing,
            optim="paged_adamw_8bit",
            model_init_kwargs=model_init_kwargs,
        )
        print(f"[sft_warmup] steps={args.sft_warmup_steps} rows={len(sft_train)}")
        sft_trainer = SFTTrainer(
            model=model_id,
            args=sft_args,
            train_dataset=sft_train,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
        sft_result = sft_trainer.train()
        sft_metrics = {
            key: (float(value) if isinstance(value, (int, float)) and math.isfinite(value) else value)
            for key, value in sft_result.metrics.items()
        }
        write_json(args.output_dir / "sft_warmup_metrics.json", sft_metrics)
        print("[sft_warmup_metrics] " + json.dumps(sft_metrics, sort_keys=True))
        model_for_grpo = sft_trainer.model
        peft_for_grpo = None
        model_init_for_grpo = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    training_args = GRPOConfig(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        max_steps=args.max_steps,
        num_train_epochs=args.num_train_epochs,
        report_to="none",
        logging_steps=args.logging_steps,
        save_strategy="no",
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        optim="paged_adamw_8bit",
        model_init_kwargs=model_init_for_grpo,
    )
    trainer = GRPOTrainer(
        model=model_for_grpo,
        processing_class=tokenizer,
        reward_funcs=reward_func,
        args=training_args,
        train_dataset=hf_train,
        peft_config=peft_for_grpo,
    )
    cuda_memory_report("after_trainer_init")
    result = trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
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
        val_metrics = evaluate_ehrmind(model, tokenizer, val_ds, args, args.output_dir / "val_predictions")
        write_json(args.output_dir / "metrics_val.json", val_metrics)
        print("[val] " + json.dumps(val_metrics, sort_keys=True))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        test_metrics = evaluate_ehrmind(model, tokenizer, test_ds, args, args.output_dir / "test_predictions")
        write_json(args.output_dir / "metrics_test.json", test_metrics)
        print("[test] " + json.dumps(test_metrics, sort_keys=True))
    print("PYHEALTH_EHRMIND_RLVR_OK")


if __name__ == "__main__":
    main()
