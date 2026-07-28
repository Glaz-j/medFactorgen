#!/usr/bin/env python
"""Train a sequence-native LLM predictor on PyHealth eICU tasks.

This first runner intentionally keeps the modeling path simple: serialize the
original PyHealth code sequences, supervise the model to emit a short label, and
evaluate with the logits assigned to the label tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression
from scipy.sparse import csr_matrix
from torch.utils.data import Dataset, Subset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
PYHEALTH_ROOT = ROOT / "pyhealth"
if str(PYHEALTH_ROOT) not in sys.path:
    sys.path.insert(0, str(PYHEALTH_ROOT))

from pyhealth.datasets import MIMIC4Dataset, eICUDataset, split_by_patient  # noqa: E402
from pyhealth.tasks import (  # noqa: E402
    LengthOfStayPredictioneICU,
    LengthOfStayPredictionMIMIC4,
    MortalityPredictionEICU,
    ReadmissionPredictionEICU,
)

try:
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from peft.tuners.lora.layer import LoraLayer
    from peft.tuners.lora.layer import VARIANT_KWARG_KEYS
except ImportError as exc:  # pragma: no cover - dependency is runtime-specific
    raise RuntimeError("This script requires peft. Install it in the active env.") from exc


DEFAULT_EICU_ROOT = ROOT.parent / "eicu" / "EICU 2.0"
DEFAULT_CACHE_DIR = ROOT / "datasets" / "cache" / "pyhealth_eicu_baselines"
DEFAULT_SPLIT_DIR = ROOT / "datasets" / "cache" / "trl_pyhealth_eicu"
DEFAULT_SPLIT_CACHE = DEFAULT_SPLIT_DIR / "readmission_pyhealth_tables_split_full.parquet"
DEFAULT_MIMIC4_ROOT = ROOT / "datasets" / "raw" / "mimic-iv-3.1"
DEFAULT_MIMIC4_CACHE_DIR = ROOT / "datasets" / "cache" / "pyhealth_mimic4_ehr"
DEFAULT_MIMIC4_SPLIT_DIR = ROOT / "datasets" / "cache" / "trl_pyhealth_mimic4"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "table15_readmission_sequence_llm"
EVIDENCE_GATE_FEATURE_DIM = 11


@dataclass(frozen=True)
class TaskSpec:
    task_name: str
    table: str
    target_col: str
    task_cls: type
    task_description: str
    label_instruction: str
    num_labels: int
    split_cache: Path
    dataset_name: str = "eicu"
    root: Path = DEFAULT_EICU_ROOT
    cache_dir: Path = DEFAULT_CACHE_DIR
    tables: tuple[str, ...] = ("diagnosis", "medication", "physicalexam")


TASK_SPECS: dict[str, TaskSpec] = {
    "table11": TaskSpec(
        task_name="mimic4_los",
        table="table11",
        target_col="los",
        task_cls=LengthOfStayPredictionMIMIC4,
        task_description="MIMIC-IV length of stay category prediction",
        label_instruction="Predict length-of-stay class as one integer from 0 to 9.",
        num_labels=10,
        split_cache=DEFAULT_MIMIC4_SPLIT_DIR / "los_pyhealth_tables_split_full_top1024.parquet",
        dataset_name="mimic4",
        root=DEFAULT_MIMIC4_ROOT,
        cache_dir=DEFAULT_MIMIC4_CACHE_DIR,
        tables=("diagnoses_icd", "procedures_icd", "prescriptions"),
    ),
    "mimic4_los": TaskSpec(
        task_name="mimic4_los",
        table="table11",
        target_col="los",
        task_cls=LengthOfStayPredictionMIMIC4,
        task_description="MIMIC-IV length of stay category prediction",
        label_instruction="Predict length-of-stay class as one integer from 0 to 9.",
        num_labels=10,
        split_cache=DEFAULT_MIMIC4_SPLIT_DIR / "los_pyhealth_tables_split_full_top1024.parquet",
        dataset_name="mimic4",
        root=DEFAULT_MIMIC4_ROOT,
        cache_dir=DEFAULT_MIMIC4_CACHE_DIR,
        tables=("diagnoses_icd", "procedures_icd", "prescriptions"),
    ),
    "mortality": TaskSpec(
        task_name="mortality",
        table="table13",
        target_col="mortality",
        task_cls=MortalityPredictionEICU,
        task_description="ICU mortality prediction",
        label_instruction="Predict mortality as 0 or 1.",
        num_labels=2,
        split_cache=DEFAULT_SPLIT_DIR / "mortality_pyhealth_tables_split_full.parquet",
    ),
    "table13": TaskSpec(
        task_name="mortality",
        table="table13",
        target_col="mortality",
        task_cls=MortalityPredictionEICU,
        task_description="ICU mortality prediction",
        label_instruction="Predict mortality as 0 or 1.",
        num_labels=2,
        split_cache=DEFAULT_SPLIT_DIR / "mortality_pyhealth_tables_split_full.parquet",
    ),
    "los": TaskSpec(
        task_name="los",
        table="table14",
        target_col="los",
        task_cls=LengthOfStayPredictioneICU,
        task_description="ICU length of stay category prediction",
        label_instruction="Predict length-of-stay class as one integer from 0 to 9.",
        num_labels=10,
        split_cache=DEFAULT_SPLIT_DIR / "los_pyhealth_tables_split_full.parquet",
    ),
    "table14": TaskSpec(
        task_name="los",
        table="table14",
        target_col="los",
        task_cls=LengthOfStayPredictioneICU,
        task_description="ICU length of stay category prediction",
        label_instruction="Predict length-of-stay class as one integer from 0 to 9.",
        num_labels=10,
        split_cache=DEFAULT_SPLIT_DIR / "los_pyhealth_tables_split_full.parquet",
    ),
    "readmission": TaskSpec(
        task_name="readmission",
        table="table15",
        target_col="readmission",
        task_cls=ReadmissionPredictionEICU,
        task_description="ICU readmission prediction",
        label_instruction="Predict readmission as 0 or 1.",
        num_labels=2,
        split_cache=DEFAULT_SPLIT_CACHE,
    ),
    "table15": TaskSpec(
        task_name="readmission",
        table="table15",
        target_col="readmission",
        task_cls=ReadmissionPredictionEICU,
        task_description="ICU readmission prediction",
        label_instruction="Predict readmission as 0 or 1.",
        num_labels=2,
        split_cache=DEFAULT_SPLIT_CACHE,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sequence-native LLM predictor for PyHealth eICU.")
    parser.add_argument("--task", choices=sorted(TASK_SPECS), default="table15")
    parser.add_argument("--model-id", default="models/Qwen3-8B")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--split-cache", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fixed-split", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dev", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dataset-workers", type=int, default=0)
    parser.add_argument("--task-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)

    parser.add_argument(
        "--representation",
        choices=["ids", "raw", "compact", "semantic_compact"],
        default="ids",
        help=(
            "ids is shortest; raw/compact expose decoded code text; "
            "semantic_compact remaps eICU diagnosis ICD codes to diagnosis text + ICD."
        ),
    )
    parser.add_argument("--max-items-per-field", type=int, default=256)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument(
        "--truncation-strategy",
        choices=["head", "tail", "head_tail"],
        default="head",
        help=(
            "How to truncate overlength prompts. head preserves legacy behavior; "
            "tail keeps the prompt end; head_tail keeps both early conditions and late fields such as drugs."
        ),
    )
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument(
        "--sample-order",
        choices=["dataset", "prompt_length_desc"],
        default="dataset",
        help="Use prompt_length_desc for long-context smoke tests.",
    )
    parser.add_argument(
        "--analyze-prompts-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Build prompts, write previews/token stats, and exit before loading the model.",
    )
    parser.add_argument(
        "--prompt-token-stats-rows",
        type=int,
        default=1024,
        help="Rows per split for token stats; use 0 or a negative value for all rows.",
    )
    parser.add_argument(
        "--prompt-token-thresholds",
        default="",
        help=(
            "Optional comma-separated token length thresholds for coverage diagnostics, "
            "for example 2048,4096,8192."
        ),
    )
    parser.add_argument(
        "--prompt-style",
        choices=["concise", "cpllm_binary", "cpllm_readmission", "cpllm_los"],
        default="concise",
        help=(
            "concise is the local compact prompt; cpllm_binary is a generic CPLLM-like binary prompt; "
            "cpllm_readmission mirrors the CPLLM readmission template; cpllm_los is the LOS variant."
        ),
    )
    parser.add_argument(
        "--training-loss",
        choices=["label_only", "causal_lm", "sequence_classification", "evidence_bottleneck"],
        default="label_only",
        help=(
            "label_only trains the 0/1 answer-token logits; causal_lm uses old answer-token LM loss; "
            "sequence_classification adds a classifier head and optimizes CE directly; "
            "evidence_bottleneck samples evidence IDs, scores evidence-only prompts, and optimizes "
            "a small self-anchored rationale policy loss for binary tasks."
        ),
    )
    parser.add_argument("--evidence-max-items", type=int, default=8)
    parser.add_argument("--evidence-max-new-tokens", type=int, default=32)
    parser.add_argument("--evidence-temperature", type=float, default=0.7)
    parser.add_argument("--evidence-top-p", type=float, default=0.9)
    parser.add_argument("--evidence-full-loss-weight", type=float, default=1.0)
    parser.add_argument("--evidence-sufficiency-loss-weight", type=float, default=1.0)
    parser.add_argument("--evidence-policy-loss-weight", type=float, default=0.1)
    parser.add_argument("--evidence-drop-reward-weight", type=float, default=0.5)
    parser.add_argument("--evidence-length-penalty", type=float, default=0.01)
    parser.add_argument("--evidence-invalid-penalty", type=float, default=0.25)
    parser.add_argument(
        "--supervised-evidence-mode",
        choices=["none", "select_only", "prefix", "suffix", "evidence_only"],
        default="none",
        help=(
            "Use train-split item log-odds as a deterministic pseudo-label teacher and "
            "inject selected evidence into the supervised classification prompt. "
            "select_only computes teacher evidence without changing the original prompt; "
            "prefix prepends evidence before the full EHR; suffix appends evidence near the answer; "
            "evidence_only keeps only selected evidence."
        ),
    )
    parser.add_argument(
        "--supervised-evidence-teacher",
        choices=["logodds", "l1_logistic", "l2_logistic", "deepset_mlp", "attn_mlp", "slot_mlp"],
        default="logodds",
        help=(
            "Evidence selector used by --supervised-evidence-mode. "
            "logodds is the original univariate train-split statistic; "
            "l1_logistic/l2_logistic train a sparse bag-of-items classifier and rank items by learned coefficients; "
            "deepset_mlp trains a small CPU DeepSets selector module and ranks items by learned standalone logits; "
            "attn_mlp trains a contextual attention selector and ranks items by per-row attention; "
            "slot_mlp trains learnable evidence slots and ranks items by slot attention."
        ),
    )
    parser.add_argument(
        "--supervised-evidence-min-count",
        type=int,
        default=5,
        help="Minimum train support for an item to be considered by the supervised evidence teacher.",
    )
    parser.add_argument(
        "--supervised-evidence-alpha",
        type=float,
        default=1.0,
        help="Smoothing alpha for supervised evidence log-odds teacher.",
    )
    parser.add_argument(
        "--supervised-evidence-logistic-c",
        type=float,
        default=0.5,
        help="Inverse regularization strength C for l1_logistic/l2_logistic evidence teachers.",
    )
    parser.add_argument(
        "--supervised-evidence-logistic-max-iter",
        type=int,
        default=1000,
        help="Maximum optimizer iterations for l1_logistic/l2_logistic evidence teachers.",
    )
    parser.add_argument("--supervised-evidence-deepset-epochs", type=int, default=8)
    parser.add_argument("--supervised-evidence-deepset-batch-size", type=int, default=512)
    parser.add_argument("--supervised-evidence-deepset-embedding-dim", type=int, default=32)
    parser.add_argument("--supervised-evidence-deepset-hidden-dim", type=int, default=64)
    parser.add_argument("--supervised-evidence-deepset-lr", type=float, default=1e-3)
    parser.add_argument("--supervised-evidence-deepset-weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--supervised-evidence-deepset-device",
        choices=["cpu", "cuda", "auto"],
        default="cpu",
        help=(
            "Device for neural evidence teachers deepset_mlp/attn_mlp/slot_mlp. "
            "Use cuda to speed cache construction before the LLM is loaded."
        ),
    )
    parser.add_argument(
        "--supervised-evidence-selector-slots",
        type=int,
        default=8,
        help="Number of learnable evidence slots used by --supervised-evidence-teacher slot_mlp.",
    )
    parser.add_argument(
        "--supervised-evidence-cache-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory for cached supervised evidence rows. This lets multiple structural "
            "ablation runs share the same teacher_evidence and teacher_logits."
        ),
    )
    parser.add_argument(
        "--supervised-evidence-cache-mode",
        choices=["off", "auto", "refresh", "readonly"],
        default="off",
        help=(
            "off disables caching; auto loads when available and otherwise writes a cache; "
            "refresh recomputes and overwrites; readonly requires an existing cache."
        ),
    )
    parser.add_argument(
        "--teacher-logit-fusion",
        choices=["none", "fixed_add"],
        default="none",
        help=(
            "Optional weak coupling between the evidence teacher and sequence classifier. "
            "fixed_add adds teacher logits to the LLM classifier logits during train/eval."
        ),
    )
    parser.add_argument(
        "--teacher-logit-weight",
        type=float,
        default=0.0,
        help="Weight used by --teacher-logit-fusion fixed_add.",
    )
    parser.add_argument(
        "--teacher-distill-weight",
        type=float,
        default=0.0,
        help=(
            "Training-only auxiliary loss weight that distills evidence-teacher logits into the "
            "sequence classifier. For binary tasks this matches the teacher logit margin."
        ),
    )
    parser.add_argument(
        "--teacher-distill-loss",
        choices=["margin_mse", "centered_mse"],
        default="margin_mse",
        help="Teacher-logit distillation objective used when --teacher-distill-weight > 0.",
    )
    parser.add_argument(
        "--teacher-logit-scope",
        choices=["all", "selected"],
        default="all",
        help="Use all row evidence candidates or only selected prefix evidence when computing teacher logits.",
    )
    parser.add_argument(
        "--dual-view-mode",
        choices=["none", "evidence_only"],
        default="none",
        help=(
            "Model-internal dual-view sequence classification. evidence_only runs the shared LLM once "
            "on the full EHR prompt and once on a compact teacher-selected evidence prompt, then fuses "
            "the two logits with a small trainable mixer."
        ),
    )
    parser.add_argument(
        "--dual-view-fusion",
        choices=["affine", "logit_gate", "teacher_prior_gate", "residual_gate"],
        default="affine",
        help=(
            "Trainable dual-view logit fusion module. affine learns global scalar weights; "
            "logit_gate learns a sample-level gate from full/evidence logit confidence features; "
            "teacher_prior_gate additionally uses evidence-teacher confidence as a structural prior; "
            "residual_gate keeps an affine base and adds a bounded sample-level gate residual."
        ),
    )
    parser.add_argument(
        "--dual-view-max-seq-length",
        type=int,
        default=512,
        help="Maximum token length for the secondary dual-view evidence prompt.",
    )
    parser.add_argument(
        "--dual-view-init-full-weight",
        type=float,
        default=1.0,
        help="Initial scalar weight on full-context logits in the dual-view affine mixer.",
    )
    parser.add_argument(
        "--dual-view-init-evidence-weight",
        type=float,
        default=0.0,
        help="Initial scalar weight on evidence-view logits in the dual-view affine mixer.",
    )
    parser.add_argument(
        "--dual-view-mixer-l2",
        type=float,
        default=0.0,
        help="Optional training-only L2 penalty on dual-view mixer scalar weights.",
    )
    parser.add_argument(
        "--dual-view-full-loss-weight",
        type=float,
        default=0.0,
        help="Training-only auxiliary CE weight on the full-context logits before dual-view fusion.",
    )
    parser.add_argument(
        "--dual-view-evidence-loss-weight",
        type=float,
        default=0.0,
        help="Training-only auxiliary CE weight on the evidence-view logits before dual-view fusion.",
    )
    parser.add_argument(
        "--dual-view-consistency-weight",
        type=float,
        default=0.0,
        help="Training-only symmetric KL consistency weight between full-context and evidence-view logits.",
    )
    parser.add_argument(
        "--dual-view-consistency-temperature",
        type=float,
        default=1.0,
        help="Temperature used by --dual-view-consistency-weight.",
    )
    parser.add_argument(
        "--dual-view-gate-delta-scale",
        type=float,
        default=0.25,
        help=(
            "Residual strength for --dual-view-fusion residual_gate. The dynamic gate starts at "
            "the affine initialization and can only add this scaled full/evidence logit delta."
        ),
    )
    parser.add_argument(
        "--classifier-head-init",
        choices=["default", "zero", "small_normal", "prior_bias", "prior_bias_small_normal"],
        default="default",
        help="Initialization for the sequence_classification score head.",
    )
    parser.add_argument(
        "--classifier-head-init-std",
        type=float,
        default=0.001,
        help="Stddev used by --classifier-head-init small_normal.",
    )
    parser.add_argument(
        "--classifier-head-prior-positive-rate",
        type=float,
        default=None,
        help=(
            "Positive class prior for --classifier-head-init prior_bias. "
            "If omitted, the training split label mean is used."
        ),
    )
    parser.add_argument(
        "--sequence-label-smoothing",
        type=float,
        default=0.0,
        help=(
            "Optional label smoothing for sequence_classification training only. "
            "Evaluation loss remains ordinary cross entropy so checkpoint selection still tracks target loss."
        ),
    )
    parser.add_argument(
        "--sequence-logit-margin-l2",
        type=float,
        default=0.0,
        help=(
            "Optional training-only L2 penalty on the binary sequence-classification logit margin "
            "(logit_1 - logit_0). This can reduce overconfident probability scale drift."
        ),
    )
    parser.add_argument(
        "--sequence-class-weight",
        choices=["none", "balanced"],
        default="none",
        help=(
            "Optional training-only class weighting for sequence_classification. "
            "Evaluation and checkpoint metrics remain ordinary cross entropy."
        ),
    )
    parser.add_argument(
        "--sequence-class-weight-max",
        type=float,
        default=0.0,
        help="Optional cap for sequence class weights; use 0 for no cap.",
    )
    parser.add_argument(
        "--sequence-label-loss-weight",
        type=float,
        default=1.0,
        help=(
            "Training-only multiplier for the sequence_classification cross-entropy label loss. "
            "Use 0 with --soft-evidence-prefix-teacher-loss-weight for selector-only warm-start."
        ),
    )

    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument(
        "--pretokenize-prompts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Tokenize and truncate prompt strings once before training instead of inside every collator call.",
    )
    parser.add_argument(
        "--group-by-length",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use Trainer length grouping. Requires input_ids; --pretokenize-prompts is enabled automatically.",
    )
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--dataloader-pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-strategy", choices=["no", "steps"], default="steps")
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument(
        "--train-eval-strategy",
        choices=["no", "steps", "epoch"],
        default="no",
        help="Optional Trainer eval during training; use steps to mimic CPLLM-style checkpoint selection.",
    )
    parser.add_argument("--train-eval-steps", type=int, default=1000)
    parser.add_argument(
        "--train-eval-max-samples",
        type=int,
        default=None,
        help=(
            "Limit only the Trainer eval dataset used during training. "
            "Final metrics_val/metrics_test still use the full val/test datasets."
        ),
    )
    parser.add_argument("--load-best-model-at-end", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--metric-for-best-model",
        default="eval_loss",
        help="Trainer metric used when --load-best-model-at-end is enabled, e.g. eval_loss or eval_prauc.",
    )
    parser.add_argument(
        "--greater-is-better",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Leave unset for Transformers defaults; set for metrics such as eval_prauc.",
    )
    parser.add_argument("--save-final-adapter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--eval-only-adapter",
        type=Path,
        default=None,
        help="Load this LoRA adapter checkpoint and run val/test evaluation without training.",
    )
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help=(
            "Initialize a trainable LoRA adapter from this checkpoint, but start a fresh optimizer/schedule. "
            "Useful for branching a promising checkpoint with a smaller LR or denser eval cadence."
        ),
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=Path,
        default=None,
        help=(
            "Resume Trainer state from a checkpoint directory, including adapter weights, optimizer, "
            "scheduler, and global step. Use this when only runtime/eval settings should change."
        ),
    )
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--fsdp",
        type=str,
        default=None,
        help='Optional PyTorch FSDP mode, for example: "full_shard auto_wrap".',
    )
    parser.add_argument("--fsdp-transformer-layer-cls-to-wrap", default="Qwen3DecoderLayer")
    parser.add_argument("--fsdp-use-orig-params", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fsdp-sync-module-states", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fsdp-forward-prefetch", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--fsdp-activation-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use FSDP activation checkpointing instead of Trainer gradient checkpointing.",
    )
    parser.add_argument(
        "--fsdp-backward-prefetch",
        choices=["NO_PREFETCH", "BACKWARD_PRE", "BACKWARD_POST"],
        default="NO_PREFETCH",
    )

    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--load-in-8bit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use bitsandbytes 8-bit loading. Pass --no-load-in-4bit --load-in-8bit to mimic CPLLM.",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--gatera-mode",
        choices=["none", "gatera", "static"],
        default="none",
        help=(
            "Token-aware LoRA gating. none is ordinary LoRA; gatera learns an input-dependent "
            "scalar gate per token and LoRA layer; static learns one token-independent gate per LoRA layer."
        ),
    )
    parser.add_argument(
        "--gatera-target-scope",
        choices=["all", "attention", "mlp"],
        default="all",
        help="Subset of LoRA target modules wrapped by GateRA.",
    )
    parser.add_argument(
        "--gatera-init-gate",
        type=float,
        default=0.95,
        help=(
            "Initial sigmoid gate value. Values near 1 start close to ordinary LoRA; "
            "values near 0.5 reproduce a more neutral gate."
        ),
    )
    parser.add_argument(
        "--gatera-entropy-weight",
        type=float,
        default=0.0,
        help="Optional training-only entropy penalty on GateRA gates; positive values encourage hard 0/1 gates.",
    )
    parser.add_argument(
        "--gatera-sparsity-weight",
        type=float,
        default=0.0,
        help="Optional training-only mean-gate penalty; positive values encourage fewer active LoRA updates.",
    )
    parser.add_argument(
        "--freeze-gatera",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Keep loaded/initialized GateRA gate parameters fixed while training the remaining "
            "LoRA adapter and sequence-classification head."
        ),
    )
    parser.add_argument(
        "--gatera-context-mode",
        choices=[
            "none",
            "prefix_bias",
            "prefix_film",
            "prefix_mlp",
            "prefix_temp",
            "prefix_cross",
            "prefix_attn",
            "evidence_mlp",
            "evidence_anchor_mlp",
            "evidence_anchor_cross",
            "evidence_anchor_attn",
            "evidence_anchor_focus_cross",
            "evidence_anchor_shared_cross",
        ],
        default="none",
        help=(
            "Architecture variants that condition GateRA gates on the prompt prefix. "
            "Use prefix_* with evidence-prefix prompts so the learned gate can see teacher-selected evidence. "
            "evidence_mlp conditions gates on compact selector-score features attached to each row. "
            "evidence_anchor_* conditions gates on embeddings of teacher-selected evidence anchors."
        ),
    )
    parser.add_argument(
        "--gatera-context-tokens",
        type=int,
        default=96,
        help="Number of leading prompt tokens pooled/attended by GateRA context variants.",
    )
    parser.add_argument(
        "--gatera-context-rank",
        type=int,
        default=16,
        help="Low-rank hidden size for prefix_cross and prefix_attn GateRA context variants.",
    )
    parser.add_argument(
        "--gatera-context-scale",
        type=float,
        default=1.0,
        help="Multiplier for the extra prefix-conditioned GateRA logit.",
    )
    parser.add_argument(
        "--gatera-evidence-feature-dim",
        type=int,
        default=EVIDENCE_GATE_FEATURE_DIM,
        help="Feature dimension used by --gatera-context-mode evidence_mlp.",
    )
    parser.add_argument(
        "--gatera-anchor-max-items",
        type=int,
        default=8,
        help="Maximum number of teacher-selected evidence anchors passed to evidence_anchor_* GateRA modes.",
    )
    parser.add_argument(
        "--gatera-anchor-source",
        choices=["teacher", "all_candidates", "teacher_first_all_candidates"],
        default="teacher",
        help=(
            "Evidence anchor source for evidence_anchor_* GateRA modes. "
            "teacher uses teacher-selected evidence; all_candidates lets GateRA condition on the "
            "row's full structured item list; teacher_first_all_candidates prepends teacher evidence "
            "and fills the rest with structured candidates."
        ),
    )
    parser.add_argument(
        "--gatera-anchor-max-tokens",
        type=int,
        default=16,
        help="Maximum tokens per evidence anchor for evidence_anchor_* GateRA modes.",
    )
    parser.add_argument(
        "--gatera-anchor-focus-top-k",
        type=int,
        default=0,
        help=(
            "If >0 and an evidence_anchor_*focus/shared* GateRA mode is used, keep only the top-k "
            "evidence anchors before forming the GateRA focus state."
        ),
    )
    parser.add_argument(
        "--gatera-anchor-focus-temperature",
        type=float,
        default=1.0,
        help="Temperature for evidence_anchor_focus/shared anchor selection. Smaller values sharpen focus.",
    )
    parser.add_argument(
        "--gatera-anchor-focus-entropy-weight",
        type=float,
        default=0.0,
        help=(
            "Training-only entropy penalty on the shared-anchor focus distribution. "
            "Positive values encourage sharper self-selection over evidence anchors."
        ),
    )
    parser.add_argument(
        "--gatera-anchor-teacher-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Training-only auxiliary loss that nudges SharedAnchor focus toward teacher-selected "
            "evidence when anchors include all candidates. This is a warm-start/regularizer only."
        ),
    )
    parser.add_argument(
        "--gatera-anchor-teacher-loss-type",
        choices=["ce", "positive_mass"],
        default="positive_mass",
        help=(
            "Loss used by --gatera-anchor-teacher-loss-weight. ce treats teacher evidence as a "
            "normalized target distribution; positive_mass only rewards assigning mass to any "
            "teacher evidence item."
        ),
    )
    parser.add_argument(
        "--evidence-attention-bias-mode",
        choices=["none", "shared_anchor_key"],
        default="none",
        help=(
            "Direct evidence-conditioned attention calibration. shared_anchor_key computes a shared "
            "teacher-evidence focus vector and adds a bounded key-token bias to Qwen3 attention logits."
        ),
    )
    parser.add_argument(
        "--evidence-attention-bias-rank",
        type=int,
        default=16,
        help="Low-rank hidden size for --evidence-attention-bias-mode shared_anchor_key.",
    )
    parser.add_argument(
        "--evidence-attention-bias-scale",
        type=float,
        default=0.1,
        help="Multiplier for the bounded evidence attention key bias.",
    )
    parser.add_argument(
        "--evidence-attention-bias-anchor-max-items",
        type=int,
        default=8,
        help="Maximum number of evidence anchors consumed by evidence attention bias.",
    )
    parser.add_argument(
        "--evidence-attention-bias-anchor-max-tokens",
        type=int,
        default=12,
        help="Maximum tokens per evidence anchor for evidence attention bias.",
    )
    parser.add_argument(
        "--evidence-attention-bias-anchor-source",
        choices=["teacher", "all_candidates", "teacher_first_all_candidates"],
        default="teacher",
        help="Evidence anchor source consumed by evidence attention bias.",
    )
    parser.add_argument(
        "--evidence-attention-bias-anchor-focus-top-k",
        type=int,
        default=4,
        help="If >0, keep only the top-k evidence anchors before building the attention-bias focus vector.",
    )
    parser.add_argument(
        "--evidence-attention-bias-anchor-focus-temperature",
        type=float,
        default=1.0,
        help="Temperature for evidence attention bias anchor focus. Smaller values sharpen focus.",
    )
    parser.add_argument(
        "--evidence-logit-adapter-mode",
        choices=["none", "anchor_delta"],
        default="none",
        help=(
            "Decision-level evidence conditioning for sequence classification. anchor_delta pools "
            "teacher evidence anchors into a focused vector and learns a small per-sample logit residual."
        ),
    )
    parser.add_argument(
        "--evidence-logit-adapter-rank",
        type=int,
        default=16,
        help="Hidden size of the decision-level evidence logit adapter.",
    )
    parser.add_argument(
        "--evidence-logit-adapter-scale",
        type=float,
        default=1.0,
        help="Multiplier for the learned evidence logit residual.",
    )
    parser.add_argument(
        "--evidence-logit-adapter-dropout",
        type=float,
        default=0.0,
        help="Dropout applied inside the evidence logit adapter.",
    )
    parser.add_argument(
        "--evidence-logit-adapter-anchor-max-items",
        type=int,
        default=8,
        help="Maximum number of evidence anchors consumed by the evidence logit adapter.",
    )
    parser.add_argument(
        "--evidence-logit-adapter-anchor-max-tokens",
        type=int,
        default=12,
        help="Maximum tokens per evidence anchor for the evidence logit adapter.",
    )
    parser.add_argument(
        "--evidence-logit-adapter-anchor-source",
        choices=["teacher", "all_candidates", "teacher_first_all_candidates"],
        default="teacher",
        help="Evidence anchor source consumed by the evidence logit adapter.",
    )
    parser.add_argument(
        "--evidence-logit-adapter-anchor-focus-top-k",
        type=int,
        default=4,
        help="If >0, keep only the top-k evidence anchors before building the logit-adapter focus vector.",
    )
    parser.add_argument(
        "--evidence-logit-adapter-anchor-focus-temperature",
        type=float,
        default=1.0,
        help="Temperature for evidence logit adapter anchor focus. Smaller values sharpen focus.",
    )
    parser.add_argument(
        "--evidence-score-head-mode",
        choices=["none", "film"],
        default="none",
        help=(
            "Evidence-conditioned classifier-head modulation for sequence classification. "
            "film pools evidence anchors into a focused vector and applies a small FiLM transform "
            "to hidden states immediately before the score head."
        ),
    )
    parser.add_argument(
        "--evidence-score-head-rank",
        type=int,
        default=32,
        help="Low-rank hidden size for --evidence-score-head-mode film.",
    )
    parser.add_argument(
        "--evidence-score-head-dropout",
        type=float,
        default=0.0,
        help="Dropout inside the evidence-conditioned score-head modulation module.",
    )
    parser.add_argument(
        "--evidence-score-head-gate-init",
        type=float,
        default=0.04,
        help=(
            "Initial sigmoid gate value for evidence score-head FiLM. "
            "Small values start close to the ordinary classifier head."
        ),
    )
    parser.add_argument(
        "--evidence-score-head-scale",
        type=float,
        default=1.0,
        help="Multiplier for the learned score-head FiLM scale/shift residual.",
    )
    parser.add_argument(
        "--evidence-score-head-anchor-max-items",
        type=int,
        default=8,
        help="Maximum number of evidence anchors consumed by the evidence score head.",
    )
    parser.add_argument(
        "--evidence-score-head-anchor-max-tokens",
        type=int,
        default=12,
        help="Maximum tokens per evidence anchor for the evidence score head.",
    )
    parser.add_argument(
        "--evidence-score-head-anchor-source",
        choices=["teacher", "all_candidates", "teacher_first_all_candidates"],
        default="teacher",
        help="Evidence anchor source consumed by the evidence score head.",
    )
    parser.add_argument(
        "--evidence-score-head-anchor-focus-top-k",
        type=int,
        default=0,
        help="If >0, keep only the top-k evidence anchors before building the score-head focus vector.",
    )
    parser.add_argument(
        "--evidence-score-head-anchor-focus-temperature",
        type=float,
        default=1.0,
        help="Temperature for evidence score-head anchor focus. Smaller values sharpen focus.",
    )
    parser.add_argument(
        "--evidence-score-head-reliability-mode",
        choices=["none", "focus_mlp", "teacher_mlp", "focus_teacher_mlp"],
        default="none",
        help=(
            "Optional sample-level reliability gate for evidence score-head FiLM. "
            "focus_mlp learns from anchor focus concentration statistics; teacher_mlp learns "
            "from teacher-logit confidence statistics; focus_teacher_mlp concatenates both."
        ),
    )
    parser.add_argument(
        "--evidence-score-head-reliability-init",
        type=float,
        default=0.1,
        help=(
            "Initial sigmoid value for --evidence-score-head-reliability-mode focus_mlp. "
            "It multiplies the global FiLM gate at startup."
        ),
    )
    parser.add_argument(
        "--evidence-score-head-reliability-feature-init-std",
        type=float,
        default=0.0,
        help=(
            "Stddev for the final reliability MLP feature weights. 0 starts as a constant gate; "
            "small positive values make the gate sample-adaptive from initialization."
        ),
    )
    parser.add_argument(
        "--soft-evidence-prefix-tokens",
        type=int,
        default=0,
        help=(
            "Number of learned soft evidence-prefix tokens to prepend to sequence-classification inputs. "
            "0 disables this module."
        ),
    )
    parser.add_argument(
        "--soft-evidence-prefix-source",
        choices=["teacher", "all_candidates", "teacher_first_all_candidates"],
        default="teacher",
        help=(
            "Source items consumed by the learned soft evidence prefix. "
            "teacher uses teacher-selected evidence from --supervised-evidence-mode; "
            "all_candidates lets learnable prefix queries attend over the row's full structured item list; "
            "teacher_first_all_candidates prepends teacher evidence and fills the rest with candidates."
        ),
    )
    parser.add_argument(
        "--soft-evidence-prefix-max-items",
        type=int,
        default=8,
        help="Maximum evidence anchors consumed by the learned soft evidence prefix.",
    )
    parser.add_argument(
        "--soft-evidence-prefix-max-tokens",
        type=int,
        default=12,
        help="Maximum tokenizer tokens per evidence anchor consumed by the learned soft evidence prefix.",
    )
    parser.add_argument(
        "--soft-evidence-prefix-rank",
        type=int,
        default=64,
        help="Internal cross-attention rank for the learned soft evidence-prefix encoder.",
    )
    parser.add_argument(
        "--soft-evidence-prefix-selector",
        choices=["query_attn", "focus_prior"],
        default="query_attn",
        help=(
            "Evidence selector used inside the learned soft evidence-prefix encoder. "
            "query_attn is the original per-prefix cross-attention. "
            "focus_prior first learns a shared patient-specific focus distribution over evidence anchors "
            "and uses it as a structural prior for all prefix tokens."
        ),
    )
    parser.add_argument(
        "--soft-evidence-prefix-selector-top-k",
        type=int,
        default=0,
        help=(
            "If >0 and --soft-evidence-prefix-selector focus_prior is used, keep only the top-k "
            "anchor scores before normalizing the focus distribution."
        ),
    )
    parser.add_argument(
        "--soft-evidence-prefix-selector-temperature",
        type=float,
        default=1.0,
        help="Temperature for the focus_prior evidence selector. Smaller values make the focus sharper.",
    )
    parser.add_argument(
        "--soft-evidence-prefix-injection",
        choices=["prepend", "gated_prepend", "residual_all", "token_gate", "token_softmax"],
        default="prepend",
        help=(
            "How the learned evidence representation is injected. "
            "prepend adds virtual tokens before the EHR sequence; "
            "gated_prepend multiplies those virtual tokens by a learned scalar gate; "
            "residual_all adds a gated evidence residual to the original token embeddings without changing sequence length; "
            "token_gate uses an evidence-conditioned per-token gate for residual injection; "
            "token_softmax uses a competing token focus distribution for sparse residual injection."
        ),
    )
    parser.add_argument(
        "--soft-evidence-prefix-gate-init",
        type=float,
        default=0.01,
        help=(
            "Initial sigmoid gate value for gated_prepend/residual_all/token_gate soft evidence injection. "
            "Use a small value to start close to the ordinary sequence-classification baseline."
        ),
    )
    parser.add_argument(
        "--soft-evidence-prefix-token-gate-top-k",
        type=int,
        default=0,
        help=(
            "If >0 and --soft-evidence-prefix-injection token_softmax is used, keep only the top-k "
            "tokens before normalizing the evidence focus distribution."
        ),
    )
    parser.add_argument(
        "--soft-evidence-prefix-token-gate-temperature",
        type=float,
        default=1.0,
        help=(
            "Temperature for token_softmax evidence focus. Smaller values make the token focus sharper."
        ),
    )
    parser.add_argument(
        "--soft-evidence-prefix-teacher-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Auxiliary loss weight that aligns the focus_prior selector distribution with "
            "teacher-selected evidence anchors. This guides attention only; it does not fuse teacher logits."
        ),
    )
    parser.add_argument(
        "--soft-evidence-prefix-teacher-loss-type",
        choices=["ce", "positive_mass"],
        default="ce",
        help=(
            "Auxiliary focus loss for teacher-selected anchors. "
            "'ce' matches the full multi-hot target distribution; "
            "'positive_mass' only maximizes total selector probability assigned to any teacher-selected anchor."
        ),
    )
    parser.add_argument(
        "--train-only-soft-evidence-prefix",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Freeze all model parameters except the learned soft evidence-prefix module. "
            "Useful for the first stage of teacher-guided selector warm-start."
        ),
    )
    parser.add_argument(
        "--soft-evidence-prefix-dropout",
        type=float,
        default=0.0,
        help="Dropout applied inside the learned soft evidence-prefix encoder.",
    )
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--optim",
        default="auto",
        help=(
            "Trainer optimizer. auto keeps the legacy default: paged_adamw_8bit for 4bit, "
            "adamw_torch otherwise."
        ),
    )
    parser.add_argument("--eval-after-train", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--eval-calibrate-logit-bias",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fit a scalar logit bias on val and report the same calibrated metrics on test.",
    )
    parser.add_argument(
        "--eval-calibrate-logit-affine",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Fit a two-parameter affine logit calibration on val, logit' = scale * logit + bias, "
            "and report calibrated val/test metrics. Useful for diagnosing overconfident checkpoints."
        ),
    )
    parser.add_argument(
        "--eval-calibrate-multiclass-temperature",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For multiclass sequence-classification tasks, fit a scalar temperature on val logits "
            "and report calibrated val/test metrics. This targets calibrated CE/test loss."
        ),
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def get_local_rank() -> int | None:
    value = os.environ.get("LOCAL_RANK")
    if value is None:
        return None
    return int(value)


def is_rank_zero() -> bool:
    return get_rank() == 0


def cleanup_distributed() -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=json_default)


def json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return str(obj)


def cuda_memory_report(stage: str) -> dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    device = torch.cuda.current_device()
    report = {
        "device": float(device),
        "allocated_gb": torch.cuda.memory_allocated(device) / 1024**3,
        "reserved_gb": torch.cuda.memory_reserved(device) / 1024**3,
        "max_allocated_gb": torch.cuda.max_memory_allocated(device) / 1024**3,
        "max_reserved_gb": torch.cuda.max_memory_reserved(device) / 1024**3,
    }
    pretty = " ".join(
        f"{key}={value:.3f}" if key != "device" else f"{key}={int(value)}"
        for key, value in report.items()
    )
    print(f"[cuda:{stage}] {pretty}")
    return report


def load_tokenizer_only(model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def make_split_from_cache(sample_dataset, split_cache: Path) -> tuple[dict[str, list[int]], dict[str, Any]]:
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
        split = split_map.get(str(sample.get("visit_id", "")))
        if split in split_indices:
            split_indices[split].append(idx)
        elif split is None:
            unmatched += 1
        else:
            other_split += 1
    if not all(split_indices[key] for key in ("train", "val", "test")):
        counts = {key: len(value) for key, value in split_indices.items()}
        raise RuntimeError(
            f"Fixed split from {split_cache} is incomplete: {counts}, "
            f"unmatched={unmatched}, other_split={other_split}"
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
    return split_indices, summary


def make_pyhealth_split(sample_dataset, seed: int) -> tuple[dict[str, list[int]], dict[str, Any]]:
    train_dataset, val_dataset, test_dataset = split_by_patient(sample_dataset, [0.8, 0.1, 0.1], seed=seed)
    # PyHealth subset datasets keep original sample objects but not always original indices, so
    # build prompt data from the subsets later via their direct range.
    split_indices = {
        "train": list(range(len(train_dataset))),
        "val": list(range(len(val_dataset))),
        "test": list(range(len(test_dataset))),
    }
    summary = {
        "mode": "split_by_patient_subset",
        "seed": seed,
        "train_rows": len(train_dataset),
        "val_rows": len(val_dataset),
        "test_rows": len(test_dataset),
    }
    return split_indices, summary, (train_dataset, val_dataset, test_dataset)


def collect_visit_ids(sample_dataset, indices: Iterable[int], max_samples: int | None = None) -> list[str]:
    indices = list(indices)
    if max_samples is not None:
        indices = indices[:max_samples]
    visit_ids: list[str] = []
    for idx in indices:
        sample = sample_dataset[idx]
        visit_id = str(sample.get("visit_id", ""))
        if visit_id:
            visit_ids.append(visit_id)
    return visit_ids


def compact_token(token: str) -> str:
    token = str(token).strip()
    if "/" in token:
        parts = [part.strip() for part in token.split("/") if part.strip()]
        if len(parts) >= 3:
            token = " / ".join(parts[-3:])
        elif parts:
            token = " / ".join(parts)
    token = " ".join(token.replace("\n", " ").replace("\t", " ").split())
    return token


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return ""
    return " ".join(text.replace("\n", " ").replace("\t", " ").split())


def compact_diagnosis_string(text: str) -> str:
    text = clean_text(text)
    if not text:
        return ""
    parts = [clean_text(part) for part in text.split("|")]
    parts = [part for part in parts if part]
    if not parts:
        return text
    tail = parts[-1]
    slash_parts = [clean_text(part) for part in re.split(r"\s*/\s*", tail)]
    slash_parts = [part for part in slash_parts if part]
    if len(slash_parts) >= 2:
        return " / ".join(slash_parts[-2:])
    if len(parts) >= 2:
        parent = parts[-2]
        broad_parents = {"diagnosis", "all diagnosis"}
        if parent.lower() not in broad_parents and parent.lower() not in tail.lower():
            return f"{parent} / {tail}"
    return tail


def format_semantic_condition(row: pd.Series) -> str:
    diagnosis = compact_diagnosis_string(row.get("diagnosisstring", ""))
    icd = clean_text(row.get("icd9code", ""))
    if diagnosis and icd:
        return f"{diagnosis} [ICD: {icd}]"
    if diagnosis:
        return diagnosis
    if icd:
        return f"ICD {icd}"
    return ""


class DiagnosisSemanticMapper:
    """Maps eICU patientunitstayid to compact diagnosis text with ICD codes."""

    USECOLS = [
        "diagnosisid",
        "patientunitstayid",
        "diagnosisoffset",
        "diagnosisstring",
        "icd9code",
        "diagnosispriority",
    ]
    PRIORITY_RANK = {"Primary": 0, "Major": 1, "Other": 2}

    def __init__(self, conditions_by_stay: dict[str, list[str]]):
        self.conditions_by_stay = conditions_by_stay

    @classmethod
    def from_eicu_root(cls, root: Path, visit_ids: Iterable[str]) -> "DiagnosisSemanticMapper":
        diagnosis_path = root / "diagnosis.csv.gz"
        visit_id_set = {str(visit_id) for visit_id in visit_ids if str(visit_id)}
        if not visit_id_set:
            return cls({})
        if not diagnosis_path.exists():
            raise FileNotFoundError(f"Cannot build semantic conditions; missing {diagnosis_path}")

        matched_chunks: list[pd.DataFrame] = []
        for chunk in pd.read_csv(
            diagnosis_path,
            usecols=cls.USECOLS,
            dtype=str,
            chunksize=200_000,
        ):
            stay_ids = chunk["patientunitstayid"].astype(str)
            sub = chunk.loc[stay_ids.isin(visit_id_set)].copy()
            if len(sub):
                matched_chunks.append(sub)
        if not matched_chunks:
            return cls({})

        df = pd.concat(matched_chunks, ignore_index=True)
        df["diagnosisoffset_num"] = pd.to_numeric(df["diagnosisoffset"], errors="coerce")
        df["priority_rank"] = df["diagnosispriority"].map(cls.PRIORITY_RANK).fillna(9)
        df["diagnosisid_num"] = pd.to_numeric(df["diagnosisid"], errors="coerce")
        df = df.sort_values(
            ["patientunitstayid", "diagnosisoffset_num", "priority_rank", "diagnosisid_num"],
            na_position="last",
        )

        conditions_by_stay: dict[str, list[str]] = {}
        for stay_id, group in df.groupby("patientunitstayid", sort=False):
            conditions: list[str] = []
            seen: set[str] = set()
            for _, row in group.iterrows():
                condition = format_semantic_condition(row)
                key = condition.lower()
                if condition and key not in seen:
                    seen.add(key)
                    conditions.append(condition)
            conditions_by_stay[str(stay_id)] = conditions
        return cls(conditions_by_stay)

    def get(self, visit_id: Any) -> list[str]:
        return self.conditions_by_stay.get(str(visit_id), [])


def tensor_to_ids(value: Any) -> list[int]:
    if isinstance(value, torch.Tensor):
        flat = value.detach().cpu().view(-1).tolist()
    elif isinstance(value, np.ndarray):
        flat = value.reshape(-1).tolist()
    elif isinstance(value, (list, tuple)):
        flat = list(value)
    else:
        flat = [value]
    return [int(x) for x in flat if int(x) != 0]


class PromptBuilder:
    def __init__(
        self,
        sample_dataset,
        representation: str,
        max_items_per_field: int,
        prompt_style: str,
        diagnosis_mapper: DiagnosisSemanticMapper | None = None,
    ):
        self.representation = representation
        self.max_items_per_field = max_items_per_field
        self.prompt_style = prompt_style
        self.diagnosis_mapper = diagnosis_mapper
        self.inv_vocabs: dict[str, dict[int, str]] = {}
        for key, processor in sample_dataset.input_processors.items():
            self.inv_vocabs[key] = {int(idx): str(token) for token, idx in processor.code_vocab.items()}

    def format_field(self, sample: dict[str, Any], key: str, prefix: str) -> str:
        values = self.field_values(sample, key, prefix)
        if not values:
            return "none"
        if self.representation == "ids":
            return " ".join(values)
        return " ; ".join(values)

    def field_values(self, sample: dict[str, Any], key: str, prefix: str) -> list[str]:
        ids = tensor_to_ids(sample[key])
        if self.max_items_per_field > 0:
            ids = ids[: self.max_items_per_field]
        if not ids:
            return []
        if self.representation == "ids":
            return [f"{prefix}{idx}" for idx in ids]
        tokens = [self.inv_vocabs[key].get(idx, "<unk>") for idx in ids]
        if self.representation in {"compact", "semantic_compact"}:
            tokens = [compact_token(token) for token in tokens]
        return tokens

    def format_conditions(self, sample: dict[str, Any]) -> str:
        values = self.condition_values(sample)
        if not values:
            return "none"
        if self.representation == "ids":
            return " ".join(values)
        return " ; ".join(values)

    def condition_values(self, sample: dict[str, Any]) -> list[str]:
        if self.representation == "semantic_compact" and self.diagnosis_mapper is not None:
            conditions = self.diagnosis_mapper.get(sample.get("visit_id", ""))
            if self.max_items_per_field > 0:
                conditions = conditions[: self.max_items_per_field]
            if conditions:
                return conditions
        return self.field_values(sample, "conditions", "c")

    def evidence_candidates(self, sample: dict[str, Any]) -> list[dict[str, str]]:
        groups = [
            ("C", "condition", self.condition_values(sample)),
            ("P", "procedure_or_exam", self.field_values(sample, "procedures", "p")),
            ("D", "drug", self.field_values(sample, "drugs", "d")),
        ]
        candidates: list[dict[str, str]] = []
        for prefix, field, values in groups:
            for idx, value in enumerate(values, start=1):
                candidates.append(
                    {
                        "id": f"{prefix}{idx}",
                        "field": field,
                        "text": value,
                    }
                )
        return candidates

    def build_evidence_selection_prompt(
        self,
        sample: dict[str, Any],
        task_description: str,
        label_instruction: str,
        max_evidence_items: int,
    ) -> tuple[str, list[dict[str, str]]]:
        candidates = self.evidence_candidates(sample)
        lines = [f"{item['id']} [{item['field']}]: {item['text']}" for item in candidates]
        if not lines:
            lines = ["None"]
        prompt = (
            "You are selecting a compact evidence bottleneck from a structured ICU EHR.\n"
            f"Task: {task_description}. {label_instruction}\n"
            f"Select 1 to {max_evidence_items} item IDs that are most useful for the prediction.\n"
            "Use only IDs shown below. Output only IDs separated by spaces, then stop.\n"
            "Do not explain. Do not write sentences. Do not output a label here.\n"
            "Valid output example: C1 D3 P2\n"
            "Patient record items:\n"
            + "\n".join(lines)
            + "\nEvidence IDs:"
        )
        return prompt, candidates

    def build_prompt(self, sample: dict[str, Any], task_description: str, label_instruction: str) -> str:
        conditions = self.format_conditions(sample)
        procedures = self.format_field(sample, "procedures", "p")
        drugs = self.format_field(sample, "drugs", "d")
        if self.prompt_style == "cpllm_readmission":
            return (
                "Your task is to predict whether a patient is likely to experience readmission based on "
                "provided diagnosis, procedures, and drugs information. Analyze the data to assess the "
                "likelihood of readmission, considering relevant factors and patterns in the diagnosis, "
                "procedures, and drugs data.\n"
                "Each description is separated by a semicolon.\n\n"
                "**Patient Diagnosis Descriptions:**\n\n"
                f"{conditions}\n\n"
                "**Patient Drugs Descriptions:**\n\n"
                f"{drugs}\n\n"
                "**Patient Procedures Descriptions:**\n\n"
                f"{procedures}\n\n"
            )
        if self.prompt_style == "cpllm_binary":
            return (
                f"Your task is to perform {task_description} based on provided diagnosis, "
                "procedures, and drugs information. Analyze the clinical descriptions and predict "
                "the binary outcome.\n"
                "Each description is separated by a semicolon.\n\n"
                "**Patient Diagnosis Descriptions:**\n\n"
                f"{conditions}\n\n"
                "**Patient Drugs Descriptions:**\n\n"
                f"{drugs}\n\n"
                "**Patient Procedures Descriptions:**\n\n"
                f"{procedures}\n\n"
            )
        if self.prompt_style == "cpllm_los":
            return (
                "Your task is to predict the ICU length-of-stay category based on provided diagnosis, "
                "procedures, and drugs information. Analyze the clinical descriptions and choose one "
                "category from 0 to 9.\n"
                "Each description is separated by a semicolon.\n\n"
                "**Patient Diagnosis Descriptions:**\n\n"
                f"{conditions}\n\n"
                "**Patient Drugs Descriptions:**\n\n"
                f"{drugs}\n\n"
                "**Patient Procedures Descriptions:**\n\n"
                f"{procedures}\n\n"
            )
        return (
            "You are given structured ICU EHR sequences.\n"
            f"Task: {task_description}. {label_instruction}\n"
            f"Conditions: {conditions}\n"
            f"Physical exams: {procedures}\n"
            f"Drugs: {drugs}\n"
            "Answer: "
        )

    @staticmethod
    def get_label(sample: dict[str, Any], target_col: str) -> int:
        value = sample[target_col]
        if isinstance(value, torch.Tensor):
            return int(float(value.detach().cpu().view(-1)[0]))
        if isinstance(value, np.ndarray):
            return int(float(value.reshape(-1)[0]))
        if isinstance(value, (list, tuple)):
            return int(float(value[0]))
        return int(float(value))


class SequencePromptDataset(Dataset):
    def __init__(
        self,
        sample_dataset,
        indices: Iterable[int],
        builder: PromptBuilder,
        task_description: str,
        label_instruction: str,
        target_col: str,
        max_samples: int | None = None,
        sample_order: str = "dataset",
        evidence_max_items: int = 8,
    ):
        indices = list(indices)
        self.rows: list[dict[str, Any]] = []
        if max_samples == 0:
            return
        if max_samples is not None and sample_order == "dataset":
            indices = indices[:max_samples]
        for idx in indices:
            sample = sample_dataset[idx]
            evidence_prompt, evidence_candidates = builder.build_evidence_selection_prompt(
                sample,
                task_description,
                label_instruction,
                evidence_max_items,
            )
            self.rows.append(
                {
                    "row_idx": len(self.rows),
                    "prompt": builder.build_prompt(sample, task_description, label_instruction),
                    "evidence_prompt": evidence_prompt,
                    "evidence_candidates": evidence_candidates,
                    "label": builder.get_label(sample, target_col),
                    "visit_id": str(sample.get("visit_id", "")),
                    "patient_id": str(sample.get("patient_id", "")),
                }
            )
        if sample_order == "prompt_length_desc":
            self.rows.sort(key=lambda row: len(row["prompt"]), reverse=True)
            if max_samples is not None:
                self.rows = self.rows[:max_samples]
            for row_idx, row in enumerate(self.rows):
                row["row_idx"] = row_idx

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


def positive_label_rate(dataset: SequencePromptDataset) -> float:
    labels = [int(row["label"]) for row in dataset.rows]
    if not labels:
        raise RuntimeError("Cannot estimate positive label prior from an empty training dataset.")
    positives = sum(labels)
    return float(positives / len(labels))


def class_label_prior(dataset: SequencePromptDataset, num_labels: int) -> np.ndarray:
    labels = np.asarray([int(row["label"]) for row in dataset.rows], dtype=int)
    if len(labels) == 0:
        raise RuntimeError("Cannot estimate class prior from an empty training dataset.")
    counts = np.bincount(labels, minlength=num_labels).astype(float)[:num_labels]
    # Tiny smoothing avoids -inf bias if a smoke subset misses a class.
    counts += 1e-6
    return counts / counts.sum()


def evidence_item_key(item: dict[str, str]) -> str:
    field = " ".join(str(item.get("field", "")).strip().lower().split())
    text = " ".join(str(item.get("text", "")).strip().lower().split())
    return f"{field}\t{text}"


def unique_evidence_items(row: dict[str, Any]) -> list[tuple[str, dict[str, str]]]:
    seen: set[str] = set()
    pairs: list[tuple[str, dict[str, str]]] = []
    for item in row.get("evidence_candidates", []):
        key = evidence_item_key(item)
        if not key or key in seen:
            continue
        seen.add(key)
        pairs.append((key, item))
    return pairs


def fit_item_logodds_teacher(
    train_ds: SequencePromptDataset,
    num_labels: int,
    alpha: float,
) -> dict[str, Any]:
    class_counts = np.zeros(num_labels, dtype=np.float64)
    item_counts: dict[str, np.ndarray] = {}
    item_examples: dict[str, dict[str, str]] = {}
    total_seen: dict[str, int] = {}
    for row in train_ds.rows:
        label = int(row["label"])
        class_counts[label] += 1.0
        for key, item in unique_evidence_items(row):
            if key not in item_counts:
                item_counts[key] = np.zeros(num_labels, dtype=np.float64)
                item_examples[key] = item
                total_seen[key] = 0
            item_counts[key][label] += 1.0
            total_seen[key] += 1
    if np.any(class_counts == 0):
        raise RuntimeError(f"Cannot fit evidence teacher; missing class in train split: {class_counts.tolist()}")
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
        "scores": scores,
        "intercept": np.zeros(num_labels, dtype=np.float64),
        "item_examples": item_examples,
        "total_seen": total_seen,
    }


def build_item_sparse_matrix(
    dataset: SequencePromptDataset,
) -> tuple[csr_matrix, np.ndarray, dict[str, int], dict[str, dict[str, str]], dict[str, int]]:
    item_to_col: dict[str, int] = {}
    item_examples: dict[str, dict[str, str]] = {}
    total_seen: dict[str, int] = {}
    labels: list[int] = []
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    for row in dataset.rows:
        labels.append(int(row["label"]))
        row_cols: list[int] = []
        for key, item in unique_evidence_items(row):
            col = item_to_col.get(key)
            if col is None:
                col = len(item_to_col)
                item_to_col[key] = col
                item_examples[key] = item
                total_seen[key] = 0
            total_seen[key] += 1
            row_cols.append(col)
        if row_cols:
            for col in sorted(set(row_cols)):
                indices.append(col)
                data.append(1.0)
        indptr.append(len(indices))
    x = csr_matrix(
        (np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(len(labels), len(item_to_col)),
        dtype=np.float32,
    )
    y = np.asarray(labels, dtype=np.int64)
    return x, y, item_to_col, item_examples, total_seen


def fit_item_logistic_teacher(
    train_ds: SequencePromptDataset,
    num_labels: int,
    penalty: str,
    c_value: float,
    max_iter: int,
    seed: int,
) -> dict[str, Any]:
    x, y, item_to_col, item_examples, total_seen = build_item_sparse_matrix(train_ds)
    if x.shape[1] == 0:
        raise RuntimeError("Cannot fit logistic evidence teacher; no evidence items were found.")
    class_counts = np.bincount(y, minlength=num_labels).astype(np.float64)[:num_labels]
    if np.any(class_counts == 0):
        raise RuntimeError(f"Cannot fit logistic evidence teacher; missing class in train split: {class_counts.tolist()}")
    model = LogisticRegression(
        penalty=penalty,
        C=float(c_value),
        solver="saga",
        max_iter=int(max_iter),
        class_weight="balanced",
        random_state=int(seed),
        n_jobs=1,
    )
    model.fit(x, y)
    coef = np.asarray(model.coef_, dtype=np.float64)
    if num_labels == 2 and coef.shape[0] == 1:
        class_coef = np.vstack([-coef[0], coef[0]])
        intercept = np.asarray([-model.intercept_[0], model.intercept_[0]], dtype=np.float64)
    else:
        class_coef = coef
        intercept = np.asarray(getattr(model, "intercept_", np.zeros(class_coef.shape[0])), dtype=np.float64)
    scores: dict[str, np.ndarray] = {}
    for key, col in item_to_col.items():
        if col < class_coef.shape[1]:
            scores[key] = class_coef[:, col].astype(np.float64)
    nonzero_items = int(sum(np.max(np.abs(score)) > 0.0 for score in scores.values()))
    return {
        "class_counts": class_counts,
        "scores": scores,
        "intercept": intercept,
        "item_examples": item_examples,
        "total_seen": total_seen,
        "feature_count": int(x.shape[1]),
        "sample_count": int(x.shape[0]),
        "nonzero_items": nonzero_items,
        "logistic_penalty": penalty,
        "logistic_c": float(c_value),
        "logistic_max_iter": int(max_iter),
        "logistic_n_iter": [int(v) for v in np.ravel(getattr(model, "n_iter_", []))],
        "train_accuracy": float(model.score(x, y)),
    }


class DeepSetEvidenceModel(torch.nn.Module):
    def __init__(self, num_items: int, num_labels: int, embedding_dim: int, hidden_dim: int):
        super().__init__()
        self.pad_idx = int(num_items)
        self.embedding = torch.nn.Embedding(num_items + 1, embedding_dim, padding_idx=self.pad_idx)
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, item_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(item_ids)
        mask_f = mask.unsqueeze(-1).to(dtype=emb.dtype)
        pooled = (emb * mask_f).sum(dim=1)
        denom = torch.clamp(mask_f.sum(dim=1), min=1.0).sqrt()
        pooled = pooled / denom
        return self.classifier(pooled)

    def standalone_item_logits(self) -> torch.Tensor:
        emb = self.embedding.weight[:-1]
        return self.classifier(emb)


class AttentionEvidenceModel(torch.nn.Module):
    def __init__(self, num_items: int, num_labels: int, embedding_dim: int, hidden_dim: int):
        super().__init__()
        self.pad_idx = int(num_items)
        self.embedding = torch.nn.Embedding(num_items + 1, embedding_dim, padding_idx=self.pad_idx)
        self.item_proj = torch.nn.Linear(embedding_dim, hidden_dim)
        self.context_proj = torch.nn.Linear(embedding_dim, hidden_dim)
        self.attn_score = torch.nn.Linear(hidden_dim, 1)
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, num_labels),
        )

    def forward(
        self,
        item_ids: torch.Tensor,
        mask: torch.Tensor,
        return_importance: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        emb = self.embedding(item_ids)
        mask_f = mask.unsqueeze(-1).to(dtype=emb.dtype)
        denom = torch.clamp(mask_f.sum(dim=1), min=1.0)
        context = (emb * mask_f).sum(dim=1) / denom
        hidden = torch.tanh(self.item_proj(emb) + self.context_proj(context).unsqueeze(1))
        scores = self.attn_score(hidden).squeeze(-1).masked_fill(~mask, -1e4)
        attn = torch.softmax(scores, dim=1) * mask.to(dtype=emb.dtype)
        attn = attn / torch.clamp(attn.sum(dim=1, keepdim=True), min=1e-6)
        pooled = (emb * attn.unsqueeze(-1)).sum(dim=1)
        logits = self.classifier(pooled)
        if return_importance:
            return logits, attn
        return logits

    def standalone_item_logits(self) -> torch.Tensor:
        device = self.embedding.weight.device
        item_ids = torch.arange(self.pad_idx, dtype=torch.long, device=device).view(-1, 1)
        mask = torch.ones_like(item_ids, dtype=torch.bool)
        logits = self.forward(item_ids, mask)
        if isinstance(logits, tuple):
            return logits[0]
        return logits


class SlotEvidenceModel(torch.nn.Module):
    def __init__(
        self,
        num_items: int,
        num_labels: int,
        embedding_dim: int,
        hidden_dim: int,
        slots: int,
    ):
        super().__init__()
        self.pad_idx = int(num_items)
        self.slots = max(1, int(slots))
        self.embedding = torch.nn.Embedding(num_items + 1, embedding_dim, padding_idx=self.pad_idx)
        self.slot_queries = torch.nn.Parameter(torch.empty(self.slots, embedding_dim))
        self.key_proj = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.value_proj = torch.nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(self.slots * embedding_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, num_labels),
        )
        torch.nn.init.normal_(self.slot_queries, mean=0.0, std=embedding_dim**-0.5)

    def forward(
        self,
        item_ids: torch.Tensor,
        mask: torch.Tensor,
        return_importance: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        emb = self.embedding(item_ids)
        key = self.key_proj(emb)
        value = self.value_proj(emb)
        scores = torch.einsum("sd,bnd->bsn", self.slot_queries, key) / math.sqrt(key.shape[-1])
        scores = scores.masked_fill(~mask.unsqueeze(1), -1e4)
        attn = torch.softmax(scores, dim=-1) * mask.unsqueeze(1).to(dtype=emb.dtype)
        attn = attn / torch.clamp(attn.sum(dim=-1, keepdim=True), min=1e-6)
        slot_context = torch.einsum("bsn,bnd->bsd", attn, value)
        logits = self.classifier(slot_context.reshape(slot_context.shape[0], -1))
        if return_importance:
            importance = attn.max(dim=1).values
            return logits, importance
        return logits

    def standalone_item_logits(self) -> torch.Tensor:
        device = self.embedding.weight.device
        item_ids = torch.arange(self.pad_idx, dtype=torch.long, device=device).view(-1, 1)
        mask = torch.ones_like(item_ids, dtype=torch.bool)
        logits = self.forward(item_ids, mask)
        if isinstance(logits, tuple):
            return logits[0]
        return logits


def pad_item_batches(
    row_cols: list[np.ndarray],
    batch_indices: np.ndarray,
    pad_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(1, max(len(row_cols[int(i)]) for i in batch_indices))
    item_ids = torch.full((len(batch_indices), max_len), int(pad_idx), dtype=torch.long)
    mask = torch.zeros((len(batch_indices), max_len), dtype=torch.bool)
    for row_pos, row_idx in enumerate(batch_indices):
        cols = row_cols[int(row_idx)]
        if len(cols) == 0:
            continue
        values = torch.as_tensor(cols, dtype=torch.long)
        item_ids[row_pos, : len(cols)] = values
        mask[row_pos, : len(cols)] = True
    return item_ids, mask


def resolve_teacher_torch_device(device_name: str) -> torch.device:
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--supervised-evidence-deepset-device cuda requested but CUDA is unavailable.")
        return torch.device("cuda")
    if device_name == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def fit_item_deepset_teacher(
    train_ds: SequencePromptDataset,
    num_labels: int,
    embedding_dim: int,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    device_name: str,
) -> dict[str, Any]:
    x, y, item_to_col, item_examples, total_seen = build_item_sparse_matrix(train_ds)
    if x.shape[1] == 0:
        raise RuntimeError("Cannot fit DeepSets evidence teacher; no evidence items were found.")
    class_counts = np.bincount(y, minlength=num_labels).astype(np.float64)[:num_labels]
    if np.any(class_counts == 0):
        raise RuntimeError(f"Cannot fit DeepSets evidence teacher; missing class in train split: {class_counts.tolist()}")
    row_cols = [
        x.indices[x.indptr[row_idx] : x.indptr[row_idx + 1]].astype(np.int64)
        for row_idx in range(x.shape[0])
    ]
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    device = resolve_teacher_torch_device(device_name)
    model = DeepSetEvidenceModel(
        num_items=int(x.shape[1]),
        num_labels=num_labels,
        embedding_dim=int(embedding_dim),
        hidden_dim=int(hidden_dim),
    ).to(device)
    class_weights = class_counts.sum() / (num_labels * np.clip(class_counts, 1.0, None))
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    labels_tensor = torch.as_tensor(y, dtype=torch.long, device=device)
    indices_all = np.arange(x.shape[0])
    losses: list[float] = []
    epochs = max(1, int(epochs))
    batch_size = max(1, int(batch_size))
    model.train()
    for _ in range(epochs):
        rng.shuffle(indices_all)
        epoch_losses: list[float] = []
        for start in range(0, len(indices_all), batch_size):
            batch_idx = indices_all[start : start + batch_size]
            item_ids, mask = pad_item_batches(row_cols, batch_idx, model.pad_idx)
            item_ids = item_ids.to(device)
            mask = mask.to(device)
            labels = labels_tensor[torch.as_tensor(batch_idx, dtype=torch.long, device=device)]
            optimizer.zero_grad(set_to_none=True)
            logits = model(item_ids, mask)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(epoch_losses)) if epoch_losses else math.nan)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, len(indices_all), batch_size):
            batch_idx = indices_all[start : start + batch_size]
            item_ids, mask = pad_item_batches(row_cols, batch_idx, model.pad_idx)
            logits = model(item_ids.to(device), mask.to(device))
            pred = torch.argmax(logits, dim=-1).cpu().numpy()
            labels = y[batch_idx]
            correct += int((pred == labels).sum())
            total += int(len(labels))
        item_logits = model.standalone_item_logits().detach().cpu().numpy().astype(np.float64)
    if num_labels == 2 and item_logits.shape[1] == 2:
        margin = item_logits[:, 1] - item_logits[:, 0]
        item_logits = np.stack([-0.5 * margin, 0.5 * margin], axis=1)
    else:
        item_logits = item_logits - item_logits.mean(axis=1, keepdims=True)
    scores: dict[str, np.ndarray] = {}
    for key, col in item_to_col.items():
        scores[key] = item_logits[col]
    nonzero_items = int(sum(np.max(np.abs(score)) > 0.0 for score in scores.values()))
    return {
        "class_counts": class_counts,
        "scores": scores,
        "intercept": np.zeros(num_labels, dtype=np.float64),
        "item_examples": item_examples,
        "total_seen": total_seen,
        "feature_count": int(x.shape[1]),
        "sample_count": int(x.shape[0]),
        "nonzero_items": nonzero_items,
        "deepset_epochs": epochs,
        "deepset_batch_size": batch_size,
        "deepset_embedding_dim": int(embedding_dim),
        "deepset_hidden_dim": int(hidden_dim),
        "deepset_lr": float(lr),
        "deepset_weight_decay": float(weight_decay),
        "deepset_device": str(device),
        "deepset_epoch_losses": losses,
        "train_accuracy": float(correct / max(1, total)),
    }


def normalize_item_logits(item_logits: np.ndarray, num_labels: int) -> np.ndarray:
    item_logits = np.asarray(item_logits, dtype=np.float64)
    if num_labels == 2 and item_logits.ndim == 2 and item_logits.shape[1] == 2:
        margin = item_logits[:, 1] - item_logits[:, 0]
        return np.stack([-0.5 * margin, 0.5 * margin], axis=1)
    return item_logits - item_logits.mean(axis=1, keepdims=True)


def fit_item_contextual_selector_teacher(
    train_ds: SequencePromptDataset,
    num_labels: int,
    selector_type: str,
    embedding_dim: int,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    slots: int,
    seed: int,
    device_name: str,
) -> dict[str, Any]:
    x, y, item_to_col, item_examples, total_seen = build_item_sparse_matrix(train_ds)
    if x.shape[1] == 0:
        raise RuntimeError(f"Cannot fit {selector_type} evidence teacher; no evidence items were found.")
    class_counts = np.bincount(y, minlength=num_labels).astype(np.float64)[:num_labels]
    if np.any(class_counts == 0):
        raise RuntimeError(
            f"Cannot fit {selector_type} evidence teacher; missing class in train split: {class_counts.tolist()}"
        )
    row_cols = [
        x.indices[x.indptr[row_idx] : x.indptr[row_idx + 1]].astype(np.int64)
        for row_idx in range(x.shape[0])
    ]
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    device = resolve_teacher_torch_device(device_name)
    if selector_type == "attn_mlp":
        model: torch.nn.Module = AttentionEvidenceModel(
            num_items=int(x.shape[1]),
            num_labels=num_labels,
            embedding_dim=int(embedding_dim),
            hidden_dim=int(hidden_dim),
        )
    elif selector_type == "slot_mlp":
        model = SlotEvidenceModel(
            num_items=int(x.shape[1]),
            num_labels=num_labels,
            embedding_dim=int(embedding_dim),
            hidden_dim=int(hidden_dim),
            slots=int(slots),
        )
    else:
        raise ValueError(f"Unsupported contextual selector type: {selector_type}")
    model = model.to(device)
    class_weights = class_counts.sum() / (num_labels * np.clip(class_counts, 1.0, None))
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    labels_tensor = torch.as_tensor(y, dtype=torch.long, device=device)
    indices_all = np.arange(x.shape[0])
    losses: list[float] = []
    epochs = max(1, int(epochs))
    batch_size = max(1, int(batch_size))
    model.train()
    for _ in range(epochs):
        rng.shuffle(indices_all)
        epoch_losses: list[float] = []
        for start in range(0, len(indices_all), batch_size):
            batch_idx = indices_all[start : start + batch_size]
            item_ids, mask = pad_item_batches(row_cols, batch_idx, getattr(model, "pad_idx"))
            item_ids = item_ids.to(device)
            mask = mask.to(device)
            labels = labels_tensor[torch.as_tensor(batch_idx, dtype=torch.long, device=device)]
            optimizer.zero_grad(set_to_none=True)
            logits = model(item_ids, mask)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu()))
        losses.append(float(np.mean(epoch_losses)) if epoch_losses else math.nan)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, len(indices_all), batch_size):
            batch_idx = indices_all[start : start + batch_size]
            item_ids, mask = pad_item_batches(row_cols, batch_idx, getattr(model, "pad_idx"))
            logits = model(item_ids.to(device), mask.to(device))
            pred = torch.argmax(logits, dim=-1).cpu().numpy()
            labels = y[batch_idx]
            correct += int((pred == labels).sum())
            total += int(len(labels))
        item_logits = model.standalone_item_logits().detach().cpu().numpy().astype(np.float64)
    item_logits = normalize_item_logits(item_logits, num_labels)
    scores: dict[str, np.ndarray] = {}
    for key, col in item_to_col.items():
        scores[key] = item_logits[col]
    nonzero_items = int(sum(np.max(np.abs(score)) > 0.0 for score in scores.values()))
    return {
        "class_counts": class_counts,
        "scores": scores,
        "intercept": np.zeros(num_labels, dtype=np.float64),
        "item_examples": item_examples,
        "total_seen": total_seen,
        "item_to_col": item_to_col,
        "selection_model": model,
        "selector_type": selector_type,
        "feature_count": int(x.shape[1]),
        "sample_count": int(x.shape[0]),
        "nonzero_items": nonzero_items,
        "selector_epochs": epochs,
        "selector_batch_size": batch_size,
        "selector_embedding_dim": int(embedding_dim),
        "selector_hidden_dim": int(hidden_dim),
        "selector_slots": int(slots) if selector_type == "slot_mlp" else 0,
        "selector_lr": float(lr),
        "selector_weight_decay": float(weight_decay),
        "selector_device": str(device),
        "selector_epoch_losses": losses,
        "train_accuracy": float(correct / max(1, total)),
    }


def fit_supervised_evidence_teacher(
    train_ds: SequencePromptDataset,
    num_labels: int,
    teacher_type: str,
    alpha: float,
    logistic_c: float,
    logistic_max_iter: int,
    deepset_epochs: int,
    deepset_batch_size: int,
    deepset_embedding_dim: int,
    deepset_hidden_dim: int,
    deepset_lr: float,
    deepset_weight_decay: float,
    selector_slots: int,
    seed: int,
    deepset_device: str,
) -> dict[str, Any]:
    if teacher_type == "logodds":
        teacher = fit_item_logodds_teacher(train_ds, num_labels, alpha)
    elif teacher_type == "l1_logistic":
        teacher = fit_item_logistic_teacher(
            train_ds,
            num_labels,
            penalty="l1",
            c_value=logistic_c,
            max_iter=logistic_max_iter,
            seed=seed,
        )
    elif teacher_type == "l2_logistic":
        teacher = fit_item_logistic_teacher(
            train_ds,
            num_labels,
            penalty="l2",
            c_value=logistic_c,
            max_iter=logistic_max_iter,
            seed=seed,
        )
    elif teacher_type == "deepset_mlp":
        teacher = fit_item_deepset_teacher(
            train_ds,
            num_labels,
            embedding_dim=deepset_embedding_dim,
            hidden_dim=deepset_hidden_dim,
            epochs=deepset_epochs,
            batch_size=deepset_batch_size,
            lr=deepset_lr,
            weight_decay=deepset_weight_decay,
            seed=seed,
            device_name=deepset_device,
        )
    elif teacher_type in {"attn_mlp", "slot_mlp"}:
        teacher = fit_item_contextual_selector_teacher(
            train_ds,
            num_labels,
            selector_type=teacher_type,
            embedding_dim=deepset_embedding_dim,
            hidden_dim=deepset_hidden_dim,
            epochs=deepset_epochs,
            batch_size=deepset_batch_size,
            lr=deepset_lr,
            weight_decay=deepset_weight_decay,
            slots=selector_slots,
            seed=seed,
            device_name=deepset_device,
        )
    else:
        raise ValueError(f"Unsupported supervised evidence teacher: {teacher_type}")
    teacher["teacher_type"] = teacher_type
    return teacher


def neural_teacher_row_pairs(
    row: dict[str, Any],
    teacher: dict[str, Any],
    min_count: int,
    scope: str = "all",
) -> list[tuple[str, dict[str, str], int]]:
    if "selection_model" not in teacher:
        return []
    if scope == "selected":
        allowed_keys = {evidence_item_key(item) for item in row.get("teacher_evidence", [])}
    elif scope == "all":
        allowed_keys = None
    else:
        raise ValueError(f"Unsupported teacher logit scope: {scope}")
    item_to_col = teacher.get("item_to_col", {})
    total_seen = teacher.get("total_seen", {})
    pairs: list[tuple[str, dict[str, str], int]] = []
    seen: set[str] = set()
    for key, item in unique_evidence_items(row):
        if key in seen:
            continue
        seen.add(key)
        if allowed_keys is not None and key not in allowed_keys:
            continue
        if int(total_seen.get(key, 0)) < min_count:
            continue
        col = item_to_col.get(key)
        if col is None:
            continue
        pairs.append((key, item, int(col)))
    return pairs


def center_teacher_logits(logits: np.ndarray, num_labels: int) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (num_labels,):
        return np.zeros(num_labels, dtype=np.float64)
    if num_labels == 2:
        margin = float(logits[1] - logits[0])
        return np.asarray([-0.5 * margin, 0.5 * margin], dtype=np.float64)
    return logits - float(np.mean(logits))


def neural_teacher_logits_for_row(
    row: dict[str, Any],
    teacher: dict[str, Any],
    num_labels: int,
    min_count: int,
    scope: str,
) -> list[float]:
    pairs = neural_teacher_row_pairs(row, teacher, min_count, scope)
    if not pairs:
        return [0.0 for _ in range(num_labels)]
    cols = [col for _, _, col in pairs]
    model = teacher["selection_model"]
    device = next(model.parameters()).device
    item_ids = torch.as_tensor([cols], dtype=torch.long, device=device)
    mask = torch.ones_like(item_ids, dtype=torch.bool, device=device)
    model.eval()
    with torch.no_grad():
        logits = model(item_ids, mask)
    if isinstance(logits, tuple):
        logits = logits[0]
    centered = center_teacher_logits(logits[0].detach().cpu().numpy(), num_labels)
    return [float(value) for value in centered.tolist()]


def neural_teacher_evidence_scores(
    row: dict[str, Any],
    teacher: dict[str, Any],
    min_count: int,
) -> list[dict[str, Any]]:
    pairs = neural_teacher_row_pairs(row, teacher, min_count, "all")
    if not pairs:
        return []
    cols = [col for _, _, col in pairs]
    model = teacher["selection_model"]
    device = next(model.parameters()).device
    item_ids = torch.as_tensor([cols], dtype=torch.long, device=device)
    mask = torch.ones_like(item_ids, dtype=torch.bool, device=device)
    model.eval()
    with torch.no_grad():
        _, importance = model(item_ids, mask, return_importance=True)
    importance_values = importance[0].detach().cpu().numpy().astype(float)
    total_seen = teacher.get("total_seen", {})
    selected: list[dict[str, Any]] = []
    for (key, item, _), score in zip(pairs, importance_values):
        selected.append(
            {
                "id": item.get("id", ""),
                "field": item.get("field", ""),
                "text": item.get("text", ""),
                "train_count": int(total_seen.get(key, 0)),
                "signal_strength": float(score),
                "selector": str(teacher.get("selector_type", teacher.get("teacher_type", ""))),
            }
        )
    selected.sort(key=lambda item: (item["signal_strength"], item["train_count"]), reverse=True)
    return selected


def pad_col_rows(
    row_cols: list[list[int]],
    pad_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(1, max((len(cols) for cols in row_cols), default=0))
    item_ids = torch.full((len(row_cols), max_len), int(pad_idx), dtype=torch.long)
    mask = torch.zeros((len(row_cols), max_len), dtype=torch.bool)
    for row_idx, cols in enumerate(row_cols):
        if not cols:
            continue
        values = torch.as_tensor(cols, dtype=torch.long)
        item_ids[row_idx, : len(cols)] = values
        mask[row_idx, : len(cols)] = True
    return item_ids, mask


def batched_model_logits_for_cols(
    model: torch.nn.Module,
    row_cols: list[list[int]],
    num_labels: int,
    batch_size: int,
) -> list[list[float]]:
    if not row_cols:
        return []
    pad_idx = int(getattr(model, "pad_idx"))
    device = next(model.parameters()).device
    out: list[list[float] | None] = [None] * len(row_cols)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(row_cols), batch_size):
            batch_cols = row_cols[start : start + batch_size]
            active_positions = [idx for idx, cols in enumerate(batch_cols) if cols]
            if not active_positions:
                for rel_idx in range(len(batch_cols)):
                    out[start + rel_idx] = [0.0 for _ in range(num_labels)]
                continue
            active_cols = [batch_cols[idx] for idx in active_positions]
            item_ids, mask = pad_col_rows(active_cols, pad_idx)
            logits = model(item_ids.to(device), mask.to(device))
            if isinstance(logits, tuple):
                logits = logits[0]
            logits_np = logits.detach().cpu().numpy()
            for active_idx, logit_row in zip(active_positions, logits_np):
                centered = center_teacher_logits(logit_row, num_labels)
                out[start + active_idx] = [float(value) for value in centered.tolist()]
            for rel_idx, cols in enumerate(batch_cols):
                if not cols:
                    out[start + rel_idx] = [0.0 for _ in range(num_labels)]
    return [values if values is not None else [0.0 for _ in range(num_labels)] for values in out]


def precompute_neural_teacher_rows(
    dataset: SequencePromptDataset,
    teacher: dict[str, Any],
    num_labels: int,
    min_count: int,
    top_k: int,
    teacher_logit_scope: str,
    batch_size: int,
    split: str,
) -> tuple[list[list[dict[str, Any]]], list[list[float]]]:
    rows = dataset.rows
    pairs_by_row = [neural_teacher_row_pairs(row, teacher, min_count, "all") for row in rows]
    col_rows = [[col for _, _, col in pairs] for pairs in pairs_by_row]
    selected_by_row: list[list[dict[str, Any]]] = [[] for _ in rows]
    all_logits_by_row: list[list[float] | None] = [None for _ in rows]
    pad_idx = int(getattr(teacher["selection_model"], "pad_idx"))
    model = teacher["selection_model"]
    device = next(model.parameters()).device
    batch_size = max(1, int(batch_size))
    model.eval()
    if is_rank_zero():
        print(
            f"[supervised_evidence:{split}] batched_selector_rows={len(rows)} "
            f"batch_size={batch_size}",
            flush=True,
        )
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            batch_pairs = pairs_by_row[start : start + batch_size]
            batch_cols = col_rows[start : start + batch_size]
            active_positions = [idx for idx, cols in enumerate(batch_cols) if cols]
            if not active_positions:
                for rel_idx in range(len(batch_cols)):
                    all_logits_by_row[start + rel_idx] = [0.0 for _ in range(num_labels)]
                continue
            active_cols = [batch_cols[idx] for idx in active_positions]
            item_ids, mask = pad_col_rows(active_cols, pad_idx)
            logits, importance = model(
                item_ids.to(device),
                mask.to(device),
                return_importance=True,
            )
            logits_np = logits.detach().cpu().numpy()
            importance_np = importance.detach().cpu().numpy()
            for local_pos, logit_row, importance_row in zip(active_positions, logits_np, importance_np):
                global_idx = start + local_pos
                pairs = batch_pairs[local_pos]
                all_logits_by_row[global_idx] = [
                    float(value)
                    for value in center_teacher_logits(logit_row, num_labels).tolist()
                ]
                selected: list[dict[str, Any]] = []
                for (key, item, _), score in zip(pairs, importance_row[: len(pairs)]):
                    selected.append(
                        {
                            "id": item.get("id", ""),
                            "field": item.get("field", ""),
                            "text": item.get("text", ""),
                            "train_count": int(teacher.get("total_seen", {}).get(key, 0)),
                            "signal_strength": float(score),
                            "selector": str(teacher.get("selector_type", teacher.get("teacher_type", ""))),
                        }
                    )
                selected.sort(key=lambda item: (item["signal_strength"], item["train_count"]), reverse=True)
                selected_by_row[global_idx] = selected[: max(0, top_k)]
            for rel_idx, cols in enumerate(batch_cols):
                if not cols:
                    all_logits_by_row[start + rel_idx] = [0.0 for _ in range(num_labels)]
    if teacher_logit_scope == "all":
        logits_by_row = [
            values if values is not None else [0.0 for _ in range(num_labels)]
            for values in all_logits_by_row
        ]
    elif teacher_logit_scope == "selected":
        item_to_col = teacher.get("item_to_col", {})
        selected_col_rows: list[list[int]] = []
        for selected in selected_by_row:
            selected_cols: list[int] = []
            for item in selected:
                key = evidence_item_key(item)
                col = item_to_col.get(key)
                if col is not None:
                    selected_cols.append(int(col))
            selected_col_rows.append(selected_cols)
        logits_by_row = batched_model_logits_for_cols(model, selected_col_rows, num_labels, batch_size)
    else:
        raise ValueError(f"Unsupported teacher logit scope: {teacher_logit_scope}")
    if is_rank_zero():
        nonempty = sum(1 for selected in selected_by_row if selected)
        print(
            f"[supervised_evidence:{split}] batched_selector_done "
            f"nonempty={nonempty}/{len(rows)}",
            flush=True,
        )
    return selected_by_row, logits_by_row


def teacher_logits_for_row(
    row: dict[str, Any],
    teacher: dict[str, Any],
    num_labels: int,
    min_count: int,
    scope: str,
) -> list[float]:
    if "selection_model" in teacher:
        return neural_teacher_logits_for_row(row, teacher, num_labels, min_count, scope)
    logits = np.asarray(teacher.get("intercept", np.zeros(num_labels, dtype=np.float64)), dtype=np.float64).copy()
    if logits.shape != (num_labels,):
        logits = np.zeros(num_labels, dtype=np.float64)
    if scope == "selected":
        keys = [evidence_item_key(item) for item in row.get("teacher_evidence", [])]
    elif scope == "all":
        keys = [key for key, _ in unique_evidence_items(row)]
    else:
        raise ValueError(f"Unsupported teacher logit scope: {scope}")
    seen: set[str] = set()
    for key in keys:
        if not key or key in seen:
            continue
        seen.add(key)
        if int(teacher["total_seen"].get(key, 0)) < min_count:
            continue
        score = teacher["scores"].get(key)
        if score is None:
            continue
        score_arr = np.asarray(score, dtype=np.float64)
        if score_arr.shape == (num_labels,):
            logits += score_arr
    if num_labels == 2:
        logits = center_teacher_logits(logits, num_labels)
    else:
        logits = center_teacher_logits(logits, num_labels)
    return [float(value) for value in logits.tolist()]


def metrics_from_teacher_logits(
    labels: list[int],
    logits: list[list[float]],
    num_labels: int,
) -> dict[str, Any]:
    if not labels or not logits:
        return {}
    y_true = np.asarray(labels, dtype=int)
    y_logits = np.asarray(logits, dtype=float)
    if y_logits.ndim != 2 or y_logits.shape[1] != num_labels:
        return {
            "error": f"expected teacher logits shape (*, {num_labels}), got {tuple(y_logits.shape)}",
        }
    if num_labels == 2:
        return binary_metrics_from_logits(y_true, y_logits[:, 1] - y_logits[:, 0])
    return multiclass_metrics_from_logits(y_true, y_logits, num_labels)


def select_teacher_evidence(
    row: dict[str, Any],
    teacher: dict[str, Any],
    top_k: int,
    min_count: int,
) -> list[dict[str, Any]]:
    if "selection_model" in teacher:
        return neural_teacher_evidence_scores(row, teacher, min_count)[: max(0, top_k)]
    selected: list[dict[str, Any]] = []
    for key, item in unique_evidence_items(row):
        if int(teacher["total_seen"].get(key, 0)) < min_count:
            continue
        score = teacher["scores"].get(key)
        if score is None:
            continue
        selected.append(
            {
                "id": item.get("id", ""),
                "field": item.get("field", ""),
                "text": item.get("text", ""),
                "train_count": int(teacher["total_seen"].get(key, 0)),
                "signal_strength": float(np.max(np.abs(score))),
            }
        )
    selected.sort(key=lambda item: (item["signal_strength"], item["train_count"]), reverse=True)
    return selected[: max(0, top_k)]


def format_teacher_evidence_lines(evidence: list[dict[str, Any]]) -> str:
    if not evidence:
        return "None"
    return "\n".join(
        f"{idx}. {item['id']} [{item['field']}]: {item['text']}"
        for idx, item in enumerate(evidence, start=1)
    )


def build_evidence_gate_features(
    selected: list[dict[str, Any]],
    teacher_logits: list[float],
    top_k: int,
    num_labels: int,
) -> list[float]:
    signals = np.asarray(
        [float(item.get("signal_strength", 0.0)) for item in selected],
        dtype=np.float64,
    )
    if signals.size:
        mean_signal = float(signals.mean())
        max_signal = float(signals.max())
        std_signal = float(signals.std())
        sum_signal = float(signals.sum())
    else:
        mean_signal = 0.0
        max_signal = 0.0
        std_signal = 0.0
        sum_signal = 0.0
    count = len(selected)
    top_k_safe = max(1, int(top_k))
    field_counts = {"condition": 0, "procedure_or_exam": 0, "drug": 0}
    for item in selected:
        field = str(item.get("field", ""))
        if field in field_counts:
            field_counts[field] += 1
    if count > 0:
        condition_frac = field_counts["condition"] / count
        procedure_frac = field_counts["procedure_or_exam"] / count
        drug_frac = field_counts["drug"] / count
        field_probs = np.asarray(
            [condition_frac, procedure_frac, drug_frac],
            dtype=np.float64,
        )
        nonzero = field_probs[field_probs > 0.0]
        field_diversity = float(-(nonzero * np.log(nonzero)).sum() / math.log(3.0)) if len(nonzero) else 0.0
    else:
        condition_frac = procedure_frac = drug_frac = field_diversity = 0.0
    logits = np.asarray(teacher_logits, dtype=np.float64)
    if logits.shape == (num_labels,):
        if num_labels == 2:
            teacher_margin = float(logits[1] - logits[0])
        else:
            sorted_logits = np.sort(logits)
            teacher_margin = float(sorted_logits[-1] - sorted_logits[-2]) if len(sorted_logits) >= 2 else 0.0
        teacher_norm = float(np.linalg.norm(logits) / math.sqrt(max(1, num_labels)))
    else:
        teacher_margin = 0.0
        teacher_norm = 0.0
    return [
        float(count / top_k_safe),
        mean_signal,
        max_signal,
        std_signal,
        float(sum_signal / top_k_safe),
        float(math.tanh(teacher_margin / 4.0)),
        float(math.tanh(teacher_norm / 4.0)),
        float(condition_frac),
        float(procedure_frac),
        float(drug_frac),
        float(field_diversity),
    ]


def strip_answer_prompt(prompt: str) -> str:
    stripped = prompt.rstrip()
    if stripped.endswith("Answer:"):
        return stripped[: -len("Answer:")].rstrip()
    return stripped


def build_supervised_evidence_prompt(
    row: dict[str, Any],
    mode: str,
    task_description: str,
    label_instruction: str,
) -> str:
    evidence_lines = format_teacher_evidence_lines(row.get("teacher_evidence", []))
    evidence_block = (
        "Teacher-selected evidence:\n"
        f"{evidence_lines}\n"
    )
    if mode == "evidence_only":
        return (
            "You are given a compact evidence bottleneck from a structured ICU EHR.\n"
            f"Task: {task_description}. {label_instruction}\n"
            "Use only the evidence below.\n"
            f"{evidence_block}"
            "Answer: "
        )
    if mode == "select_only":
        return row["prompt"]
    if mode == "prefix":
        return (
            "The following evidence items were automatically selected from the patient's EHR.\n"
            "Use them as a compact hint while also considering the full record.\n"
            f"{evidence_block}\n"
            f"{row['prompt']}"
        )
    if mode == "suffix":
        base_prompt = strip_answer_prompt(row["prompt"])
        return (
            f"{base_prompt}\n\n"
            "The following evidence items were automatically selected from the same EHR.\n"
            f"{evidence_block}"
            "Answer: "
        )
    raise ValueError(f"Unsupported supervised evidence mode: {mode}")


def supervised_evidence_cache_split_path(cache_dir: Path, split: str) -> Path:
    return cache_dir / f"{split}.jsonl"


def supervised_evidence_cache_summary_path(cache_dir: Path) -> Path:
    return cache_dir / "summary.json"


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise RuntimeError(f"Expected JSON object in {path}")
    return data


def supervised_evidence_cache_exists(cache_dir: Path, datasets: dict[str, SequencePromptDataset]) -> bool:
    if not supervised_evidence_cache_summary_path(cache_dir).exists():
        return False
    return all(supervised_evidence_cache_split_path(cache_dir, split).exists() for split in datasets)


def supervised_evidence_cache_record(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "row_idx": int(row["row_idx"]),
        "visit_id": str(row.get("visit_id", "")),
        "patient_id": str(row.get("patient_id", "")),
        "label": int(row["label"]),
        "teacher_evidence": row.get("teacher_evidence", []),
        "teacher_logits": row.get("teacher_logits", []),
    }


def save_supervised_evidence_cache(
    cache_dir: Path,
    summary: dict[str, Any],
    datasets: dict[str, SequencePromptDataset],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_json(supervised_evidence_cache_summary_path(cache_dir), summary)
    for split, dataset in datasets.items():
        path = supervised_evidence_cache_split_path(cache_dir, split)
        with path.open("w", encoding="utf-8") as f:
            for row in dataset.rows:
                f.write(json.dumps(supervised_evidence_cache_record(row), ensure_ascii=False) + "\n")


def load_supervised_evidence_cache(
    cache_dir: Path,
    datasets: dict[str, SequencePromptDataset],
    num_labels: int,
    mode: str,
    teacher_type: str,
    top_k: int,
    min_count: int,
    teacher_logit_scope: str,
    task_description: str,
    label_instruction: str,
) -> dict[str, Any]:
    summary = read_json(supervised_evidence_cache_summary_path(cache_dir))
    expected = {
        "teacher": teacher_type,
        "top_k": int(top_k),
        "min_count": int(min_count),
        "teacher_logit_scope": teacher_logit_scope,
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            raise RuntimeError(
                f"Supervised evidence cache mismatch for {key}: "
                f"cache={summary.get(key)!r} current={value!r}"
            )
    for split, dataset in datasets.items():
        path = supervised_evidence_cache_split_path(cache_dir, split)
        with path.open("r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        if len(records) != len(dataset.rows):
            raise RuntimeError(
                f"Supervised evidence cache split {split} has {len(records)} rows, "
                f"expected {len(dataset.rows)}."
            )
        for row_idx, (row, record) in enumerate(zip(dataset.rows, records)):
            for key in ["visit_id", "patient_id"]:
                if str(record.get(key, "")) != str(row.get(key, "")):
                    raise RuntimeError(
                        f"Supervised evidence cache split {split} row {row_idx} {key} mismatch: "
                        f"cache={record.get(key)!r} current={row.get(key)!r}"
                    )
            if int(record.get("label", -1)) != int(row["label"]):
                raise RuntimeError(
                    f"Supervised evidence cache split {split} row {row_idx} label mismatch: "
                    f"cache={record.get('label')!r} current={row['label']!r}"
                )
            selected = record.get("teacher_evidence", [])
            if not isinstance(selected, list):
                raise RuntimeError(f"Invalid cached teacher_evidence at split {split} row {row_idx}")
            logits = record.get("teacher_logits", [])
            if not isinstance(logits, list) or len(logits) != num_labels:
                raise RuntimeError(f"Invalid cached teacher_logits at split {split} row {row_idx}")
            row["teacher_evidence"] = selected
            row["teacher_logits"] = [float(value) for value in logits]
            row["prompt_original"] = row["prompt"]
            row["dual_view_evidence_prompt"] = build_supervised_evidence_prompt(
                row,
                "evidence_only",
                task_description,
                label_instruction,
            )
            row["prompt"] = build_supervised_evidence_prompt(
                row,
                mode,
                task_description,
                label_instruction,
            )
            row["evidence_gate_features"] = build_evidence_gate_features(
                selected,
                row["teacher_logits"],
                top_k,
                num_labels,
            )
    loaded_summary = dict(summary)
    loaded_summary["mode"] = mode
    loaded_summary["loaded_from_cache"] = str(cache_dir)
    return loaded_summary


def apply_supervised_evidence_teacher(
    datasets: dict[str, SequencePromptDataset],
    num_labels: int,
    mode: str,
    teacher_type: str,
    top_k: int,
    min_count: int,
    alpha: float,
    logistic_c: float,
    logistic_max_iter: int,
    deepset_epochs: int,
    deepset_batch_size: int,
    deepset_embedding_dim: int,
    deepset_hidden_dim: int,
    deepset_lr: float,
    deepset_weight_decay: float,
    selector_slots: int,
    seed: int,
    deepset_device: str,
    teacher_logit_fusion: str,
    teacher_logit_scope: str,
    task_description: str,
    label_instruction: str,
    cache_dir: Path | None = None,
    cache_mode: str = "off",
) -> dict[str, Any]:
    if mode == "none":
        return {}
    if cache_mode != "off" and cache_dir is not None and cache_mode != "refresh":
        if supervised_evidence_cache_exists(cache_dir, datasets):
            summary = load_supervised_evidence_cache(
                cache_dir,
                datasets,
                num_labels,
                mode,
                teacher_type,
                top_k,
                min_count,
                teacher_logit_scope,
                task_description,
                label_instruction,
            )
            if is_rank_zero():
                print(f"[supervised_evidence_cache] loaded {cache_dir}", flush=True)
            return summary
        if cache_mode == "readonly":
            raise RuntimeError(f"Supervised evidence cache not found or incomplete: {cache_dir}")
    train_ds = datasets["train"]
    teacher = fit_supervised_evidence_teacher(
        train_ds,
        num_labels,
        teacher_type,
        alpha,
        logistic_c,
        logistic_max_iter,
        deepset_epochs,
        deepset_batch_size,
        deepset_embedding_dim,
        deepset_hidden_dim,
        deepset_lr,
        deepset_weight_decay,
        selector_slots,
        seed,
        deepset_device,
    )
    summary: dict[str, Any] = {
        "mode": mode,
        "teacher": teacher_type,
        "top_k": top_k,
        "min_count": min_count,
        "alpha": alpha,
        "logistic_c": logistic_c,
        "logistic_max_iter": logistic_max_iter,
        "deepset_epochs": deepset_epochs,
        "deepset_batch_size": deepset_batch_size,
        "deepset_embedding_dim": deepset_embedding_dim,
        "deepset_hidden_dim": deepset_hidden_dim,
        "deepset_lr": deepset_lr,
        "deepset_weight_decay": deepset_weight_decay,
        "deepset_device": deepset_device,
        "selector_slots": selector_slots,
        "teacher_logit_fusion": teacher_logit_fusion,
        "teacher_logit_scope": teacher_logit_scope,
        "class_counts": teacher["class_counts"].astype(int).tolist(),
        "unique_items": len(teacher["scores"]),
        "teacher_fit": {
            key: teacher[key]
            for key in [
                "feature_count",
                "sample_count",
                "nonzero_items",
                "logistic_penalty",
                "logistic_c",
                "logistic_max_iter",
                "logistic_n_iter",
                "deepset_epochs",
                "deepset_batch_size",
                "deepset_embedding_dim",
                "deepset_hidden_dim",
                "deepset_lr",
                "deepset_weight_decay",
                "deepset_device",
                "deepset_epoch_losses",
                "selector_epochs",
                "selector_batch_size",
                "selector_embedding_dim",
                "selector_hidden_dim",
                "selector_slots",
                "selector_lr",
                "selector_weight_decay",
                "selector_device",
                "selector_epoch_losses",
                "train_accuracy",
            ]
            if key in teacher
        },
        "splits": {},
    }
    for split, dataset in datasets.items():
        precomputed_selected: list[list[dict[str, Any]]] | None = None
        precomputed_logits: list[list[float]] | None = None
        if "selection_model" in teacher:
            precomputed_selected, precomputed_logits = precompute_neural_teacher_rows(
                dataset,
                teacher,
                num_labels,
                min_count,
                top_k,
                teacher_logit_scope,
                deepset_batch_size,
                split,
            )
        candidate_counts: list[int] = []
        selected_counts: list[int] = []
        split_labels: list[int] = []
        split_teacher_logits: list[list[float]] = []
        teacher_norm_values: list[float] = []
        teacher_margin_values: list[float] = []
        field_counts: dict[str, int] = {}
        for row_idx, row in enumerate(dataset.rows):
            candidate_counts.append(len(unique_evidence_items(row)))
            split_labels.append(int(row["label"]))
            if precomputed_selected is not None:
                selected = precomputed_selected[row_idx]
            else:
                selected = select_teacher_evidence(row, teacher, top_k, min_count)
            row["teacher_evidence"] = selected
            row["prompt_original"] = row["prompt"]
            row["dual_view_evidence_prompt"] = build_supervised_evidence_prompt(
                row,
                "evidence_only",
                task_description,
                label_instruction,
            )
            row["prompt"] = build_supervised_evidence_prompt(
                row,
                mode,
                task_description,
                label_instruction,
            )
            if precomputed_logits is not None:
                teacher_logits = precomputed_logits[row_idx]
            else:
                teacher_logits = teacher_logits_for_row(
                    row,
                    teacher,
                    num_labels,
                    min_count,
                    teacher_logit_scope,
                )
            row["teacher_logits"] = teacher_logits
            row["evidence_gate_features"] = build_evidence_gate_features(
                selected,
                teacher_logits,
                top_k,
                num_labels,
            )
            logit_arr = np.asarray(teacher_logits, dtype=np.float64)
            split_teacher_logits.append(teacher_logits)
            teacher_norm_values.append(float(np.linalg.norm(logit_arr)))
            if logit_arr.shape == (2,):
                teacher_margin_values.append(float(logit_arr[1] - logit_arr[0]))
            selected_counts.append(len(selected))
            for item in selected:
                field = str(item.get("field", ""))
                field_counts[field] = field_counts.get(field, 0) + 1
        split_summary = {
            "rows": len(dataset.rows),
            "candidate_mean": float(np.mean(candidate_counts)) if candidate_counts else 0.0,
            "selected_mean": float(np.mean(selected_counts)) if selected_counts else 0.0,
            "selected_empty_rate": float(np.mean([count == 0 for count in selected_counts])) if selected_counts else 0.0,
            "field_counts": field_counts,
        }
        split_summary["teacher_logit_norm_mean"] = float(np.mean(teacher_norm_values)) if teacher_norm_values else 0.0
        split_summary["teacher_logit_norm_p95"] = (
            float(np.percentile(teacher_norm_values, 95)) if teacher_norm_values else 0.0
        )
        if teacher_margin_values:
            split_summary["teacher_logit_margin_mean"] = float(np.mean(teacher_margin_values))
            split_summary["teacher_logit_margin_std"] = float(np.std(teacher_margin_values))
            split_summary["teacher_logit_margin_p05"] = float(np.percentile(teacher_margin_values, 5))
            split_summary["teacher_logit_margin_p95"] = float(np.percentile(teacher_margin_values, 95))
        split_summary["teacher_only_metrics"] = metrics_from_teacher_logits(
            split_labels,
            split_teacher_logits,
            num_labels,
        )
        summary["splits"][split] = split_summary
    if cache_mode != "off" and cache_dir is not None:
        save_supervised_evidence_cache(cache_dir, summary, datasets)
        if is_rank_zero():
            print(f"[supervised_evidence_cache] saved {cache_dir}", flush=True)
    return summary


def save_supervised_evidence_preview(path: Path, dataset: SequencePromptDataset, n: int = 5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in dataset.rows[:n]:
            record = {
                "row_idx": row["row_idx"],
                "visit_id": row["visit_id"],
                "patient_id": row["patient_id"],
                "label": int(row["label"]),
                "teacher_evidence": row.get("teacher_evidence", []),
                "teacher_logits": row.get("teacher_logits"),
                "evidence_gate_features": row.get("evidence_gate_features"),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def format_evidence_anchor_text(item: dict[str, Any]) -> str:
    field = str(item.get("field", "")).strip()
    item_id = str(item.get("id", "")).strip()
    text = str(item.get("text", "")).strip()
    pieces = []
    if item_id:
        pieces.append(item_id)
    if field:
        pieces.append(f"[{field}]")
    if text:
        pieces.append(text)
    return " ".join(pieces) if pieces else "unknown evidence"


def encode_evidence_anchor_batch(
    examples: Sequence[dict[str, Any]],
    tokenizer,
    max_items: int,
    max_tokens: int,
    source: str = "teacher",
) -> tuple[torch.Tensor, torch.Tensor]:
    input_ids, attention_mask, _ = encode_evidence_anchor_batch_with_targets(
        examples,
        tokenizer,
        max_items,
        max_tokens,
        source,
        include_teacher_targets=False,
    )
    return input_ids, attention_mask


def evidence_anchor_items_for_row(
    row: dict[str, Any],
    max_items: int,
    source: str,
) -> list[dict[str, Any]]:
    if source == "teacher":
        return list(row.get("teacher_evidence", []))[:max_items]
    if source == "all_candidates":
        return [item for _, item in unique_evidence_items(row)][:max_items]
    if source == "teacher_first_all_candidates":
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in row.get("teacher_evidence", []):
            key = evidence_item_key(item)
            if key and key not in seen:
                out.append(item)
                seen.add(key)
            if len(out) >= max_items:
                return out
        for key, item in unique_evidence_items(row):
            if key in seen:
                continue
            out.append(item)
            seen.add(key)
            if len(out) >= max_items:
                break
        return out
    raise ValueError(f"Unsupported evidence anchor source: {source}")


def encode_evidence_anchor_batch_with_targets(
    examples: Sequence[dict[str, Any]],
    tokenizer,
    max_items: int,
    max_tokens: int,
    source: str = "teacher",
    include_teacher_targets: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    max_items = max(1, int(max_items))
    max_tokens = max(1, int(max_tokens))
    if source not in {"teacher", "all_candidates", "teacher_first_all_candidates"}:
        raise ValueError(f"Unsupported evidence anchor source: {source}")
    pad_id = int(tokenizer.pad_token_id)
    input_ids = torch.full((len(examples), max_items, max_tokens), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), max_items, max_tokens), dtype=torch.long)
    teacher_targets = torch.zeros((len(examples), max_items), dtype=torch.float32) if include_teacher_targets else None
    for row_idx, ex in enumerate(examples):
        evidence = evidence_anchor_items_for_row(ex, max_items, source)
        teacher_keys = {evidence_item_key(item) for item in ex.get("teacher_evidence", [])}
        for item_idx, item in enumerate(evidence):
            ids = tokenizer(format_evidence_anchor_text(item), add_special_tokens=False)["input_ids"][:max_tokens]
            if not ids:
                continue
            length = len(ids)
            input_ids[row_idx, item_idx, :length] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row_idx, item_idx, :length] = 1
            if teacher_targets is not None and evidence_item_key(item) in teacher_keys:
                teacher_targets[row_idx, item_idx] = 1.0
    return input_ids, attention_mask, teacher_targets


class SoftEvidencePrefixEncoder(torch.nn.Module):
    """Turn evidence anchors into learned soft prefix tokens."""

    def __init__(
        self,
        hidden_size: int,
        prefix_tokens: int,
        rank: int,
        dropout: float = 0.0,
        selector: str = "query_attn",
        selector_top_k: int = 0,
        selector_temperature: float = 1.0,
        injection: str = "prepend",
        gate_init: float = 0.01,
        token_gate_top_k: int = 0,
        token_gate_temperature: float = 1.0,
    ):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if prefix_tokens <= 0:
            raise ValueError("prefix_tokens must be positive.")
        if rank <= 0:
            raise ValueError("rank must be positive.")
        if selector not in {"query_attn", "focus_prior"}:
            raise ValueError(f"Unsupported soft evidence prefix selector: {selector}")
        if selector_temperature <= 0.0:
            raise ValueError("selector_temperature must be positive.")
        if injection not in {"prepend", "gated_prepend", "residual_all", "token_gate", "token_softmax"}:
            raise ValueError(f"Unsupported soft evidence prefix injection: {injection}")
        if gate_init <= 0.0 or gate_init >= 1.0:
            raise ValueError("gate_init must be in (0, 1).")
        if token_gate_top_k < 0:
            raise ValueError("token_gate_top_k must be non-negative.")
        if token_gate_temperature <= 0.0:
            raise ValueError("token_gate_temperature must be positive.")
        self.hidden_size = int(hidden_size)
        self.prefix_tokens = int(prefix_tokens)
        self.rank = int(rank)
        self.selector = selector
        self.selector_top_k = int(selector_top_k)
        self.selector_temperature = float(selector_temperature)
        self.injection = injection
        self.gate_init = float(gate_init)
        self.token_gate_top_k = int(token_gate_top_k)
        self.token_gate_temperature = float(token_gate_temperature)
        self.query = torch.nn.Parameter(torch.empty(prefix_tokens, rank))
        self.key_proj = torch.nn.Linear(hidden_size, rank, bias=False)
        self.value_proj = torch.nn.Linear(hidden_size, rank, bias=False)
        if selector == "focus_prior":
            self.selector_score = torch.nn.Sequential(
                torch.nn.Linear(hidden_size, rank, bias=True),
                torch.nn.Tanh(),
                torch.nn.Linear(rank, 1, bias=False),
            )
        else:
            self.selector_score = None
        self.out_proj = torch.nn.Linear(rank, hidden_size, bias=True)
        if injection in {"token_gate", "token_softmax"}:
            self.token_gate_token_proj = torch.nn.Linear(hidden_size, rank, bias=False)
            self.token_gate_evidence_proj = torch.nn.Linear(hidden_size, rank, bias=True)
            self.token_gate_out = torch.nn.Linear(rank, 1, bias=False)
            self.token_gate_norm = torch.nn.LayerNorm(hidden_size)
        else:
            self.token_gate_token_proj = None
            self.token_gate_evidence_proj = None
            self.token_gate_out = None
            self.token_gate_norm = None
        gate_logit = math.log(self.gate_init / (1.0 - self.gate_init))
        self.gate_logit = torch.nn.Parameter(torch.tensor(gate_logit, dtype=torch.float32))
        self.dropout = torch.nn.Dropout(float(dropout))
        self.norm = torch.nn.LayerNorm(hidden_size)
        self._last_focus_distribution: torch.Tensor | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.query.normal_(mean=0.0, std=0.02)
            self.key_proj.weight.normal_(mean=0.0, std=0.02)
            self.value_proj.weight.normal_(mean=0.0, std=0.02)
            if self.selector_score is not None:
                for module in self.selector_score.modules():
                    if isinstance(module, torch.nn.Linear):
                        module.weight.normal_(mean=0.0, std=0.02)
                        if module.bias is not None:
                            module.bias.zero_()
            self.out_proj.weight.normal_(mean=0.0, std=0.002)
            self.out_proj.bias.zero_()
            if self.token_gate_token_proj is not None:
                self.token_gate_token_proj.weight.normal_(mean=0.0, std=0.02)
            if self.token_gate_evidence_proj is not None:
                self.token_gate_evidence_proj.weight.normal_(mean=0.0, std=0.02)
                self.token_gate_evidence_proj.bias.zero_()
            if self.token_gate_out is not None:
                self.token_gate_out.weight.normal_(mean=0.0, std=0.02)
            self.gate_logit.fill_(math.log(self.gate_init / (1.0 - self.gate_init)))

    def gate_value(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_logit)

    def _token_gate_logits(
        self,
        token_embeddings: torch.Tensor,
        evidence_residual: torch.Tensor,
    ) -> torch.Tensor:
        if (
            self.token_gate_token_proj is None
            or self.token_gate_evidence_proj is None
            or self.token_gate_out is None
            or self.token_gate_norm is None
        ):
            raise RuntimeError("Token focus injection was requested but token gate layers are missing.")
        tokens = token_embeddings.to(device=self.query.device, dtype=self.query.dtype)
        evidence = evidence_residual.to(device=self.query.device, dtype=self.query.dtype)
        hidden = self.token_gate_token_proj(self.token_gate_norm(tokens))
        hidden = hidden + self.token_gate_evidence_proj(evidence).unsqueeze(1)
        return self.token_gate_out(torch.tanh(hidden)).squeeze(-1)

    def _record_token_gate_stats(self, gates: torch.Tensor, attention_mask: torch.Tensor) -> None:
        with torch.no_grad():
            valid = attention_mask.to(device=gates.device, dtype=torch.bool)
            if bool(valid.any()):
                gate_values = gates[valid]
                self._last_token_gate_mean = gate_values.float().mean().detach()
                self._last_token_gate_p95 = gate_values.float().quantile(0.95).detach()
                self._last_token_gate_max = gate_values.float().max().detach()
                active = (gate_values.float() > 1e-6).float()
                self._last_token_gate_active_rate = active.mean().detach()
            else:
                zero = torch.tensor(0.0, device=gates.device)
                self._last_token_gate_mean = zero
                self._last_token_gate_p95 = zero
                self._last_token_gate_max = zero
                self._last_token_gate_active_rate = zero

    def token_gate(
        self,
        token_embeddings: torch.Tensor,
        evidence_residual: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        gate_logits = self._token_gate_logits(token_embeddings, evidence_residual)
        gate_logits = gate_logits + self.gate_logit.to(device=gate_logits.device, dtype=gate_logits.dtype)
        gates = torch.sigmoid(gate_logits)
        gates = gates * attention_mask.to(device=gates.device, dtype=gates.dtype)
        self._record_token_gate_stats(gates, attention_mask)
        return gates

    def token_softmax_gate(
        self,
        token_embeddings: torch.Tensor,
        evidence_residual: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        scores = self._token_gate_logits(token_embeddings, evidence_residual) / self.token_gate_temperature
        valid = attention_mask.to(device=scores.device, dtype=torch.bool)
        min_value = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~valid, min_value)
        if self.token_gate_top_k > 0 and self.token_gate_top_k < scores.shape[-1]:
            keep_k = int(self.token_gate_top_k)
            top_values, _ = scores.topk(keep_k, dim=-1)
            threshold = top_values[:, -1:].expand_as(scores)
            top_mask = (scores >= threshold) & valid
            scores = scores.masked_fill(~top_mask, min_value)
        no_token = ~valid.any(dim=-1)
        if bool(no_token.any()):
            scores = scores.clone()
            scores[no_token] = 0.0
        focus = torch.softmax(scores.float(), dim=-1).to(dtype=scores.dtype)
        focus = focus.masked_fill(~valid, 0.0)
        denom = focus.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(focus.dtype).tiny)
        focus = focus / denom
        valid_count = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(dtype=focus.dtype)
        if self.token_gate_top_k > 0:
            active_count = torch.minimum(
                valid_count,
                torch.full_like(valid_count, float(self.token_gate_top_k)),
            )
        else:
            active_count = valid_count
        gate = self.gate_value().to(device=focus.device, dtype=focus.dtype)
        gates = (focus * active_count * gate).clamp(max=1.0)
        gates = gates.masked_fill(no_token[:, None], 0.0)
        self._record_token_gate_stats(gates, attention_mask)
        return gates

    def _focus_log_prior(self, anchors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.selector_score is None:
            raise RuntimeError("focus_prior selector is missing selector_score.")
        scores = self.selector_score(anchors).squeeze(-1) / self.selector_temperature
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        if self.selector_top_k > 0 and self.selector_top_k < scores.shape[-1]:
            valid_count = mask.sum(dim=-1)
            keep_k = int(self.selector_top_k)
            top_values, _ = scores.topk(keep_k, dim=-1)
            threshold = top_values[:, -1:].expand_as(scores)
            top_mask = scores >= threshold
            scores = scores.masked_fill(~top_mask, torch.finfo(scores.dtype).min)
            no_valid_top = valid_count <= 0
            if bool(no_valid_top.any()):
                scores = scores.clone()
                scores[no_valid_top] = 0.0
        no_anchor = ~mask.any(dim=1)
        if bool(no_anchor.any()):
            scores = scores.clone()
            scores[no_anchor] = 0.0
        focus = torch.softmax(scores.float(), dim=-1).to(dtype=anchors.dtype)
        focus = focus.masked_fill(~mask, 0.0)
        denom = focus.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(focus.dtype).tiny)
        focus = focus / denom
        focus = focus.masked_fill(no_anchor[:, None], 1.0 / max(1, scores.shape[-1]))
        with torch.no_grad():
            focus_float = focus.float().clamp_min(1e-12)
            entropy = -(focus_float * focus_float.log()).sum(dim=-1)
            effective = torch.exp(entropy)
            self._last_focus_entropy = entropy.mean().detach()
            self._last_focus_effective_items = effective.mean().detach()
        self._last_focus_distribution = focus
        return focus.clamp_min(torch.finfo(focus.dtype).tiny).log()

    def forward(self, anchor_embeddings: torch.Tensor, anchor_mask: torch.Tensor) -> torch.Tensor:
        if anchor_embeddings.ndim != 3:
            raise RuntimeError(
                f"SoftEvidencePrefixEncoder expects anchors [batch, items, hidden], "
                f"got {tuple(anchor_embeddings.shape)}."
            )
        if anchor_mask.ndim != 2:
            raise RuntimeError(f"Expected anchor mask [batch, items], got {tuple(anchor_mask.shape)}.")
        if anchor_embeddings.shape[:2] != anchor_mask.shape:
            raise RuntimeError(
                f"Anchor embeddings shape {tuple(anchor_embeddings.shape)} does not match "
                f"mask shape {tuple(anchor_mask.shape)}."
            )
        ref = self.query
        anchors = anchor_embeddings.to(device=ref.device, dtype=ref.dtype)
        mask = anchor_mask.to(device=ref.device, dtype=torch.bool)
        batch = anchors.shape[0]
        q = self.query.unsqueeze(0).expand(batch, -1, -1)
        k = self.key_proj(anchors)
        v = self.value_proj(anchors)
        scores = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(self.rank)
        if self.selector == "focus_prior":
            scores = scores + self._focus_log_prior(anchors, mask).unsqueeze(1)
        scores = scores.masked_fill(~mask[:, None, :], torch.finfo(scores.dtype).min)
        no_anchor = ~mask.any(dim=1)
        if bool(no_anchor.any()):
            scores = scores.clone()
            scores[no_anchor] = 0.0
        attn = torch.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        attended = torch.matmul(attn, v)
        prefix = self.out_proj(self.dropout(attended))
        return self.norm(prefix)


def model_uses_soft_evidence_prefix(model: torch.nn.Module) -> bool:
    return isinstance(getattr(model, "soft_evidence_prefix", None), SoftEvidencePrefixEncoder)


def install_soft_evidence_prefix(
    model: torch.nn.Module,
    prefix_tokens: int,
    rank: int,
    dropout: float,
    selector: str = "query_attn",
    selector_top_k: int = 0,
    selector_temperature: float = 1.0,
    injection: str = "prepend",
    gate_init: float = 0.01,
    token_gate_top_k: int = 0,
    token_gate_temperature: float = 1.0,
) -> dict[str, Any]:
    if prefix_tokens <= 0:
        return {"enabled": False}
    hidden_size = int(getattr(model.config, "hidden_size", 0) or 0)
    if hidden_size <= 0:
        text_config = getattr(model.config, "text_config", None)
        if text_config is not None:
            hidden_size = int(getattr(text_config, "hidden_size", 0) or 0)
    if hidden_size <= 0:
        raise RuntimeError("Could not infer model hidden_size for soft evidence prefix.")
    module = SoftEvidencePrefixEncoder(
        hidden_size=hidden_size,
        prefix_tokens=int(prefix_tokens),
        rank=int(rank),
        dropout=float(dropout),
        selector=str(selector),
        selector_top_k=int(selector_top_k),
        selector_temperature=float(selector_temperature),
        injection=str(injection),
        gate_init=float(gate_init),
        token_gate_top_k=int(token_gate_top_k),
        token_gate_temperature=float(token_gate_temperature),
    )
    embed = model.get_input_embeddings()
    device = embed.weight.device
    module.to(device=device)
    model.soft_evidence_prefix = module
    trainable = sum(int(param.numel()) for param in module.parameters() if param.requires_grad)
    return {
        "enabled": True,
        "prefix_tokens": int(prefix_tokens),
        "rank": int(rank),
        "dropout": float(dropout),
        "selector": str(selector),
        "selector_top_k": int(selector_top_k),
        "selector_temperature": float(selector_temperature),
        "injection": str(injection),
        "gate_init": float(gate_init),
        "gate_value": float(module.gate_value().detach().cpu().item()),
        "token_gate_top_k": int(token_gate_top_k),
        "token_gate_temperature": float(token_gate_temperature),
        "hidden_size": hidden_size,
        "trainable_parameters": trainable,
    }


def soft_evidence_anchor_embeddings(
    model: torch.nn.Module,
    evidence_anchor_input_ids: torch.Tensor,
    evidence_anchor_attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if evidence_anchor_input_ids.ndim != 3 or evidence_anchor_attention_mask.ndim != 3:
        raise RuntimeError(
            "Expected evidence anchor tensors with shape [batch, anchors, tokens], "
            f"got ids={tuple(evidence_anchor_input_ids.shape)} "
            f"mask={tuple(evidence_anchor_attention_mask.shape)}."
        )
    embed = model.get_input_embeddings()
    embed_param = embed.weight
    ids = evidence_anchor_input_ids.to(device=embed_param.device)
    mask = evidence_anchor_attention_mask.to(device=embed_param.device)
    batch, anchors, tokens = ids.shape
    flat_ids = ids.reshape(batch * anchors, tokens)
    flat_mask = mask.reshape(batch * anchors, tokens)
    flat_emb = embed(flat_ids)
    weights = flat_mask.to(dtype=flat_emb.dtype).unsqueeze(-1)
    denom = weights.sum(dim=1).clamp_min(1.0)
    pooled = (flat_emb * weights).sum(dim=1) / denom
    pooled = pooled.reshape(batch, anchors, -1)
    anchor_mask = mask.bool().any(dim=-1)
    return pooled, anchor_mask


def apply_soft_evidence_prefix_to_inputs(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    evidence_anchor_input_ids: torch.Tensor | None,
    evidence_anchor_attention_mask: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    module = getattr(model, "soft_evidence_prefix", None)
    if not isinstance(module, SoftEvidencePrefixEncoder):
        return inputs
    if evidence_anchor_input_ids is None or evidence_anchor_attention_mask is None:
        raise RuntimeError("Soft evidence prefix requires evidence_anchor_input_ids and evidence_anchor_attention_mask.")
    if "input_ids" not in inputs:
        raise RuntimeError("Soft evidence prefix expects input_ids before embedding prepend.")
    input_ids = inputs.pop("input_ids")
    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)
    embed = model.get_input_embeddings()
    input_ids = input_ids.to(device=embed.weight.device)
    attention_mask = attention_mask.to(device=embed.weight.device)
    token_embeddings = embed(input_ids)
    anchor_embeddings, anchor_mask = soft_evidence_anchor_embeddings(
        model,
        evidence_anchor_input_ids,
        evidence_anchor_attention_mask,
    )
    soft_prefix = model.soft_evidence_prefix(anchor_embeddings, anchor_mask)
    soft_prefix = soft_prefix.to(device=token_embeddings.device, dtype=token_embeddings.dtype)
    if module.injection == "residual_all":
        gate = module.gate_value().to(device=token_embeddings.device, dtype=token_embeddings.dtype)
        residual = soft_prefix.mean(dim=1, keepdim=True) * gate
        token_embeddings = token_embeddings + residual * attention_mask.to(dtype=token_embeddings.dtype).unsqueeze(-1)
        inputs["inputs_embeds"] = token_embeddings
        inputs["attention_mask"] = attention_mask
        return inputs
    if module.injection in {"token_gate", "token_softmax"}:
        residual = soft_prefix.mean(dim=1)
        if module.injection == "token_softmax":
            token_gates = module.token_softmax_gate(token_embeddings, residual, attention_mask)
        else:
            token_gates = module.token_gate(token_embeddings, residual, attention_mask)
        token_gates = token_gates.to(device=token_embeddings.device, dtype=token_embeddings.dtype)
        residual = residual.to(device=token_embeddings.device, dtype=token_embeddings.dtype).unsqueeze(1)
        token_embeddings = token_embeddings + residual * token_gates.unsqueeze(-1)
        inputs["inputs_embeds"] = token_embeddings
        inputs["attention_mask"] = attention_mask
        return inputs
    if module.injection == "gated_prepend":
        gate = module.gate_value().to(device=token_embeddings.device, dtype=token_embeddings.dtype)
        soft_prefix = soft_prefix * gate
    prefix_mask = torch.ones(
        (attention_mask.shape[0], soft_prefix.shape[1]),
        dtype=attention_mask.dtype,
        device=attention_mask.device,
    )
    inputs["inputs_embeds"] = torch.cat([soft_prefix, token_embeddings], dim=1)
    inputs["attention_mask"] = torch.cat([prefix_mask, attention_mask], dim=1)
    return inputs


def soft_evidence_prefix_teacher_loss(
    model: torch.nn.Module,
    teacher_targets: torch.Tensor | None,
    anchor_attention_mask: torch.Tensor | None,
    loss_type: str = "ce",
) -> torch.Tensor | None:
    module = getattr(model, "soft_evidence_prefix", None)
    if not isinstance(module, SoftEvidencePrefixEncoder):
        return None
    focus = getattr(module, "_last_focus_distribution", None)
    if focus is None or teacher_targets is None or anchor_attention_mask is None:
        return None
    if focus.ndim != 2 or teacher_targets.shape != focus.shape:
        raise RuntimeError(
            f"Focus teacher target shape {tuple(teacher_targets.shape)} does not match "
            f"focus shape {tuple(focus.shape)}."
        )
    anchor_mask = anchor_attention_mask.to(device=focus.device).bool().any(dim=-1)
    targets = teacher_targets.to(device=focus.device, dtype=torch.float32).masked_fill(~anchor_mask, 0.0)
    valid_rows = targets.sum(dim=-1) > 0.0
    if not bool(valid_rows.any()):
        return None
    if loss_type == "positive_mass":
        focus_rows = focus[valid_rows].float().clamp_min(1e-8)
        target_rows = targets[valid_rows]
        positive_mass = (focus_rows * target_rows).sum(dim=-1).clamp_min(1e-8)
        return -positive_mass.log().mean()
    if loss_type != "ce":
        raise RuntimeError(f"Unsupported soft evidence prefix teacher loss type: {loss_type}")
    target_dist = targets[valid_rows]
    target_dist = target_dist / target_dist.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    focus_rows = focus[valid_rows].float().clamp_min(1e-8)
    loss = -(target_dist * focus_rows.log()).sum(dim=-1).mean()
    return loss


def save_soft_evidence_prefix_state(path: Path, model: torch.nn.Module) -> None:
    module = getattr(model, "soft_evidence_prefix", None)
    if not isinstance(module, SoftEvidencePrefixEncoder):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "prefix_tokens": int(module.prefix_tokens),
            "rank": int(module.rank),
            "hidden_size": int(module.hidden_size),
            "selector": str(module.selector),
            "selector_top_k": int(module.selector_top_k),
            "selector_temperature": float(module.selector_temperature),
            "injection": str(module.injection),
            "gate_init": float(module.gate_init),
            "gate_value": float(module.gate_value().detach().cpu().item()),
            "token_gate_top_k": int(module.token_gate_top_k),
            "token_gate_temperature": float(module.token_gate_temperature),
            "token_gate_mean": (
                float(module._last_token_gate_mean.detach().cpu().item())
                if hasattr(module, "_last_token_gate_mean")
                else None
            ),
            "token_gate_p95": (
                float(module._last_token_gate_p95.detach().cpu().item())
                if hasattr(module, "_last_token_gate_p95")
                else None
            ),
            "token_gate_max": (
                float(module._last_token_gate_max.detach().cpu().item())
                if hasattr(module, "_last_token_gate_max")
                else None
            ),
            "token_gate_active_rate": (
                float(module._last_token_gate_active_rate.detach().cpu().item())
                if hasattr(module, "_last_token_gate_active_rate")
                else None
            ),
            "state_dict": module.state_dict(),
        },
        path,
    )


def load_soft_evidence_prefix_state(path: Path, model: torch.nn.Module) -> int:
    module = getattr(model, "soft_evidence_prefix", None)
    if not isinstance(module, SoftEvidencePrefixEncoder) or not path.exists():
        return 0
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload)
    current = module.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and tuple(current[key].shape) == tuple(value.shape)
    }
    module.load_state_dict(compatible, strict=False)
    module.to(device=next(model.parameters()).device)
    return len(compatible)


class DualViewAffineMixer(torch.nn.Module):
    """Fuse full-context and evidence-view logits inside the sequence classifier."""

    fusion_name = "affine"

    def __init__(
        self,
        num_labels: int,
        full_weight: float = 1.0,
        evidence_weight: float = 0.0,
    ):
        super().__init__()
        self.num_labels = int(num_labels)
        self.full_weight = torch.nn.Parameter(torch.tensor(float(full_weight), dtype=torch.float32))
        self.evidence_weight = torch.nn.Parameter(torch.tensor(float(evidence_weight), dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.zeros(self.num_labels, dtype=torch.float32))

    def forward(self, full_logits: torch.Tensor, evidence_logits: torch.Tensor) -> torch.Tensor:
        if full_logits.shape != evidence_logits.shape:
            raise RuntimeError(
                f"Dual-view logits must have the same shape, got "
                f"full={tuple(full_logits.shape)} evidence={tuple(evidence_logits.shape)}."
            )
        bias = self.bias.to(device=full_logits.device, dtype=full_logits.dtype)
        return (
            self.full_weight.to(device=full_logits.device, dtype=full_logits.dtype) * full_logits
            + self.evidence_weight.to(device=full_logits.device, dtype=full_logits.dtype) * evidence_logits
            + bias
        )

    def l2_penalty(self) -> torch.Tensor:
        return self.full_weight.float().square() + self.evidence_weight.float().square()


class DualViewLogitGateMixer(torch.nn.Module):
    """Sample-level gate that chooses between full-context and evidence-view logits."""

    fusion_name = "logit_gate"

    def __init__(
        self,
        num_labels: int,
        full_weight: float = 1.0,
        evidence_weight: float = 0.0,
    ):
        super().__init__()
        self.num_labels = int(num_labels)
        self.gate = torch.nn.Linear(5, 1)
        self.bias = torch.nn.Parameter(torch.zeros(self.num_labels, dtype=torch.float32))

        denom = float(full_weight) + float(evidence_weight)
        init_gate = float(full_weight) / denom if denom > 1e-8 else 0.5
        init_gate = min(max(init_gate, 0.05), 0.95)
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.fill_(math.log(init_gate / (1.0 - init_gate)))

    def _binary_margin(self, logits: torch.Tensor) -> torch.Tensor:
        return logits[:, 1] - logits[:, 0]

    def _multiclass_margin(self, logits: torch.Tensor) -> torch.Tensor:
        top2 = logits.topk(k=2, dim=-1).values
        return top2[:, 0] - top2[:, 1]

    def _margin(self, logits: torch.Tensor) -> torch.Tensor:
        logits_float = logits.float()
        if self.num_labels == 2:
            return self._binary_margin(logits_float)
        return self._multiclass_margin(logits_float)

    def _agreement(self, full_logits: torch.Tensor, evidence_logits: torch.Tensor) -> torch.Tensor:
        if self.num_labels == 2:
            full_margin = self._binary_margin(full_logits.float())
            evidence_margin = self._binary_margin(evidence_logits.float())
            return torch.where(
                torch.sign(full_margin) == torch.sign(evidence_margin),
                torch.ones_like(full_margin),
                -torch.ones_like(full_margin),
            )
        return torch.where(
            full_logits.float().argmax(dim=-1) == evidence_logits.float().argmax(dim=-1),
            torch.ones(full_logits.shape[0], device=full_logits.device, dtype=torch.float32),
            -torch.ones(full_logits.shape[0], device=full_logits.device, dtype=torch.float32),
        )

    def _features(self, full_logits: torch.Tensor, evidence_logits: torch.Tensor) -> torch.Tensor:
        full_margin = self._margin(full_logits)
        evidence_margin = self._margin(evidence_logits)
        full_conf = full_margin.abs()
        evidence_conf = evidence_margin.abs()
        conf_gap = (full_conf - evidence_conf).abs()
        centered_full = full_logits.float() - full_logits.float().mean(dim=-1, keepdim=True)
        centered_evidence = evidence_logits.float() - evidence_logits.float().mean(dim=-1, keepdim=True)
        cosine = torch.nn.functional.cosine_similarity(
            centered_full,
            centered_evidence,
            dim=-1,
            eps=1e-6,
        ).clamp(-1.0, 1.0)
        return torch.stack(
            [
                torch.tanh(full_conf / 4.0),
                torch.tanh(evidence_conf / 4.0),
                torch.tanh(conf_gap / 4.0),
                self._agreement(full_logits, evidence_logits),
                cosine,
            ],
            dim=-1,
        )

    def forward(self, full_logits: torch.Tensor, evidence_logits: torch.Tensor) -> torch.Tensor:
        if full_logits.shape != evidence_logits.shape:
            raise RuntimeError(
                f"Dual-view logits must have the same shape, got "
                f"full={tuple(full_logits.shape)} evidence={tuple(evidence_logits.shape)}."
            )
        gate_param = self.gate.weight
        features = self._features(full_logits, evidence_logits).to(
            device=gate_param.device,
            dtype=gate_param.dtype,
        )
        gate = torch.sigmoid(self.gate(features)).to(device=full_logits.device, dtype=full_logits.dtype)
        bias = self.bias.to(device=full_logits.device, dtype=full_logits.dtype)
        return gate * full_logits + (1.0 - gate) * evidence_logits + bias

    def l2_penalty(self) -> torch.Tensor:
        return (
            self.gate.weight.float().square().mean()
            + self.gate.bias.float().square().mean()
        )


class DualViewTeacherPriorGateMixer(DualViewLogitGateMixer):
    """Dynamic dual-view gate with a teacher-evidence confidence prior."""

    fusion_name = "teacher_prior_gate"

    def __init__(
        self,
        num_labels: int,
        full_weight: float = 1.0,
        evidence_weight: float = 0.0,
    ):
        torch.nn.Module.__init__(self)
        self.num_labels = int(num_labels)
        self.gate = torch.nn.Linear(7, 1)
        self.bias = torch.nn.Parameter(torch.zeros(self.num_labels, dtype=torch.float32))

        denom = float(full_weight) + float(evidence_weight)
        init_gate = float(full_weight) / denom if denom > 1e-8 else 0.5
        init_gate = min(max(init_gate, 0.05), 0.95)
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.fill_(math.log(init_gate / (1.0 - init_gate)))

    def _teacher_agreement(
        self,
        teacher_logits: torch.Tensor,
        evidence_logits: torch.Tensor,
    ) -> torch.Tensor:
        if self.num_labels == 2:
            teacher_margin = self._binary_margin(teacher_logits.float())
            evidence_margin = self._binary_margin(evidence_logits.float())
            return torch.where(
                torch.sign(teacher_margin) == torch.sign(evidence_margin),
                torch.ones_like(teacher_margin),
                -torch.ones_like(teacher_margin),
            )
        return torch.where(
            teacher_logits.float().argmax(dim=-1) == evidence_logits.float().argmax(dim=-1),
            torch.ones(evidence_logits.shape[0], device=evidence_logits.device, dtype=torch.float32),
            -torch.ones(evidence_logits.shape[0], device=evidence_logits.device, dtype=torch.float32),
        )

    def _teacher_features(
        self,
        teacher_logits: torch.Tensor | None,
        evidence_logits: torch.Tensor,
    ) -> torch.Tensor:
        if teacher_logits is None:
            return torch.zeros(evidence_logits.shape[0], 2, device=evidence_logits.device, dtype=torch.float32)
        teacher_logits = teacher_logits.to(device=evidence_logits.device, dtype=torch.float32)
        if teacher_logits.shape != evidence_logits.shape:
            raise RuntimeError(
                f"teacher_logits shape {tuple(teacher_logits.shape)} does not match evidence logits "
                f"shape {tuple(evidence_logits.shape)} for --dual-view-fusion teacher_prior_gate."
            )
        teacher_conf = self._margin(teacher_logits).abs()
        teacher_agreement = self._teacher_agreement(teacher_logits, evidence_logits)
        return torch.stack(
            [
                torch.tanh(teacher_conf / 4.0),
                teacher_agreement,
            ],
            dim=-1,
        )

    def forward(
        self,
        full_logits: torch.Tensor,
        evidence_logits: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if full_logits.shape != evidence_logits.shape:
            raise RuntimeError(
                f"Dual-view logits must have the same shape, got "
                f"full={tuple(full_logits.shape)} evidence={tuple(evidence_logits.shape)}."
            )
        base_features = self._features(full_logits, evidence_logits)
        teacher_features = self._teacher_features(teacher_logits, evidence_logits)
        features = torch.cat([base_features, teacher_features], dim=-1)
        gate_param = self.gate.weight
        features = features.to(device=gate_param.device, dtype=gate_param.dtype)
        gate = torch.sigmoid(self.gate(features)).to(device=full_logits.device, dtype=full_logits.dtype)
        bias = self.bias.to(device=full_logits.device, dtype=full_logits.dtype)
        return gate * full_logits + (1.0 - gate) * evidence_logits + bias


class DualViewResidualGateMixer(DualViewLogitGateMixer):
    """Affine dual-view fusion with a bounded sample-level residual gate."""

    fusion_name = "residual_gate"

    def __init__(
        self,
        num_labels: int,
        full_weight: float = 1.0,
        evidence_weight: float = 0.0,
        gate_delta_scale: float = 0.25,
    ):
        torch.nn.Module.__init__(self)
        self.num_labels = int(num_labels)
        self.full_weight = torch.nn.Parameter(torch.tensor(float(full_weight), dtype=torch.float32))
        self.evidence_weight = torch.nn.Parameter(torch.tensor(float(evidence_weight), dtype=torch.float32))
        self.gate = torch.nn.Linear(5, 1)
        self.bias = torch.nn.Parameter(torch.zeros(self.num_labels, dtype=torch.float32))
        self.gate_delta_scale = float(gate_delta_scale)

        denom = float(full_weight) + float(evidence_weight)
        init_gate = float(full_weight) / denom if denom > 1e-8 else 0.5
        init_gate = min(max(init_gate, 0.05), 0.95)
        self.register_buffer("init_gate", torch.tensor(init_gate, dtype=torch.float32), persistent=True)
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.fill_(math.log(init_gate / (1.0 - init_gate)))

    def forward(self, full_logits: torch.Tensor, evidence_logits: torch.Tensor) -> torch.Tensor:
        if full_logits.shape != evidence_logits.shape:
            raise RuntimeError(
                f"Dual-view logits must have the same shape, got "
                f"full={tuple(full_logits.shape)} evidence={tuple(evidence_logits.shape)}."
            )
        bias = self.bias.to(device=full_logits.device, dtype=full_logits.dtype)
        base = (
            self.full_weight.to(device=full_logits.device, dtype=full_logits.dtype) * full_logits
            + self.evidence_weight.to(device=full_logits.device, dtype=full_logits.dtype) * evidence_logits
            + bias
        )
        gate_param = self.gate.weight
        features = self._features(full_logits, evidence_logits).to(
            device=gate_param.device,
            dtype=gate_param.dtype,
        )
        gate = torch.sigmoid(self.gate(features)).to(device=full_logits.device, dtype=full_logits.dtype)
        init_gate = self.init_gate.to(device=full_logits.device, dtype=full_logits.dtype)
        residual = (gate - init_gate) * (full_logits - evidence_logits)
        return base + float(self.gate_delta_scale) * residual

    def l2_penalty(self) -> torch.Tensor:
        return (
            self.full_weight.float().square()
            + self.evidence_weight.float().square()
            + self.gate.weight.float().square().mean()
            + self.gate.bias.float().square().mean()
        )


DUAL_VIEW_MIXER_TYPES = (
    DualViewAffineMixer,
    DualViewLogitGateMixer,
    DualViewTeacherPriorGateMixer,
    DualViewResidualGateMixer,
)


def model_uses_dual_view(model: torch.nn.Module) -> bool:
    return isinstance(get_dual_view_mixer(model), DUAL_VIEW_MIXER_TYPES)


def dual_view_mixer_container(model: torch.nn.Module) -> torch.nn.Module:
    base_model = getattr(model, "base_model", None)
    inner_model = getattr(base_model, "model", None)
    if isinstance(inner_model, torch.nn.Module):
        return inner_model
    return model


def get_dual_view_mixer(
    model: torch.nn.Module,
) -> DualViewAffineMixer | DualViewLogitGateMixer | DualViewTeacherPriorGateMixer | DualViewResidualGateMixer | None:
    container = dual_view_mixer_container(model)
    module = getattr(container, "dual_view_mixer", None)
    if isinstance(module, DUAL_VIEW_MIXER_TYPES):
        return module
    module = getattr(model, "dual_view_mixer", None)
    if isinstance(module, DUAL_VIEW_MIXER_TYPES):
        return module
    return None


def install_dual_view_mixer(
    model: torch.nn.Module,
    mode: str,
    fusion: str,
    num_labels: int,
    full_weight: float,
    evidence_weight: float,
    gate_delta_scale: float,
) -> dict[str, Any]:
    if mode == "none":
        return {"enabled": False}
    if mode != "evidence_only":
        raise RuntimeError(f"Unsupported --dual-view-mode: {mode}")
    if fusion == "affine":
        module = DualViewAffineMixer(
            num_labels=int(num_labels),
            full_weight=float(full_weight),
            evidence_weight=float(evidence_weight),
        )
    elif fusion == "logit_gate":
        module = DualViewLogitGateMixer(
            num_labels=int(num_labels),
            full_weight=float(full_weight),
            evidence_weight=float(evidence_weight),
        )
    elif fusion == "teacher_prior_gate":
        module = DualViewTeacherPriorGateMixer(
            num_labels=int(num_labels),
            full_weight=float(full_weight),
            evidence_weight=float(evidence_weight),
        )
    elif fusion == "residual_gate":
        module = DualViewResidualGateMixer(
            num_labels=int(num_labels),
            full_weight=float(full_weight),
            evidence_weight=float(evidence_weight),
            gate_delta_scale=float(gate_delta_scale),
        )
    else:
        raise RuntimeError(f"Unsupported --dual-view-fusion: {fusion}")
    ref = next(model.parameters())
    module.to(device=ref.device)
    dual_view_mixer_container(model).dual_view_mixer = module
    trainable = sum(int(param.numel()) for param in module.parameters() if param.requires_grad)
    return {
        "enabled": True,
        "mode": mode,
        "fusion": fusion,
        "num_labels": int(num_labels),
        "init_full_weight": float(full_weight),
        "init_evidence_weight": float(evidence_weight),
        "gate_delta_scale": float(gate_delta_scale) if fusion == "residual_gate" else None,
        "trainable_parameters": trainable,
    }


def save_dual_view_mixer_state(path: Path, model: torch.nn.Module) -> None:
    module = get_dual_view_mixer(model)
    if not isinstance(module, DUAL_VIEW_MIXER_TYPES):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "fusion": getattr(module, "fusion_name", module.__class__.__name__),
            "num_labels": int(module.num_labels),
            "state_dict": module.state_dict(),
        },
        path,
    )


def load_dual_view_mixer_state(path: Path, model: torch.nn.Module) -> int:
    module = get_dual_view_mixer(model)
    if not isinstance(module, DUAL_VIEW_MIXER_TYPES) or not path.exists():
        return 0
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload)
    current = module.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and tuple(current[key].shape) == tuple(value.shape)
    }
    module.load_state_dict(compatible, strict=False)
    module.to(device=next(model.parameters()).device)
    return len(compatible)


def dual_view_mixer_summary(model: torch.nn.Module) -> dict[str, Any]:
    module = get_dual_view_mixer(model)
    if not isinstance(module, DUAL_VIEW_MIXER_TYPES):
        return {"enabled": False}
    summary: dict[str, Any] = {
        "enabled": True,
        "fusion": getattr(module, "fusion_name", module.__class__.__name__),
        "num_labels": int(module.num_labels),
        "bias": [float(value) for value in module.bias.detach().cpu().tolist()],
    }
    if isinstance(module, DualViewAffineMixer):
        summary.update(
            {
                "full_weight": float(module.full_weight.detach().cpu()),
                "evidence_weight": float(module.evidence_weight.detach().cpu()),
            }
        )
    elif isinstance(module, DualViewResidualGateMixer):
        summary.update(
            {
                "full_weight": float(module.full_weight.detach().cpu()),
                "evidence_weight": float(module.evidence_weight.detach().cpu()),
                "init_gate": float(module.init_gate.detach().cpu()),
                "gate_delta_scale": float(module.gate_delta_scale),
                "gate_weight": [
                    float(value)
                    for value in module.gate.weight.detach().cpu().flatten().tolist()
                ],
                "gate_bias": [
                    float(value)
                    for value in module.gate.bias.detach().cpu().flatten().tolist()
                ],
            }
        )
    elif isinstance(module, DualViewLogitGateMixer):
        summary.update(
            {
                "gate_weight": [
                    float(value)
                    for value in module.gate.weight.detach().cpu().flatten().tolist()
                ],
                "gate_bias": [
                    float(value)
                    for value in module.gate.bias.detach().cpu().flatten().tolist()
                ],
            }
        )
    return summary


def dual_view_fuse_logits(
    model: torch.nn.Module,
    full_logits: torch.Tensor,
    evidence_logits: torch.Tensor | None,
    teacher_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    if not model_uses_dual_view(model):
        return full_logits
    if evidence_logits is None:
        raise RuntimeError("Dual-view mixer is enabled but evidence-view logits are missing.")
    mixer = get_dual_view_mixer(model)
    if not isinstance(mixer, DUAL_VIEW_MIXER_TYPES):
        raise RuntimeError("Dual-view mixer is enabled but could not be found on the model.")
    if isinstance(mixer, DualViewTeacherPriorGateMixer):
        return mixer(full_logits, evidence_logits, teacher_logits)
    return mixer(full_logits, evidence_logits)


def balanced_class_weights(class_prior: np.ndarray, max_weight: float = 0.0) -> np.ndarray:
    if class_prior.ndim != 1:
        raise ValueError("class_prior must be one-dimensional.")
    num_labels = int(class_prior.shape[0])
    eps = 1e-6
    weights = 1.0 / (num_labels * np.clip(class_prior.astype(float), eps, None))
    if max_weight and max_weight > 0.0:
        weights = np.minimum(weights, float(max_weight))
    return weights.astype(np.float32)


def truncate_token_ids(ids: list[int], max_seq_length: int, strategy: str) -> list[int]:
    if len(ids) <= max_seq_length:
        return ids
    if max_seq_length <= 0:
        return []
    if strategy == "tail":
        return ids[-max_seq_length:]
    if strategy == "head_tail":
        head_len = max_seq_length // 2
        tail_len = max_seq_length - head_len
        return ids[:head_len] + ids[-tail_len:]
    return ids[:max_seq_length]


def prompt_ids_from_example(
    ex: dict[str, Any],
    tokenizer,
    max_seq_length: int,
    truncation_strategy: str,
) -> list[int]:
    if "input_ids" in ex:
        ids = ex["input_ids"]
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        else:
            ids = list(ids)
    else:
        ids = tokenizer(ex["prompt"], add_special_tokens=False)["input_ids"]
    return truncate_token_ids(ids, max_seq_length, truncation_strategy)


def pretokenize_prompt_dataset(
    name: str,
    dataset: SequencePromptDataset,
    tokenizer,
    max_seq_length: int,
    truncation_strategy: str,
) -> None:
    if not dataset.rows:
        print(f"[pretokenize] {name}=0")
        return
    raw_lengths: list[int] = []
    kept_lengths: list[int] = []
    for row in dataset.rows:
        ids = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        raw_lengths.append(len(ids))
        ids = truncate_token_ids(ids, max_seq_length, truncation_strategy)
        kept_lengths.append(len(ids))
        row["input_ids"] = ids
    print(
        "[pretokenize] "
        f"{name} rows={len(dataset.rows)} "
        f"raw_p50={float(np.percentile(raw_lengths, 50)):.1f} "
        f"raw_p95={float(np.percentile(raw_lengths, 95)):.1f} "
        f"raw_max={max(raw_lengths)} "
        f"kept_max={max(kept_lengths)}"
    )


def left_pad_token_id_sequences(
    sequences: list[list[int]],
    tokenizer,
) -> dict[str, torch.Tensor]:
    max_len = max(len(ids) for ids in sequences)
    input_ids = torch.full(
        (len(sequences), max_len),
        tokenizer.pad_token_id,
        dtype=torch.long,
    )
    attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.long)
    for row_idx, ids in enumerate(sequences):
        length = len(ids)
        input_ids[row_idx, max_len - length :] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row_idx, max_len - length :] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def encode_prompt_batch(
    tokenizer,
    prompts: list[str],
    max_seq_length: int,
    truncation_strategy: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    sequences = [
        truncate_token_ids(
            tokenizer(prompt, add_special_tokens=False)["input_ids"],
            max_seq_length,
            truncation_strategy,
        )
        for prompt in prompts
    ]
    enc = left_pad_token_id_sequences(sequences, tokenizer)
    return {key: value.to(device) for key, value in enc.items()}


class CausalLabelCollator:
    def __init__(self, tokenizer, max_seq_length: int, truncation_strategy: str):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.truncation_strategy = truncation_strategy

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_ids: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        eos = self.tokenizer.eos_token or ""
        for ex in examples:
            answer_text = str(int(ex["label"])) + eos
            answer_ids = self.tokenizer(answer_text, add_special_tokens=False)["input_ids"]
            max_prompt_len = max(1, self.max_seq_length - len(answer_ids))
            prompt_ids = prompt_ids_from_example(
                ex,
                self.tokenizer,
                max_prompt_len,
                self.truncation_strategy,
            )
            full_ids = prompt_ids + answer_ids
            label_ids = [-100] * len(prompt_ids) + answer_ids
            input_ids.append(torch.tensor(full_ids, dtype=torch.long))
            labels.append(torch.tensor(label_ids, dtype=torch.long))
        padded = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        padded_labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=-100
        )
        attention_mask = (padded != self.tokenizer.pad_token_id).long()
        return {"input_ids": padded, "attention_mask": attention_mask, "labels": padded_labels}


class BinaryLabelCollator:
    def __init__(self, tokenizer, max_seq_length: int, truncation_strategy: str):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.truncation_strategy = truncation_strategy

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        sequences: list[list[int]] = []
        labels: list[int] = []
        for ex in examples:
            prompt_ids = prompt_ids_from_example(
                ex,
                self.tokenizer,
                self.max_seq_length,
                self.truncation_strategy,
            )
            sequences.append(prompt_ids)
            labels.append(int(ex["label"]))
        padded = left_pad_token_id_sequences(sequences, self.tokenizer)
        return {
            "input_ids": padded["input_ids"],
            "attention_mask": padded["attention_mask"],
            "class_labels": torch.tensor(labels, dtype=torch.long),
        }


class EvidenceBottleneckCollator:
    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return {
            "row_indices": torch.tensor([int(ex["row_idx"]) for ex in examples], dtype=torch.long),
            "class_labels": torch.tensor([int(ex["label"]) for ex in examples], dtype=torch.long),
        }


class SequenceClassificationCollator:
    def __init__(
        self,
        tokenizer,
        max_seq_length: int,
        truncation_strategy: str,
        include_teacher_logits: bool = False,
        num_labels: int | None = None,
        include_evidence_gate_features: bool = False,
        evidence_gate_feature_dim: int = EVIDENCE_GATE_FEATURE_DIM,
        include_evidence_anchor_tokens: bool = False,
        evidence_anchor_max_items: int = 8,
        evidence_anchor_max_tokens: int = 16,
        evidence_anchor_source: str = "teacher",
        include_evidence_anchor_teacher_targets: bool = False,
        include_dual_view_tokens: bool = False,
        dual_view_max_seq_length: int = 512,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.truncation_strategy = truncation_strategy
        self.include_teacher_logits = include_teacher_logits
        self.num_labels = num_labels
        self.include_evidence_gate_features = include_evidence_gate_features
        self.evidence_gate_feature_dim = int(evidence_gate_feature_dim)
        self.include_evidence_anchor_tokens = include_evidence_anchor_tokens
        self.evidence_anchor_max_items = int(evidence_anchor_max_items)
        self.evidence_anchor_max_tokens = int(evidence_anchor_max_tokens)
        self.evidence_anchor_source = evidence_anchor_source
        self.include_evidence_anchor_teacher_targets = bool(include_evidence_anchor_teacher_targets)
        self.include_dual_view_tokens = include_dual_view_tokens
        self.dual_view_max_seq_length = int(dual_view_max_seq_length)

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        sequences: list[list[int]] = []
        labels: list[int] = []
        teacher_logits: list[list[float]] = []
        evidence_gate_features: list[list[float]] = []
        for ex in examples:
            prompt_ids = prompt_ids_from_example(
                ex,
                self.tokenizer,
                self.max_seq_length,
                self.truncation_strategy,
            )
            sequences.append(prompt_ids)
            labels.append(int(ex["label"]))
            if self.include_teacher_logits:
                values = ex.get("teacher_logits")
                if values is None:
                    if self.num_labels is None:
                        raise RuntimeError("num_labels is required when teacher logits are enabled.")
                    values = [0.0] * int(self.num_labels)
                teacher_logits.append([float(value) for value in values])
            if self.include_evidence_gate_features:
                feature_values = ex.get("evidence_gate_features")
                if feature_values is None:
                    feature_values = [0.0] * self.evidence_gate_feature_dim
                feature_row = [float(value) for value in feature_values]
                if len(feature_row) != self.evidence_gate_feature_dim:
                    raise RuntimeError(
                        f"Expected evidence_gate_features length {self.evidence_gate_feature_dim}, "
                        f"got {len(feature_row)}"
                    )
                evidence_gate_features.append(feature_row)
        padded = left_pad_token_id_sequences(sequences, self.tokenizer)
        batch = {
            "input_ids": padded["input_ids"],
            "attention_mask": padded["attention_mask"],
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        if self.include_dual_view_tokens:
            dual_sequences: list[list[int]] = []
            for ex in examples:
                prompt = ex.get("dual_view_evidence_prompt")
                if not prompt:
                    prompt = ex.get("prompt_original") or ex.get("prompt")
                ids = self.tokenizer(str(prompt), add_special_tokens=False)["input_ids"]
                dual_sequences.append(
                    truncate_token_ids(
                        ids,
                        self.dual_view_max_seq_length,
                        self.truncation_strategy,
                    )
                )
            dual_padded = left_pad_token_id_sequences(dual_sequences, self.tokenizer)
            batch["dual_view_input_ids"] = dual_padded["input_ids"]
            batch["dual_view_attention_mask"] = dual_padded["attention_mask"]
        if self.include_teacher_logits:
            batch["teacher_logits"] = torch.tensor(teacher_logits, dtype=torch.float32)
        if self.include_evidence_gate_features:
            batch["evidence_gate_features"] = torch.tensor(evidence_gate_features, dtype=torch.float32)
        if self.include_evidence_anchor_tokens:
            anchor_ids, anchor_mask, teacher_targets = encode_evidence_anchor_batch_with_targets(
                examples,
                self.tokenizer,
                self.evidence_anchor_max_items,
                self.evidence_anchor_max_tokens,
                self.evidence_anchor_source,
                include_teacher_targets=self.include_evidence_anchor_teacher_targets,
            )
            batch["evidence_anchor_input_ids"] = anchor_ids
            batch["evidence_anchor_attention_mask"] = anchor_mask
            if teacher_targets is not None:
                batch["evidence_anchor_teacher_targets"] = teacher_targets
        return batch


EVIDENCE_ID_RE = re.compile(r"\b[CPD]\d+\b", re.IGNORECASE)


def parse_evidence_ids(
    text: str,
    candidates: list[dict[str, str]],
    max_items: int,
) -> list[str]:
    valid_ids = {item["id"].upper() for item in candidates}
    selected: list[str] = []
    for match in EVIDENCE_ID_RE.findall(text.upper()):
        if match in valid_ids and match not in selected:
            selected.append(match)
        if len(selected) >= max_items:
            break
    return selected


def evidence_items_by_id(candidates: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {item["id"].upper(): item for item in candidates}


def build_selected_evidence_prompt(
    selected_ids: list[str],
    candidates: list[dict[str, str]],
    task_description: str,
    label_instruction: str,
) -> str:
    item_map = evidence_items_by_id(candidates)
    lines = []
    for item_id in selected_ids:
        item = item_map.get(item_id.upper())
        if item is not None:
            lines.append(f"{item['id']} [{item['field']}]: {item['text']}")
    if not lines:
        lines = ["No selected evidence."]
    return (
        "You are given only a compact evidence bottleneck from a structured ICU EHR.\n"
        f"Task: {task_description}. {label_instruction}\n"
        "Base the prediction only on the selected evidence items below.\n"
        "Selected evidence:\n"
        + "\n".join(lines)
        + "\nAnswer: "
    )


def build_drop_evidence_prompt(
    selected_ids: list[str],
    candidates: list[dict[str, str]],
    task_description: str,
    label_instruction: str,
) -> str:
    selected = {item_id.upper() for item_id in selected_ids}
    lines = [
        f"{item['id']} [{item['field']}]: {item['text']}"
        for item in candidates
        if item["id"].upper() not in selected
    ]
    if not lines:
        lines = ["No remaining evidence."]
    return (
        "You are given a structured ICU EHR after removing the selected evidence bottleneck.\n"
        f"Task: {task_description}. {label_instruction}\n"
        "Predict from the remaining items.\n"
        "Remaining items:\n"
        + "\n".join(lines)
        + "\nAnswer: "
    )


def batch_label_loss_for_prompts(
    model,
    tokenizer,
    prompts: list[str],
    labels: torch.Tensor,
    max_seq_length: int,
    truncation_strategy: str,
    zero_token_id: int,
    one_token_id: int,
) -> torch.Tensor:
    device = labels.device
    enc = encode_prompt_batch(tokenizer, prompts, max_seq_length, truncation_strategy, device)
    outputs = model(**enc, logits_to_keep=1)
    logits = outputs.logits[:, -1, [zero_token_id, one_token_id]]
    return torch.nn.functional.cross_entropy(logits.float(), labels)


def batch_label_loss_values_for_prompts(
    model,
    tokenizer,
    prompts: list[str],
    labels: torch.Tensor,
    max_seq_length: int,
    truncation_strategy: str,
    zero_token_id: int,
    one_token_id: int,
) -> torch.Tensor:
    device = labels.device
    enc = encode_prompt_batch(tokenizer, prompts, max_seq_length, truncation_strategy, device)
    outputs = model(**enc, logits_to_keep=1)
    logits = outputs.logits[:, -1, [zero_token_id, one_token_id]]
    return torch.nn.functional.cross_entropy(logits.float(), labels, reduction="none")


def completion_logprobs(
    model,
    tokenizer,
    prompts: list[str],
    completions: list[list[int]],
    max_seq_length: int,
    truncation_strategy: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = next(model.parameters()).device
    logprobs: list[torch.Tensor] = []
    token_counts: list[int] = []
    for prompt, completion in zip(prompts, completions):
        completion = [int(token_id) for token_id in completion if int(token_id) != tokenizer.pad_token_id]
        if tokenizer.eos_token_id is not None and tokenizer.eos_token_id in completion:
            completion = completion[: completion.index(tokenizer.eos_token_id) + 1]
        if not completion:
            completion = [tokenizer.eos_token_id or tokenizer.pad_token_id]
        max_prompt_len = max(1, max_seq_length - len(completion))
        prompt_ids = truncate_token_ids(
            tokenizer(prompt, add_special_tokens=False)["input_ids"],
            max_prompt_len,
            truncation_strategy,
        )
        full_ids = prompt_ids + completion
        token_counts.append(len(completion))
        input_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_tensor)
        # Keep one extra tail logit: the first completion token is predicted by
        # the final prompt position, and the final generated-position logit is
        # not needed for the policy loss.
        outputs = model(
            input_ids=input_tensor,
            attention_mask=attention_mask,
            logits_to_keep=len(completion) + 1,
        )
        logits = outputs.logits[0, : len(completion), :].float()
        targets = torch.tensor(completion, dtype=torch.long, device=device)
        neg_logprob_sum = torch.nn.functional.cross_entropy(
            logits,
            targets,
            reduction="sum",
        )
        logprobs.append(-neg_logprob_sum)
    counts = torch.tensor(token_counts, dtype=torch.float32, device=device).clamp_min(1.0)
    mean_logprob = torch.stack(logprobs) / counts
    return mean_logprob, counts


def clipped_logit_probability(value: float) -> float:
    value = float(value)
    value = min(max(value, 1e-4), 1.0 - 1e-4)
    return math.log(value / (1.0 - value))


def is_gatera_target_module(module_name: str, scope: str) -> bool:
    if scope == "all":
        return True
    leaf = module_name.rsplit(".", 1)[-1]
    if scope == "attention":
        return leaf in {"q_proj", "k_proj", "v_proj", "o_proj"}
    if scope == "mlp":
        return leaf in {"gate_proj", "up_proj", "down_proj"}
    raise ValueError(f"Unsupported GateRA target scope: {scope}")


def infer_model_hidden_size(model: torch.nn.Module) -> int:
    config = getattr(model, "config", None)
    hidden_size = int(getattr(config, "hidden_size", 0) or 0)
    if hidden_size <= 0:
        text_config = getattr(config, "text_config", None)
        hidden_size = int(getattr(text_config, "hidden_size", 0) or 0) if text_config is not None else 0
    if hidden_size <= 0:
        base_model = getattr(model, "base_model", None)
        base_config = getattr(base_model, "config", None)
        hidden_size = int(getattr(base_config, "hidden_size", 0) or 0)
    if hidden_size <= 0:
        raise RuntimeError("Could not infer model hidden_size for GateRA anchor context.")
    return hidden_size


GATERA_MODULE_STATE_ATTRS = (
    "gatera_gate",
    "gatera_context_bias",
    "gatera_context_film",
    "gatera_context_mlp",
    "gatera_context_temp",
    "gatera_context_token_proj",
    "gatera_context_context_proj",
    "gatera_context_q_proj",
    "gatera_context_k_proj",
    "gatera_context_v_proj",
    "gatera_context_out_proj",
    "gatera_evidence_mlp",
    "gatera_anchor_mlp",
    "gatera_anchor_token_proj",
    "gatera_anchor_context_proj",
    "gatera_anchor_q_proj",
    "gatera_anchor_k_proj",
    "gatera_anchor_v_proj",
    "gatera_anchor_out_proj",
    "gatera_anchor_score",
)


class SharedAnchorFocusController(torch.nn.Module):
    def __init__(
        self,
        anchor_feature_dim: int,
        context_rank: int,
        top_k: int = 0,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if anchor_feature_dim <= 0:
            raise ValueError("anchor_feature_dim must be positive.")
        if context_rank <= 0:
            raise ValueError("context_rank must be positive.")
        if top_k < 0:
            raise ValueError("top_k must be non-negative.")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        self.top_k = int(top_k)
        self.temperature = float(temperature)
        self.score = torch.nn.Sequential(
            torch.nn.Linear(anchor_feature_dim, context_rank, bias=True),
            torch.nn.Tanh(),
            torch.nn.Linear(context_rank, 1, bias=True),
        )
        with torch.no_grad():
            self.score[0].weight.normal_(mean=0.0, std=0.02)
            self.score[0].bias.zero_()
            self.score[2].weight.normal_(mean=0.0, std=0.02)
            self.score[2].bias.zero_()

    def forward(self, anchors: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if anchors.ndim != 3:
            raise RuntimeError(f"Expected anchor embeddings [batch, anchors, hidden], got {tuple(anchors.shape)}.")
        if mask.ndim != 2:
            raise RuntimeError(f"Expected anchor mask [batch, anchors], got {tuple(mask.shape)}.")
        if mask.shape[:2] != anchors.shape[:2]:
            raise RuntimeError(f"Anchor mask shape {tuple(mask.shape)} does not match anchors {tuple(anchors.shape)}.")
        scores = self.score(anchors).squeeze(-1) / self.temperature
        mask = mask.to(device=scores.device, dtype=torch.bool)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        if self.top_k > 0 and self.top_k < scores.shape[-1]:
            top_values, top_indices = scores.topk(self.top_k, dim=-1)
            top_mask = torch.zeros_like(mask, dtype=torch.bool, device=scores.device)
            top_mask.scatter_(1, top_indices, True)
            scores = scores.masked_fill(~(top_mask & mask), torch.finfo(scores.dtype).min)
        no_anchor = ~mask.any(dim=1)
        if bool(no_anchor.any()):
            scores = scores.clone()
            scores[no_anchor.to(device=scores.device)] = 0.0
        focus = torch.softmax(scores.float(), dim=-1).to(dtype=anchors.dtype)
        focus = focus.masked_fill(~mask.to(device=focus.device), 0.0)
        denom = focus.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(focus.dtype).tiny)
        focus = focus / denom
        focus = focus.masked_fill(no_anchor[:, None].to(device=focus.device), 0.0)
        self._last_focus_distribution = focus.detach()
        self._last_focus_distribution_for_loss = focus
        self._last_focus_mask_for_loss = mask.to(device=focus.device)
        with torch.no_grad():
            valid_focus = focus[mask.to(device=focus.device)].float()
            if bool(valid_focus.numel() > 0):
                focus_float = focus.float().clamp_min(1e-12)
                entropy = -(focus_float * focus_float.log()).sum(dim=-1)
                self._gatera_last_anchor_focus_entropy = entropy.mean().detach()
                self._gatera_last_anchor_focus_effective = torch.exp(entropy).mean().detach()
                self._gatera_last_anchor_focus_max = focus.float().max(dim=-1).values.mean().detach()
                self._gatera_last_anchor_focus_active_rate = (valid_focus > 1e-6).float().mean().detach()
        return torch.einsum("ba,bah->bh", focus, anchors)


def is_gatera_evidence_context_mode(mode: str) -> bool:
    return str(mode).startswith("evidence_")


def is_gatera_feature_context_mode(mode: str) -> bool:
    return str(mode) == "evidence_mlp"


def is_gatera_anchor_context_mode(mode: str) -> bool:
    return str(mode).startswith("evidence_anchor_")


def model_uses_gatera_evidence_context(model: torch.nn.Module) -> bool:
    return any(
        is_gatera_evidence_context_mode(getattr(module, "gatera_context_mode", "none"))
        for module in model.modules()
    )


def model_uses_gatera_feature_context(model: torch.nn.Module) -> bool:
    return any(
        is_gatera_feature_context_mode(getattr(module, "gatera_context_mode", "none"))
        for module in model.modules()
    )


def model_uses_gatera_anchor_context(model: torch.nn.Module) -> bool:
    return any(
        is_gatera_anchor_context_mode(getattr(module, "gatera_context_mode", "none"))
        for module in model.modules()
    )


def model_uses_gatera_shared_anchor_focus(model: torch.nn.Module) -> bool:
    return any(
        str(getattr(module, "gatera_context_mode", "none")) == "evidence_anchor_shared_cross"
        for module in model.modules()
    )


def set_gatera_evidence_context(model: torch.nn.Module, context: Any | None) -> None:
    if context is None:
        if model_uses_gatera_evidence_context(model):
            raise RuntimeError("GateRA evidence context is enabled but context tensors are missing.")
        return
    for module in model.modules():
        if is_gatera_evidence_context_mode(getattr(module, "gatera_context_mode", "none")):
            module._gatera_evidence_context = context


def clear_gatera_evidence_context(model: torch.nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "_gatera_evidence_context"):
            module._gatera_evidence_context = None


def evidence_context_for_logits(
    module: LoraLayer,
    logits: torch.Tensor,
) -> torch.Tensor | None:
    features = getattr(module, "_gatera_evidence_context", None)
    if features is None:
        return None
    if features.ndim != 2:
        raise RuntimeError(f"Expected 2D evidence context features, got shape {tuple(features.shape)}.")
    proj = getattr(module, "gatera_evidence_mlp", None)
    if not isinstance(proj, torch.nn.Module):
        raise RuntimeError("GateRA evidence context mode is missing gatera_evidence_mlp.")
    proj_param = next(proj.parameters())
    features = features.to(device=proj_param.device, dtype=proj_param.dtype)
    delta = proj(features).to(device=logits.device, dtype=logits.dtype)
    batch = int(features.shape[0])
    if logits.ndim >= 3:
        if logits.shape[0] != batch:
            raise RuntimeError(
                f"Evidence context batch {batch} does not match GateRA logits shape {tuple(logits.shape)}."
            )
        view_shape = [batch] + [1] * (logits.ndim - 2) + [1]
        return delta.view(*view_shape)
    if logits.ndim == 2:
        if logits.shape[0] == batch:
            return delta.view(batch, 1)
        if batch == 1:
            return delta.view(1, 1)
    raise RuntimeError(
        f"Unsupported GateRA logits shape {tuple(logits.shape)} for evidence context batch {batch}."
    )


def anchor_context_tensors(
    module: LoraLayer,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
    context = getattr(module, "_gatera_evidence_context", None)
    if context is None:
        return None, None
    if not isinstance(context, dict):
        raise RuntimeError("GateRA evidence_anchor context expects a dict with anchors/mask tensors.")
    anchors = context.get("anchors")
    mask = context.get("mask")
    if not isinstance(anchors, torch.Tensor) or not isinstance(mask, torch.Tensor):
        raise RuntimeError("GateRA evidence_anchor context missing anchors or mask tensor.")
    if anchors.ndim != 3:
        raise RuntimeError(f"Expected anchor embeddings [batch, anchors, hidden], got {tuple(anchors.shape)}.")
    if mask.ndim != 2:
        raise RuntimeError(f"Expected anchor mask [batch, anchors], got {tuple(mask.shape)}.")
    ref_param = None
    for attr in (
        "gatera_anchor_mlp",
        "gatera_anchor_token_proj",
        "gatera_anchor_score",
        "gatera_anchor_q_proj",
    ):
        mod = getattr(module, attr, None)
        if isinstance(mod, torch.nn.Module):
            ref_param = next(mod.parameters())
            break
    if ref_param is None:
        raise RuntimeError("GateRA evidence_anchor mode is missing anchor projection modules.")
    anchors = anchors.to(device=ref_param.device, dtype=ref_param.dtype)
    mask = mask.to(device=ref_param.device, dtype=torch.bool)
    return anchors, mask


def pooled_anchor_context(module: LoraLayer) -> torch.Tensor | None:
    anchors, mask = anchor_context_tensors(module)
    if anchors is None or mask is None:
        return None
    weights = mask.to(dtype=anchors.dtype).unsqueeze(-1)
    denom = weights.sum(dim=1, keepdim=False).clamp_min(1.0)
    return (anchors * weights).sum(dim=1) / denom


def focused_anchor_context(module: LoraLayer) -> torch.Tensor | None:
    anchors, mask = anchor_context_tensors(module)
    if anchors is None or mask is None:
        return None
    score_module = getattr(module, "gatera_anchor_score", None)
    if not isinstance(score_module, torch.nn.Module):
        raise RuntimeError("GateRA evidence_anchor_focus_cross is missing gatera_anchor_score.")
    top_k = int(getattr(module, "gatera_anchor_focus_top_k", 0))
    temperature = float(getattr(module, "gatera_anchor_focus_temperature", 1.0))
    if temperature <= 0.0:
        raise RuntimeError("gatera_anchor_focus_temperature must be positive.")
    scores = score_module(anchors).squeeze(-1) / temperature
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    if top_k > 0 and top_k < scores.shape[-1]:
        top_values, top_indices = scores.topk(top_k, dim=-1)
        top_mask = torch.zeros_like(mask, dtype=torch.bool, device=scores.device)
        top_mask.scatter_(1, top_indices, True)
        top_mask = top_mask & mask.to(device=scores.device)
        scores = scores.masked_fill(~top_mask, torch.finfo(scores.dtype).min)
    no_anchor = ~mask.any(dim=1)
    if bool(no_anchor.any()):
        scores = scores.clone()
        scores[no_anchor.to(device=scores.device)] = 0.0
    focus = torch.softmax(scores.float(), dim=-1).to(dtype=anchors.dtype)
    focus = focus.masked_fill(~mask.to(device=focus.device), 0.0)
    denom = focus.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(focus.dtype).tiny)
    focus = focus / denom
    focus = focus.masked_fill(no_anchor[:, None].to(device=focus.device), 0.0)
    with torch.no_grad():
        valid_focus = focus[mask.to(device=focus.device)].float()
        if bool(valid_focus.numel() > 0):
            entropy = -(focus.float().clamp_min(1e-12) * focus.float().clamp_min(1e-12).log()).sum(dim=-1)
            module._gatera_last_anchor_focus_entropy = entropy.mean().detach()
            module._gatera_last_anchor_focus_effective = torch.exp(entropy).mean().detach()
            module._gatera_last_anchor_focus_max = focus.float().max(dim=-1).values.mean().detach()
            module._gatera_last_anchor_focus_active_rate = (valid_focus > 1e-6).float().mean().detach()
    return torch.einsum("ba,bah->bh", focus, anchors)


def shared_focused_anchor_context(module: LoraLayer) -> torch.Tensor | None:
    context = getattr(module, "_gatera_evidence_context", None)
    if context is None:
        return None
    if not isinstance(context, dict):
        raise RuntimeError("GateRA evidence_anchor_shared_cross expects a dict evidence context.")
    focused = context.get("focused_anchor")
    if not isinstance(focused, torch.Tensor):
        raise RuntimeError("GateRA evidence_anchor_shared_cross missing focused_anchor tensor.")
    ref_param = None
    for attr in ("gatera_anchor_context_proj", "gatera_anchor_token_proj"):
        mod = getattr(module, attr, None)
        if isinstance(mod, torch.nn.Module):
            ref_param = next(mod.parameters())
            break
    if ref_param is None:
        raise RuntimeError("GateRA evidence_anchor_shared_cross is missing projection modules.")
    return focused.to(device=ref_param.device, dtype=ref_param.dtype)


def broadcast_anchor_delta(
    delta: torch.Tensor,
    logits: torch.Tensor,
) -> torch.Tensor:
    batch = int(delta.shape[0])
    if logits.ndim >= 3:
        if logits.shape[0] != batch:
            raise RuntimeError(
                f"Anchor context batch {batch} does not match GateRA logits shape {tuple(logits.shape)}."
            )
        view_shape = [batch] + [1] * (logits.ndim - 2) + [1]
        return delta.view(*view_shape).to(device=logits.device, dtype=logits.dtype)
    if logits.ndim == 2:
        if logits.shape[0] == batch:
            return delta.view(batch, 1).to(device=logits.device, dtype=logits.dtype)
        if batch == 1:
            return delta.view(1, 1).to(device=logits.device, dtype=logits.dtype)
    raise RuntimeError(f"Unsupported GateRA logits shape {tuple(logits.shape)} for anchor delta batch {batch}.")


def anchor_context_for_logits(
    module: LoraLayer,
    x: torch.Tensor,
    logits: torch.Tensor,
) -> torch.Tensor | None:
    context_mode = getattr(module, "gatera_context_mode", "none")
    context_scale = float(getattr(module, "gatera_context_scale", 1.0))
    rank = max(1, int(getattr(module, "gatera_context_rank", 16)))

    if context_mode == "evidence_anchor_mlp":
        pooled = pooled_anchor_context(module)
        if pooled is None:
            return None
        delta = module.gatera_anchor_mlp(pooled).to(device=logits.device, dtype=logits.dtype)
        return logits + context_scale * broadcast_anchor_delta(delta, logits)

    if context_mode == "evidence_anchor_cross":
        pooled = pooled_anchor_context(module)
        if pooled is None:
            return None
        pooled_low = module.gatera_anchor_context_proj(pooled).to(device=x.device, dtype=x.dtype)
        token_low = module.gatera_anchor_token_proj(x)
        if token_low.ndim >= 3:
            if token_low.shape[0] != pooled_low.shape[0]:
                raise RuntimeError(
                    f"Anchor batch {pooled_low.shape[0]} does not match token tensor {tuple(token_low.shape)}."
                )
            interaction = (token_low * pooled_low[:, None, :]).sum(dim=-1, keepdim=True) / math.sqrt(rank)
        elif token_low.ndim == 2 and pooled_low.shape[0] == 1:
            interaction = (token_low * pooled_low[0:1, :]).sum(dim=-1, keepdim=True) / math.sqrt(rank)
        else:
            raise RuntimeError(f"Unsupported token tensor shape for evidence_anchor_cross: {tuple(token_low.shape)}.")
        return logits + context_scale * interaction.to(device=logits.device, dtype=logits.dtype)

    if context_mode == "evidence_anchor_focus_cross":
        pooled = focused_anchor_context(module)
        if pooled is None:
            return None
        pooled_low = module.gatera_anchor_context_proj(pooled).to(device=x.device, dtype=x.dtype)
        token_low = module.gatera_anchor_token_proj(x)
        if token_low.ndim >= 3:
            if token_low.shape[0] != pooled_low.shape[0]:
                raise RuntimeError(
                    f"Focused anchor batch {pooled_low.shape[0]} does not match token tensor {tuple(token_low.shape)}."
                )
            interaction = (token_low * pooled_low[:, None, :]).sum(dim=-1, keepdim=True) / math.sqrt(rank)
        elif token_low.ndim == 2 and pooled_low.shape[0] == 1:
            interaction = (token_low * pooled_low[0:1, :]).sum(dim=-1, keepdim=True) / math.sqrt(rank)
        else:
            raise RuntimeError(
                f"Unsupported token tensor shape for evidence_anchor_focus_cross: {tuple(token_low.shape)}."
            )
        return logits + context_scale * interaction.to(device=logits.device, dtype=logits.dtype)

    if context_mode == "evidence_anchor_shared_cross":
        pooled = shared_focused_anchor_context(module)
        if pooled is None:
            return None
        pooled_low = module.gatera_anchor_context_proj(pooled).to(device=x.device, dtype=x.dtype)
        token_low = module.gatera_anchor_token_proj(x)
        if token_low.ndim >= 3:
            if token_low.shape[0] != pooled_low.shape[0]:
                raise RuntimeError(
                    f"Shared anchor batch {pooled_low.shape[0]} does not match token tensor {tuple(token_low.shape)}."
                )
            interaction = (token_low * pooled_low[:, None, :]).sum(dim=-1, keepdim=True) / math.sqrt(rank)
        elif token_low.ndim == 2 and pooled_low.shape[0] == 1:
            interaction = (token_low * pooled_low[0:1, :]).sum(dim=-1, keepdim=True) / math.sqrt(rank)
        else:
            raise RuntimeError(
                f"Unsupported token tensor shape for evidence_anchor_shared_cross: {tuple(token_low.shape)}."
            )
        return logits + context_scale * interaction.to(device=logits.device, dtype=logits.dtype)

    if context_mode == "evidence_anchor_attn":
        anchors, mask = anchor_context_tensors(module)
        if anchors is None or mask is None:
            return None
        squeeze_batch = False
        x_attn = x
        if x_attn.ndim == 2:
            if anchors.shape[0] != 1:
                raise RuntimeError(
                    f"2D evidence_anchor_attn input requires batch=1 anchors, got {anchors.shape[0]}."
                )
            x_attn = x_attn.unsqueeze(0)
            squeeze_batch = True
        if x_attn.ndim != 3:
            raise RuntimeError(
                f"evidence_anchor_attn GateRA expects a 2D or 3D hidden tensor, got shape {tuple(x.shape)}."
            )
        if x_attn.shape[0] != anchors.shape[0]:
            raise RuntimeError(f"Anchor batch {anchors.shape[0]} does not match hidden tensor {tuple(x_attn.shape)}.")
        q = module.gatera_anchor_q_proj(x_attn)
        k = module.gatera_anchor_k_proj(anchors)
        v = module.gatera_anchor_v_proj(anchors)
        scores = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(rank)
        scores = scores.masked_fill(~mask[:, None, :].to(device=scores.device), torch.finfo(scores.dtype).min)
        no_anchor = ~mask.any(dim=1)
        if bool(no_anchor.any()):
            scores = scores.clone()
            scores[no_anchor.to(device=scores.device)] = 0.0
        attn = torch.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        attended = torch.matmul(attn, v)
        delta = module.gatera_anchor_out_proj(attended)
        if squeeze_batch:
            delta = delta.squeeze(0)
        return logits + context_scale * delta.to(device=logits.device, dtype=logits.dtype)

    raise RuntimeError(f"Unsupported GateRA anchor context mode: {context_mode}")


def leading_token_context(x: torch.Tensor, max_tokens: int) -> torch.Tensor:
    if max_tokens <= 0:
        raise ValueError("--gatera-context-tokens must be positive.")
    token_dim = -2
    token_count = x.shape[token_dim]
    use_tokens = min(max_tokens, token_count)
    prefix = x.narrow(token_dim, 0, use_tokens)
    return prefix.mean(dim=token_dim, keepdim=True)


def add_prefix_context_to_gatera_logits(
    module: LoraLayer,
    x: torch.Tensor,
    logits: torch.Tensor,
) -> torch.Tensor:
    context_mode = getattr(module, "gatera_context_mode", "none")
    if context_mode == "none":
        return logits
    context_tokens = int(getattr(module, "gatera_context_tokens", 96))
    context_scale = float(getattr(module, "gatera_context_scale", 1.0))
    rank = max(1, int(getattr(module, "gatera_context_rank", 16)))

    if context_mode == "prefix_bias":
        context = leading_token_context(x, context_tokens)
        return logits + context_scale * module.gatera_context_bias(context).to(dtype=logits.dtype)

    if context_mode == "prefix_film":
        context = leading_token_context(x, context_tokens)
        scale, bias = module.gatera_context_film(context).chunk(2, dim=-1)
        scale = 0.1 * torch.tanh(scale)
        return logits * (1.0 + scale.to(dtype=logits.dtype)) + context_scale * bias.to(dtype=logits.dtype)

    if context_mode == "prefix_mlp":
        context = leading_token_context(x, context_tokens)
        return logits + context_scale * module.gatera_context_mlp(context).to(dtype=logits.dtype)

    if context_mode == "prefix_temp":
        context = leading_token_context(x, context_tokens)
        temp_logit, bias = module.gatera_context_temp(context).chunk(2, dim=-1)
        # Keep this route bounded. An unconstrained temperature can quickly
        # saturate the sequence classifier and create zero-loss/nan-gradient
        # runs, while the bounded form still lets evidence sharpen or soften gates.
        temperature = 0.5 + 1.5 * torch.sigmoid(temp_logit)
        bounded_bias = 0.5 * torch.tanh(bias)
        return logits / temperature.to(dtype=logits.dtype) + context_scale * bounded_bias.to(dtype=logits.dtype)

    if context_mode == "prefix_cross":
        context = leading_token_context(x, context_tokens)
        token_low = module.gatera_context_token_proj(x)
        context_low = module.gatera_context_context_proj(context)
        interaction = (token_low * context_low).sum(dim=-1, keepdim=True) / math.sqrt(rank)
        return logits + context_scale * interaction.to(dtype=logits.dtype)

    if context_mode == "prefix_attn":
        squeeze_batch = False
        x_attn = x
        if x_attn.ndim == 2:
            x_attn = x_attn.unsqueeze(0)
            squeeze_batch = True
        if x_attn.ndim != 3:
            raise RuntimeError(f"prefix_attn GateRA expects a 2D or 3D hidden tensor, got shape {tuple(x.shape)}.")
        use_tokens = min(context_tokens, x_attn.shape[1])
        prefix = x_attn[:, :use_tokens, :]
        q = module.gatera_context_q_proj(x_attn)
        k = module.gatera_context_k_proj(prefix)
        v = module.gatera_context_v_proj(prefix)
        scores = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(rank)
        attn = torch.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
        attended = torch.matmul(attn, v)
        delta = module.gatera_context_out_proj(attended)
        if squeeze_batch:
            delta = delta.squeeze(0)
        return logits + context_scale * delta.to(dtype=logits.dtype)

    if context_mode == "evidence_mlp":
        delta = evidence_context_for_logits(module, logits)
        if delta is None:
            return logits
        return logits + context_scale * delta

    if is_gatera_anchor_context_mode(context_mode):
        updated = anchor_context_for_logits(module, x, logits)
        return logits if updated is None else updated

    raise RuntimeError(f"Unsupported GateRA context mode: {context_mode}")


def gatera_gate_for_input(module: LoraLayer, x: torch.Tensor) -> torch.Tensor:
    mode = getattr(module, "gatera_mode", "none")
    if mode == "static":
        gate = torch.sigmoid(module.gatera_logit)
        view_shape = [1] * max(1, x.ndim)
        view_shape[-1] = 1
        return gate.to(device=x.device, dtype=x.dtype).view(*view_shape)
    if mode == "gatera":
        gate_layer = module.gatera_gate
        gate_input = x.to(dtype=gate_layer.weight.dtype)
        gate_logits = gate_layer(gate_input)
        gate_logits = add_prefix_context_to_gatera_logits(module, gate_input, gate_logits)
        return torch.sigmoid(gate_logits).to(dtype=x.dtype)
    raise RuntimeError(f"Unsupported GateRA mode on module: {mode}")


def gatera_lora_linear_forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
    self._check_forward_args(x, *args, **kwargs)
    adapter_names = kwargs.pop("adapter_names", None)
    variant_kwargs = {k: kwargs.pop(k, None) for k in VARIANT_KWARG_KEYS}

    if self.disable_adapters:
        if self.merged:
            self.unmerge()
        result = self.base_layer(x, *args, **kwargs)
    elif adapter_names is not None:
        # Mixed-adapter batches are rare in this runner; defer to PEFT's native path.
        result = self._mixed_batch_forward(x, *args, adapter_names=adapter_names, **variant_kwargs, **kwargs)
    elif self.merged:
        result = self.base_layer(x, *args, **kwargs)
    else:
        result = self.base_layer(x, *args, **kwargs)
        if self.__class__.__name__ == "Linear4bit":
            result = result.clone()
        torch_result_dtype = result.dtype

        lora_A_keys = self.lora_A.keys()
        gate_values: list[torch.Tensor] = []
        gate_entropies: list[torch.Tensor] = []
        for active_adapter in self.active_adapters:
            if active_adapter not in lora_A_keys:
                continue

            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]
            x_lora = self._cast_input_dtype(x, lora_A.weight.dtype)
            if active_adapter not in self.lora_variant:
                delta = lora_B(lora_A(dropout(x_lora))) * scaling
                delta = delta.to(torch_result_dtype)
            else:
                delta = self.lora_variant[active_adapter].forward(
                    self,
                    active_adapter=active_adapter,
                    x=x_lora,
                    result=torch.zeros_like(result),
                    **variant_kwargs,
                    **kwargs,
                )
                delta = delta.to(torch_result_dtype)
            gate = gatera_gate_for_input(self, x_lora).to(dtype=delta.dtype, device=delta.device)
            result = result + gate * delta
            gate_float = gate.float().clamp(1e-6, 1.0 - 1e-6)
            gate_values.append(gate_float.mean())
            gate_entropies.append(
                (-(gate_float * gate_float.log()) - ((1.0 - gate_float) * (1.0 - gate_float).log())).mean()
            )

        if gate_values:
            self._gatera_last_gate_mean = torch.stack(gate_values).mean()
            self._gatera_last_gate_entropy = torch.stack(gate_entropies).mean()
        result = result.to(torch_result_dtype)

    return result


def install_gatera_on_lora_layers(
    model: torch.nn.Module,
    mode: str,
    target_scope: str,
    init_gate: float,
    context_mode: str = "none",
    context_tokens: int = 96,
    context_rank: int = 16,
    context_scale: float = 1.0,
    evidence_feature_dim: int = EVIDENCE_GATE_FEATURE_DIM,
    anchor_focus_top_k: int = 0,
    anchor_focus_temperature: float = 1.0,
) -> dict[str, Any]:
    if mode == "none":
        if context_mode != "none":
            raise ValueError("--gatera-context-mode requires --gatera-mode gatera.")
        return {"mode": "none", "wrapped_layers": 0}
    if mode != "gatera" and context_mode != "none":
        raise ValueError("--gatera-context-mode currently requires --gatera-mode gatera.")
    if context_tokens <= 0:
        raise ValueError("--gatera-context-tokens must be positive.")
    if context_rank <= 0:
        raise ValueError("--gatera-context-rank must be positive.")
    if anchor_focus_top_k < 0:
        raise ValueError("--gatera-anchor-focus-top-k must be non-negative.")
    if anchor_focus_temperature <= 0.0:
        raise ValueError("--gatera-anchor-focus-temperature must be positive.")
    anchor_feature_dim = infer_model_hidden_size(model)
    init_logit = clipped_logit_probability(init_gate)
    wrapped: list[str] = []
    shared_anchor_controller: SharedAnchorFocusController | None = None
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue
        if not is_gatera_target_module(name, target_scope):
            continue
        if not module.lora_A:
            continue
        first_adapter = next(iter(module.lora_A.keys()))
        ref_param = module.lora_A[first_adapter].weight
        module.gatera_mode = mode
        if mode == "gatera":
            gate = torch.nn.Linear(module.in_features, 1, bias=True)
            with torch.no_grad():
                gate.weight.zero_()
                gate.bias.fill_(init_logit)
            module.gatera_gate = gate.to(device=ref_param.device, dtype=ref_param.dtype)
            module.gatera_context_mode = context_mode
            module.gatera_context_tokens = int(context_tokens)
            module.gatera_context_rank = int(context_rank)
            module.gatera_context_scale = float(context_scale)
            module.gatera_anchor_focus_top_k = int(anchor_focus_top_k)
            module.gatera_anchor_focus_temperature = float(anchor_focus_temperature)
            if context_mode == "evidence_anchor_shared_cross" and shared_anchor_controller is None:
                shared_anchor_controller = SharedAnchorFocusController(
                    anchor_feature_dim,
                    context_rank,
                    top_k=anchor_focus_top_k,
                    temperature=anchor_focus_temperature,
                ).to(device=ref_param.device, dtype=ref_param.dtype)
            if context_mode == "prefix_bias":
                context_bias = torch.nn.Linear(module.in_features, 1, bias=True)
                with torch.no_grad():
                    context_bias.weight.zero_()
                    context_bias.bias.zero_()
                module.gatera_context_bias = context_bias.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode == "prefix_film":
                context_film = torch.nn.Linear(module.in_features, 2, bias=True)
                with torch.no_grad():
                    context_film.weight.zero_()
                    context_film.bias.zero_()
                module.gatera_context_film = context_film.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode == "prefix_mlp":
                context_mlp = torch.nn.Sequential(
                    torch.nn.Linear(module.in_features, context_rank, bias=True),
                    torch.nn.SiLU(),
                    torch.nn.Linear(context_rank, 1, bias=True),
                )
                with torch.no_grad():
                    context_mlp[0].weight.normal_(mean=0.0, std=0.02)
                    context_mlp[0].bias.zero_()
                    context_mlp[2].weight.zero_()
                    context_mlp[2].bias.zero_()
                module.gatera_context_mlp = context_mlp.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode == "prefix_temp":
                context_temp = torch.nn.Linear(module.in_features, 2, bias=True)
                with torch.no_grad():
                    context_temp.weight.zero_()
                    context_temp.bias.zero_()
                module.gatera_context_temp = context_temp.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode == "prefix_cross":
                token_proj = torch.nn.Linear(module.in_features, context_rank, bias=False)
                context_proj = torch.nn.Linear(module.in_features, context_rank, bias=False)
                with torch.no_grad():
                    token_proj.weight.normal_(mean=0.0, std=0.02)
                    context_proj.weight.zero_()
                module.gatera_context_token_proj = token_proj.to(device=ref_param.device, dtype=ref_param.dtype)
                module.gatera_context_context_proj = context_proj.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode == "prefix_attn":
                q_proj = torch.nn.Linear(module.in_features, context_rank, bias=False)
                k_proj = torch.nn.Linear(module.in_features, context_rank, bias=False)
                v_proj = torch.nn.Linear(module.in_features, context_rank, bias=False)
                out_proj = torch.nn.Linear(context_rank, 1, bias=True)
                with torch.no_grad():
                    q_proj.weight.normal_(mean=0.0, std=0.02)
                    k_proj.weight.normal_(mean=0.0, std=0.02)
                    v_proj.weight.normal_(mean=0.0, std=0.02)
                    out_proj.weight.zero_()
                    out_proj.bias.zero_()
                module.gatera_context_q_proj = q_proj.to(device=ref_param.device, dtype=ref_param.dtype)
                module.gatera_context_k_proj = k_proj.to(device=ref_param.device, dtype=ref_param.dtype)
                module.gatera_context_v_proj = v_proj.to(device=ref_param.device, dtype=ref_param.dtype)
                module.gatera_context_out_proj = out_proj.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode == "evidence_mlp":
                evidence_mlp = torch.nn.Sequential(
                    torch.nn.Linear(evidence_feature_dim, context_rank, bias=True),
                    torch.nn.SiLU(),
                    torch.nn.Linear(context_rank, 1, bias=True),
                )
                with torch.no_grad():
                    evidence_mlp[0].weight.normal_(mean=0.0, std=0.02)
                    evidence_mlp[0].bias.zero_()
                    evidence_mlp[2].weight.zero_()
                    evidence_mlp[2].bias.zero_()
                module.gatera_evidence_mlp = evidence_mlp.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode == "evidence_anchor_mlp":
                anchor_mlp = torch.nn.Sequential(
                    torch.nn.Linear(anchor_feature_dim, context_rank, bias=True),
                    torch.nn.SiLU(),
                    torch.nn.Linear(context_rank, 1, bias=True),
                )
                with torch.no_grad():
                    anchor_mlp[0].weight.normal_(mean=0.0, std=0.02)
                    anchor_mlp[0].bias.zero_()
                    anchor_mlp[2].weight.zero_()
                    anchor_mlp[2].bias.zero_()
                module.gatera_anchor_mlp = anchor_mlp.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode == "evidence_anchor_cross":
                token_proj = torch.nn.Linear(module.in_features, context_rank, bias=False)
                context_proj = torch.nn.Linear(anchor_feature_dim, context_rank, bias=False)
                with torch.no_grad():
                    token_proj.weight.normal_(mean=0.0, std=0.02)
                    context_proj.weight.zero_()
                module.gatera_anchor_token_proj = token_proj.to(device=ref_param.device, dtype=ref_param.dtype)
                module.gatera_anchor_context_proj = context_proj.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode == "evidence_anchor_focus_cross":
                token_proj = torch.nn.Linear(module.in_features, context_rank, bias=False)
                context_proj = torch.nn.Linear(anchor_feature_dim, context_rank, bias=False)
                anchor_score = torch.nn.Sequential(
                    torch.nn.Linear(anchor_feature_dim, context_rank, bias=True),
                    torch.nn.Tanh(),
                    torch.nn.Linear(context_rank, 1, bias=True),
                )
                with torch.no_grad():
                    token_proj.weight.normal_(mean=0.0, std=0.02)
                    context_proj.weight.normal_(mean=0.0, std=0.02)
                    anchor_score[0].weight.normal_(mean=0.0, std=0.02)
                    anchor_score[0].bias.zero_()
                    anchor_score[2].weight.normal_(mean=0.0, std=0.02)
                    anchor_score[2].bias.zero_()
                module.gatera_anchor_token_proj = token_proj.to(device=ref_param.device, dtype=ref_param.dtype)
                module.gatera_anchor_context_proj = context_proj.to(device=ref_param.device, dtype=ref_param.dtype)
                module.gatera_anchor_score = anchor_score.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode == "evidence_anchor_shared_cross":
                token_proj = torch.nn.Linear(module.in_features, context_rank, bias=False)
                context_proj = torch.nn.Linear(anchor_feature_dim, context_rank, bias=False)
                with torch.no_grad():
                    token_proj.weight.normal_(mean=0.0, std=0.02)
                    context_proj.weight.normal_(mean=0.0, std=0.02)
                module.gatera_anchor_token_proj = token_proj.to(device=ref_param.device, dtype=ref_param.dtype)
                module.gatera_anchor_context_proj = context_proj.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode == "evidence_anchor_attn":
                q_proj = torch.nn.Linear(module.in_features, context_rank, bias=False)
                k_proj = torch.nn.Linear(anchor_feature_dim, context_rank, bias=False)
                v_proj = torch.nn.Linear(anchor_feature_dim, context_rank, bias=False)
                out_proj = torch.nn.Linear(context_rank, 1, bias=True)
                with torch.no_grad():
                    q_proj.weight.normal_(mean=0.0, std=0.02)
                    k_proj.weight.normal_(mean=0.0, std=0.02)
                    v_proj.weight.normal_(mean=0.0, std=0.02)
                    out_proj.weight.zero_()
                    out_proj.bias.zero_()
                module.gatera_anchor_q_proj = q_proj.to(device=ref_param.device, dtype=ref_param.dtype)
                module.gatera_anchor_k_proj = k_proj.to(device=ref_param.device, dtype=ref_param.dtype)
                module.gatera_anchor_v_proj = v_proj.to(device=ref_param.device, dtype=ref_param.dtype)
                module.gatera_anchor_out_proj = out_proj.to(device=ref_param.device, dtype=ref_param.dtype)
            elif context_mode != "none":
                raise ValueError(f"Unsupported GateRA context mode: {context_mode}")
        elif mode == "static":
            module.gatera_logit = torch.nn.Parameter(
                torch.full((), init_logit, device=ref_param.device, dtype=ref_param.dtype)
            )
        else:
            raise ValueError(f"Unsupported GateRA mode: {mode}")
        module.forward = types.MethodType(gatera_lora_linear_forward, module)
        wrapped.append(name)
    if shared_anchor_controller is not None:
        model.add_module("gatera_shared_anchor_focus", shared_anchor_controller)
    return {
        "mode": mode,
        "target_scope": target_scope,
        "init_gate": float(init_gate),
        "context_mode": context_mode,
        "context_tokens": int(context_tokens),
        "context_rank": int(context_rank),
        "context_scale": float(context_scale),
        "evidence_feature_dim": int(evidence_feature_dim),
        "anchor_feature_dim": int(anchor_feature_dim),
        "anchor_focus_top_k": int(anchor_focus_top_k),
        "anchor_focus_temperature": float(anchor_focus_temperature),
        "wrapped_layers": len(wrapped),
        "wrapped_layer_preview": wrapped[:12],
    }


def gatera_regularization_loss(
    model: torch.nn.Module,
    entropy_weight: float,
    sparsity_weight: float,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    if entropy_weight <= 0.0 and sparsity_weight <= 0.0:
        return None, {}
    means: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    for module in model.modules():
        mean_value = getattr(module, "_gatera_last_gate_mean", None)
        entropy_value = getattr(module, "_gatera_last_gate_entropy", None)
        if isinstance(mean_value, torch.Tensor) and isinstance(entropy_value, torch.Tensor):
            means.append(mean_value)
            entropies.append(entropy_value)
    if not means:
        return None, {}
    mean_gate = torch.stack(means).mean()
    entropy = torch.stack(entropies).mean()
    loss = entropy_weight * entropy + sparsity_weight * mean_gate
    stats = {
        "gatera_gate_mean": float(mean_gate.detach().cpu()),
        "gatera_gate_entropy": float(entropy.detach().cpu()),
    }
    return loss, stats


def add_gatera_regularization(
    model: torch.nn.Module,
    loss: torch.Tensor,
    entropy_weight: float,
    sparsity_weight: float,
) -> torch.Tensor:
    reg_loss, _ = gatera_regularization_loss(model, entropy_weight, sparsity_weight)
    if reg_loss is None:
        return loss
    return loss + reg_loss.to(device=loss.device, dtype=loss.dtype)


def shared_anchor_focus_distribution(model: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor] | None:
    controller = getattr(model, "gatera_shared_anchor_focus", None)
    if not isinstance(controller, SharedAnchorFocusController):
        return None
    focus = getattr(controller, "_last_focus_distribution_for_loss", None)
    mask = getattr(controller, "_last_focus_mask_for_loss", None)
    if not isinstance(focus, torch.Tensor) or not isinstance(mask, torch.Tensor):
        return None
    if focus.ndim != 2 or mask.ndim != 2 or focus.shape != mask.shape:
        return None
    return focus, mask.to(device=focus.device, dtype=torch.bool)


def shared_anchor_focus_entropy_loss(
    model: torch.nn.Module,
    entropy_weight: float,
) -> torch.Tensor | None:
    if entropy_weight <= 0.0:
        return None
    focus_pair = shared_anchor_focus_distribution(model)
    if focus_pair is None:
        return None
    focus, mask = focus_pair
    active = mask.any(dim=-1)
    if not bool(active.any()):
        return None
    focus_float = focus.float().clamp_min(1e-12)
    entropy = -(focus_float * focus_float.log()).sum(dim=-1)
    return float(entropy_weight) * entropy[active].mean()


def shared_anchor_teacher_focus_loss(
    model: torch.nn.Module,
    teacher_targets: torch.Tensor | None,
    loss_type: str,
) -> torch.Tensor | None:
    if teacher_targets is None:
        return None
    focus_pair = shared_anchor_focus_distribution(model)
    if focus_pair is None:
        return None
    focus, mask = focus_pair
    targets = teacher_targets.to(device=focus.device, dtype=focus.dtype)
    if targets.shape != focus.shape:
        return None
    targets = targets * mask.to(dtype=targets.dtype)
    positive = targets.sum(dim=-1) > 0
    if not bool(positive.any()):
        return None
    focus_float = focus.float().clamp_min(1e-12)
    targets_float = targets.float()
    if loss_type == "positive_mass":
        mass = (focus_float * targets_float).sum(dim=-1).clamp_min(1e-8)
        return -torch.log(mass[positive]).mean()
    if loss_type == "ce":
        denom = targets_float.sum(dim=-1, keepdim=True).clamp_min(1.0)
        target_dist = targets_float / denom
        loss = -(target_dist * focus_float.log()).sum(dim=-1)
        return loss[positive].mean()
    raise RuntimeError(f"Unsupported shared anchor teacher focus loss: {loss_type}")


def build_gatera_evidence_context(
    model: torch.nn.Module,
    evidence_gate_features: torch.Tensor | None = None,
    evidence_anchor_input_ids: torch.Tensor | None = None,
    evidence_anchor_attention_mask: torch.Tensor | None = None,
) -> Any | None:
    if model_uses_gatera_anchor_context(model):
        if evidence_anchor_input_ids is None or evidence_anchor_attention_mask is None:
            raise RuntimeError("GateRA evidence_anchor context requires evidence_anchor_input_ids and mask.")
        if evidence_anchor_input_ids.ndim != 3 or evidence_anchor_attention_mask.ndim != 3:
            raise RuntimeError(
                "Expected evidence anchor tensors with shape [batch, anchors, tokens], "
                f"got ids={tuple(evidence_anchor_input_ids.shape)} "
                f"mask={tuple(evidence_anchor_attention_mask.shape)}."
            )
        embed = model.get_input_embeddings()
        embed_param = embed.weight
        ids = evidence_anchor_input_ids.to(device=embed_param.device)
        mask = evidence_anchor_attention_mask.to(device=embed_param.device)
        batch, anchors, tokens = ids.shape
        flat_ids = ids.reshape(batch * anchors, tokens)
        flat_mask = mask.reshape(batch * anchors, tokens)
        flat_emb = embed(flat_ids)
        weights = flat_mask.to(dtype=flat_emb.dtype).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)
        pooled = (flat_emb * weights).sum(dim=1) / denom
        pooled = pooled.reshape(batch, anchors, -1)
        anchor_mask = mask.bool().any(dim=-1)
        context = {"anchors": pooled, "mask": anchor_mask}
        if model_uses_gatera_shared_anchor_focus(model):
            controller = getattr(model, "gatera_shared_anchor_focus", None)
            if not isinstance(controller, SharedAnchorFocusController):
                raise RuntimeError("GateRA evidence_anchor_shared_cross is missing model.gatera_shared_anchor_focus.")
            controller_param = next(controller.parameters())
            focused = controller(
                pooled.to(device=controller_param.device, dtype=controller_param.dtype),
                anchor_mask.to(device=controller_param.device),
            )
            context["focused_anchor"] = focused
        return context
    if model_uses_gatera_feature_context(model):
        if evidence_gate_features is None:
            raise RuntimeError("GateRA evidence_mlp context requires evidence_gate_features.")
        return evidence_gate_features
    return None


def collect_gatera_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    shared_controller = getattr(model, "gatera_shared_anchor_focus", None)
    if isinstance(shared_controller, SharedAnchorFocusController):
        for param_name, tensor in shared_controller.state_dict().items():
            state[f"gatera_shared_anchor_focus.{param_name}"] = tensor.detach().cpu()
    for name, module in model.named_modules():
        mode = getattr(module, "gatera_mode", "none")
        if mode == "gatera":
            for attr in GATERA_MODULE_STATE_ATTRS:
                submodule = getattr(module, attr, None)
                if not isinstance(submodule, torch.nn.Module):
                    continue
                for param_name, tensor in submodule.state_dict().items():
                    state[f"{name}.{attr}.{param_name}"] = tensor.detach().cpu()
        elif mode == "static" and hasattr(module, "gatera_logit"):
            state[f"{name}.gatera_logit"] = module.gatera_logit.detach().cpu()
    return state


def collect_gatera_runtime_stats(model: torch.nn.Module) -> dict[str, float | None]:
    gate_means: list[torch.Tensor] = []
    gate_entropies: list[torch.Tensor] = []
    focus_entropies: list[torch.Tensor] = []
    focus_effective: list[torch.Tensor] = []
    focus_max: list[torch.Tensor] = []
    focus_active: list[torch.Tensor] = []
    for module in model.modules():
        gate_mean = getattr(module, "_gatera_last_gate_mean", None)
        gate_entropy = getattr(module, "_gatera_last_gate_entropy", None)
        if isinstance(gate_mean, torch.Tensor):
            gate_means.append(gate_mean.detach().float())
        if isinstance(gate_entropy, torch.Tensor):
            gate_entropies.append(gate_entropy.detach().float())
        anchor_entropy = getattr(module, "_gatera_last_anchor_focus_entropy", None)
        anchor_effective = getattr(module, "_gatera_last_anchor_focus_effective", None)
        anchor_max = getattr(module, "_gatera_last_anchor_focus_max", None)
        anchor_active = getattr(module, "_gatera_last_anchor_focus_active_rate", None)
        if isinstance(anchor_entropy, torch.Tensor):
            focus_entropies.append(anchor_entropy.detach().float())
        if isinstance(anchor_effective, torch.Tensor):
            focus_effective.append(anchor_effective.detach().float())
        if isinstance(anchor_max, torch.Tensor):
            focus_max.append(anchor_max.detach().float())
        if isinstance(anchor_active, torch.Tensor):
            focus_active.append(anchor_active.detach().float())

    def mean_or_none(values: list[torch.Tensor]) -> float | None:
        if not values:
            return None
        return float(torch.stack(values).mean().cpu().item())

    return {
        "gate_mean": mean_or_none(gate_means),
        "gate_entropy": mean_or_none(gate_entropies),
        "anchor_focus_entropy": mean_or_none(focus_entropies),
        "anchor_focus_effective": mean_or_none(focus_effective),
        "anchor_focus_max": mean_or_none(focus_max),
        "anchor_focus_active_rate": mean_or_none(focus_active),
    }


def save_gatera_state(path: Path, model: torch.nn.Module, args: argparse.Namespace) -> None:
    if args.gatera_mode == "none":
        return
    state = collect_gatera_state(model)
    if not state:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mode": args.gatera_mode,
            "target_scope": args.gatera_target_scope,
            "init_gate": float(args.gatera_init_gate),
            "context_mode": args.gatera_context_mode,
            "context_tokens": int(args.gatera_context_tokens),
            "context_rank": int(args.gatera_context_rank),
            "context_scale": float(args.gatera_context_scale),
            "evidence_feature_dim": int(args.gatera_evidence_feature_dim),
            "anchor_max_items": int(args.gatera_anchor_max_items),
            "anchor_source": str(args.gatera_anchor_source),
            "anchor_max_tokens": int(args.gatera_anchor_max_tokens),
            "anchor_focus_top_k": int(args.gatera_anchor_focus_top_k),
            "anchor_focus_temperature": float(args.gatera_anchor_focus_temperature),
            "runtime_stats": collect_gatera_runtime_stats(model),
            "state_dict": state,
        },
        path,
    )


def load_gatera_state(path: Path, model: torch.nn.Module) -> int:
    if not path.exists():
        return 0
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload)
    loaded = 0
    module_map = dict(model.named_modules())
    for key, value in state.items():
        if key.startswith("gatera_shared_anchor_focus."):
            shared_controller = getattr(model, "gatera_shared_anchor_focus", None)
            if not isinstance(shared_controller, SharedAnchorFocusController):
                continue
            shared_key = key[len("gatera_shared_anchor_focus.") :]
            shared_state = shared_controller.state_dict()
            if shared_key not in shared_state:
                continue
            target = shared_state[shared_key]
            target.copy_(value.to(device=target.device, dtype=target.dtype))
            loaded += 1
            continue
        if key.endswith(".gatera_logit"):
            module_name = key[: -len(".gatera_logit")]
            module = module_map.get(module_name)
            if module is None or not hasattr(module, "gatera_logit"):
                continue
            target = module.gatera_logit
        else:
            target = None
            for attr in GATERA_MODULE_STATE_ATTRS:
                marker = f".{attr}."
                if marker not in key:
                    continue
                module_name, param_name = key.split(marker, 1)
                module = module_map.get(module_name)
                submodule = getattr(module, attr, None) if module is not None else None
                if not isinstance(submodule, torch.nn.Module):
                    break
                named_params = dict(submodule.named_parameters())
                named_buffers = dict(submodule.named_buffers())
                target = named_params.get(param_name, named_buffers.get(param_name))
                break
            if target is None:
                continue
        if tuple(target.shape) != tuple(value.shape):
            continue
        with torch.no_grad():
            target.copy_(value.to(device=target.device, dtype=target.dtype))
            loaded += 1
    return loaded


EVIDENCE_ATTENTION_BIAS_MODULE_STATE_ATTRS = (
    "evidence_attention_bias_token_proj",
    "evidence_attention_bias_anchor_proj",
)


def model_uses_evidence_attention_bias(model: torch.nn.Module) -> bool:
    return any(
        str(getattr(module, "evidence_attention_bias_mode", "none")) != "none"
        for module in model.modules()
    )


def set_evidence_attention_bias_context(model: torch.nn.Module, context: Any | None) -> None:
    if context is None:
        if model_uses_evidence_attention_bias(model):
            raise RuntimeError("Evidence attention bias is enabled but context tensors are missing.")
        return
    for module in model.modules():
        if str(getattr(module, "evidence_attention_bias_mode", "none")) != "none":
            module._evidence_attention_bias_context = context


def clear_evidence_attention_bias_context(model: torch.nn.Module) -> None:
    for module in model.modules():
        if hasattr(module, "_evidence_attention_bias_context"):
            module._evidence_attention_bias_context = None


def build_evidence_attention_bias_context(
    model: torch.nn.Module,
    evidence_anchor_input_ids: torch.Tensor | None,
    evidence_anchor_attention_mask: torch.Tensor | None,
) -> dict[str, torch.Tensor] | None:
    if not model_uses_evidence_attention_bias(model):
        return None
    if evidence_anchor_input_ids is None or evidence_anchor_attention_mask is None:
        raise RuntimeError("Evidence attention bias requires evidence_anchor_input_ids and mask.")
    if evidence_anchor_input_ids.ndim != 3 or evidence_anchor_attention_mask.ndim != 3:
        raise RuntimeError(
            "Expected evidence anchor tensors with shape [batch, anchors, tokens], "
            f"got ids={tuple(evidence_anchor_input_ids.shape)} "
            f"mask={tuple(evidence_anchor_attention_mask.shape)}."
        )
    embed = model.get_input_embeddings()
    embed_param = embed.weight
    ids = evidence_anchor_input_ids.to(device=embed_param.device)
    mask = evidence_anchor_attention_mask.to(device=embed_param.device)
    batch, anchors, tokens = ids.shape
    flat_ids = ids.reshape(batch * anchors, tokens)
    flat_mask = mask.reshape(batch * anchors, tokens)
    flat_emb = embed(flat_ids)
    weights = flat_mask.to(dtype=flat_emb.dtype).unsqueeze(-1)
    denom = weights.sum(dim=1).clamp_min(1.0)
    pooled = (flat_emb * weights).sum(dim=1) / denom
    pooled = pooled.reshape(batch, anchors, -1)
    anchor_mask = mask.bool().any(dim=-1)
    controller = getattr(model, "evidence_attention_anchor_focus", None)
    if not isinstance(controller, SharedAnchorFocusController):
        raise RuntimeError("Evidence attention bias is missing model.evidence_attention_anchor_focus.")
    controller_param = next(controller.parameters())
    focused = controller(
        pooled.to(device=controller_param.device, dtype=controller_param.dtype),
        anchor_mask.to(device=controller_param.device),
    )
    return {"focused_anchor": focused, "anchors": pooled, "mask": anchor_mask}


def evidence_attention_key_bias(
    module: torch.nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor | None:
    context = getattr(module, "_evidence_attention_bias_context", None)
    if context is None:
        return attention_mask
    if not isinstance(context, dict):
        raise RuntimeError("Evidence attention bias context must be a dict.")
    focused = context.get("focused_anchor")
    if not isinstance(focused, torch.Tensor):
        raise RuntimeError("Evidence attention bias context missing focused_anchor tensor.")
    token_proj = getattr(module, "evidence_attention_bias_token_proj", None)
    anchor_proj = getattr(module, "evidence_attention_bias_anchor_proj", None)
    if not isinstance(token_proj, torch.nn.Module) or not isinstance(anchor_proj, torch.nn.Module):
        raise RuntimeError("Evidence attention bias modules are missing projections.")
    if attention_mask is None:
        return None
    if attention_mask.ndim != 4:
        return attention_mask
    rank = max(1, int(getattr(module, "evidence_attention_bias_rank", 16)))
    scale = float(getattr(module, "evidence_attention_bias_scale", 0.1))
    hidden_low = token_proj(hidden_states.to(dtype=token_proj.weight.dtype))
    focused_low = anchor_proj(focused.to(device=token_proj.weight.device, dtype=token_proj.weight.dtype))
    if hidden_low.shape[0] != focused_low.shape[0]:
        raise RuntimeError(
            f"Evidence attention bias batch {focused_low.shape[0]} does not match hidden tensor {tuple(hidden_low.shape)}."
        )
    key_scores = (hidden_low * focused_low[:, None, :]).sum(dim=-1) / math.sqrt(rank)
    key_scores = scale * torch.tanh(key_scores)
    key_len = int(attention_mask.shape[-1])
    query_len = int(attention_mask.shape[-2])
    if key_scores.shape[-1] < key_len:
        raise RuntimeError(
            f"Evidence attention key scores length {key_scores.shape[-1]} is shorter than key_len {key_len}."
        )
    key_scores = key_scores[:, -key_len:]
    bias = key_scores[:, None, None, :].expand(-1, 1, query_len, -1)
    with torch.no_grad():
        valid_bias = bias.detach().float()
        module._evidence_attention_last_bias_mean = valid_bias.mean()
        module._evidence_attention_last_bias_abs_mean = valid_bias.abs().mean()
        module._evidence_attention_last_bias_max = valid_bias.max()
        module._evidence_attention_last_bias_min = valid_bias.min()
    return attention_mask + bias.to(device=attention_mask.device, dtype=attention_mask.dtype)


def evidence_biased_qwen3_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values=None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    from transformers.models.qwen3.modeling_qwen3 import (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb,
        eager_attention_forward,
    )

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    biased_attention_mask = evidence_attention_key_bias(self, hidden_states, attention_mask)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation,
        eager_attention_forward,
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        biased_attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def install_evidence_attention_bias(
    model: torch.nn.Module,
    mode: str,
    rank: int,
    scale: float,
    anchor_focus_top_k: int,
    anchor_focus_temperature: float,
) -> dict[str, Any]:
    if mode == "none":
        return {"enabled": False, "mode": "none", "wrapped_layers": 0}
    if mode != "shared_anchor_key":
        raise ValueError(f"Unsupported --evidence-attention-bias-mode: {mode}")
    if rank <= 0:
        raise ValueError("--evidence-attention-bias-rank must be positive.")
    if anchor_focus_top_k < 0:
        raise ValueError("--evidence-attention-bias-anchor-focus-top-k must be non-negative.")
    if anchor_focus_temperature <= 0.0:
        raise ValueError("--evidence-attention-bias-anchor-focus-temperature must be positive.")
    anchor_feature_dim = infer_model_hidden_size(model)
    wrapped: list[str] = []
    controller: SharedAnchorFocusController | None = None
    for name, module in model.named_modules():
        if module.__class__.__name__ != "Qwen3Attention":
            continue
        ref_param = module.q_proj.weight
        ref_dtype = None
        for param in module.parameters():
            if param.dtype.is_floating_point or param.dtype.is_complex:
                ref_dtype = param.dtype
                break
        if ref_dtype is None:
            ref_dtype = torch.float32
        if controller is None:
            controller = SharedAnchorFocusController(
                anchor_feature_dim,
                rank,
                top_k=anchor_focus_top_k,
                temperature=anchor_focus_temperature,
            ).to(device=ref_param.device, dtype=ref_dtype)
        token_proj = torch.nn.Linear(module.q_proj.in_features, rank, bias=False)
        anchor_proj = torch.nn.Linear(anchor_feature_dim, rank, bias=False)
        with torch.no_grad():
            token_proj.weight.normal_(mean=0.0, std=0.02)
            anchor_proj.weight.normal_(mean=0.0, std=0.02)
        module.evidence_attention_bias_mode = mode
        module.evidence_attention_bias_rank = int(rank)
        module.evidence_attention_bias_scale = float(scale)
        module.evidence_attention_bias_token_proj = token_proj.to(device=ref_param.device, dtype=ref_dtype)
        module.evidence_attention_bias_anchor_proj = anchor_proj.to(device=ref_param.device, dtype=ref_dtype)
        module.forward = types.MethodType(evidence_biased_qwen3_attention_forward, module)
        wrapped.append(name)
    if controller is None:
        raise RuntimeError("No Qwen3Attention modules found for evidence attention bias.")
    model.add_module("evidence_attention_anchor_focus", controller)
    return {
        "enabled": True,
        "mode": mode,
        "rank": int(rank),
        "scale": float(scale),
        "anchor_feature_dim": int(anchor_feature_dim),
        "anchor_focus_top_k": int(anchor_focus_top_k),
        "anchor_focus_temperature": float(anchor_focus_temperature),
        "wrapped_layers": len(wrapped),
        "wrapped_layer_preview": wrapped[:12],
    }


def collect_evidence_attention_bias_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    controller = getattr(model, "evidence_attention_anchor_focus", None)
    if isinstance(controller, SharedAnchorFocusController):
        for param_name, tensor in controller.state_dict().items():
            state[f"evidence_attention_anchor_focus.{param_name}"] = tensor.detach().cpu()
    for name, module in model.named_modules():
        if str(getattr(module, "evidence_attention_bias_mode", "none")) == "none":
            continue
        for attr in EVIDENCE_ATTENTION_BIAS_MODULE_STATE_ATTRS:
            submodule = getattr(module, attr, None)
            if not isinstance(submodule, torch.nn.Module):
                continue
            for param_name, tensor in submodule.state_dict().items():
                state[f"{name}.{attr}.{param_name}"] = tensor.detach().cpu()
    return state


def collect_evidence_attention_bias_runtime_stats(model: torch.nn.Module) -> dict[str, float | None]:
    means: list[torch.Tensor] = []
    abs_means: list[torch.Tensor] = []
    maxes: list[torch.Tensor] = []
    mins: list[torch.Tensor] = []
    focus_entropies: list[torch.Tensor] = []
    focus_effective: list[torch.Tensor] = []
    focus_max: list[torch.Tensor] = []
    focus_active: list[torch.Tensor] = []
    controller = getattr(model, "evidence_attention_anchor_focus", None)
    if isinstance(controller, SharedAnchorFocusController):
        for attr, out in (
            ("_gatera_last_anchor_focus_entropy", focus_entropies),
            ("_gatera_last_anchor_focus_effective", focus_effective),
            ("_gatera_last_anchor_focus_max", focus_max),
            ("_gatera_last_anchor_focus_active_rate", focus_active),
        ):
            value = getattr(controller, attr, None)
            if isinstance(value, torch.Tensor):
                out.append(value.detach().float())
    for module in model.modules():
        for attr, out in (
            ("_evidence_attention_last_bias_mean", means),
            ("_evidence_attention_last_bias_abs_mean", abs_means),
            ("_evidence_attention_last_bias_max", maxes),
            ("_evidence_attention_last_bias_min", mins),
        ):
            value = getattr(module, attr, None)
            if isinstance(value, torch.Tensor):
                out.append(value.detach().float())

    def mean_or_none(values: list[torch.Tensor]) -> float | None:
        if not values:
            return None
        return float(torch.stack(values).mean().cpu().item())

    return {
        "bias_mean": mean_or_none(means),
        "bias_abs_mean": mean_or_none(abs_means),
        "bias_max": mean_or_none(maxes),
        "bias_min": mean_or_none(mins),
        "anchor_focus_entropy": mean_or_none(focus_entropies),
        "anchor_focus_effective": mean_or_none(focus_effective),
        "anchor_focus_max": mean_or_none(focus_max),
        "anchor_focus_active_rate": mean_or_none(focus_active),
    }


def save_evidence_attention_bias_state(path: Path, model: torch.nn.Module, args: argparse.Namespace) -> None:
    if args.evidence_attention_bias_mode == "none":
        return
    state = collect_evidence_attention_bias_state(model)
    if not state:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mode": args.evidence_attention_bias_mode,
            "rank": int(args.evidence_attention_bias_rank),
            "scale": float(args.evidence_attention_bias_scale),
            "anchor_max_items": int(args.evidence_attention_bias_anchor_max_items),
            "anchor_source": str(args.evidence_attention_bias_anchor_source),
            "anchor_max_tokens": int(args.evidence_attention_bias_anchor_max_tokens),
            "anchor_focus_top_k": int(args.evidence_attention_bias_anchor_focus_top_k),
            "anchor_focus_temperature": float(args.evidence_attention_bias_anchor_focus_temperature),
            "runtime_stats": collect_evidence_attention_bias_runtime_stats(model),
            "state_dict": state,
        },
        path,
    )


def load_evidence_attention_bias_state(path: Path, model: torch.nn.Module) -> int:
    if not path.exists():
        return 0
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload)
    module_map = dict(model.named_modules())
    loaded = 0
    for key, value in state.items():
        if key.startswith("evidence_attention_anchor_focus."):
            controller = getattr(model, "evidence_attention_anchor_focus", None)
            if not isinstance(controller, SharedAnchorFocusController):
                continue
            controller_key = key[len("evidence_attention_anchor_focus.") :]
            controller_state = controller.state_dict()
            if controller_key not in controller_state:
                continue
            target = controller_state[controller_key]
            target.copy_(value.to(device=target.device, dtype=target.dtype))
            loaded += 1
            continue
        target = None
        for attr in EVIDENCE_ATTENTION_BIAS_MODULE_STATE_ATTRS:
            marker = f".{attr}."
            if marker not in key:
                continue
            module_name, param_name = key.split(marker, 1)
            module = module_map.get(module_name)
            submodule = getattr(module, attr, None) if module is not None else None
            if not isinstance(submodule, torch.nn.Module):
                continue
            sub_state = submodule.state_dict()
            if param_name not in sub_state:
                continue
            target = sub_state[param_name]
            break
        if target is None:
            continue
        target.copy_(value.to(device=target.device, dtype=target.dtype))
        loaded += 1
    return loaded


class EvidenceLogitAdapter(torch.nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_labels: int,
        rank: int,
        scale: float = 1.0,
        dropout: float = 0.0,
        focus_top_k: int = 0,
        focus_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if num_labels <= 1:
            raise ValueError("num_labels must be at least 2.")
        if rank <= 0:
            raise ValueError("rank must be positive.")
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError("dropout must be in [0, 1).")
        self.hidden_size = int(hidden_size)
        self.num_labels = int(num_labels)
        self.rank = int(rank)
        self.scale = float(scale)
        self.dropout_p = float(dropout)
        self.focus_top_k = int(focus_top_k)
        self.focus_temperature = float(focus_temperature)
        self.focus = SharedAnchorFocusController(
            anchor_feature_dim=hidden_size,
            context_rank=rank,
            top_k=focus_top_k,
            temperature=focus_temperature,
        )
        self.norm = torch.nn.LayerNorm(hidden_size)
        self.down = torch.nn.Linear(hidden_size, rank)
        self.dropout = torch.nn.Dropout(dropout)
        self.out = torch.nn.Linear(rank, num_labels)
        with torch.no_grad():
            self.down.weight.normal_(mean=0.0, std=0.02)
            self.down.bias.zero_()
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(
        self,
        logits: torch.Tensor,
        anchor_embeddings: torch.Tensor,
        anchor_mask: torch.Tensor,
    ) -> torch.Tensor:
        if logits.ndim != 2:
            raise RuntimeError(f"EvidenceLogitAdapter expects logits [batch, labels], got {tuple(logits.shape)}.")
        if logits.shape[-1] != self.num_labels:
            raise RuntimeError(
                f"EvidenceLogitAdapter num_labels={self.num_labels} does not match logits {tuple(logits.shape)}."
            )
        ref = self.down.weight
        anchors = anchor_embeddings.to(device=ref.device, dtype=ref.dtype)
        mask = anchor_mask.to(device=ref.device, dtype=torch.bool)
        focus = self.focus(anchors, mask)
        hidden = torch.tanh(self.down(self.norm(focus)))
        delta = self.out(self.dropout(hidden)) * self.scale
        has_anchor = mask.any(dim=1).to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
        delta = delta * has_anchor
        with torch.no_grad():
            delta_float = delta.detach().float()
            self._last_delta_abs_mean = delta_float.abs().mean()
            self._last_delta_max_abs = delta_float.abs().max()
            self._last_delta_norm = delta_float.norm(dim=-1).mean()
            self._last_has_anchor_rate = has_anchor.detach().float().mean()
        return logits + delta.to(device=logits.device, dtype=logits.dtype)


def model_uses_evidence_logit_adapter(model: torch.nn.Module) -> bool:
    return isinstance(getattr(model, "evidence_logit_adapter", None), EvidenceLogitAdapter)


def install_evidence_logit_adapter(
    model: torch.nn.Module,
    mode: str,
    num_labels: int,
    rank: int,
    scale: float,
    dropout: float,
    focus_top_k: int,
    focus_temperature: float,
) -> dict[str, Any]:
    if mode == "none":
        return {"enabled": False, "mode": "none"}
    if mode != "anchor_delta":
        raise ValueError(f"Unsupported --evidence-logit-adapter-mode: {mode}")
    hidden_size = infer_model_hidden_size(model)
    module = EvidenceLogitAdapter(
        hidden_size=hidden_size,
        num_labels=int(num_labels),
        rank=int(rank),
        scale=float(scale),
        dropout=float(dropout),
        focus_top_k=int(focus_top_k),
        focus_temperature=float(focus_temperature),
    )
    embed = model.get_input_embeddings()
    module.to(device=embed.weight.device)
    model.add_module("evidence_logit_adapter", module)
    trainable = sum(int(param.numel()) for param in module.parameters() if param.requires_grad)
    return {
        "enabled": True,
        "mode": mode,
        "hidden_size": int(hidden_size),
        "num_labels": int(num_labels),
        "rank": int(rank),
        "scale": float(scale),
        "dropout": float(dropout),
        "anchor_focus_top_k": int(focus_top_k),
        "anchor_focus_temperature": float(focus_temperature),
        "trainable_parameters": trainable,
    }


def evidence_logit_adapter_fuse_logits(
    model: torch.nn.Module,
    logits: torch.Tensor,
    evidence_anchor_input_ids: torch.Tensor | None,
    evidence_anchor_attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    module = getattr(model, "evidence_logit_adapter", None)
    if not isinstance(module, EvidenceLogitAdapter):
        return logits
    if evidence_anchor_input_ids is None or evidence_anchor_attention_mask is None:
        raise RuntimeError("Evidence logit adapter requires evidence_anchor_input_ids and mask.")
    anchor_embeddings, anchor_mask = soft_evidence_anchor_embeddings(
        model,
        evidence_anchor_input_ids,
        evidence_anchor_attention_mask,
    )
    return module(logits, anchor_embeddings, anchor_mask)


def collect_evidence_logit_adapter_runtime_stats(model: torch.nn.Module) -> dict[str, float | None]:
    module = getattr(model, "evidence_logit_adapter", None)
    if not isinstance(module, EvidenceLogitAdapter):
        return {}

    def tensor_attr(name: str) -> float | None:
        value = getattr(module, name, None)
        if isinstance(value, torch.Tensor):
            return float(value.detach().float().cpu().item())
        return None

    focus = module.focus

    def focus_attr(name: str) -> float | None:
        value = getattr(focus, name, None)
        if isinstance(value, torch.Tensor):
            return float(value.detach().float().cpu().item())
        return None

    return {
        "delta_abs_mean": tensor_attr("_last_delta_abs_mean"),
        "delta_max_abs": tensor_attr("_last_delta_max_abs"),
        "delta_norm": tensor_attr("_last_delta_norm"),
        "has_anchor_rate": tensor_attr("_last_has_anchor_rate"),
        "anchor_focus_entropy": focus_attr("_gatera_last_anchor_focus_entropy"),
        "anchor_focus_effective": focus_attr("_gatera_last_anchor_focus_effective"),
        "anchor_focus_max": focus_attr("_gatera_last_anchor_focus_max"),
        "anchor_focus_active_rate": focus_attr("_gatera_last_anchor_focus_active_rate"),
    }


def save_evidence_logit_adapter_state(path: Path, model: torch.nn.Module, args: argparse.Namespace) -> None:
    module = getattr(model, "evidence_logit_adapter", None)
    if args.evidence_logit_adapter_mode == "none" or not isinstance(module, EvidenceLogitAdapter):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mode": args.evidence_logit_adapter_mode,
            "rank": int(module.rank),
            "scale": float(module.scale),
            "dropout": float(module.dropout_p),
            "hidden_size": int(module.hidden_size),
            "num_labels": int(module.num_labels),
            "anchor_max_items": int(args.evidence_logit_adapter_anchor_max_items),
            "anchor_max_tokens": int(args.evidence_logit_adapter_anchor_max_tokens),
            "anchor_source": str(args.evidence_logit_adapter_anchor_source),
            "anchor_focus_top_k": int(module.focus_top_k),
            "anchor_focus_temperature": float(module.focus_temperature),
            "runtime_stats": collect_evidence_logit_adapter_runtime_stats(model),
            "state_dict": module.state_dict(),
        },
        path,
    )


def load_evidence_logit_adapter_state(path: Path, model: torch.nn.Module) -> int:
    module = getattr(model, "evidence_logit_adapter", None)
    if not isinstance(module, EvidenceLogitAdapter) or not path.exists():
        return 0
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload)
    current = module.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and tuple(current[key].shape) == tuple(value.shape)
    }
    module.load_state_dict(compatible, strict=False)
    module.to(device=next(model.parameters()).device)
    return len(compatible)


class EvidenceFiLMScoreHead(torch.nn.Module):
    """Evidence-conditioned FiLM wrapper around the sequence-classification score head."""

    FOCUS_RELIABILITY_FEATURE_DIM = 5
    TEACHER_RELIABILITY_FEATURE_DIM = 6

    @classmethod
    def reliability_feature_dim_for_mode(cls, mode: str) -> int:
        if mode == "none":
            return 0
        if mode == "focus_mlp":
            return cls.FOCUS_RELIABILITY_FEATURE_DIM
        if mode == "teacher_mlp":
            return cls.TEACHER_RELIABILITY_FEATURE_DIM
        if mode == "focus_teacher_mlp":
            return cls.FOCUS_RELIABILITY_FEATURE_DIM + cls.TEACHER_RELIABILITY_FEATURE_DIM
        raise ValueError(f"Unsupported reliability_mode: {mode}")

    def __init__(
        self,
        base_score: torch.nn.Module,
        hidden_size: int,
        rank: int,
        dropout: float,
        gate_init: float,
        scale: float,
        focus_top_k: int,
        focus_temperature: float,
        reliability_mode: str,
        reliability_init: float,
        reliability_feature_init_std: float,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if rank <= 0:
            raise ValueError("rank must be positive.")
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if gate_init <= 0.0 or gate_init >= 1.0:
            raise ValueError("gate_init must be in (0, 1).")
        if focus_top_k < 0:
            raise ValueError("focus_top_k must be non-negative.")
        if focus_temperature <= 0.0:
            raise ValueError("focus_temperature must be positive.")
        reliability_feature_dim = self.reliability_feature_dim_for_mode(reliability_mode)
        if reliability_init <= 0.0 or reliability_init >= 1.0:
            raise ValueError("reliability_init must be in (0, 1).")
        if reliability_feature_init_std < 0.0:
            raise ValueError("reliability_feature_init_std must be non-negative.")
        self.base_score = base_score
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.dropout_p = float(dropout)
        self.gate_init = float(gate_init)
        self.scale = float(scale)
        self.focus_top_k = int(focus_top_k)
        self.focus_temperature = float(focus_temperature)
        self.reliability_mode = str(reliability_mode)
        self.reliability_init = float(reliability_init)
        self.reliability_feature_init_std = float(reliability_feature_init_std)
        self.reliability_feature_dim = int(reliability_feature_dim)
        self.focus = SharedAnchorFocusController(
            anchor_feature_dim=hidden_size,
            context_rank=rank,
            top_k=focus_top_k,
            temperature=focus_temperature,
        )
        self.norm = torch.nn.LayerNorm(hidden_size)
        self.down = torch.nn.Linear(hidden_size, rank)
        self.dropout = torch.nn.Dropout(dropout)
        self.scale_out = torch.nn.Linear(rank, hidden_size)
        self.shift_out = torch.nn.Linear(rank, hidden_size)
        self.reliability_mlp: torch.nn.Module | None = None
        if self.reliability_mode != "none":
            self.reliability_mlp = torch.nn.Sequential(
                torch.nn.Linear(self.reliability_feature_dim, rank),
                torch.nn.Tanh(),
                torch.nn.Linear(rank, 1),
            )
        gate_logit = math.log(gate_init / (1.0 - gate_init))
        self.gate_logit = torch.nn.Parameter(torch.tensor(gate_logit, dtype=torch.float32))
        self._evidence_score_head_context: dict[str, torch.Tensor] | None = None
        with torch.no_grad():
            self.down.weight.normal_(mean=0.0, std=0.02)
            self.down.bias.zero_()
            self.scale_out.weight.normal_(mean=0.0, std=0.001)
            self.scale_out.bias.zero_()
            self.shift_out.weight.normal_(mean=0.0, std=0.001)
            self.shift_out.bias.zero_()
            if isinstance(self.reliability_mlp, torch.nn.Sequential):
                self.reliability_mlp[0].weight.normal_(mean=0.0, std=0.02)
                self.reliability_mlp[0].bias.zero_()
                if self.reliability_feature_init_std > 0.0:
                    self.reliability_mlp[2].weight.normal_(mean=0.0, std=self.reliability_feature_init_std)
                else:
                    self.reliability_mlp[2].weight.zero_()
                self.reliability_mlp[2].bias.fill_(clipped_logit_probability(reliability_init))

    def gate_value(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_logit)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = self._evidence_score_head_context
        if context is None:
            return self.base_score(hidden_states)
        focused = context.get("focused_anchor")
        has_anchor = context.get("has_anchor")
        if not isinstance(focused, torch.Tensor):
            raise RuntimeError("Evidence score-head context missing focused_anchor tensor.")
        if hidden_states.shape[0] != focused.shape[0]:
            raise RuntimeError(
                f"Evidence score-head batch {focused.shape[0]} does not match hidden states "
                f"{tuple(hidden_states.shape)}."
            )
        ref = self.down.weight
        evidence = focused.to(device=ref.device, dtype=ref.dtype)
        z = torch.tanh(self.down(self.norm(evidence)))
        z = self.dropout(z)
        gate = self.gate_value().to(device=ref.device, dtype=ref.dtype) * float(self.scale)
        reliability = None
        if self.reliability_mlp is not None:
            reliability_features = context.get("reliability_features")
            if not isinstance(reliability_features, torch.Tensor):
                raise RuntimeError("Evidence score-head reliability gate requires reliability_features.")
            if reliability_features.shape[-1] != self.reliability_feature_dim:
                raise RuntimeError(
                    f"Evidence score-head reliability feature dim {reliability_features.shape[-1]} "
                    f"does not match expected {self.reliability_feature_dim} for mode {self.reliability_mode}."
                )
            reliability_logits = self.reliability_mlp(
                reliability_features.to(device=ref.device, dtype=ref.dtype)
            ).squeeze(-1)
            reliability = torch.sigmoid(reliability_logits).view(-1, 1)
            gate = gate * reliability
        scale_delta = torch.tanh(self.scale_out(z)) * gate
        shift_delta = self.shift_out(z) * gate
        if isinstance(has_anchor, torch.Tensor):
            anchor_gate = has_anchor.to(device=ref.device, dtype=ref.dtype).view(-1, 1)
            scale_delta = scale_delta * anchor_gate
            shift_delta = shift_delta * anchor_gate
            if reliability is not None:
                reliability = reliability * anchor_gate
        while scale_delta.ndim < hidden_states.ndim:
            scale_delta = scale_delta.unsqueeze(1)
            shift_delta = shift_delta.unsqueeze(1)
        modulated = hidden_states * (1.0 + scale_delta.to(device=hidden_states.device, dtype=hidden_states.dtype))
        modulated = modulated + shift_delta.to(device=hidden_states.device, dtype=hidden_states.dtype)
        with torch.no_grad():
            self._last_gate_value = self.gate_value().detach().float()
            self._last_scale_abs_mean = scale_delta.detach().float().abs().mean()
            self._last_scale_max_abs = scale_delta.detach().float().abs().max()
            self._last_shift_abs_mean = shift_delta.detach().float().abs().mean()
            self._last_shift_max_abs = shift_delta.detach().float().abs().max()
            if isinstance(has_anchor, torch.Tensor):
                self._last_has_anchor_rate = has_anchor.detach().float().mean()
            if reliability is not None:
                reliability_float = reliability.detach().float()
                self._last_reliability_mean = reliability_float.mean()
                self._last_reliability_min = reliability_float.min()
                self._last_reliability_max = reliability_float.max()
                self._last_reliability_std = reliability_float.std(unbiased=False)
        return self.base_score(modulated)


def find_sequence_score_head_container(model: torch.nn.Module) -> torch.nn.Module:
    candidates: list[Any] = [model]
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        candidates.append(base_model)
        nested = getattr(base_model, "model", None)
        if nested is not None:
            candidates.append(nested)
            nested_model = getattr(nested, "model", None)
            if nested_model is not None:
                candidates.append(nested_model)
    seen: set[int] = set()
    for candidate in reversed(candidates):
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if hasattr(candidate, "score"):
            return candidate
    raise RuntimeError("Could not find a sequence-classification score head on the model.")


def get_evidence_score_head(model: torch.nn.Module) -> EvidenceFiLMScoreHead | None:
    try:
        score = getattr(find_sequence_score_head_container(model), "score", None)
    except RuntimeError:
        score = None
    if isinstance(score, EvidenceFiLMScoreHead):
        return score
    module = getattr(model, "evidence_score_head", None)
    if isinstance(module, EvidenceFiLMScoreHead):
        return module
    return None


def model_uses_evidence_score_head(model: torch.nn.Module) -> bool:
    return get_evidence_score_head(model) is not None


def install_evidence_score_head(
    model: torch.nn.Module,
    mode: str,
    rank: int,
    dropout: float,
    gate_init: float,
    scale: float,
    focus_top_k: int,
    focus_temperature: float,
    reliability_mode: str,
    reliability_init: float,
    reliability_feature_init_std: float,
) -> dict[str, Any]:
    if mode == "none":
        return {"enabled": False, "mode": "none"}
    if mode != "film":
        raise ValueError(f"Unsupported --evidence-score-head-mode: {mode}")
    if isinstance(get_evidence_score_head(model), EvidenceFiLMScoreHead):
        return {"enabled": True, "mode": mode, "already_installed": True}
    hidden_size = infer_model_hidden_size(model)
    container = find_sequence_score_head_container(model)
    base_score = getattr(container, "score", None)
    if base_score is None:
        raise RuntimeError("Evidence score head requires the model to expose a score module.")
    module = EvidenceFiLMScoreHead(
        base_score=base_score,
        hidden_size=hidden_size,
        rank=int(rank),
        dropout=float(dropout),
        gate_init=float(gate_init),
        scale=float(scale),
        focus_top_k=int(focus_top_k),
        focus_temperature=float(focus_temperature),
        reliability_mode=str(reliability_mode),
        reliability_init=float(reliability_init),
        reliability_feature_init_std=float(reliability_feature_init_std),
    )
    try:
        ref_param = next(base_score.parameters())
        ref_device = ref_param.device
        ref_dtype = ref_param.dtype if ref_param.dtype.is_floating_point else torch.float32
    except StopIteration:
        embed_param = model.get_input_embeddings().weight
        ref_device = embed_param.device
        ref_dtype = embed_param.dtype
    module.to(device=ref_device, dtype=ref_dtype)
    setattr(container, "score", module)
    trainable = sum(int(param.numel()) for param in module.parameters() if param.requires_grad)
    return {
        "enabled": True,
        "mode": mode,
        "hidden_size": int(hidden_size),
        "rank": int(rank),
        "dropout": float(dropout),
        "gate_init": float(gate_init),
        "gate_value": float(module.gate_value().detach().cpu().item()),
        "scale": float(scale),
        "anchor_focus_top_k": int(focus_top_k),
        "anchor_focus_temperature": float(focus_temperature),
        "reliability_mode": str(reliability_mode),
        "reliability_init": float(reliability_init),
        "reliability_feature_init_std": float(reliability_feature_init_std),
        "reliability_feature_dim": int(module.reliability_feature_dim),
        "trainable_parameters": trainable,
    }


def evidence_score_head_focus_reliability_features(
    focus_distribution: torch.Tensor | None,
    anchor_mask: torch.Tensor,
    has_anchor: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    anchor_mask_ref = anchor_mask.to(device=device, dtype=torch.bool)
    valid_count = anchor_mask_ref.float().sum(dim=1)
    if isinstance(focus_distribution, torch.Tensor) and tuple(focus_distribution.shape[:2]) == tuple(anchor_mask.shape):
        focus_float = focus_distribution.to(device=device, dtype=torch.float32)
    else:
        mask_float = anchor_mask_ref.float()
        focus_float = mask_float / valid_count.clamp_min(1.0).view(-1, 1)
    focus_float = focus_float.masked_fill(~anchor_mask_ref, 0.0)
    focus_sum = focus_float.sum(dim=1, keepdim=True).clamp_min(1e-12)
    focus_float = focus_float / focus_sum
    focus_max = focus_float.max(dim=1).values
    focus_entropy = -(focus_float.clamp_min(1e-12) * focus_float.clamp_min(1e-12).log()).sum(dim=1)
    entropy_denom = valid_count.clamp_min(2.0).log().clamp_min(1e-6)
    normalized_entropy = (focus_entropy / entropy_denom).clamp(min=0.0, max=1.0)
    effective_ratio = (torch.exp(focus_entropy) / valid_count.clamp_min(1.0)).clamp(min=0.0, max=1.0)
    valid_count_ratio = (valid_count / max(float(anchor_mask.shape[1]), 1.0)).clamp(min=0.0, max=1.0)
    features = torch.stack(
        [
            focus_max,
            normalized_entropy,
            effective_ratio,
            valid_count_ratio,
            has_anchor.float(),
        ],
        dim=1,
    )
    return features.to(device=device, dtype=dtype)


def evidence_score_head_teacher_reliability_features(
    teacher_logits: torch.Tensor | None,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if teacher_logits is None:
        return torch.zeros(
            batch_size,
            EvidenceFiLMScoreHead.TEACHER_RELIABILITY_FEATURE_DIM,
            device=device,
            dtype=dtype,
        )
    logits = teacher_logits.to(device=device, dtype=torch.float32)
    if logits.ndim != 2 or logits.shape[0] != batch_size:
        raise RuntimeError(
            f"Expected teacher_logits [batch, labels] with batch={batch_size}, got {tuple(logits.shape)}."
        )
    centered = logits - logits.mean(dim=-1, keepdim=True)
    logit_norm = torch.sqrt(torch.mean(centered * centered, dim=-1).clamp_min(0.0))
    probs = torch.softmax(logits, dim=-1)
    max_prob, top_idx = probs.max(dim=-1)
    entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1)
    entropy_denom = torch.tensor(
        math.log(max(int(logits.shape[-1]), 2)),
        device=device,
        dtype=torch.float32,
    )
    normalized_entropy = (entropy / entropy_denom.clamp_min(1e-6)).clamp(min=0.0, max=1.0)
    if logits.shape[-1] == 2:
        signed_margin = logits[:, 1] - logits[:, 0]
        top_margin = signed_margin.abs()
        positive_prob = probs[:, 1]
    else:
        top_values = torch.topk(logits, k=2, dim=-1).values
        top_margin = top_values[:, 0] - top_values[:, 1]
        signed_margin = top_margin
        positive_prob = top_idx.float() / max(float(logits.shape[-1] - 1), 1.0)
    features = torch.stack(
        [
            torch.tanh(signed_margin / 4.0),
            torch.tanh(top_margin / 4.0),
            max_prob,
            1.0 - normalized_entropy,
            torch.tanh(logit_norm / 4.0),
            positive_prob,
        ],
        dim=1,
    )
    return features.to(device=device, dtype=dtype)


def build_evidence_score_head_context(
    model: torch.nn.Module,
    evidence_anchor_input_ids: torch.Tensor | None,
    evidence_anchor_attention_mask: torch.Tensor | None,
    teacher_logits: torch.Tensor | None = None,
) -> dict[str, torch.Tensor] | None:
    module = get_evidence_score_head(model)
    if module is None:
        return None
    if evidence_anchor_input_ids is None or evidence_anchor_attention_mask is None:
        raise RuntimeError("Evidence score head requires evidence_anchor_input_ids and mask.")
    anchor_embeddings, anchor_mask = soft_evidence_anchor_embeddings(
        model,
        evidence_anchor_input_ids,
        evidence_anchor_attention_mask,
    )
    ref = module.down.weight
    focused = module.focus(
        anchor_embeddings.to(device=ref.device, dtype=ref.dtype),
        anchor_mask.to(device=ref.device),
    )
    has_anchor = anchor_mask.any(dim=1).to(device=ref.device, dtype=ref.dtype)
    focus_distribution = getattr(module.focus, "_last_focus_distribution", None)
    reliability_features = None
    if module.reliability_mode in {"focus_mlp", "focus_teacher_mlp"}:
        focus_features = evidence_score_head_focus_reliability_features(
            focus_distribution,
            anchor_mask,
            has_anchor,
            ref.device,
            ref.dtype,
        )
        reliability_features = focus_features if reliability_features is None else torch.cat(
            [reliability_features, focus_features],
            dim=1,
        )
    if module.reliability_mode in {"teacher_mlp", "focus_teacher_mlp"}:
        teacher_features = evidence_score_head_teacher_reliability_features(
            teacher_logits,
            int(anchor_mask.shape[0]),
            ref.device,
            ref.dtype,
        )
        reliability_features = teacher_features if reliability_features is None else torch.cat(
            [reliability_features, teacher_features],
            dim=1,
        )
    return {
        "focused_anchor": focused,
        "has_anchor": has_anchor,
        "mask": anchor_mask,
        "reliability_features": reliability_features
        if reliability_features is not None
        else torch.empty(int(anchor_mask.shape[0]), 0, device=ref.device, dtype=ref.dtype),
    }


def set_evidence_score_head_context(model: torch.nn.Module, context: dict[str, torch.Tensor] | None) -> None:
    module = get_evidence_score_head(model)
    if module is None:
        if context is not None:
            raise RuntimeError("Evidence score-head context was provided but the module is disabled.")
        return
    if context is None:
        raise RuntimeError("Evidence score head is enabled but context tensors are missing.")
    module._evidence_score_head_context = context


def clear_evidence_score_head_context(model: torch.nn.Module) -> None:
    module = get_evidence_score_head(model)
    if module is not None:
        module._evidence_score_head_context = None


def collect_evidence_score_head_runtime_stats(model: torch.nn.Module) -> dict[str, float | None]:
    module = get_evidence_score_head(model)
    if module is None:
        return {}

    def tensor_attr(name: str) -> float | None:
        value = getattr(module, name, None)
        if isinstance(value, torch.Tensor):
            return float(value.detach().float().cpu().item())
        return None

    def focus_attr(name: str) -> float | None:
        value = getattr(module.focus, name, None)
        if isinstance(value, torch.Tensor):
            return float(value.detach().float().cpu().item())
        return None

    return {
        "gate_value": tensor_attr("_last_gate_value"),
        "scale_abs_mean": tensor_attr("_last_scale_abs_mean"),
        "scale_max_abs": tensor_attr("_last_scale_max_abs"),
        "shift_abs_mean": tensor_attr("_last_shift_abs_mean"),
        "shift_max_abs": tensor_attr("_last_shift_max_abs"),
        "has_anchor_rate": tensor_attr("_last_has_anchor_rate"),
        "reliability_mean": tensor_attr("_last_reliability_mean"),
        "reliability_min": tensor_attr("_last_reliability_min"),
        "reliability_max": tensor_attr("_last_reliability_max"),
        "reliability_std": tensor_attr("_last_reliability_std"),
        "anchor_focus_entropy": focus_attr("_gatera_last_anchor_focus_entropy"),
        "anchor_focus_effective": focus_attr("_gatera_last_anchor_focus_effective"),
        "anchor_focus_max": focus_attr("_gatera_last_anchor_focus_max"),
        "anchor_focus_active_rate": focus_attr("_gatera_last_anchor_focus_active_rate"),
    }


def save_evidence_score_head_state(path: Path, model: torch.nn.Module, args: argparse.Namespace) -> None:
    module = get_evidence_score_head(model)
    if args.evidence_score_head_mode == "none" or module is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mode": args.evidence_score_head_mode,
            "rank": int(module.rank),
            "dropout": float(module.dropout_p),
            "gate_init": float(module.gate_init),
            "gate_value": float(module.gate_value().detach().cpu().item()),
            "scale": float(module.scale),
            "hidden_size": int(module.hidden_size),
            "anchor_max_items": int(args.evidence_score_head_anchor_max_items),
            "anchor_max_tokens": int(args.evidence_score_head_anchor_max_tokens),
            "anchor_source": str(args.evidence_score_head_anchor_source),
            "anchor_focus_top_k": int(module.focus_top_k),
            "anchor_focus_temperature": float(module.focus_temperature),
            "reliability_mode": str(module.reliability_mode),
            "reliability_init": float(module.reliability_init),
            "reliability_feature_init_std": float(module.reliability_feature_init_std),
            "reliability_feature_dim": int(module.reliability_feature_dim),
            "runtime_stats": collect_evidence_score_head_runtime_stats(model),
            "state_dict": module.state_dict(),
        },
        path,
    )


def load_evidence_score_head_state(path: Path, model: torch.nn.Module) -> int:
    module = get_evidence_score_head(model)
    if module is None or not path.exists():
        return 0
    payload = torch.load(path, map_location="cpu")
    state = payload.get("state_dict", payload)
    current = module.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and tuple(current[key].shape) == tuple(value.shape)
    }
    module.load_state_dict(compatible, strict=False)
    module.to(device=next(model.parameters()).device)
    return len(compatible)


def freeze_gatera_parameters(model: torch.nn.Module) -> dict[str, int]:
    frozen_tensors = 0
    frozen_parameters = 0
    for module in model.modules():
        for attr in GATERA_MODULE_STATE_ATTRS:
            submodule = getattr(module, attr, None)
            if not isinstance(submodule, torch.nn.Module):
                continue
            for param in submodule.parameters():
                if param.requires_grad:
                    frozen_tensors += 1
                    frozen_parameters += int(param.numel())
                param.requires_grad_(False)
        if hasattr(module, "gatera_logit"):
            param = module.gatera_logit
            if isinstance(param, torch.nn.Parameter):
                if param.requires_grad:
                    frozen_tensors += 1
                    frozen_parameters += int(param.numel())
                param.requires_grad_(False)
    return {"frozen_tensors": frozen_tensors, "frozen_parameters": frozen_parameters}


def freeze_except_soft_evidence_prefix(model: torch.nn.Module) -> dict[str, int]:
    module = getattr(model, "soft_evidence_prefix", None)
    if not isinstance(module, SoftEvidencePrefixEncoder):
        raise RuntimeError("--train-only-soft-evidence-prefix requires --soft-evidence-prefix-tokens > 0.")
    frozen_tensors = 0
    frozen_parameters = 0
    for param in model.parameters():
        if param.requires_grad:
            frozen_tensors += 1
            frozen_parameters += int(param.numel())
        param.requires_grad_(False)
    trainable_tensors = 0
    trainable_parameters = 0
    for param in module.parameters():
        param.requires_grad_(True)
        trainable_tensors += 1
        trainable_parameters += int(param.numel())
    return {
        "frozen_tensors": frozen_tensors,
        "frozen_parameters": frozen_parameters,
        "trainable_tensors": trainable_tensors,
        "trainable_parameters": trainable_parameters,
    }


class BinaryLabelTrainer(Trainer):
    def __init__(
        self,
        *args,
        zero_token_id: int,
        one_token_id: int,
        gatera_entropy_weight: float = 0.0,
        gatera_sparsity_weight: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.zero_token_id = int(zero_token_id)
        self.one_token_id = int(one_token_id)
        self.gatera_entropy_weight = float(gatera_entropy_weight)
        self.gatera_sparsity_weight = float(gatera_sparsity_weight)

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch=None,
    ):
        labels = inputs.pop("class_labels")
        outputs = model(**inputs, logits_to_keep=1)
        logits = outputs.logits[:, -1, [self.zero_token_id, self.one_token_id]]
        loss = torch.nn.functional.cross_entropy(logits.float(), labels)
        if model.training:
            loss = add_gatera_regularization(
                model,
                loss,
                self.gatera_entropy_weight,
                self.gatera_sparsity_weight,
            )
        return (loss, outputs) if return_outputs else loss

    def prediction_step(
        self,
        model,
        inputs,
        prediction_loss_only: bool,
        ignore_keys=None,
    ):
        inputs = self._prepare_inputs(inputs)
        labels = inputs.pop("class_labels")
        with torch.no_grad():
            outputs = model(**inputs, logits_to_keep=1)
            logits = outputs.logits[:, -1, [self.zero_token_id, self.one_token_id]]
            loss = torch.nn.functional.cross_entropy(logits.float(), labels)
        if prediction_loss_only:
            return (loss.detach(), None, None)
        return (loss.detach(), logits.detach(), labels.detach())


class EvidenceBottleneckTrainer(Trainer):
    def __init__(
        self,
        *args,
        tokenizer,
        task_description: str,
        label_instruction: str,
        zero_token_id: int,
        one_token_id: int,
        max_seq_length: int,
        truncation_strategy: str,
        evidence_max_items: int,
        evidence_max_new_tokens: int,
        evidence_temperature: float,
        evidence_top_p: float,
        evidence_full_loss_weight: float,
        evidence_sufficiency_loss_weight: float,
        evidence_policy_loss_weight: float,
        evidence_drop_reward_weight: float,
        evidence_length_penalty: float,
        evidence_invalid_penalty: float,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.task_description = task_description
        self.label_instruction = label_instruction
        self.zero_token_id = int(zero_token_id)
        self.one_token_id = int(one_token_id)
        self.max_seq_length = int(max_seq_length)
        self.truncation_strategy = truncation_strategy
        self.evidence_max_items = int(evidence_max_items)
        self.evidence_max_new_tokens = int(evidence_max_new_tokens)
        self.evidence_temperature = float(evidence_temperature)
        self.evidence_top_p = float(evidence_top_p)
        self.evidence_full_loss_weight = float(evidence_full_loss_weight)
        self.evidence_sufficiency_loss_weight = float(evidence_sufficiency_loss_weight)
        self.evidence_policy_loss_weight = float(evidence_policy_loss_weight)
        self.evidence_drop_reward_weight = float(evidence_drop_reward_weight)
        self.evidence_length_penalty = float(evidence_length_penalty)
        self.evidence_invalid_penalty = float(evidence_invalid_penalty)

    def _rows_from_inputs(self, inputs: dict[str, Any]) -> list[dict[str, Any]]:
        row_indices = inputs["row_indices"].detach().cpu().tolist()
        if not hasattr(self.train_dataset, "rows"):
            raise RuntimeError("EvidenceBottleneckTrainer expects a SequencePromptDataset train_dataset.")
        return [self.train_dataset.rows[int(idx)] for idx in row_indices]

    def _generate_evidence(self, model, rows: list[dict[str, Any]]) -> tuple[list[str], list[list[int]], list[list[str]]]:
        prompts = [row["evidence_prompt"] for row in rows]
        device = next(model.parameters()).device
        max_prompt_len = max(1, self.max_seq_length - self.evidence_max_new_tokens)
        enc = encode_prompt_batch(
            self.tokenizer,
            prompts,
            max_prompt_len,
            self.truncation_strategy,
            device,
        )
        was_training = model.training
        model.eval()
        with torch.no_grad():
            generated = model.generate(
                **enc,
                max_new_tokens=self.evidence_max_new_tokens,
                do_sample=self.evidence_temperature > 0.0,
                temperature=max(self.evidence_temperature, 1e-6),
                top_p=self.evidence_top_p,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        if was_training:
            model.train()
        prompt_width = enc["input_ids"].shape[1]
        completion_ids: list[list[int]] = []
        completion_texts: list[str] = []
        selected_ids: list[list[str]] = []
        for row, seq in zip(rows, generated):
            completion = seq[prompt_width:].detach().cpu().tolist()
            completion_ids.append(completion)
            text = self.tokenizer.decode(completion, skip_special_tokens=True)
            completion_texts.append(text)
            selected_ids.append(
                parse_evidence_ids(
                    text,
                    row["evidence_candidates"],
                    self.evidence_max_items,
                )
            )
        return completion_texts, completion_ids, selected_ids

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch=None,
    ):
        labels = inputs["class_labels"]
        rows = self._rows_from_inputs(inputs)
        completion_texts, completion_ids, selected_ids = self._generate_evidence(model, rows)
        selected_counts = [len(ids) for ids in selected_ids]
        full_prompts = [row["prompt"] for row in rows]
        evidence_prompts = [
            build_selected_evidence_prompt(
                ids,
                row["evidence_candidates"],
                self.task_description,
                self.label_instruction,
            )
            for row, ids in zip(rows, selected_ids)
        ]
        drop_prompts = [
            build_drop_evidence_prompt(
                ids,
                row["evidence_candidates"],
                self.task_description,
                self.label_instruction,
            )
            for row, ids in zip(rows, selected_ids)
        ]

        zero = self.zero_token_id
        one = self.one_token_id
        full_loss = batch_label_loss_for_prompts(
            model,
            self.tokenizer,
            full_prompts,
            labels,
            self.max_seq_length,
            self.truncation_strategy,
            zero,
            one,
        )
        evidence_loss = batch_label_loss_for_prompts(
            model,
            self.tokenizer,
            evidence_prompts,
            labels,
            self.max_seq_length,
            self.truncation_strategy,
            zero,
            one,
        )
        loss = (
            self.evidence_full_loss_weight * full_loss
            + self.evidence_sufficiency_loss_weight * evidence_loss
        )

        if self.evidence_policy_loss_weight > 0.0:
            with torch.no_grad():
                evidence_loss_values = batch_label_loss_values_for_prompts(
                    model,
                    self.tokenizer,
                    evidence_prompts,
                    labels,
                    self.max_seq_length,
                    self.truncation_strategy,
                    zero,
                    one,
                )
                drop_loss_values = batch_label_loss_values_for_prompts(
                    model,
                    self.tokenizer,
                    drop_prompts,
                    labels,
                    self.max_seq_length,
                    self.truncation_strategy,
                    zero,
                    one,
                )
                lengths = torch.tensor(
                    [len(ids) / max(1, self.evidence_max_items) for ids in selected_ids],
                    dtype=torch.float32,
                    device=labels.device,
                )
                invalid = torch.tensor(
                    [1.0 if not ids else 0.0 for ids in selected_ids],
                    dtype=torch.float32,
                    device=labels.device,
                )
                reward = (
                    -evidence_loss_values
                    + self.evidence_drop_reward_weight * drop_loss_values
                    - self.evidence_length_penalty * lengths
                    - self.evidence_invalid_penalty * invalid
                )
                reward_mean = float(reward.detach().float().mean().cpu())
                if reward.numel() > 1:
                    advantage = reward - reward.mean()
                else:
                    advantage = reward
                advantage = advantage.detach()
            evidence_prompts_for_generation = [row["evidence_prompt"] for row in rows]
            mean_logprob, _ = completion_logprobs(
                model,
                self.tokenizer,
                evidence_prompts_for_generation,
                completion_ids,
                self.max_seq_length,
                self.truncation_strategy,
            )
            policy_loss = -(advantage * mean_logprob).mean()
            loss = loss + self.evidence_policy_loss_weight * policy_loss
        else:
            reward_mean = math.nan

        if is_rank_zero() and self.state.global_step % max(1, self.args.logging_steps) == 0:
            invalid_rate = sum(1 for count in selected_counts if count == 0) / max(1, len(selected_counts))
            mean_selected = sum(selected_counts) / max(1, len(selected_counts))
            print(
                "[evidence_step] "
                f"step={self.state.global_step} "
                f"selected_mean={mean_selected:.2f} "
                f"invalid_rate={invalid_rate:.3f} "
                f"reward_mean={reward_mean:.4g} "
                f"sample_ids={selected_ids[0] if selected_ids else []} "
                f"sample_text={completion_texts[0][:120]!r}"
            )

        return (loss, None) if return_outputs else loss


class RegularizedSequenceClassificationTrainer(Trainer):
    def __init__(
        self,
        *args,
        sequence_label_smoothing: float,
        sequence_logit_margin_l2: float,
        sequence_label_loss_weight: float = 1.0,
        sequence_class_weights: list[float] | None = None,
        teacher_logit_weight: float = 0.0,
        teacher_distill_weight: float = 0.0,
        teacher_distill_loss: str = "margin_mse",
        gatera_entropy_weight: float = 0.0,
        gatera_sparsity_weight: float = 0.0,
        gatera_anchor_focus_entropy_weight: float = 0.0,
        gatera_anchor_teacher_loss_weight: float = 0.0,
        gatera_anchor_teacher_loss_type: str = "positive_mass",
        use_gatera_evidence_context: bool = False,
        use_evidence_attention_bias: bool = False,
        use_evidence_logit_adapter: bool = False,
        use_evidence_score_head: bool = False,
        use_dual_view: bool = False,
        dual_view_mixer_l2: float = 0.0,
        dual_view_full_loss_weight: float = 0.0,
        dual_view_evidence_loss_weight: float = 0.0,
        dual_view_consistency_weight: float = 0.0,
        dual_view_consistency_temperature: float = 1.0,
        soft_evidence_prefix_teacher_loss_weight: float = 0.0,
        soft_evidence_prefix_teacher_loss_type: str = "ce",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if sequence_label_smoothing < 0.0 or sequence_label_smoothing >= 1.0:
            raise ValueError("--sequence-label-smoothing must be in [0, 1).")
        if sequence_label_loss_weight < 0.0:
            raise ValueError("--sequence-label-loss-weight must be non-negative.")
        if sequence_logit_margin_l2 < 0.0:
            raise ValueError("--sequence-logit-margin-l2 must be non-negative.")
        if teacher_distill_weight < 0.0:
            raise ValueError("--teacher-distill-weight must be non-negative.")
        if dual_view_full_loss_weight < 0.0:
            raise ValueError("--dual-view-full-loss-weight must be non-negative.")
        if dual_view_evidence_loss_weight < 0.0:
            raise ValueError("--dual-view-evidence-loss-weight must be non-negative.")
        if dual_view_consistency_weight < 0.0:
            raise ValueError("--dual-view-consistency-weight must be non-negative.")
        if dual_view_consistency_temperature <= 0.0:
            raise ValueError("--dual-view-consistency-temperature must be positive.")
        if teacher_distill_loss not in {"margin_mse", "centered_mse"}:
            raise ValueError(f"Unsupported --teacher-distill-loss: {teacher_distill_loss}")
        if gatera_anchor_focus_entropy_weight < 0.0:
            raise ValueError("--gatera-anchor-focus-entropy-weight must be non-negative.")
        if gatera_anchor_teacher_loss_weight < 0.0:
            raise ValueError("--gatera-anchor-teacher-loss-weight must be non-negative.")
        if gatera_anchor_teacher_loss_type not in {"ce", "positive_mass"}:
            raise ValueError(f"Unsupported --gatera-anchor-teacher-loss-type: {gatera_anchor_teacher_loss_type}")
        self.sequence_label_smoothing = float(sequence_label_smoothing)
        self.sequence_label_loss_weight = float(sequence_label_loss_weight)
        self.sequence_logit_margin_l2 = float(sequence_logit_margin_l2)
        self.sequence_class_weights = (
            torch.tensor(sequence_class_weights, dtype=torch.float32)
            if sequence_class_weights is not None
            else None
        )
        self.teacher_logit_weight = float(teacher_logit_weight)
        self.teacher_distill_weight = float(teacher_distill_weight)
        self.teacher_distill_loss = teacher_distill_loss
        self.gatera_entropy_weight = float(gatera_entropy_weight)
        self.gatera_sparsity_weight = float(gatera_sparsity_weight)
        self.gatera_anchor_focus_entropy_weight = float(gatera_anchor_focus_entropy_weight)
        self.gatera_anchor_teacher_loss_weight = float(gatera_anchor_teacher_loss_weight)
        self.gatera_anchor_teacher_loss_type = gatera_anchor_teacher_loss_type
        self.use_gatera_evidence_context = bool(use_gatera_evidence_context)
        self.use_evidence_attention_bias = bool(use_evidence_attention_bias)
        self.use_evidence_logit_adapter = bool(use_evidence_logit_adapter)
        self.use_evidence_score_head = bool(use_evidence_score_head)
        self.use_dual_view = bool(use_dual_view)
        self.dual_view_mixer_l2 = float(dual_view_mixer_l2)
        self.dual_view_full_loss_weight = float(dual_view_full_loss_weight)
        self.dual_view_evidence_loss_weight = float(dual_view_evidence_loss_weight)
        self.dual_view_consistency_weight = float(dual_view_consistency_weight)
        self.dual_view_consistency_temperature = float(dual_view_consistency_temperature)
        self.soft_evidence_prefix_teacher_loss_weight = float(soft_evidence_prefix_teacher_loss_weight)
        if soft_evidence_prefix_teacher_loss_type not in {"ce", "positive_mass"}:
            raise ValueError(
                f"Unsupported --soft-evidence-prefix-teacher-loss-type: "
                f"{soft_evidence_prefix_teacher_loss_type}"
            )
        self.soft_evidence_prefix_teacher_loss_type = soft_evidence_prefix_teacher_loss_type

    def _fuse_teacher_logits(
        self,
        logits: torch.Tensor,
        teacher_logits: torch.Tensor | None,
    ) -> torch.Tensor:
        if teacher_logits is None or self.teacher_logit_weight == 0.0:
            return logits
        if teacher_logits.shape != logits.shape:
            raise RuntimeError(
                f"teacher_logits shape {tuple(teacher_logits.shape)} does not match logits shape {tuple(logits.shape)}"
            )
        return logits + self.teacher_logit_weight * teacher_logits.to(device=logits.device, dtype=logits.dtype)

    def _teacher_distillation_loss(
        self,
        logits: torch.Tensor,
        teacher_logits: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.teacher_distill_weight == 0.0:
            return None
        if teacher_logits is None:
            raise RuntimeError("--teacher-distill-weight requires teacher_logits in the training batch.")
        teacher_logits = teacher_logits.to(device=logits.device, dtype=torch.float32)
        logits_float = logits.float()
        if teacher_logits.shape != logits_float.shape:
            raise RuntimeError(
                f"teacher_logits shape {tuple(teacher_logits.shape)} does not match logits shape {tuple(logits_float.shape)}"
            )
        if self.teacher_distill_loss == "margin_mse":
            if logits_float.shape[-1] != 2:
                raise RuntimeError("--teacher-distill-loss margin_mse currently expects binary logits.")
            student_margin = logits_float[:, 1] - logits_float[:, 0]
            teacher_margin = teacher_logits[:, 1] - teacher_logits[:, 0]
            return torch.nn.functional.mse_loss(student_margin, teacher_margin)
        centered_student = logits_float - logits_float.mean(dim=-1, keepdim=True)
        centered_teacher = teacher_logits - teacher_logits.mean(dim=-1, keepdim=True)
        return torch.nn.functional.mse_loss(centered_student, centered_teacher)

    def _dual_view_consistency_loss(
        self,
        full_logits: torch.Tensor,
        evidence_logits: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.dual_view_consistency_weight == 0.0:
            return None
        if evidence_logits is None:
            raise RuntimeError("--dual-view-consistency-weight requires --dual-view-mode.")
        if full_logits.shape != evidence_logits.shape:
            raise RuntimeError(
                f"Dual-view consistency expects matching logits, got "
                f"full={tuple(full_logits.shape)} evidence={tuple(evidence_logits.shape)}."
            )
        temperature = float(self.dual_view_consistency_temperature)
        full_scaled = full_logits.float() / temperature
        evidence_scaled = evidence_logits.float() / temperature
        full_log_prob = torch.nn.functional.log_softmax(full_scaled, dim=-1)
        evidence_log_prob = torch.nn.functional.log_softmax(evidence_scaled, dim=-1)
        full_prob = full_log_prob.exp()
        evidence_prob = evidence_log_prob.exp()
        full_to_evidence = torch.nn.functional.kl_div(
            full_log_prob,
            evidence_prob.detach(),
            reduction="batchmean",
        )
        evidence_to_full = torch.nn.functional.kl_div(
            evidence_log_prob,
            full_prob.detach(),
            reduction="batchmean",
        )
        return 0.5 * (full_to_evidence + evidence_to_full) * (temperature * temperature)

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch=None,
    ):
        labels = inputs.pop("labels")
        teacher_logits = inputs.pop("teacher_logits", None)
        evidence_gate_features = inputs.pop("evidence_gate_features", None)
        evidence_anchor_input_ids = inputs.pop("evidence_anchor_input_ids", None)
        evidence_anchor_attention_mask = inputs.pop("evidence_anchor_attention_mask", None)
        evidence_anchor_teacher_targets = inputs.pop("evidence_anchor_teacher_targets", None)
        dual_view_input_ids = inputs.pop("dual_view_input_ids", None)
        dual_view_attention_mask = inputs.pop("dual_view_attention_mask", None)
        if self.use_gatera_evidence_context:
            set_gatera_evidence_context(
                model,
                build_gatera_evidence_context(
                    model,
                    evidence_gate_features=evidence_gate_features,
                    evidence_anchor_input_ids=evidence_anchor_input_ids,
                    evidence_anchor_attention_mask=evidence_anchor_attention_mask,
                ),
            )
        if self.use_evidence_attention_bias:
            set_evidence_attention_bias_context(
                model,
                build_evidence_attention_bias_context(
                    model,
                    evidence_anchor_input_ids,
                    evidence_anchor_attention_mask,
                ),
            )
        if self.use_evidence_score_head:
            set_evidence_score_head_context(
                model,
                build_evidence_score_head_context(
                    model,
                    evidence_anchor_input_ids,
                    evidence_anchor_attention_mask,
                    teacher_logits,
                ),
            )
        inputs = apply_soft_evidence_prefix_to_inputs(
            model,
            inputs,
            evidence_anchor_input_ids,
            evidence_anchor_attention_mask,
        )
        outputs = model(**inputs)
        # Keep the context alive through gradient-checkpoint recomputation.
        # The next batch overwrites it before its forward pass; eval paths
        # clear explicitly because they do not need backward recomputation.
        if self.use_gatera_evidence_context and not model.training:
            clear_gatera_evidence_context(model)
        if self.use_evidence_attention_bias and not model.training:
            clear_evidence_attention_bias_context(model)
        if self.use_evidence_score_head and not model.training:
            clear_evidence_score_head_context(model)
        evidence_logits = None
        if self.use_dual_view:
            if dual_view_input_ids is None or dual_view_attention_mask is None:
                raise RuntimeError("--dual-view-mode requires dual_view_input_ids and dual_view_attention_mask.")
            dual_outputs = model(
                input_ids=dual_view_input_ids,
                attention_mask=dual_view_attention_mask,
            )
            evidence_logits = dual_outputs.logits
        raw_logits = dual_view_fuse_logits(model, outputs.logits, evidence_logits, teacher_logits)
        if self.use_evidence_logit_adapter:
            raw_logits = evidence_logit_adapter_fuse_logits(
                model,
                raw_logits,
                evidence_anchor_input_ids,
                evidence_anchor_attention_mask,
            )
        logits = self._fuse_teacher_logits(raw_logits, teacher_logits)
        smoothing = self.sequence_label_smoothing if model.training else 0.0
        weight = self.sequence_class_weights.to(logits.device) if model.training and self.sequence_class_weights is not None else None
        label_loss = torch.nn.functional.cross_entropy(
            logits.float(),
            labels,
            weight=weight,
            label_smoothing=smoothing,
        )
        loss = self.sequence_label_loss_weight * label_loss
        if model.training and self.use_dual_view:
            if self.dual_view_full_loss_weight > 0.0:
                full_loss = torch.nn.functional.cross_entropy(
                    outputs.logits.float(),
                    labels,
                    weight=weight,
                    label_smoothing=smoothing,
                )
                loss = loss + self.dual_view_full_loss_weight * full_loss
            if self.dual_view_evidence_loss_weight > 0.0:
                if evidence_logits is None:
                    raise RuntimeError("--dual-view-evidence-loss-weight requires --dual-view-mode.")
                evidence_loss = torch.nn.functional.cross_entropy(
                    evidence_logits.float(),
                    labels,
                    weight=weight,
                    label_smoothing=smoothing,
                )
                loss = loss + self.dual_view_evidence_loss_weight * evidence_loss
            if self.dual_view_consistency_weight > 0.0:
                consistency_loss = self._dual_view_consistency_loss(outputs.logits, evidence_logits)
                if consistency_loss is not None:
                    loss = loss + self.dual_view_consistency_weight * consistency_loss
        if model.training and self.sequence_logit_margin_l2 > 0.0:
            if logits.shape[-1] != 2:
                raise RuntimeError("--sequence-logit-margin-l2 currently expects binary logits.")
            margin = logits.float()[:, 1] - logits.float()[:, 0]
            loss = loss + self.sequence_logit_margin_l2 * torch.mean(margin * margin)
        if model.training and self.teacher_distill_weight > 0.0:
            distill_loss = self._teacher_distillation_loss(raw_logits, teacher_logits)
            if distill_loss is not None:
                loss = loss + self.teacher_distill_weight * distill_loss
        if model.training and self.soft_evidence_prefix_teacher_loss_weight > 0.0:
            focus_loss = soft_evidence_prefix_teacher_loss(
                model,
                evidence_anchor_teacher_targets,
                evidence_anchor_attention_mask,
                self.soft_evidence_prefix_teacher_loss_type,
            )
            if focus_loss is not None:
                loss = loss + self.soft_evidence_prefix_teacher_loss_weight * focus_loss
        if model.training and self.gatera_anchor_teacher_loss_weight > 0.0:
            focus_loss = shared_anchor_teacher_focus_loss(
                model,
                evidence_anchor_teacher_targets,
                self.gatera_anchor_teacher_loss_type,
            )
            if focus_loss is not None:
                loss = loss + self.gatera_anchor_teacher_loss_weight * focus_loss
        if model.training and self.gatera_anchor_focus_entropy_weight > 0.0:
            focus_entropy = shared_anchor_focus_entropy_loss(
                model,
                self.gatera_anchor_focus_entropy_weight,
            )
            if focus_entropy is not None:
                loss = loss + focus_entropy.to(device=loss.device, dtype=loss.dtype)
        if model.training and self.dual_view_mixer_l2 > 0.0 and model_uses_dual_view(model):
            mixer = get_dual_view_mixer(model)
            if isinstance(mixer, DUAL_VIEW_MIXER_TYPES):
                mixer_penalty = mixer.l2_penalty()
                loss = loss + self.dual_view_mixer_l2 * mixer_penalty
        if model.training:
            loss = add_gatera_regularization(
                model,
                loss,
                self.gatera_entropy_weight,
                self.gatera_sparsity_weight,
            )
        return (loss, outputs) if return_outputs else loss

    def prediction_step(
        self,
        model,
        inputs,
        prediction_loss_only: bool,
        ignore_keys=None,
    ):
        inputs = self._prepare_inputs(inputs)
        labels = inputs.pop("labels")
        teacher_logits = inputs.pop("teacher_logits", None)
        evidence_gate_features = inputs.pop("evidence_gate_features", None)
        evidence_anchor_input_ids = inputs.pop("evidence_anchor_input_ids", None)
        evidence_anchor_attention_mask = inputs.pop("evidence_anchor_attention_mask", None)
        inputs.pop("evidence_anchor_teacher_targets", None)
        dual_view_input_ids = inputs.pop("dual_view_input_ids", None)
        dual_view_attention_mask = inputs.pop("dual_view_attention_mask", None)
        with torch.no_grad():
            if self.use_gatera_evidence_context:
                set_gatera_evidence_context(
                    model,
                    build_gatera_evidence_context(
                        model,
                        evidence_gate_features=evidence_gate_features,
                        evidence_anchor_input_ids=evidence_anchor_input_ids,
                        evidence_anchor_attention_mask=evidence_anchor_attention_mask,
                    ),
                )
            if self.use_evidence_attention_bias:
                set_evidence_attention_bias_context(
                    model,
                    build_evidence_attention_bias_context(
                        model,
                        evidence_anchor_input_ids,
                        evidence_anchor_attention_mask,
                    ),
                )
            if self.use_evidence_score_head:
                set_evidence_score_head_context(
                    model,
                    build_evidence_score_head_context(
                        model,
                        evidence_anchor_input_ids,
                        evidence_anchor_attention_mask,
                        teacher_logits,
                    ),
                )
            inputs = apply_soft_evidence_prefix_to_inputs(
                model,
                inputs,
                evidence_anchor_input_ids,
                evidence_anchor_attention_mask,
            )
            try:
                outputs = model(**inputs)
                evidence_logits = None
                if self.use_dual_view:
                    if dual_view_input_ids is None or dual_view_attention_mask is None:
                        raise RuntimeError("--dual-view-mode requires dual_view_input_ids and dual_view_attention_mask.")
                    dual_outputs = model(
                        input_ids=dual_view_input_ids,
                        attention_mask=dual_view_attention_mask,
                    )
                    evidence_logits = dual_outputs.logits
            finally:
                if self.use_gatera_evidence_context:
                    clear_gatera_evidence_context(model)
                if self.use_evidence_attention_bias:
                    clear_evidence_attention_bias_context(model)
                if self.use_evidence_score_head:
                    clear_evidence_score_head_context(model)
            raw_logits = dual_view_fuse_logits(model, outputs.logits, evidence_logits, teacher_logits)
            if self.use_evidence_logit_adapter:
                raw_logits = evidence_logit_adapter_fuse_logits(
                    model,
                    raw_logits,
                    evidence_anchor_input_ids,
                    evidence_anchor_attention_mask,
                )
            logits = self._fuse_teacher_logits(raw_logits, teacher_logits)
            loss = torch.nn.functional.cross_entropy(logits.float(), labels)
        if prediction_loss_only:
            return (loss.detach(), None, None)
        return (loss.detach(), logits.detach(), labels.detach())


def ensure_linear_bias(module: torch.nn.Module) -> torch.nn.Linear:
    if not isinstance(module, torch.nn.Linear):
        raise RuntimeError("--classifier-head-init prior_bias expects the score head to be torch.nn.Linear.")
    if module.bias is not None:
        return module
    replacement = torch.nn.Linear(
        module.in_features,
        module.out_features,
        bias=True,
        device=module.weight.device,
        dtype=module.weight.dtype,
    )
    with torch.no_grad():
        replacement.weight.copy_(module.weight)
        replacement.bias.zero_()
    return replacement


def load_model_and_tokenizer(
    args: argparse.Namespace,
    num_labels: int,
    sequence_class_prior: np.ndarray | None = None,
):
    local_rank = get_local_rank()
    if local_rank is not None and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    load_modes = [
        args.eval_only_adapter is not None,
        args.init_adapter is not None,
        args.resume_from_checkpoint is not None,
    ]
    if sum(load_modes) > 1:
        raise RuntimeError(
            "Use at most one of --eval-only-adapter, --init-adapter, and --resume-from-checkpoint."
        )
    eval_only = args.eval_only_adapter is not None
    init_adapter = args.init_adapter is not None
    use_trainer_gradient_checkpointing = args.gradient_checkpointing and not args.fsdp_activation_checkpointing
    if args.load_in_4bit and args.load_in_8bit:
        raise RuntimeError("Use at most one of --load-in-4bit and --load-in-8bit.")
    if args.fsdp and (args.load_in_4bit or args.load_in_8bit):
        raise RuntimeError(
            "This runner's FSDP smoke path intentionally requires --no-load-in-4bit --no-load-in-8bit. "
            "FSDP with quantized weights needs a separate compatibility pass."
        )

    tokenizer = load_tokenizer_only(args.model_id)

    quantization_config = None
    compute_dtype = torch.bfloat16 if args.bf16 else torch.float16
    if args.load_in_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )
    elif args.load_in_8bit:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
    device_map: str | dict[str, int] | None = "auto"
    if args.fsdp:
        device_map = None
    elif local_rank is not None:
        device_map = {"": local_rank}

    if args.training_loss == "sequence_classification":
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_id,
            num_labels=num_labels,
            problem_type="single_label_classification",
            quantization_config=quantization_config,
            torch_dtype=compute_dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        if not eval_only and not init_adapter and args.classifier_head_init != "default":
            score = getattr(model, "score", None)
            if score is None or not hasattr(score, "weight"):
                raise RuntimeError("--classifier-head-init requires the model to expose a score.weight head.")
            if args.classifier_head_init in {"prior_bias", "prior_bias_small_normal"}:
                score = ensure_linear_bias(score)
                model.score = score
            with torch.no_grad():
                if args.classifier_head_init == "zero":
                    score.weight.zero_()
                    if getattr(score, "bias", None) is not None:
                        score.bias.zero_()
                elif args.classifier_head_init == "small_normal":
                    score.weight.normal_(mean=0.0, std=args.classifier_head_init_std)
                    if getattr(score, "bias", None) is not None:
                        score.bias.zero_()
                elif args.classifier_head_init in {"prior_bias", "prior_bias_small_normal"}:
                    prior_array = sequence_class_prior
                    if args.classifier_head_prior_positive_rate is not None:
                        if num_labels != 2:
                            raise RuntimeError(
                                "--classifier-head-prior-positive-rate can only be used for binary tasks."
                            )
                        positive_prior = float(args.classifier_head_prior_positive_rate)
                        prior_array = np.asarray([1.0 - positive_prior, positive_prior], dtype=float)
                    if prior_array is None:
                        raise RuntimeError(
                            "--classifier-head-init prior_bias requires a class prior or training dataset."
                        )
                    eps = 1e-6
                    prior_array = np.asarray(prior_array, dtype=float)
                    if prior_array.shape != (num_labels,):
                        raise RuntimeError(
                            f"Expected class prior shape {(num_labels,)}, got {prior_array.shape}."
                        )
                    prior_array = np.clip(prior_array, eps, None)
                    prior_array = prior_array / prior_array.sum()
                    prior_logits = np.log(prior_array)
                    if args.classifier_head_init == "prior_bias_small_normal":
                        score.weight.normal_(mean=0.0, std=args.classifier_head_init_std)
                    else:
                        score.weight.zero_()
                    score.bias.zero_()
                    score.bias.copy_(
                        torch.as_tensor(prior_logits, device=score.bias.device, dtype=score.bias.dtype)
                    )
            if is_rank_zero():
                print(
                    f"[classifier_head] init={args.classifier_head_init} "
                    f"std={args.classifier_head_init_std} "
                    f"class_prior={None if sequence_class_prior is None else sequence_class_prior.tolist()}"
                )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            quantization_config=quantization_config,
            torch_dtype=compute_dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
    if use_trainer_gradient_checkpointing and not eval_only:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if (args.load_in_4bit or args.load_in_8bit) and not eval_only:
        model = prepare_model_for_kbit_training(model)
    if eval_only:
        model = PeftModel.from_pretrained(model, str(args.eval_only_adapter), is_trainable=False)
        gatera_summary = install_gatera_on_lora_layers(
            model,
            args.gatera_mode,
            args.gatera_target_scope,
            args.gatera_init_gate,
            context_mode=args.gatera_context_mode,
            context_tokens=args.gatera_context_tokens,
            context_rank=args.gatera_context_rank,
            context_scale=args.gatera_context_scale,
            evidence_feature_dim=args.gatera_evidence_feature_dim,
            anchor_focus_top_k=args.gatera_anchor_focus_top_k,
            anchor_focus_temperature=args.gatera_anchor_focus_temperature,
        )
        loaded_gatera = load_gatera_state(args.eval_only_adapter / "gatera_state.pt", model)
        if args.freeze_gatera:
            gatera_summary["freeze"] = freeze_gatera_parameters(model)
        if is_rank_zero() and args.gatera_mode != "none":
            gatera_summary["loaded_tensors"] = loaded_gatera
            print("[gatera] " + json.dumps(gatera_summary, sort_keys=True))
        evidence_attention_summary = install_evidence_attention_bias(
            model,
            args.evidence_attention_bias_mode,
            args.evidence_attention_bias_rank,
            args.evidence_attention_bias_scale,
            args.evidence_attention_bias_anchor_focus_top_k,
            args.evidence_attention_bias_anchor_focus_temperature,
        )
        loaded_evidence_attention = load_evidence_attention_bias_state(
            args.eval_only_adapter / "evidence_attention_bias.pt",
            model,
        )
        if is_rank_zero() and evidence_attention_summary.get("enabled"):
            evidence_attention_summary["loaded_tensors"] = loaded_evidence_attention
            print("[evidence_attention_bias] " + json.dumps(evidence_attention_summary, sort_keys=True))
        model.eval()
        return model, tokenizer
    if init_adapter:
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
        gatera_summary = install_gatera_on_lora_layers(
            model,
            args.gatera_mode,
            args.gatera_target_scope,
            args.gatera_init_gate,
            context_mode=args.gatera_context_mode,
            context_tokens=args.gatera_context_tokens,
            context_rank=args.gatera_context_rank,
            context_scale=args.gatera_context_scale,
            evidence_feature_dim=args.gatera_evidence_feature_dim,
            anchor_focus_top_k=args.gatera_anchor_focus_top_k,
            anchor_focus_temperature=args.gatera_anchor_focus_temperature,
        )
        loaded_gatera = load_gatera_state(args.init_adapter / "gatera_state.pt", model)
        if args.freeze_gatera:
            gatera_summary["freeze"] = freeze_gatera_parameters(model)
        if is_rank_zero() and args.gatera_mode != "none":
            gatera_summary["loaded_tensors"] = loaded_gatera
            print("[gatera] " + json.dumps(gatera_summary, sort_keys=True))
        evidence_attention_summary = install_evidence_attention_bias(
            model,
            args.evidence_attention_bias_mode,
            args.evidence_attention_bias_rank,
            args.evidence_attention_bias_scale,
            args.evidence_attention_bias_anchor_focus_top_k,
            args.evidence_attention_bias_anchor_focus_temperature,
        )
        loaded_evidence_attention = load_evidence_attention_bias_state(
            args.init_adapter / "evidence_attention_bias.pt",
            model,
        )
        if is_rank_zero() and evidence_attention_summary.get("enabled"):
            evidence_attention_summary["loaded_tensors"] = loaded_evidence_attention
            print("[evidence_attention_bias] " + json.dumps(evidence_attention_summary, sort_keys=True))
        model.print_trainable_parameters()
        return model, tokenizer
    lora_config_kwargs = {
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "bias": "none",
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    }
    if args.training_loss == "sequence_classification":
        lora_config_kwargs["task_type"] = "SEQ_CLS"
        lora_config_kwargs["modules_to_save"] = ["score"]
    else:
        lora_config_kwargs["task_type"] = "CAUSAL_LM"
    lora_config = LoraConfig(
        **lora_config_kwargs,
    )
    model = get_peft_model(model, lora_config)
    gatera_summary = install_gatera_on_lora_layers(
        model,
        args.gatera_mode,
        args.gatera_target_scope,
        args.gatera_init_gate,
        context_mode=args.gatera_context_mode,
        context_tokens=args.gatera_context_tokens,
        context_rank=args.gatera_context_rank,
        context_scale=args.gatera_context_scale,
        evidence_feature_dim=args.gatera_evidence_feature_dim,
        anchor_focus_top_k=args.gatera_anchor_focus_top_k,
        anchor_focus_temperature=args.gatera_anchor_focus_temperature,
    )
    if args.freeze_gatera:
        gatera_summary["freeze"] = freeze_gatera_parameters(model)
    if is_rank_zero() and args.gatera_mode != "none":
        print("[gatera] " + json.dumps(gatera_summary, sort_keys=True))
    evidence_attention_summary = install_evidence_attention_bias(
        model,
        args.evidence_attention_bias_mode,
        args.evidence_attention_bias_rank,
        args.evidence_attention_bias_scale,
        args.evidence_attention_bias_anchor_focus_top_k,
        args.evidence_attention_bias_anchor_focus_temperature,
    )
    if is_rank_zero() and evidence_attention_summary.get("enabled"):
        print("[evidence_attention_bias] " + json.dumps(evidence_attention_summary, sort_keys=True))
    model.print_trainable_parameters()
    return model, tokenizer


def single_token_id(tokenizer, text: str) -> int:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not ids:
        raise RuntimeError(f"Candidate label {text!r} tokenized to no ids.")
    if len(ids) != 1:
        print(f"[warn] label {text!r} tokenized to {ids}; using first token for scoring.")
    return int(ids[0])


@torch.no_grad()
def evaluate_label_logits(
    model,
    tokenizer,
    dataset: SequencePromptDataset,
    batch_size: int,
    max_seq_length: int,
    truncation_strategy: str,
    num_labels: int,
    target_col: str,
    output_path: Path | None = None,
    return_arrays: bool = False,
    teacher_logit_weight: float = 0.0,
    evidence_anchor_max_items: int = 8,
    evidence_anchor_max_tokens: int = 16,
    evidence_anchor_source: str = "teacher",
    evidence_attention_bias_anchor_max_items: int = 8,
    evidence_attention_bias_anchor_max_tokens: int = 12,
    evidence_attention_bias_anchor_source: str = "teacher",
    soft_evidence_prefix_max_items: int = 8,
    soft_evidence_prefix_max_tokens: int = 12,
    soft_evidence_prefix_source: str = "teacher",
    evidence_logit_adapter_anchor_max_items: int = 8,
    evidence_logit_adapter_anchor_max_tokens: int = 12,
    evidence_logit_adapter_anchor_source: str = "teacher",
    evidence_score_head_anchor_max_items: int = 8,
    evidence_score_head_anchor_max_tokens: int = 12,
    evidence_score_head_anchor_source: str = "teacher",
    dual_view_max_seq_length: int = 512,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
    if num_labels != 2:
        raise RuntimeError("label_only evaluation currently supports binary tasks only.")
    model.eval()
    zero_id = single_token_id(tokenizer, "0")
    one_id = single_token_id(tokenizer, "1")
    rows = dataset.rows
    probs: list[float] = []
    score_logits: list[float] = []
    labels: list[int] = []
    predictions: list[dict[str, Any]] = []
    device = next(model.parameters()).device
    use_evidence_context = model_uses_gatera_evidence_context(model)
    use_evidence_attention_bias = model_uses_evidence_attention_bias(model)
    use_soft_prefix = model_uses_soft_evidence_prefix(model)
    for start in tqdm(range(0, len(rows), batch_size), desc="eval", leave=False):
        batch = rows[start : start + batch_size]
        prompts = [row["prompt"] for row in batch]
        enc = encode_prompt_batch(tokenizer, prompts, max_seq_length, truncation_strategy, device)
        soft_anchor_ids = soft_anchor_mask = None
        if use_soft_prefix:
            soft_anchor_ids, soft_anchor_mask = encode_evidence_anchor_batch(
                batch,
                tokenizer,
                soft_evidence_prefix_max_items,
                soft_evidence_prefix_max_tokens,
                soft_evidence_prefix_source,
            )
            soft_anchor_ids = soft_anchor_ids.to(device)
            soft_anchor_mask = soft_anchor_mask.to(device)
        if use_evidence_context:
            features = None
            if model_uses_gatera_feature_context(model):
                features = [
                    row.get("evidence_gate_features", [0.0] * EVIDENCE_GATE_FEATURE_DIM)
                    for row in batch
                ]
                features = torch.as_tensor(features, dtype=torch.float32, device=device)
            anchor_ids = anchor_mask = None
            if model_uses_gatera_anchor_context(model):
                anchor_ids, anchor_mask = encode_evidence_anchor_batch(
                    batch,
                    tokenizer,
                    evidence_anchor_max_items,
                    evidence_anchor_max_tokens,
                    evidence_anchor_source,
                )
                anchor_ids = anchor_ids.to(device)
                anchor_mask = anchor_mask.to(device)
            set_gatera_evidence_context(
                model,
                build_gatera_evidence_context(
                    model,
                    evidence_gate_features=features,
                    evidence_anchor_input_ids=anchor_ids,
                    evidence_anchor_attention_mask=anchor_mask,
                ),
            )
        if use_evidence_attention_bias:
            bias_anchor_ids, bias_anchor_mask = encode_evidence_anchor_batch(
                batch,
                tokenizer,
                evidence_attention_bias_anchor_max_items,
                evidence_attention_bias_anchor_max_tokens,
                evidence_attention_bias_anchor_source,
            )
            bias_anchor_ids = bias_anchor_ids.to(device)
            bias_anchor_mask = bias_anchor_mask.to(device)
            set_evidence_attention_bias_context(
                model,
                build_evidence_attention_bias_context(model, bias_anchor_ids, bias_anchor_mask),
            )
        if use_soft_prefix:
            enc = apply_soft_evidence_prefix_to_inputs(
                model,
                enc,
                soft_anchor_ids,
                soft_anchor_mask,
            )
        try:
            out = model(**enc, logits_to_keep=1)
        finally:
            if use_evidence_context:
                clear_gatera_evidence_context(model)
            if use_evidence_attention_bias:
                clear_evidence_attention_bias_context(model)
        logits = out.logits[:, -1, [zero_id, one_id]]
        score = (logits.float()[:, 1] - logits.float()[:, 0]).detach().cpu().numpy()
        p1 = 1.0 / (1.0 + np.exp(-score))
        for row, prob, score_logit in zip(batch, p1, score):
            label = int(row["label"])
            probs.append(float(prob))
            score_logits.append(float(score_logit))
            labels.append(label)
            predictions.append(
                {
                    "visit_id": row["visit_id"],
                    "patient_id": row["patient_id"],
                    "label": label,
                    f"logit_{target_col}": float(score_logit),
                    f"prob_{target_col}": float(prob),
                    "pred": int(prob >= 0.5),
                }
            )
    y_true = np.asarray(labels, dtype=int)
    y_logit = np.asarray(score_logits, dtype=float)
    metrics = binary_metrics_from_logits(y_true, y_logit)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(predictions).to_parquet(output_path, index=False)
    if return_arrays:
        return metrics, {"labels": y_true, "logits": y_logit}
    return metrics


@torch.no_grad()
def evaluate_sequence_classifier_logits(
    model,
    tokenizer,
    dataset: SequencePromptDataset,
    batch_size: int,
    max_seq_length: int,
    truncation_strategy: str,
    num_labels: int,
    target_col: str,
    output_path: Path | None = None,
    return_arrays: bool = False,
    teacher_logit_weight: float = 0.0,
    evidence_anchor_max_items: int = 8,
    evidence_anchor_max_tokens: int = 16,
    evidence_anchor_source: str = "teacher",
    evidence_attention_bias_anchor_max_items: int = 8,
    evidence_attention_bias_anchor_max_tokens: int = 12,
    evidence_attention_bias_anchor_source: str = "teacher",
    soft_evidence_prefix_max_items: int = 8,
    soft_evidence_prefix_max_tokens: int = 12,
    soft_evidence_prefix_source: str = "teacher",
    evidence_logit_adapter_anchor_max_items: int = 8,
    evidence_logit_adapter_anchor_max_tokens: int = 12,
    evidence_logit_adapter_anchor_source: str = "teacher",
    evidence_score_head_anchor_max_items: int = 8,
    evidence_score_head_anchor_max_tokens: int = 12,
    evidence_score_head_anchor_source: str = "teacher",
    dual_view_max_seq_length: int = 512,
) -> dict[str, Any] | tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.eval()
    if num_labels < 2:
        raise RuntimeError(f"num_labels must be >= 2, got {num_labels}.")
    rows = dataset.rows
    probs: list[float] = []
    score_logits: list[float] = []
    logits_all: list[np.ndarray] = []
    labels: list[int] = []
    predictions: list[dict[str, Any]] = []
    device = next(model.parameters()).device
    use_evidence_context = model_uses_gatera_evidence_context(model)
    use_evidence_attention_bias = model_uses_evidence_attention_bias(model)
    use_soft_prefix = model_uses_soft_evidence_prefix(model)
    use_dual_view = model_uses_dual_view(model)
    use_evidence_logit_adapter = model_uses_evidence_logit_adapter(model)
    use_evidence_score_head = model_uses_evidence_score_head(model)
    for start in tqdm(range(0, len(rows), batch_size), desc="eval", leave=False):
        batch = rows[start : start + batch_size]
        prompts = [row["prompt"] for row in batch]
        enc = encode_prompt_batch(tokenizer, prompts, max_seq_length, truncation_strategy, device)
        soft_anchor_ids = soft_anchor_mask = None
        if use_soft_prefix:
            soft_anchor_ids, soft_anchor_mask = encode_evidence_anchor_batch(
                batch,
                tokenizer,
                soft_evidence_prefix_max_items,
                soft_evidence_prefix_max_tokens,
                soft_evidence_prefix_source,
            )
            soft_anchor_ids = soft_anchor_ids.to(device)
            soft_anchor_mask = soft_anchor_mask.to(device)
        if use_evidence_context:
            features = None
            if model_uses_gatera_feature_context(model):
                features = [
                    row.get("evidence_gate_features", [0.0] * EVIDENCE_GATE_FEATURE_DIM)
                    for row in batch
                ]
                features = torch.as_tensor(features, dtype=torch.float32, device=device)
            anchor_ids = anchor_mask = None
            if model_uses_gatera_anchor_context(model):
                anchor_ids, anchor_mask = encode_evidence_anchor_batch(
                    batch,
                    tokenizer,
                    evidence_anchor_max_items,
                    evidence_anchor_max_tokens,
                    evidence_anchor_source,
                )
                anchor_ids = anchor_ids.to(device)
                anchor_mask = anchor_mask.to(device)
            set_gatera_evidence_context(
                model,
                build_gatera_evidence_context(
                    model,
                    evidence_gate_features=features,
                    evidence_anchor_input_ids=anchor_ids,
                    evidence_anchor_attention_mask=anchor_mask,
                ),
            )
        if use_evidence_attention_bias:
            bias_anchor_ids, bias_anchor_mask = encode_evidence_anchor_batch(
                batch,
                tokenizer,
                evidence_attention_bias_anchor_max_items,
                evidence_attention_bias_anchor_max_tokens,
                evidence_attention_bias_anchor_source,
            )
            bias_anchor_ids = bias_anchor_ids.to(device)
            bias_anchor_mask = bias_anchor_mask.to(device)
            set_evidence_attention_bias_context(
                model,
                build_evidence_attention_bias_context(model, bias_anchor_ids, bias_anchor_mask),
            )
        adapter_anchor_ids = adapter_anchor_mask = None
        if use_evidence_logit_adapter:
            adapter_anchor_ids, adapter_anchor_mask = encode_evidence_anchor_batch(
                batch,
                tokenizer,
                evidence_logit_adapter_anchor_max_items,
                evidence_logit_adapter_anchor_max_tokens,
                evidence_logit_adapter_anchor_source,
            )
            adapter_anchor_ids = adapter_anchor_ids.to(device)
            adapter_anchor_mask = adapter_anchor_mask.to(device)
        score_anchor_ids = score_anchor_mask = None
        if use_evidence_score_head:
            score_anchor_ids, score_anchor_mask = encode_evidence_anchor_batch(
                batch,
                tokenizer,
                evidence_score_head_anchor_max_items,
                evidence_score_head_anchor_max_tokens,
                evidence_score_head_anchor_source,
            )
            score_anchor_ids = score_anchor_ids.to(device)
            score_anchor_mask = score_anchor_mask.to(device)
            score_teacher_values = [
                row.get("teacher_logits", [0.0] * num_labels)
                for row in batch
            ]
            score_teacher_tensor = torch.as_tensor(score_teacher_values, dtype=torch.float32, device=device)
            set_evidence_score_head_context(
                model,
                build_evidence_score_head_context(model, score_anchor_ids, score_anchor_mask, score_teacher_tensor),
            )
        if use_soft_prefix:
            enc = apply_soft_evidence_prefix_to_inputs(
                model,
                enc,
                soft_anchor_ids,
                soft_anchor_mask,
            )
        try:
            out = model(**enc)
            evidence_logits = None
            if use_dual_view:
                dual_prompts = [
                    str(row.get("dual_view_evidence_prompt") or row.get("prompt_original") or row.get("prompt"))
                    for row in batch
                ]
                dual_enc = encode_prompt_batch(
                    tokenizer,
                    dual_prompts,
                    dual_view_max_seq_length,
                    truncation_strategy,
                    device,
                )
                dual_out = model(**dual_enc)
                evidence_logits = dual_out.logits
        finally:
            if use_evidence_context:
                clear_gatera_evidence_context(model)
            if use_evidence_attention_bias:
                clear_evidence_attention_bias_context(model)
            if use_evidence_score_head:
                clear_evidence_score_head_context(model)
        dual_teacher_tensor = None
        if use_dual_view:
            dual_teacher_values = [
                row.get("teacher_logits", [0.0] * num_labels)
                for row in batch
            ]
            dual_teacher_tensor = torch.as_tensor(
                dual_teacher_values,
                dtype=out.logits.dtype,
                device=out.logits.device,
            )
        logits = dual_view_fuse_logits(model, out.logits, evidence_logits, dual_teacher_tensor)
        if use_evidence_logit_adapter:
            logits = evidence_logit_adapter_fuse_logits(
                model,
                logits,
                adapter_anchor_ids,
                adapter_anchor_mask,
            )
        logits = logits.float()
        if teacher_logit_weight != 0.0:
            teacher_values = [
                row.get("teacher_logits", [0.0] * num_labels)
                for row in batch
            ]
            teacher_tensor = torch.as_tensor(teacher_values, dtype=logits.dtype, device=logits.device)
            if teacher_tensor.shape != logits.shape:
                raise RuntimeError(
                    f"teacher_logits shape {tuple(teacher_tensor.shape)} does not match logits shape {tuple(logits.shape)}"
                )
            logits = logits + float(teacher_logit_weight) * teacher_tensor
        batch_logits = logits.detach().cpu().numpy()
        logits_all.extend(list(batch_logits))
        if num_labels == 2:
            score = batch_logits[:, 1] - batch_logits[:, 0]
            p1 = 1.0 / (1.0 + np.exp(-score))
            for row, prob, score_logit in zip(batch, p1, score):
                label = int(row["label"])
                probs.append(float(prob))
                score_logits.append(float(score_logit))
                labels.append(label)
                predictions.append(
                    {
                        "visit_id": row["visit_id"],
                        "patient_id": row["patient_id"],
                        "label": label,
                        f"logit_{target_col}": float(score_logit),
                        f"prob_{target_col}": float(prob),
                        "pred": int(prob >= 0.5),
                    }
                )
        else:
            batch_prob = softmax_np(batch_logits)
            batch_pred = np.argmax(batch_prob, axis=1)
            for row, prob_row, logit_row, pred in zip(batch, batch_prob, batch_logits, batch_pred):
                label = int(row["label"])
                labels.append(label)
                record: dict[str, Any] = {
                    "visit_id": row["visit_id"],
                    "patient_id": row["patient_id"],
                    "label": label,
                    "pred": int(pred),
                }
                for class_idx in range(num_labels):
                    record[f"logit_{target_col}_{class_idx}"] = float(logit_row[class_idx])
                    record[f"prob_{target_col}_{class_idx}"] = float(prob_row[class_idx])
                predictions.append(record)
    y_true = np.asarray(labels, dtype=int)
    if num_labels == 2:
        y_logit = np.asarray(score_logits, dtype=float)
        metrics = binary_metrics_from_logits(y_true, y_logit)
        arrays = {"labels": y_true, "logits": y_logit}
    else:
        y_logits_matrix = np.asarray(logits_all, dtype=float)
        metrics = multiclass_metrics_from_logits(y_true, y_logits_matrix, num_labels)
        arrays = {"labels": y_true, "logits": y_logits_matrix}
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(predictions).to_parquet(output_path, index=False)
    if return_arrays:
        return metrics, arrays
    return metrics


def choose_evaluator(args: argparse.Namespace):
    if args.training_loss == "sequence_classification":
        return evaluate_sequence_classifier_logits
    return evaluate_label_logits


def binary_metrics_from_logits(
    y_true: np.ndarray,
    y_logit: np.ndarray,
    logit_bias: float = 0.0,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_logit = np.asarray(y_logit, dtype=float) + float(logit_bias)
    y_prob = 1.0 / (1.0 + np.exp(-y_logit))
    y_pred = (y_prob >= 0.5).astype(int)
    eps = 1e-7
    y_prob_clip = np.clip(y_prob, eps, 1 - eps)
    metrics: dict[str, Any] = {
        "rows": int(len(y_true)),
        "loss": float(log_loss(y_true, np.stack([1 - y_prob_clip, y_prob_clip], axis=1), labels=[0, 1])),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "positive_rate_true": float(y_true.mean()) if len(y_true) else math.nan,
        "positive_rate_pred": float(y_pred.mean()) if len(y_pred) else math.nan,
    }
    if len(np.unique(y_true)) == 2:
        metrics["auroc"] = float(roc_auc_score(y_true, y_prob))
        metrics["prauc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["auroc"] = math.nan
        metrics["prauc"] = math.nan
    return metrics


def softmax_np(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=float)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def multiclass_metrics_from_logits(
    y_true: np.ndarray,
    logits: np.ndarray,
    num_labels: int,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    prob = softmax_np(np.asarray(logits, dtype=float))
    pred = np.argmax(prob, axis=1)
    labels = list(range(num_labels))
    eps = 1e-7
    prob_clip = np.clip(prob, eps, 1 - eps)
    prob_clip = prob_clip / np.sum(prob_clip, axis=1, keepdims=True)
    metrics: dict[str, Any] = {
        "rows": int(len(y_true)),
        "loss": float(log_loss(y_true, prob_clip, labels=labels)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, pred, average="micro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
    }
    try:
        y_onehot = np.eye(num_labels, dtype=int)[y_true]
        roc_auc_macro_ovr = roc_auc_score(
            y_onehot,
            prob,
            average="macro",
            multi_class="ovr",
            labels=labels,
        )
        metrics["roc_auc_macro_ovr"] = float(roc_auc_macro_ovr) if math.isfinite(roc_auc_macro_ovr) else None
    except ValueError:
        metrics["roc_auc_macro_ovr"] = None
    return metrics


def multiclass_log_loss_from_logits(
    y_true: np.ndarray,
    logits: np.ndarray,
    num_labels: int,
    temperature: float = 1.0,
) -> float:
    temperature = max(float(temperature), 1e-6)
    prob = softmax_np(np.asarray(logits, dtype=float) / temperature)
    eps = 1e-7
    prob_clip = np.clip(prob, eps, 1 - eps)
    prob_clip = prob_clip / np.sum(prob_clip, axis=1, keepdims=True)
    return float(log_loss(np.asarray(y_true, dtype=int), prob_clip, labels=list(range(num_labels))))


def fit_multiclass_temperature(
    y_true: np.ndarray,
    logits: np.ndarray,
    num_labels: int,
) -> tuple[float, float]:
    # One-dimensional validation NLL fit over log-temperature.
    lo = math.log(0.05)
    hi = math.log(20.0)
    for _ in range(100):
        left = lo + (hi - lo) / 3.0
        right = hi - (hi - lo) / 3.0
        left_loss = multiclass_log_loss_from_logits(y_true, logits, num_labels, math.exp(left))
        right_loss = multiclass_log_loss_from_logits(y_true, logits, num_labels, math.exp(right))
        if left_loss <= right_loss:
            hi = right
        else:
            lo = left
    temperature = math.exp((lo + hi) / 2.0)
    return float(temperature), multiclass_log_loss_from_logits(y_true, logits, num_labels, temperature)


def compute_trainer_metrics_for_num_labels(num_labels: int):
    def compute_trainer_metrics(eval_pred: Any) -> dict[str, float]:
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]
        logits_array = np.asarray(logits)
        labels_array = np.asarray(labels, dtype=int)
        if num_labels == 2:
            if logits_array.ndim == 2 and logits_array.shape[1] >= 2:
                y_logit = logits_array[:, 1] - logits_array[:, 0]
            else:
                y_logit = logits_array.reshape(-1)
            metrics = binary_metrics_from_logits(labels_array, y_logit)
        else:
            metrics = multiclass_metrics_from_logits(labels_array, logits_array, num_labels)
        return {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float, np.integer, np.floating)) and not math.isnan(float(value))
        }

    return compute_trainer_metrics


def compute_trainer_binary_metrics(eval_pred: Any) -> dict[str, float]:
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    logits = np.asarray(logits)
    labels = np.asarray(labels, dtype=int)
    if logits.ndim == 2 and logits.shape[1] >= 2:
        y_logit = logits[:, 1] - logits[:, 0]
    else:
        y_logit = logits.reshape(-1)
    metrics = binary_metrics_from_logits(labels, y_logit)
    return {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float, np.integer, np.floating)) and not math.isnan(float(value))
    }


def log_loss_from_logits(y_true: np.ndarray, y_logit: np.ndarray, bias: float = 0.0) -> float:
    y = np.asarray(y_true, dtype=float)
    x = np.asarray(y_logit, dtype=float) + float(bias)
    return float(np.mean(np.logaddexp(0.0, x) - y * x))


def log_loss_from_affine_logits(
    y_true: np.ndarray,
    y_logit: np.ndarray,
    scale: float = 1.0,
    bias: float = 0.0,
) -> float:
    y = np.asarray(y_true, dtype=float)
    x = float(scale) * np.asarray(y_logit, dtype=float) + float(bias)
    return float(np.mean(np.logaddexp(0.0, x) - y * x))


def fit_logit_bias(y_true: np.ndarray, y_logit: np.ndarray) -> tuple[float, float]:
    # One-dimensional convex calibration for the intercept only.
    lo = -20.0
    hi = 20.0
    for _ in range(100):
        left = lo + (hi - lo) / 3.0
        right = hi - (hi - lo) / 3.0
        if log_loss_from_logits(y_true, y_logit, left) <= log_loss_from_logits(y_true, y_logit, right):
            hi = right
        else:
            lo = left
    bias = (lo + hi) / 2.0
    return float(bias), log_loss_from_logits(y_true, y_logit, bias)


def fit_logit_affine(y_true: np.ndarray, y_logit: np.ndarray) -> tuple[float, float, float]:
    # Two-parameter Platt-style calibration with Newton updates.
    y = np.asarray(y_true, dtype=float)
    x = np.asarray(y_logit, dtype=float)
    design = np.column_stack([x, np.ones_like(x)])
    params = np.array([1.0, 0.0], dtype=float)
    best = params.copy()
    best_loss = log_loss_from_affine_logits(y, x, scale=best[0], bias=best[1])
    damping = 1e-4
    for _ in range(100):
        z = design @ params
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
        grad = design.T @ (p - y) / len(y)
        w = p * (1.0 - p)
        hess = (design.T * w) @ design / len(y)
        hess = hess + np.eye(2) * damping
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        current_loss = log_loss_from_affine_logits(y, x, scale=params[0], bias=params[1])
        accepted = False
        for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = params - factor * step
            if not np.all(np.isfinite(candidate)):
                continue
            candidate_loss = log_loss_from_affine_logits(
                y,
                x,
                scale=candidate[0],
                bias=candidate[1],
            )
            if candidate_loss <= current_loss + 1e-12:
                params = candidate
                accepted = True
                if candidate_loss < best_loss:
                    best_loss = candidate_loss
                    best = candidate.copy()
                break
        if not accepted or np.linalg.norm(step) < 1e-8:
            break
    return float(best[0]), float(best[1]), float(best_loss)


def attach_val_bias_calibration(
    val_metrics: dict[str, Any],
    val_arrays: dict[str, np.ndarray],
    test_metrics: dict[str, Any] | None = None,
    test_arrays: dict[str, np.ndarray] | None = None,
) -> float:
    bias, val_loss = fit_logit_bias(val_arrays["labels"], val_arrays["logits"])
    val_metrics["val_logit_bias_calibrated"] = {
        "bias": bias,
        **binary_metrics_from_logits(val_arrays["labels"], val_arrays["logits"], bias),
    }
    val_metrics["val_logit_bias_calibrated"]["loss_fit"] = val_loss
    if test_metrics is not None and test_arrays is not None:
        test_metrics["val_logit_bias_calibrated"] = {
            "bias_from_val": bias,
            **binary_metrics_from_logits(test_arrays["labels"], test_arrays["logits"], bias),
        }
    return bias


def attach_val_affine_calibration(
    val_metrics: dict[str, Any],
    val_arrays: dict[str, np.ndarray],
    test_metrics: dict[str, Any] | None = None,
    test_arrays: dict[str, np.ndarray] | None = None,
) -> tuple[float, float]:
    scale, bias, val_loss = fit_logit_affine(val_arrays["labels"], val_arrays["logits"])
    val_logits = scale * val_arrays["logits"] + bias
    val_metrics["val_logit_affine_calibrated"] = {
        "scale": scale,
        "bias": bias,
        **binary_metrics_from_logits(val_arrays["labels"], val_logits),
    }
    val_metrics["val_logit_affine_calibrated"]["loss_fit"] = val_loss
    if test_metrics is not None and test_arrays is not None:
        test_logits = scale * test_arrays["logits"] + bias
        test_metrics["val_logit_affine_calibrated"] = {
            "scale_from_val": scale,
            "bias_from_val": bias,
            **binary_metrics_from_logits(test_arrays["labels"], test_logits),
        }
    return scale, bias


def attach_val_temperature_calibration(
    val_metrics: dict[str, Any],
    val_arrays: dict[str, np.ndarray],
    num_labels: int,
    test_metrics: dict[str, Any] | None = None,
    test_arrays: dict[str, np.ndarray] | None = None,
) -> float:
    temperature, val_loss = fit_multiclass_temperature(
        val_arrays["labels"],
        val_arrays["logits"],
        num_labels,
    )
    val_logits = val_arrays["logits"] / temperature
    val_metrics["val_temperature_calibrated"] = {
        "temperature": temperature,
        **multiclass_metrics_from_logits(val_arrays["labels"], val_logits, num_labels),
    }
    val_metrics["val_temperature_calibrated"]["loss_fit"] = val_loss
    if test_metrics is not None and test_arrays is not None:
        test_logits = test_arrays["logits"] / temperature
        test_metrics["val_temperature_calibrated"] = {
            "temperature_from_val": temperature,
            **multiclass_metrics_from_logits(test_arrays["labels"], test_logits, num_labels),
        }
    return temperature


def save_prompt_preview(path: Path, dataset: SequencePromptDataset, n: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(dataset.rows[:n]):
            f.write(f"--- example {idx} label={row['label']} visit_id={row['visit_id']} ---\n")
            f.write(row["prompt"])
            f.write("\n\n")


def prompt_token_stats(
    tokenizer,
    dataset: SequencePromptDataset,
    max_rows: int = 1024,
    max_seq_length: int | None = None,
    thresholds: list[int] | None = None,
) -> dict[str, Any]:
    rows = dataset.rows if max_rows <= 0 else dataset.rows[:max_rows]
    lengths = [
        len(tokenizer(row["prompt"], add_special_tokens=False)["input_ids"])
        for row in rows
    ]
    if not lengths:
        return {"rows": 0}
    arr = np.asarray(lengths, dtype=float)
    stats: dict[str, Any] = {
        "rows": int(len(lengths)),
        "min": int(arr.min()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(arr.max()),
    }
    if max_seq_length is not None and max_seq_length > 0:
        over_limit = arr > max_seq_length
        stats["max_seq_length"] = int(max_seq_length)
        stats["over_limit"] = int(over_limit.sum())
        stats["over_limit_rate"] = float(over_limit.mean())
        stats["within_limit_rate"] = float(1.0 - over_limit.mean())
    if thresholds:
        coverage: dict[str, dict[str, Any]] = {}
        for threshold in thresholds:
            if threshold <= 0:
                continue
            over_threshold = arr > threshold
            coverage[str(threshold)] = {
                "over_limit": int(over_threshold.sum()),
                "over_limit_rate": float(over_threshold.mean()),
                "within_limit_rate": float(1.0 - over_threshold.mean()),
            }
        stats["thresholds"] = coverage
    return stats


def parse_token_thresholds(value: str) -> list[int]:
    thresholds: list[int] = []
    for item in str(value or "").split(","):
        item = item.strip()
        if not item:
            continue
        thresholds.append(int(item))
    return sorted(set(thresholds))


def main() -> None:
    args = parse_args()
    if args.group_by_length and not args.pretokenize_prompts:
        args.pretokenize_prompts = True
    if args.supervised_evidence_cache_mode != "off" and args.supervised_evidence_cache_dir is None:
        raise RuntimeError("--supervised-evidence-cache-mode requires --supervised-evidence-cache-dir.")
    if args.teacher_logit_fusion != "none":
        if args.training_loss != "sequence_classification":
            raise RuntimeError("--teacher-logit-fusion currently requires --training-loss sequence_classification.")
        if args.supervised_evidence_mode == "none":
            raise RuntimeError("--teacher-logit-fusion requires a supervised evidence mode.")
    if args.teacher_distill_weight < 0.0:
        raise RuntimeError("--teacher-distill-weight must be non-negative.")
    if args.sequence_label_loss_weight < 0.0:
        raise RuntimeError("--sequence-label-loss-weight must be non-negative.")
    if args.teacher_distill_weight > 0.0:
        if args.training_loss != "sequence_classification":
            raise RuntimeError("--teacher-distill-weight currently requires --training-loss sequence_classification.")
        if args.supervised_evidence_mode == "none":
            raise RuntimeError("--teacher-distill-weight requires a supervised evidence mode.")
    if args.soft_evidence_prefix_teacher_loss_weight < 0.0:
        raise RuntimeError("--soft-evidence-prefix-teacher-loss-weight must be non-negative.")
    if args.soft_evidence_prefix_teacher_loss_type not in {"ce", "positive_mass"}:
        raise RuntimeError(
            f"Unsupported --soft-evidence-prefix-teacher-loss-type: "
            f"{args.soft_evidence_prefix_teacher_loss_type}"
        )
    if args.gatera_anchor_focus_entropy_weight < 0.0:
        raise RuntimeError("--gatera-anchor-focus-entropy-weight must be non-negative.")
    if args.gatera_anchor_teacher_loss_weight < 0.0:
        raise RuntimeError("--gatera-anchor-teacher-loss-weight must be non-negative.")
    if args.gatera_anchor_teacher_loss_type not in {"ce", "positive_mass"}:
        raise RuntimeError(
            f"Unsupported --gatera-anchor-teacher-loss-type: {args.gatera_anchor_teacher_loss_type}"
        )
    if args.gatera_anchor_teacher_loss_weight > 0.0:
        if args.training_loss != "sequence_classification":
            raise RuntimeError("--gatera-anchor-teacher-loss-weight requires --training-loss sequence_classification.")
        if args.supervised_evidence_mode == "none":
            raise RuntimeError("--gatera-anchor-teacher-loss-weight requires a supervised evidence mode.")
        if args.gatera_context_mode != "evidence_anchor_shared_cross":
            raise RuntimeError(
                "--gatera-anchor-teacher-loss-weight currently supports "
                "--gatera-context-mode evidence_anchor_shared_cross."
            )
    if args.gatera_anchor_focus_entropy_weight > 0.0:
        if args.training_loss != "sequence_classification":
            raise RuntimeError("--gatera-anchor-focus-entropy-weight requires --training-loss sequence_classification.")
        if args.gatera_context_mode != "evidence_anchor_shared_cross":
            raise RuntimeError(
                "--gatera-anchor-focus-entropy-weight currently supports "
                "--gatera-context-mode evidence_anchor_shared_cross."
            )
    if args.soft_evidence_prefix_teacher_loss_weight > 0.0:
        if args.training_loss != "sequence_classification":
            raise RuntimeError(
                "--soft-evidence-prefix-teacher-loss-weight currently requires --training-loss sequence_classification."
            )
        if args.supervised_evidence_mode == "none":
            raise RuntimeError("--soft-evidence-prefix-teacher-loss-weight requires a supervised evidence mode.")
        if args.soft_evidence_prefix_tokens <= 0:
            raise RuntimeError("--soft-evidence-prefix-teacher-loss-weight requires --soft-evidence-prefix-tokens > 0.")
        if args.soft_evidence_prefix_selector != "focus_prior":
            raise RuntimeError("--soft-evidence-prefix-teacher-loss-weight requires --soft-evidence-prefix-selector focus_prior.")
    if args.dual_view_mode != "none":
        if args.training_loss != "sequence_classification":
            raise RuntimeError("--dual-view-mode currently requires --training-loss sequence_classification.")
        if args.supervised_evidence_mode == "none":
            raise RuntimeError("--dual-view-mode requires a supervised evidence mode.")
        if args.dual_view_max_seq_length <= 0:
            raise RuntimeError("--dual-view-max-seq-length must be positive.")
        if args.dual_view_mixer_l2 < 0.0:
            raise RuntimeError("--dual-view-mixer-l2 must be non-negative.")
        if args.dual_view_full_loss_weight < 0.0:
            raise RuntimeError("--dual-view-full-loss-weight must be non-negative.")
        if args.dual_view_evidence_loss_weight < 0.0:
            raise RuntimeError("--dual-view-evidence-loss-weight must be non-negative.")
        if args.dual_view_consistency_weight < 0.0:
            raise RuntimeError("--dual-view-consistency-weight must be non-negative.")
        if args.dual_view_consistency_temperature <= 0.0:
            raise RuntimeError("--dual-view-consistency-temperature must be positive.")
        if args.dual_view_gate_delta_scale < 0.0:
            raise RuntimeError("--dual-view-gate-delta-scale must be non-negative.")
    if is_gatera_evidence_context_mode(args.gatera_context_mode):
        if args.gatera_mode != "gatera":
            raise RuntimeError("--gatera-context-mode evidence_* requires --gatera-mode gatera.")
        if args.training_loss != "sequence_classification":
            raise RuntimeError("--gatera-context-mode evidence_* currently requires --training-loss sequence_classification.")
        if args.supervised_evidence_mode == "none" and (
            is_gatera_feature_context_mode(args.gatera_context_mode)
            or args.gatera_anchor_source == "teacher"
            or args.gatera_anchor_source == "teacher_first_all_candidates"
        ):
            raise RuntimeError(
                "--gatera-context-mode evidence_mlp or teacher-source evidence_anchor_* "
                "requires a supervised evidence mode."
            )
        if is_gatera_feature_context_mode(args.gatera_context_mode) and args.gatera_evidence_feature_dim != EVIDENCE_GATE_FEATURE_DIM:
            raise RuntimeError(
                f"This runner currently builds {EVIDENCE_GATE_FEATURE_DIM} evidence gate features; "
                f"got --gatera-evidence-feature-dim {args.gatera_evidence_feature_dim}."
            )
        if is_gatera_anchor_context_mode(args.gatera_context_mode):
            if args.gatera_anchor_max_items <= 0:
                raise RuntimeError("--gatera-anchor-max-items must be positive for evidence_anchor_* modes.")
            if args.gatera_anchor_max_tokens <= 0:
                raise RuntimeError("--gatera-anchor-max-tokens must be positive for evidence_anchor_* modes.")
            if args.gatera_anchor_focus_top_k < 0:
                raise RuntimeError("--gatera-anchor-focus-top-k must be non-negative.")
            if args.gatera_anchor_focus_temperature <= 0.0:
                raise RuntimeError("--gatera-anchor-focus-temperature must be positive.")
            if args.soft_evidence_prefix_tokens > 0 and args.gatera_anchor_source != args.soft_evidence_prefix_source:
                raise RuntimeError(
                    "This runner currently shares one evidence-anchor tensor between GateRA and "
                    "soft evidence prefix. Use matching --gatera-anchor-source and "
                    "--soft-evidence-prefix-source when both modules are enabled."
                )
    if args.evidence_attention_bias_mode != "none":
        if args.training_loss != "sequence_classification":
            raise RuntimeError("--evidence-attention-bias-mode requires --training-loss sequence_classification.")
        if args.evidence_attention_bias_rank <= 0:
            raise RuntimeError("--evidence-attention-bias-rank must be positive.")
        if args.evidence_attention_bias_anchor_max_items <= 0:
            raise RuntimeError("--evidence-attention-bias-anchor-max-items must be positive.")
        if args.evidence_attention_bias_anchor_max_tokens <= 0:
            raise RuntimeError("--evidence-attention-bias-anchor-max-tokens must be positive.")
        if args.evidence_attention_bias_anchor_focus_top_k < 0:
            raise RuntimeError("--evidence-attention-bias-anchor-focus-top-k must be non-negative.")
        if args.evidence_attention_bias_anchor_focus_temperature <= 0.0:
            raise RuntimeError("--evidence-attention-bias-anchor-focus-temperature must be positive.")
        if (
            args.evidence_attention_bias_anchor_source in {"teacher", "teacher_first_all_candidates"}
            and args.supervised_evidence_mode == "none"
        ):
            raise RuntimeError("--evidence-attention-bias-mode with teacher anchors requires a supervised evidence mode.")
    if args.evidence_logit_adapter_mode != "none":
        if args.training_loss != "sequence_classification":
            raise RuntimeError("--evidence-logit-adapter-mode requires --training-loss sequence_classification.")
        if args.evidence_logit_adapter_rank <= 0:
            raise RuntimeError("--evidence-logit-adapter-rank must be positive.")
        if args.evidence_logit_adapter_dropout < 0.0 or args.evidence_logit_adapter_dropout >= 1.0:
            raise RuntimeError("--evidence-logit-adapter-dropout must be in [0, 1).")
        if args.evidence_logit_adapter_anchor_max_items <= 0:
            raise RuntimeError("--evidence-logit-adapter-anchor-max-items must be positive.")
        if args.evidence_logit_adapter_anchor_max_tokens <= 0:
            raise RuntimeError("--evidence-logit-adapter-anchor-max-tokens must be positive.")
        if args.evidence_logit_adapter_anchor_focus_top_k < 0:
            raise RuntimeError("--evidence-logit-adapter-anchor-focus-top-k must be non-negative.")
        if args.evidence_logit_adapter_anchor_focus_temperature <= 0.0:
            raise RuntimeError("--evidence-logit-adapter-anchor-focus-temperature must be positive.")
        if (
            args.evidence_logit_adapter_anchor_source in {"teacher", "teacher_first_all_candidates"}
            and args.supervised_evidence_mode == "none"
        ):
            raise RuntimeError("--evidence-logit-adapter-mode with teacher anchors requires a supervised evidence mode.")
    if args.evidence_score_head_mode != "none":
        if args.training_loss != "sequence_classification":
            raise RuntimeError("--evidence-score-head-mode requires --training-loss sequence_classification.")
        if args.evidence_score_head_rank <= 0:
            raise RuntimeError("--evidence-score-head-rank must be positive.")
        if args.evidence_score_head_dropout < 0.0 or args.evidence_score_head_dropout >= 1.0:
            raise RuntimeError("--evidence-score-head-dropout must be in [0, 1).")
        if args.evidence_score_head_gate_init <= 0.0 or args.evidence_score_head_gate_init >= 1.0:
            raise RuntimeError("--evidence-score-head-gate-init must be in (0, 1).")
        if args.evidence_score_head_anchor_max_items <= 0:
            raise RuntimeError("--evidence-score-head-anchor-max-items must be positive.")
        if args.evidence_score_head_anchor_max_tokens <= 0:
            raise RuntimeError("--evidence-score-head-anchor-max-tokens must be positive.")
        if args.evidence_score_head_anchor_focus_top_k < 0:
            raise RuntimeError("--evidence-score-head-anchor-focus-top-k must be non-negative.")
        if args.evidence_score_head_anchor_focus_temperature <= 0.0:
            raise RuntimeError("--evidence-score-head-anchor-focus-temperature must be positive.")
        if args.evidence_score_head_reliability_init <= 0.0 or args.evidence_score_head_reliability_init >= 1.0:
            raise RuntimeError("--evidence-score-head-reliability-init must be in (0, 1).")
        if args.evidence_score_head_reliability_feature_init_std < 0.0:
            raise RuntimeError("--evidence-score-head-reliability-feature-init-std must be non-negative.")
        if (
            args.evidence_score_head_reliability_mode in {"teacher_mlp", "focus_teacher_mlp"}
            and args.supervised_evidence_mode == "none"
        ):
            raise RuntimeError(
                "--evidence-score-head-reliability-mode teacher_mlp/focus_teacher_mlp requires a supervised evidence mode."
            )
        if (
            args.evidence_score_head_anchor_source in {"teacher", "teacher_first_all_candidates"}
            and args.supervised_evidence_mode == "none"
        ):
            raise RuntimeError("--evidence-score-head-mode with teacher anchors requires a supervised evidence mode.")
    if args.soft_evidence_prefix_tokens > 0:
        if args.training_loss != "sequence_classification":
            raise RuntimeError("--soft-evidence-prefix-tokens currently requires --training-loss sequence_classification.")
        if (
            args.soft_evidence_prefix_source in {"teacher", "teacher_first_all_candidates"}
            and args.supervised_evidence_mode == "none"
        ):
            raise RuntimeError("--soft-evidence-prefix-tokens requires a supervised evidence mode.")
        if args.soft_evidence_prefix_max_items <= 0:
            raise RuntimeError("--soft-evidence-prefix-max-items must be positive.")
        if args.soft_evidence_prefix_max_tokens <= 0:
            raise RuntimeError("--soft-evidence-prefix-max-tokens must be positive.")
        if args.soft_evidence_prefix_rank <= 0:
            raise RuntimeError("--soft-evidence-prefix-rank must be positive.")
        if args.soft_evidence_prefix_selector_top_k < 0:
            raise RuntimeError("--soft-evidence-prefix-selector-top-k must be non-negative.")
        if args.soft_evidence_prefix_selector_temperature <= 0.0:
            raise RuntimeError("--soft-evidence-prefix-selector-temperature must be positive.")
        if args.soft_evidence_prefix_injection not in {
            "prepend",
            "gated_prepend",
            "residual_all",
            "token_gate",
            "token_softmax",
        }:
            raise RuntimeError(
                f"Unsupported --soft-evidence-prefix-injection: {args.soft_evidence_prefix_injection}"
            )
        if args.soft_evidence_prefix_gate_init <= 0.0 or args.soft_evidence_prefix_gate_init >= 1.0:
            raise RuntimeError("--soft-evidence-prefix-gate-init must be in (0, 1).")
        if args.soft_evidence_prefix_token_gate_top_k < 0:
            raise RuntimeError("--soft-evidence-prefix-token-gate-top-k must be non-negative.")
        if args.soft_evidence_prefix_token_gate_temperature <= 0.0:
            raise RuntimeError("--soft-evidence-prefix-token-gate-temperature must be positive.")
    shared_anchor_sources: list[str] = []
    if is_gatera_anchor_context_mode(args.gatera_context_mode):
        shared_anchor_sources.append(args.gatera_anchor_source)
    if args.soft_evidence_prefix_tokens > 0:
        shared_anchor_sources.append(args.soft_evidence_prefix_source)
    if args.evidence_attention_bias_mode != "none":
        shared_anchor_sources.append(args.evidence_attention_bias_anchor_source)
    if args.evidence_logit_adapter_mode != "none":
        shared_anchor_sources.append(args.evidence_logit_adapter_anchor_source)
    if args.evidence_score_head_mode != "none":
        shared_anchor_sources.append(args.evidence_score_head_anchor_source)
    if len(set(shared_anchor_sources)) > 1:
        raise RuntimeError(
            "GateRA, soft evidence prefix, evidence attention bias, evidence logit adapter, and evidence score head share one evidence-anchor "
            "tensor in training/eval plumbing. Use matching anchor sources when multiple modules are enabled."
        )
    if args.train_only_soft_evidence_prefix:
        if args.training_loss != "sequence_classification":
            raise RuntimeError("--train-only-soft-evidence-prefix requires --training-loss sequence_classification.")
        if args.soft_evidence_prefix_tokens <= 0:
            raise RuntimeError("--train-only-soft-evidence-prefix requires --soft-evidence-prefix-tokens > 0.")
        if args.sequence_label_loss_weight == 0.0 and args.soft_evidence_prefix_teacher_loss_weight == 0.0:
            raise RuntimeError(
                "--train-only-soft-evidence-prefix with zero label loss requires "
                "--soft-evidence-prefix-teacher-loss-weight > 0."
            )
    if args.bf16:
        args.fp16 = False
    set_seed(args.seed)
    task = TASK_SPECS[args.task]
    args.root = args.root or task.root
    args.cache_dir = args.cache_dir or task.cache_dir
    if task.num_labels != 2 and args.training_loss != "sequence_classification":
        raise RuntimeError(
            f"{task.table} {task.task_name} has {task.num_labels} labels; "
            "use --training-loss sequence_classification."
        )
    if task.num_labels != 2 and (args.eval_calibrate_logit_bias or args.eval_calibrate_logit_affine):
        if is_rank_zero():
            print("[calibration] disabled binary logit calibration for multiclass task")
        args.eval_calibrate_logit_bias = False
        args.eval_calibrate_logit_affine = False
    if task.num_labels == 2:
        args.eval_calibrate_multiclass_temperature = False
    split_cache = args.split_cache or task.split_cache
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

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
        task_cache_dir = args.cache_dir
        print(f"[data] dataset=mimic4 ehr_root={args.root} cache={task_cache_dir}")
        base_dataset = MIMIC4Dataset(
            ehr_root=str(args.root),
            ehr_tables=list(task.tables),
            num_workers=args.dataset_workers,
            cache_dir=str(task_cache_dir),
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
        train_visit_limit = args.max_train_samples if args.sample_order == "dataset" else None
        val_visit_limit = args.max_val_samples if args.sample_order == "dataset" else None
        test_visit_limit = args.max_test_samples if args.sample_order == "dataset" else None
        if subset_datasets is None:
            visit_ids = (
                collect_visit_ids(sample_dataset, split_indices["train"], train_visit_limit)
                + collect_visit_ids(sample_dataset, split_indices["val"], val_visit_limit)
                + collect_visit_ids(sample_dataset, split_indices["test"], test_visit_limit)
            )
        else:
            train_sub, val_sub, test_sub = subset_datasets
            visit_ids = (
                collect_visit_ids(train_sub, split_indices["train"], train_visit_limit)
                + collect_visit_ids(val_sub, split_indices["val"], val_visit_limit)
                + collect_visit_ids(test_sub, split_indices["test"], test_visit_limit)
            )
        unique_visit_ids = sorted(set(visit_ids))
        diagnosis_mapper = DiagnosisSemanticMapper.from_eicu_root(args.root, unique_visit_ids)
        print(
            "[semantic] condition_text_stays="
            f"{len(diagnosis_mapper.conditions_by_stay)}/{len(unique_visit_ids)}"
        )
    elif args.representation == "semantic_compact":
        print(
            "[semantic] dataset-specific condition text mapper unavailable; "
            "using compact decoded code tokens."
        )

    builder_source = sample_dataset if subset_datasets is None else subset_datasets[0]
    builder = PromptBuilder(
        builder_source,
        representation=args.representation,
        max_items_per_field=args.max_items_per_field,
        prompt_style=args.prompt_style,
        diagnosis_mapper=diagnosis_mapper,
    )
    if subset_datasets is None:
        train_ds = SequencePromptDataset(
            sample_dataset,
            split_indices["train"],
            builder,
            task.task_description,
            task.label_instruction,
            task.target_col,
            max_samples=args.max_train_samples,
            sample_order=args.sample_order,
            evidence_max_items=args.evidence_max_items,
        )
        val_ds = SequencePromptDataset(
            sample_dataset,
            split_indices["val"],
            builder,
            task.task_description,
            task.label_instruction,
            task.target_col,
            max_samples=args.max_val_samples,
            sample_order=args.sample_order,
            evidence_max_items=args.evidence_max_items,
        )
        test_ds = SequencePromptDataset(
            sample_dataset,
            split_indices["test"],
            builder,
            task.task_description,
            task.label_instruction,
            task.target_col,
            max_samples=args.max_test_samples,
            sample_order=args.sample_order,
            evidence_max_items=args.evidence_max_items,
        )
    else:
        train_sub, val_sub, test_sub = subset_datasets
        train_ds = SequencePromptDataset(
            train_sub,
            split_indices["train"],
            builder,
            task.task_description,
            task.label_instruction,
            task.target_col,
            max_samples=args.max_train_samples,
            sample_order=args.sample_order,
            evidence_max_items=args.evidence_max_items,
        )
        val_ds = SequencePromptDataset(
            val_sub,
            split_indices["val"],
            builder,
            task.task_description,
            task.label_instruction,
            task.target_col,
            max_samples=args.max_val_samples,
            sample_order=args.sample_order,
            evidence_max_items=args.evidence_max_items,
        )
        test_ds = SequencePromptDataset(
            test_sub,
            split_indices["test"],
            builder,
            task.task_description,
            task.label_instruction,
            task.target_col,
            max_samples=args.max_test_samples,
            sample_order=args.sample_order,
            evidence_max_items=args.evidence_max_items,
        )
    print(f"[prompts] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} representation={args.representation}")
    supervised_evidence_summary: dict[str, Any] = {}
    if args.supervised_evidence_mode != "none":
        supervised_evidence_summary = apply_supervised_evidence_teacher(
            {"train": train_ds, "val": val_ds, "test": test_ds},
            task.num_labels,
            args.supervised_evidence_mode,
            args.supervised_evidence_teacher,
            args.evidence_max_items,
            args.supervised_evidence_min_count,
            args.supervised_evidence_alpha,
            args.supervised_evidence_logistic_c,
            args.supervised_evidence_logistic_max_iter,
            args.supervised_evidence_deepset_epochs,
            args.supervised_evidence_deepset_batch_size,
            args.supervised_evidence_deepset_embedding_dim,
            args.supervised_evidence_deepset_hidden_dim,
            args.supervised_evidence_deepset_lr,
            args.supervised_evidence_deepset_weight_decay,
            args.supervised_evidence_selector_slots,
            args.seed,
            args.supervised_evidence_deepset_device,
            args.teacher_logit_fusion,
            args.teacher_logit_scope,
            task.task_description,
            task.label_instruction,
            args.supervised_evidence_cache_dir,
            args.supervised_evidence_cache_mode,
        )
        if is_rank_zero():
            print("[supervised_evidence] " + json.dumps(supervised_evidence_summary, sort_keys=True))
    if is_rank_zero():
        save_prompt_preview(output_dir / "prompt_preview.txt", train_ds)
        if supervised_evidence_summary:
            write_json(output_dir / "supervised_evidence_summary.json", supervised_evidence_summary)
            save_supervised_evidence_preview(output_dir / "supervised_evidence_preview.jsonl", train_ds)
        write_json(
            output_dir / "run_config.json",
            {
                "args": vars(args),
                "split": split_summary,
                "supervised_evidence": supervised_evidence_summary,
            },
        )

    sequence_class_prior = None
    if args.training_loss == "sequence_classification" and args.classifier_head_init in {
        "prior_bias",
        "prior_bias_small_normal",
    }:
        if args.classifier_head_prior_positive_rate is not None:
            if task.num_labels != 2:
                raise RuntimeError("--classifier-head-prior-positive-rate can only be used for binary tasks.")
            positive_prior = float(args.classifier_head_prior_positive_rate)
            sequence_class_prior = np.asarray([1.0 - positive_prior, positive_prior], dtype=float)
        else:
            sequence_class_prior = class_label_prior(train_ds, task.num_labels)
        if is_rank_zero():
            print(f"[classifier_head] estimated_class_prior={sequence_class_prior.tolist()}")

    sequence_class_weights = None
    if args.training_loss == "sequence_classification" and args.sequence_class_weight != "none":
        class_prior_for_weights = sequence_class_prior
        if class_prior_for_weights is None:
            class_prior_for_weights = class_label_prior(train_ds, task.num_labels)
        if args.sequence_class_weight == "balanced":
            sequence_class_weights = balanced_class_weights(
                class_prior_for_weights,
                max_weight=args.sequence_class_weight_max,
            ).tolist()
        if is_rank_zero():
            print(
                "[sequence_loss] "
                f"class_weight={args.sequence_class_weight} "
                f"weights={sequence_class_weights}"
            )

    if args.analyze_prompts_only:
        tokenizer = load_tokenizer_only(args.model_id)
        if is_rank_zero():
            token_thresholds = parse_token_thresholds(args.prompt_token_thresholds)
            token_stats = {
                "max_seq_length": args.max_seq_length,
                "stats_rows": "all" if args.prompt_token_stats_rows <= 0 else args.prompt_token_stats_rows,
                "thresholds": token_thresholds,
                "train": prompt_token_stats(
                    tokenizer,
                    train_ds,
                    max_rows=args.prompt_token_stats_rows,
                    max_seq_length=args.max_seq_length,
                    thresholds=token_thresholds,
                ),
                "val": prompt_token_stats(
                    tokenizer,
                    val_ds,
                    max_rows=args.prompt_token_stats_rows,
                    max_seq_length=args.max_seq_length,
                    thresholds=token_thresholds,
                ),
                "test": prompt_token_stats(
                    tokenizer,
                    test_ds,
                    max_rows=args.prompt_token_stats_rows,
                    max_seq_length=args.max_seq_length,
                    thresholds=token_thresholds,
                ),
            }
            write_json(output_dir / "prompt_token_stats.json", token_stats)
            print("[prompt_tokens] " + json.dumps(token_stats, sort_keys=True))
            print("[analyze_prompts_only] done")
        return

    model, tokenizer = load_model_and_tokenizer(
        args,
        num_labels=task.num_labels,
        sequence_class_prior=sequence_class_prior,
    )
    dual_view_summary = install_dual_view_mixer(
        model,
        args.dual_view_mode,
        args.dual_view_fusion,
        task.num_labels,
        args.dual_view_init_full_weight,
        args.dual_view_init_evidence_weight,
        args.dual_view_gate_delta_scale,
    )
    if dual_view_summary.get("enabled"):
        dual_state_dir = args.eval_only_adapter or args.init_adapter
        if dual_state_dir is not None:
            loaded_dual = load_dual_view_mixer_state(
                Path(dual_state_dir) / "dual_view_mixer.pt",
                model,
            )
            dual_view_summary["loaded_tensors"] = loaded_dual
    if is_rank_zero() and dual_view_summary.get("enabled"):
        print("[dual_view] " + json.dumps(dual_view_summary, sort_keys=True))
    soft_prefix_summary = install_soft_evidence_prefix(
        model,
        args.soft_evidence_prefix_tokens,
        args.soft_evidence_prefix_rank,
        args.soft_evidence_prefix_dropout,
        args.soft_evidence_prefix_selector,
        args.soft_evidence_prefix_selector_top_k,
        args.soft_evidence_prefix_selector_temperature,
        args.soft_evidence_prefix_injection,
        args.soft_evidence_prefix_gate_init,
        args.soft_evidence_prefix_token_gate_top_k,
        args.soft_evidence_prefix_token_gate_temperature,
    )
    if soft_prefix_summary.get("enabled"):
        soft_state_dir = args.eval_only_adapter or args.init_adapter
        if soft_state_dir is not None:
            loaded_soft = load_soft_evidence_prefix_state(
                Path(soft_state_dir) / "soft_evidence_prefix.pt",
                model,
            )
            soft_prefix_summary["loaded_tensors"] = loaded_soft
        if args.train_only_soft_evidence_prefix and args.eval_only_adapter is None:
            soft_prefix_summary["freeze"] = freeze_except_soft_evidence_prefix(model)
    if is_rank_zero() and soft_prefix_summary.get("enabled"):
        print("[soft_evidence_prefix] " + json.dumps(soft_prefix_summary, sort_keys=True))
    evidence_logit_adapter_summary = install_evidence_logit_adapter(
        model,
        args.evidence_logit_adapter_mode,
        task.num_labels,
        args.evidence_logit_adapter_rank,
        args.evidence_logit_adapter_scale,
        args.evidence_logit_adapter_dropout,
        args.evidence_logit_adapter_anchor_focus_top_k,
        args.evidence_logit_adapter_anchor_focus_temperature,
    )
    if evidence_logit_adapter_summary.get("enabled"):
        evidence_logit_state_dir = args.eval_only_adapter or args.init_adapter
        if evidence_logit_state_dir is not None:
            loaded_evidence_logit = load_evidence_logit_adapter_state(
                Path(evidence_logit_state_dir) / "evidence_logit_adapter.pt",
                model,
            )
            evidence_logit_adapter_summary["loaded_tensors"] = loaded_evidence_logit
    if is_rank_zero() and evidence_logit_adapter_summary.get("enabled"):
        print("[evidence_logit_adapter] " + json.dumps(evidence_logit_adapter_summary, sort_keys=True))
    evidence_score_head_summary = install_evidence_score_head(
        model,
        args.evidence_score_head_mode,
        args.evidence_score_head_rank,
        args.evidence_score_head_dropout,
        args.evidence_score_head_gate_init,
        args.evidence_score_head_scale,
        args.evidence_score_head_anchor_focus_top_k,
        args.evidence_score_head_anchor_focus_temperature,
        args.evidence_score_head_reliability_mode,
        args.evidence_score_head_reliability_init,
        args.evidence_score_head_reliability_feature_init_std,
    )
    if evidence_score_head_summary.get("enabled"):
        evidence_score_state_dir = args.eval_only_adapter or args.init_adapter
        if evidence_score_state_dir is not None:
            loaded_evidence_score = load_evidence_score_head_state(
                Path(evidence_score_state_dir) / "evidence_score_head.pt",
                model,
            )
            evidence_score_head_summary["loaded_tensors"] = loaded_evidence_score
    if is_rank_zero() and evidence_score_head_summary.get("enabled"):
        print("[evidence_score_head] " + json.dumps(evidence_score_head_summary, sort_keys=True))
    evaluate_logits = choose_evaluator(args)
    eval_teacher_logit_weight = (
        float(args.teacher_logit_weight)
        if args.training_loss == "sequence_classification" and args.teacher_logit_fusion == "fixed_add"
        else 0.0
    )
    if is_rank_zero():
        token_thresholds = parse_token_thresholds(args.prompt_token_thresholds)
        token_stats = {
            "max_seq_length": args.max_seq_length,
            "stats_rows": "all" if args.prompt_token_stats_rows <= 0 else args.prompt_token_stats_rows,
            "thresholds": token_thresholds,
            "train": prompt_token_stats(
                tokenizer,
                train_ds,
                max_rows=args.prompt_token_stats_rows,
                max_seq_length=args.max_seq_length,
                thresholds=token_thresholds,
            ),
            "val": prompt_token_stats(
                tokenizer,
                val_ds,
                max_rows=args.prompt_token_stats_rows,
                max_seq_length=args.max_seq_length,
                thresholds=token_thresholds,
            ),
            "test": prompt_token_stats(
                tokenizer,
                test_ds,
                max_rows=args.prompt_token_stats_rows,
                max_seq_length=args.max_seq_length,
                thresholds=token_thresholds,
            ),
        }
        write_json(output_dir / "prompt_token_stats.json", token_stats)
        print("[prompt_tokens] " + json.dumps(token_stats, sort_keys=True))
    if args.pretokenize_prompts:
        pretokenize_prompt_dataset(
            "train",
            train_ds,
            tokenizer,
            args.max_seq_length,
            args.truncation_strategy,
        )
        pretokenize_prompt_dataset(
            "val",
            val_ds,
            tokenizer,
            args.max_seq_length,
            args.truncation_strategy,
        )
        pretokenize_prompt_dataset(
            "test",
            test_ds,
            tokenizer,
            args.max_seq_length,
            args.truncation_strategy,
        )
    cuda_memory_report("after_model_load")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    needs_calibration_arrays = (
        args.eval_calibrate_logit_bias
        or args.eval_calibrate_logit_affine
        or args.eval_calibrate_multiclass_temperature
    )

    if args.eval_only_adapter is not None:
        if args.fsdp:
            raise RuntimeError("--eval-only-adapter should be evaluated on a single process without --fsdp.")
        val_eval = evaluate_logits(
            model,
            tokenizer,
            val_ds,
            batch_size=args.per_device_eval_batch_size,
            max_seq_length=args.max_seq_length,
            truncation_strategy=args.truncation_strategy,
            num_labels=task.num_labels,
            target_col=task.target_col,
            output_path=output_dir / "val_predictions.parquet",
            return_arrays=needs_calibration_arrays,
            teacher_logit_weight=eval_teacher_logit_weight,
            evidence_anchor_max_items=args.gatera_anchor_max_items,
            evidence_anchor_max_tokens=args.gatera_anchor_max_tokens,
            evidence_anchor_source=args.gatera_anchor_source,
            evidence_attention_bias_anchor_max_items=args.evidence_attention_bias_anchor_max_items,
            evidence_attention_bias_anchor_max_tokens=args.evidence_attention_bias_anchor_max_tokens,
            evidence_attention_bias_anchor_source=args.evidence_attention_bias_anchor_source,
            soft_evidence_prefix_max_items=args.soft_evidence_prefix_max_items,
            soft_evidence_prefix_max_tokens=args.soft_evidence_prefix_max_tokens,
            soft_evidence_prefix_source=args.soft_evidence_prefix_source,
            evidence_logit_adapter_anchor_max_items=args.evidence_logit_adapter_anchor_max_items,
            evidence_logit_adapter_anchor_max_tokens=args.evidence_logit_adapter_anchor_max_tokens,
            evidence_logit_adapter_anchor_source=args.evidence_logit_adapter_anchor_source,
            evidence_score_head_anchor_max_items=args.evidence_score_head_anchor_max_items,
            evidence_score_head_anchor_max_tokens=args.evidence_score_head_anchor_max_tokens,
            evidence_score_head_anchor_source=args.evidence_score_head_anchor_source,
            dual_view_max_seq_length=args.dual_view_max_seq_length,
        )
        if needs_calibration_arrays:
            val_metrics, val_arrays = val_eval
        else:
            val_metrics = val_eval
        write_json(output_dir / "metrics_val.json", val_metrics)
        print("[val] " + json.dumps(val_metrics, sort_keys=True))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        test_eval = evaluate_logits(
            model,
            tokenizer,
            test_ds,
            batch_size=args.per_device_eval_batch_size,
            max_seq_length=args.max_seq_length,
            truncation_strategy=args.truncation_strategy,
            num_labels=task.num_labels,
            target_col=task.target_col,
            output_path=output_dir / "test_predictions.parquet",
            return_arrays=needs_calibration_arrays,
            teacher_logit_weight=eval_teacher_logit_weight,
            evidence_anchor_max_items=args.gatera_anchor_max_items,
            evidence_anchor_max_tokens=args.gatera_anchor_max_tokens,
            evidence_anchor_source=args.gatera_anchor_source,
            evidence_attention_bias_anchor_max_items=args.evidence_attention_bias_anchor_max_items,
            evidence_attention_bias_anchor_max_tokens=args.evidence_attention_bias_anchor_max_tokens,
            evidence_attention_bias_anchor_source=args.evidence_attention_bias_anchor_source,
            soft_evidence_prefix_max_items=args.soft_evidence_prefix_max_items,
            soft_evidence_prefix_max_tokens=args.soft_evidence_prefix_max_tokens,
            soft_evidence_prefix_source=args.soft_evidence_prefix_source,
            evidence_logit_adapter_anchor_max_items=args.evidence_logit_adapter_anchor_max_items,
            evidence_logit_adapter_anchor_max_tokens=args.evidence_logit_adapter_anchor_max_tokens,
            evidence_logit_adapter_anchor_source=args.evidence_logit_adapter_anchor_source,
            evidence_score_head_anchor_max_items=args.evidence_score_head_anchor_max_items,
            evidence_score_head_anchor_max_tokens=args.evidence_score_head_anchor_max_tokens,
            evidence_score_head_anchor_source=args.evidence_score_head_anchor_source,
            dual_view_max_seq_length=args.dual_view_max_seq_length,
        )
        if needs_calibration_arrays:
            test_metrics, test_arrays = test_eval
            if args.eval_calibrate_logit_bias:
                attach_val_bias_calibration(val_metrics, val_arrays, test_metrics, test_arrays)
            if args.eval_calibrate_logit_affine:
                attach_val_affine_calibration(val_metrics, val_arrays, test_metrics, test_arrays)
            if args.eval_calibrate_multiclass_temperature:
                attach_val_temperature_calibration(
                    val_metrics,
                    val_arrays,
                    task.num_labels,
                    test_metrics,
                    test_arrays,
                )
            write_json(output_dir / "metrics_val.json", val_metrics)
        else:
            test_metrics = test_eval
        write_json(output_dir / "metrics_test.json", test_metrics)
        print("[test] " + json.dumps(test_metrics, sort_keys=True))
        eval_memory = cuda_memory_report("after_eval")
        write_json(output_dir / "cuda_memory.json", {"eval": eval_memory})
        print("PYHEALTH_EICU_SEQUENCE_LLM_EVAL_OK")
        cleanup_distributed()
        return

    if args.training_loss == "label_only":
        collator = BinaryLabelCollator(tokenizer, args.max_seq_length, args.truncation_strategy)
    elif args.training_loss == "evidence_bottleneck":
        collator = EvidenceBottleneckCollator()
    elif args.training_loss == "sequence_classification":
        use_gatera_anchor_tokens = is_gatera_anchor_context_mode(args.gatera_context_mode)
        use_soft_prefix_tokens = args.soft_evidence_prefix_tokens > 0
        use_evidence_attention_tokens = args.evidence_attention_bias_mode != "none"
        use_evidence_logit_adapter_tokens = args.evidence_logit_adapter_mode != "none"
        use_evidence_score_head_tokens = args.evidence_score_head_mode != "none"
        anchor_item_candidates: list[int] = []
        anchor_token_candidates: list[int] = []
        anchor_source_candidates: list[str] = []
        if use_gatera_anchor_tokens:
            anchor_item_candidates.append(args.gatera_anchor_max_items)
            anchor_token_candidates.append(args.gatera_anchor_max_tokens)
            anchor_source_candidates.append(args.gatera_anchor_source)
        if use_soft_prefix_tokens:
            anchor_item_candidates.append(args.soft_evidence_prefix_max_items)
            anchor_token_candidates.append(args.soft_evidence_prefix_max_tokens)
            anchor_source_candidates.append(args.soft_evidence_prefix_source)
        if use_evidence_attention_tokens:
            anchor_item_candidates.append(args.evidence_attention_bias_anchor_max_items)
            anchor_token_candidates.append(args.evidence_attention_bias_anchor_max_tokens)
            anchor_source_candidates.append(args.evidence_attention_bias_anchor_source)
        if use_evidence_logit_adapter_tokens:
            anchor_item_candidates.append(args.evidence_logit_adapter_anchor_max_items)
            anchor_token_candidates.append(args.evidence_logit_adapter_anchor_max_tokens)
            anchor_source_candidates.append(args.evidence_logit_adapter_anchor_source)
        if use_evidence_score_head_tokens:
            anchor_item_candidates.append(args.evidence_score_head_anchor_max_items)
            anchor_token_candidates.append(args.evidence_score_head_anchor_max_tokens)
            anchor_source_candidates.append(args.evidence_score_head_anchor_source)
        if len(set(anchor_source_candidates)) > 1:
            raise RuntimeError(
                "This runner shares one evidence-anchor tensor across GateRA, soft evidence prefix, "
                "evidence attention bias, evidence logit adapter, and evidence score head. Use matching anchor sources when multiple modules are enabled."
            )
        evidence_anchor_collator_items = max(anchor_item_candidates) if anchor_item_candidates else args.gatera_anchor_max_items
        evidence_anchor_collator_tokens = max(anchor_token_candidates) if anchor_token_candidates else args.gatera_anchor_max_tokens
        evidence_anchor_collator_source = anchor_source_candidates[0] if anchor_source_candidates else args.gatera_anchor_source
        collator = SequenceClassificationCollator(
            tokenizer,
            args.max_seq_length,
            args.truncation_strategy,
            include_teacher_logits=(
                args.teacher_logit_fusion != "none"
                or args.teacher_distill_weight > 0.0
                or args.dual_view_fusion == "teacher_prior_gate"
                or args.evidence_score_head_reliability_mode in {"teacher_mlp", "focus_teacher_mlp"}
            ),
            num_labels=task.num_labels,
            include_evidence_gate_features=is_gatera_feature_context_mode(args.gatera_context_mode),
            evidence_gate_feature_dim=args.gatera_evidence_feature_dim,
            include_evidence_anchor_tokens=(
                use_gatera_anchor_tokens
                or use_soft_prefix_tokens
                or use_evidence_attention_tokens
                or use_evidence_logit_adapter_tokens
                or use_evidence_score_head_tokens
            ),
            evidence_anchor_max_items=evidence_anchor_collator_items,
            evidence_anchor_max_tokens=evidence_anchor_collator_tokens,
            evidence_anchor_source=evidence_anchor_collator_source,
            include_evidence_anchor_teacher_targets=(
                args.soft_evidence_prefix_teacher_loss_weight > 0.0
                or args.gatera_anchor_teacher_loss_weight > 0.0
            ),
            include_dual_view_tokens=args.dual_view_mode != "none",
            dual_view_max_seq_length=args.dual_view_max_seq_length,
        )
    else:
        collator = CausalLabelCollator(tokenizer, args.max_seq_length, args.truncation_strategy)

    fsdp_config = None
    if args.fsdp:
        fsdp_config = {
            "transformer_layer_cls_to_wrap": args.fsdp_transformer_layer_cls_to_wrap,
            "use_orig_params": args.fsdp_use_orig_params,
            "sync_module_states": args.fsdp_sync_module_states,
            "forward_prefetch": args.fsdp_forward_prefetch,
            "backward_prefetch": args.fsdp_backward_prefetch,
            "activation_checkpointing": args.fsdp_activation_checkpointing,
        }

    optim_name = args.optim
    if optim_name == "auto":
        optim_name = "paged_adamw_8bit" if args.load_in_4bit else "adamw_torch"

    train_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_steps=args.max_steps,
        num_train_epochs=args.num_train_epochs,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_strategy=args.save_strategy,
        eval_strategy=args.train_eval_strategy,
        eval_steps=args.train_eval_steps,
        load_best_model_at_end=args.load_best_model_at_end,
        metric_for_best_model=args.metric_for_best_model,
        greater_is_better=args.greater_is_better,
        report_to=[],
        fp16=args.fp16,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing and not args.fsdp_activation_checkpointing,
        remove_unused_columns=False,
        optim=optim_name,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=args.dataloader_pin_memory,
        train_sampling_strategy="group_by_length" if args.group_by_length else "random",
        ddp_find_unused_parameters=False,
        fsdp=args.fsdp,
        fsdp_config=fsdp_config,
    )
    trainer_cls = Trainer
    trainer_kwargs: dict[str, Any] = {}
    if args.training_loss == "label_only":
        trainer_cls = BinaryLabelTrainer
        trainer_kwargs = {
            "zero_token_id": single_token_id(tokenizer, "0"),
            "one_token_id": single_token_id(tokenizer, "1"),
            "gatera_entropy_weight": args.gatera_entropy_weight,
            "gatera_sparsity_weight": args.gatera_sparsity_weight,
        }
    elif args.training_loss == "evidence_bottleneck":
        if task.num_labels != 2:
            raise RuntimeError("--training-loss evidence_bottleneck currently supports binary tasks only.")
        trainer_cls = EvidenceBottleneckTrainer
        trainer_kwargs = {
            "tokenizer": tokenizer,
            "task_description": task.task_description,
            "label_instruction": task.label_instruction,
            "zero_token_id": single_token_id(tokenizer, "0"),
            "one_token_id": single_token_id(tokenizer, "1"),
            "max_seq_length": args.max_seq_length,
            "truncation_strategy": args.truncation_strategy,
            "evidence_max_items": args.evidence_max_items,
            "evidence_max_new_tokens": args.evidence_max_new_tokens,
            "evidence_temperature": args.evidence_temperature,
            "evidence_top_p": args.evidence_top_p,
            "evidence_full_loss_weight": args.evidence_full_loss_weight,
            "evidence_sufficiency_loss_weight": args.evidence_sufficiency_loss_weight,
            "evidence_policy_loss_weight": args.evidence_policy_loss_weight,
            "evidence_drop_reward_weight": args.evidence_drop_reward_weight,
            "evidence_length_penalty": args.evidence_length_penalty,
            "evidence_invalid_penalty": args.evidence_invalid_penalty,
        }
        if is_rank_zero():
            print(
                "[evidence_bottleneck] "
                f"max_items={args.evidence_max_items} "
                f"max_new_tokens={args.evidence_max_new_tokens} "
                f"full_weight={args.evidence_full_loss_weight} "
                f"suff_weight={args.evidence_sufficiency_loss_weight} "
                f"policy_weight={args.evidence_policy_loss_weight} "
                f"drop_reward_weight={args.evidence_drop_reward_weight}"
            )
    elif (
        args.training_loss == "sequence_classification"
        and (
            args.sequence_label_smoothing > 0.0
            or args.sequence_label_loss_weight != 1.0
            or args.sequence_logit_margin_l2 > 0.0
            or args.sequence_class_weight != "none"
            or args.teacher_logit_fusion != "none"
            or args.teacher_distill_weight > 0.0
            or args.gatera_entropy_weight > 0.0
            or args.gatera_sparsity_weight > 0.0
            or args.gatera_anchor_focus_entropy_weight > 0.0
            or args.gatera_anchor_teacher_loss_weight > 0.0
            or is_gatera_evidence_context_mode(args.gatera_context_mode)
            or args.evidence_attention_bias_mode != "none"
            or args.evidence_logit_adapter_mode != "none"
            or args.evidence_score_head_mode != "none"
            or args.soft_evidence_prefix_tokens > 0
            or args.soft_evidence_prefix_teacher_loss_weight > 0.0
            or args.dual_view_mode != "none"
        )
    ):
        trainer_cls = RegularizedSequenceClassificationTrainer
        trainer_kwargs = {
            "sequence_label_smoothing": args.sequence_label_smoothing,
            "sequence_logit_margin_l2": args.sequence_logit_margin_l2,
            "sequence_label_loss_weight": args.sequence_label_loss_weight,
            "sequence_class_weights": sequence_class_weights,
            "teacher_logit_weight": eval_teacher_logit_weight,
            "teacher_distill_weight": args.teacher_distill_weight,
            "teacher_distill_loss": args.teacher_distill_loss,
            "gatera_entropy_weight": args.gatera_entropy_weight,
            "gatera_sparsity_weight": args.gatera_sparsity_weight,
            "gatera_anchor_focus_entropy_weight": args.gatera_anchor_focus_entropy_weight,
            "gatera_anchor_teacher_loss_weight": args.gatera_anchor_teacher_loss_weight,
            "gatera_anchor_teacher_loss_type": args.gatera_anchor_teacher_loss_type,
            "use_gatera_evidence_context": is_gatera_evidence_context_mode(args.gatera_context_mode),
            "use_evidence_attention_bias": args.evidence_attention_bias_mode != "none",
            "use_evidence_logit_adapter": args.evidence_logit_adapter_mode != "none",
            "use_evidence_score_head": args.evidence_score_head_mode != "none",
            "use_dual_view": args.dual_view_mode != "none",
            "dual_view_mixer_l2": args.dual_view_mixer_l2,
            "dual_view_full_loss_weight": args.dual_view_full_loss_weight,
            "dual_view_evidence_loss_weight": args.dual_view_evidence_loss_weight,
            "dual_view_consistency_weight": args.dual_view_consistency_weight,
            "dual_view_consistency_temperature": args.dual_view_consistency_temperature,
            "soft_evidence_prefix_teacher_loss_weight": args.soft_evidence_prefix_teacher_loss_weight,
            "soft_evidence_prefix_teacher_loss_type": args.soft_evidence_prefix_teacher_loss_type,
        }
        if is_rank_zero():
            print(
                "[sequence_loss] "
                f"label_smoothing={args.sequence_label_smoothing} "
                f"label_loss_weight={args.sequence_label_loss_weight} "
                f"logit_margin_l2={args.sequence_logit_margin_l2} "
                f"teacher_logit_fusion={args.teacher_logit_fusion} "
                f"teacher_logit_weight={eval_teacher_logit_weight} "
                f"teacher_distill_weight={args.teacher_distill_weight} "
                f"teacher_distill_loss={args.teacher_distill_loss} "
                f"gatera_entropy_weight={args.gatera_entropy_weight} "
                f"gatera_sparsity_weight={args.gatera_sparsity_weight} "
                f"gatera_anchor_focus_entropy_weight={args.gatera_anchor_focus_entropy_weight} "
                f"gatera_anchor_teacher_loss_weight={args.gatera_anchor_teacher_loss_weight} "
                f"gatera_anchor_teacher_loss_type={args.gatera_anchor_teacher_loss_type} "
                f"gatera_context_mode={args.gatera_context_mode} "
                f"evidence_attention_bias_mode={args.evidence_attention_bias_mode} "
                f"evidence_logit_adapter_mode={args.evidence_logit_adapter_mode} "
                f"evidence_score_head_mode={args.evidence_score_head_mode} "
                f"soft_evidence_prefix_tokens={args.soft_evidence_prefix_tokens} "
                f"soft_evidence_prefix_source={args.soft_evidence_prefix_source} "
                f"soft_evidence_prefix_teacher_loss_weight={args.soft_evidence_prefix_teacher_loss_weight} "
                f"soft_evidence_prefix_teacher_loss_type={args.soft_evidence_prefix_teacher_loss_type} "
                f"dual_view_mode={args.dual_view_mode} "
                f"dual_view_fusion={args.dual_view_fusion} "
                f"dual_view_mixer_l2={args.dual_view_mixer_l2} "
                f"dual_view_full_loss_weight={args.dual_view_full_loss_weight} "
                f"dual_view_evidence_loss_weight={args.dual_view_evidence_loss_weight} "
                f"dual_view_consistency_weight={args.dual_view_consistency_weight} "
                f"dual_view_consistency_temperature={args.dual_view_consistency_temperature}"
            )
    train_eval_ds = None
    if args.train_eval_strategy != "no":
        if args.training_loss == "evidence_bottleneck":
            raise RuntimeError("--train-eval-strategy is not supported with evidence_bottleneck yet.")
        train_eval_ds = val_ds
        if args.train_eval_max_samples is not None:
            n_eval = min(args.train_eval_max_samples, len(val_ds))
            if n_eval <= 0:
                raise ValueError("--train-eval-max-samples must be positive when training eval is enabled.")
            train_eval_ds = Subset(val_ds, list(range(n_eval)))
            if is_rank_zero():
                print(f"[train_eval] using {n_eval}/{len(val_ds)} validation rows during training eval")

    trainer = trainer_cls(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=train_eval_ds,
        compute_metrics=compute_trainer_metrics_for_num_labels(task.num_labels)
        if args.training_loss in {"label_only", "sequence_classification"} and args.train_eval_strategy != "no"
        else None,
        data_collator=collator,
        **trainer_kwargs,
    )
    resume_checkpoint = str(args.resume_from_checkpoint) if args.resume_from_checkpoint is not None else None
    if resume_checkpoint and is_rank_zero():
        print(f"[resume] checkpoint={resume_checkpoint}")
    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    train_memory = cuda_memory_report("after_train")
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        trained_model = trainer.accelerator.unwrap_model(trainer.model_wrapped)
        dual_after_train = dual_view_mixer_summary(trained_model)
        evidence_logit_after_train = collect_evidence_logit_adapter_runtime_stats(trained_model)
        evidence_score_after_train = collect_evidence_score_head_runtime_stats(trained_model)
        if dual_after_train.get("enabled"):
            print("[dual_view:after_train] " + json.dumps(dual_after_train, sort_keys=True))
        if evidence_logit_after_train:
            print("[evidence_logit_adapter:after_train] " + json.dumps(evidence_logit_after_train, sort_keys=True))
        if evidence_score_after_train:
            print("[evidence_score_head:after_train] " + json.dumps(evidence_score_after_train, sort_keys=True))
        if args.save_final_adapter:
            trainer.save_model(str(output_dir / "final_adapter"))
            save_gatera_state(output_dir / "final_adapter" / "gatera_state.pt", trained_model, args)
            save_evidence_attention_bias_state(
                output_dir / "final_adapter" / "evidence_attention_bias.pt",
                trained_model,
                args,
            )
            save_soft_evidence_prefix_state(output_dir / "final_adapter" / "soft_evidence_prefix.pt", trained_model)
            save_dual_view_mixer_state(output_dir / "final_adapter" / "dual_view_mixer.pt", trained_model)
            save_evidence_logit_adapter_state(
                output_dir / "final_adapter" / "evidence_logit_adapter.pt",
                trained_model,
                args,
            )
            save_evidence_score_head_state(
                output_dir / "final_adapter" / "evidence_score_head.pt",
                trained_model,
                args,
            )
        write_json(
            output_dir / "train_result.json",
            {
                "metrics": train_result.metrics,
                "cuda_memory": train_memory,
                "dual_view": dual_after_train,
                "evidence_logit_adapter": evidence_logit_after_train,
                "evidence_score_head": evidence_score_after_train,
            },
        )
    else:
        cleanup_distributed()
        return

    model = trainer.accelerator.unwrap_model(trainer.model_wrapped)
    if args.eval_after_train:
        val_eval = evaluate_logits(
            model,
            tokenizer,
            val_ds,
            batch_size=args.per_device_eval_batch_size,
            max_seq_length=args.max_seq_length,
            truncation_strategy=args.truncation_strategy,
            num_labels=task.num_labels,
            target_col=task.target_col,
            output_path=output_dir / "val_predictions.parquet",
            return_arrays=needs_calibration_arrays,
            teacher_logit_weight=eval_teacher_logit_weight,
            evidence_anchor_max_items=args.gatera_anchor_max_items,
            evidence_anchor_max_tokens=args.gatera_anchor_max_tokens,
            evidence_anchor_source=args.gatera_anchor_source,
            evidence_attention_bias_anchor_max_items=args.evidence_attention_bias_anchor_max_items,
            evidence_attention_bias_anchor_max_tokens=args.evidence_attention_bias_anchor_max_tokens,
            evidence_attention_bias_anchor_source=args.evidence_attention_bias_anchor_source,
            soft_evidence_prefix_max_items=args.soft_evidence_prefix_max_items,
            soft_evidence_prefix_max_tokens=args.soft_evidence_prefix_max_tokens,
            soft_evidence_prefix_source=args.soft_evidence_prefix_source,
            evidence_logit_adapter_anchor_max_items=args.evidence_logit_adapter_anchor_max_items,
            evidence_logit_adapter_anchor_max_tokens=args.evidence_logit_adapter_anchor_max_tokens,
            evidence_logit_adapter_anchor_source=args.evidence_logit_adapter_anchor_source,
            evidence_score_head_anchor_max_items=args.evidence_score_head_anchor_max_items,
            evidence_score_head_anchor_max_tokens=args.evidence_score_head_anchor_max_tokens,
            evidence_score_head_anchor_source=args.evidence_score_head_anchor_source,
            dual_view_max_seq_length=args.dual_view_max_seq_length,
        )
        if needs_calibration_arrays:
            val_metrics, val_arrays = val_eval
        else:
            val_metrics = val_eval
        write_json(output_dir / "metrics_val.json", val_metrics)
        print("[val] " + json.dumps(val_metrics, sort_keys=True))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        test_eval = evaluate_logits(
            model,
            tokenizer,
            test_ds,
            batch_size=args.per_device_eval_batch_size,
            max_seq_length=args.max_seq_length,
            truncation_strategy=args.truncation_strategy,
            num_labels=task.num_labels,
            target_col=task.target_col,
            output_path=output_dir / "test_predictions.parquet",
            return_arrays=needs_calibration_arrays,
            teacher_logit_weight=eval_teacher_logit_weight,
            evidence_anchor_max_items=args.gatera_anchor_max_items,
            evidence_anchor_max_tokens=args.gatera_anchor_max_tokens,
            evidence_anchor_source=args.gatera_anchor_source,
            evidence_attention_bias_anchor_max_items=args.evidence_attention_bias_anchor_max_items,
            evidence_attention_bias_anchor_max_tokens=args.evidence_attention_bias_anchor_max_tokens,
            evidence_attention_bias_anchor_source=args.evidence_attention_bias_anchor_source,
            soft_evidence_prefix_max_items=args.soft_evidence_prefix_max_items,
            soft_evidence_prefix_max_tokens=args.soft_evidence_prefix_max_tokens,
            soft_evidence_prefix_source=args.soft_evidence_prefix_source,
            evidence_logit_adapter_anchor_max_items=args.evidence_logit_adapter_anchor_max_items,
            evidence_logit_adapter_anchor_max_tokens=args.evidence_logit_adapter_anchor_max_tokens,
            evidence_logit_adapter_anchor_source=args.evidence_logit_adapter_anchor_source,
            evidence_score_head_anchor_max_items=args.evidence_score_head_anchor_max_items,
            evidence_score_head_anchor_max_tokens=args.evidence_score_head_anchor_max_tokens,
            evidence_score_head_anchor_source=args.evidence_score_head_anchor_source,
            dual_view_max_seq_length=args.dual_view_max_seq_length,
        )
        if needs_calibration_arrays:
            test_metrics, test_arrays = test_eval
            if args.eval_calibrate_logit_bias:
                attach_val_bias_calibration(val_metrics, val_arrays, test_metrics, test_arrays)
            if args.eval_calibrate_logit_affine:
                attach_val_affine_calibration(val_metrics, val_arrays, test_metrics, test_arrays)
            if args.eval_calibrate_multiclass_temperature:
                attach_val_temperature_calibration(
                    val_metrics,
                    val_arrays,
                    task.num_labels,
                    test_metrics,
                    test_arrays,
                )
            write_json(output_dir / "metrics_val.json", val_metrics)
        else:
            test_metrics = test_eval
        write_json(output_dir / "metrics_test.json", test_metrics)
        print("[test] " + json.dumps(test_metrics, sort_keys=True))
        eval_memory = cuda_memory_report("after_eval")
        write_json(output_dir / "cuda_memory.json", {"train": train_memory, "eval": eval_memory})
    print("PYHEALTH_EICU_SEQUENCE_LLM_OK")
    cleanup_distributed()


if __name__ == "__main__":
    main()
