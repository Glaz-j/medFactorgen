#!/usr/bin/env python3
"""Train TRL GRPO with free-form clinical formulas and factor-zoo loss reward."""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
    TrainerCallback,
)
from trl import GRPOConfig, GRPOTrainer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_trl_pyhealth_factor_zoo import (  # noqa: E402
    FactorZooEvaluator,
    TaskSpec,
    infer_task,
    split_by_patient,
    split_by_existing_column,
    split_by_patient_three_way_pyhealth,
)


DEFAULT_LABELED_CACHE = ROOT / "datasets" / "cache" / "trl_pyhealth_los" / "eicu_los_continuous24_labeled.parquet"

DEFAULT_VARIABLES = [
    "vp_heartrate_mean",
    "vp_respiration_mean",
    "vp_temperature_mean",
    "vp_sao2_mean",
    "vp_sao2_min",
    "va_noninvasivesystolic_mean",
    "va_noninvasivesystolic_min",
    "va_noninvasivediastolic_mean",
    "va_noninvasivemean_mean",
    "va_noninvasivemean_min",
    "lab_pao2_labresult_mean",
    "lab_paco2_labresult_mean",
    "lab_sodium_labresult_mean",
    "lab_chloride_labresult_mean",
    "lab_bicarbonate_labresult_mean",
    "lab_bun_labresult_mean",
    "lab_creatinine_labresult_mean",
    "lab_glucose_labresult_mean",
    "lab_lactate_labresult_mean",
    "lab_wbc_labresult_mean",
    "lab_platelets_labresult_mean",
    "apache_heartrate",
    "apache_respiratoryrate",
    "apache_meanbp",
    "apache_pao2",
    "apache_fio2",
    "apache_bun",
    "apache_creatinine",
    "apache_glucose",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled-cache", default=str(DEFAULT_LABELED_CACHE))
    parser.add_argument("--target-col", default="long_los")
    parser.add_argument("--task-description", default="long ICU length of stay")
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "trl_pyhealth_formula_zoo"))
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model-id", default="tiny")
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-peft", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--max-completion-length", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-prompts", type=int, default=24)
    parser.add_argument("--variable-source", choices=["default", "all_numeric"], default="default")
    parser.add_argument("--variable-limit", type=int, default=24)
    parser.add_argument("--prompt-variable-count", type=int, default=12)
    parser.add_argument(
        "--prompt-variable-sampling",
        choices=[
            "random",
            "alternating_top_random",
            "adaptive_replay_random",
            "bucketed",
            "adaptive_mixture",
            "positive_mixture",
            "prevalence_mixture",
        ],
        default="random",
        help=(
            "How to choose variables shown in prompts. random matches the old behavior; "
            "alternating_top_random alternates stable top-variance prompts with all-variable random prompts; "
            "adaptive_replay_random increases replay of variables from the live formula zoo after plateau; "
            "bucketed uses fixed anchor/top/modality/random quotas; "
            "adaptive_mixture mixes random, supervised top-score, modality-aware, anchor, and zoo replay pools; "
            "positive_mixture keeps a large random floor while adding positive-class enriched variables and capping scalar burden anchors; "
            "prevalence_mixture also balances columns by nonzero prevalence buckets."
        ),
    )
    parser.add_argument("--mixture-random-count", type=int, default=72)
    parser.add_argument("--mixture-task-count", type=int, default=32)
    parser.add_argument("--mixture-modality-count", type=int, default=16)
    parser.add_argument("--mixture-anchor-count", type=int, default=4)
    parser.add_argument("--mixture-replay-count", type=int, default=4)
    parser.add_argument("--mixture-score-pool-size", type=int, default=512)
    parser.add_argument("--mixture-min-zoo-size", type=int, default=16)
    parser.add_argument("--mixture-usage-penalty", type=float, default=0.15)
    parser.add_argument("--mixture-score-temperature", type=float, default=0.7)
    parser.add_argument(
        "--mixture-plateau-steps",
        type=int,
        default=100,
        help="For adaptive_mixture, after this many reward calls without zoo update, shift some random quota to task-score variables.",
    )
    parser.add_argument(
        "--mixture-plateau-shift-count",
        type=int,
        default=16,
        help="For adaptive_mixture, maximum random-to-task quota shift during formula-zoo plateau.",
    )
    parser.add_argument("--positive-random-count", type=int, default=80)
    parser.add_argument("--positive-enriched-count", type=int, default=32)
    parser.add_argument("--positive-task-count", type=int, default=8)
    parser.add_argument("--positive-anchor-count", type=int, default=4)
    parser.add_argument("--positive-replay-count", type=int, default=4)
    parser.add_argument("--positive-score-pool-size", type=int, default=768)
    parser.add_argument("--positive-min-zoo-size", type=int, default=24)
    parser.add_argument("--positive-usage-penalty", type=float, default=0.25)
    parser.add_argument("--positive-score-temperature", type=float, default=0.8)
    parser.add_argument(
        "--positive-global-cap",
        type=int,
        default=8,
        help="For positive_mixture, maximum scalar/global burden variables shown in one prompt before fallback fill.",
    )
    parser.add_argument("--prevalence-random-count", type=int, default=64)
    parser.add_argument("--prevalence-task-count", type=int, default=24)
    parser.add_argument("--prevalence-positive-count", type=int, default=16)
    parser.add_argument("--prevalence-bucket-count", type=int, default=16)
    parser.add_argument("--prevalence-anchor-count", type=int, default=4)
    parser.add_argument("--prevalence-replay-count", type=int, default=4)
    parser.add_argument("--prevalence-score-pool-size", type=int, default=768)
    parser.add_argument("--prevalence-min-zoo-size", type=int, default=24)
    parser.add_argument("--prevalence-usage-penalty", type=float, default=0.20)
    parser.add_argument("--prevalence-score-temperature", type=float, default=0.8)
    parser.add_argument("--prevalence-global-cap", type=int, default=8)
    parser.add_argument(
        "--prevalence-ultrarare-threshold",
        type=float,
        default=0.001,
        help="Columns with lower nonzero prevalence are excluded from guided prevalence/positive pools unless needed as fallback.",
    )
    parser.add_argument("--prevalence-rare-threshold", type=float, default=0.01)
    parser.add_argument("--prevalence-common-threshold", type=float, default=0.10)
    parser.add_argument(
        "--bucket-anchor-count",
        type=int,
        default=8,
        help="For bucketed prompt sampling, number of scalar anchor variables to include.",
    )
    parser.add_argument(
        "--bucket-top-count",
        type=int,
        default=40,
        help="For bucketed prompt sampling, number of high-ranked variables to include.",
    )
    parser.add_argument(
        "--bucket-modality-count",
        type=int,
        default=48,
        help="For bucketed prompt sampling, number of variables sampled evenly from condition/procedure/drug buckets.",
    )
    parser.add_argument(
        "--bucket-zoo-replay-count",
        type=int,
        default=0,
        help="For bucketed prompt sampling, number of variables sampled from current formula-zoo usage.",
    )
    parser.add_argument(
        "--adaptive-replay-plateau-steps",
        type=int,
        default=75,
        help="For adaptive_replay_random, start replay after this many reward calls without a zoo update.",
    )
    parser.add_argument(
        "--adaptive-replay-check-steps",
        type=int,
        default=25,
        help="For adaptive_replay_random, increase replay by one level every N extra plateau reward calls.",
    )
    parser.add_argument(
        "--adaptive-replay-step-ratio",
        type=float,
        default=0.125,
        help="For adaptive_replay_random, replay ratio added at each plateau level.",
    )
    parser.add_argument(
        "--adaptive-replay-max-ratio",
        type=float,
        default=0.375,
        help="For adaptive_replay_random, maximum fraction of prompt variables drawn from formula-zoo replay.",
    )
    parser.add_argument(
        "--adaptive-replay-min-zoo-size",
        type=int,
        default=4,
        help="For adaptive_replay_random, require at least this many zoo formulas before replay is used.",
    )
    parser.add_argument(
        "--compact-variable-prompt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Render structured count-code variables as compact schemas plus valid code id lists.",
    )
    parser.add_argument(
        "--feature-map",
        default=None,
        help="Optional feature_map JSON with variable descriptions for prompt rendering.",
    )
    parser.add_argument(
        "--variable-description-mode",
        choices=["none", "inline"],
        default="none",
        help="When set to inline, render prompt variables as '<name>  # <description>'.",
    )
    parser.add_argument(
        "--variable-description-max-chars",
        type=int,
        default=120,
        help="Maximum description length shown next to each prompt variable.",
    )
    parser.add_argument(
        "--prompt-variable-display",
        choices=["raw", "alias"],
        default="raw",
        help=(
            "How variables are rendered in prompts. raw shows the actual column names; "
            "alias shows '<short_alias> = <actual_column>' and allows formulas to use the alias."
        ),
    )
    parser.add_argument(
        "--prompt-alias-prefix",
        default="v",
        help="Prefix for stable short prompt variable aliases when --prompt-variable-display alias is used.",
    )
    parser.add_argument(
        "--formula-output-format",
        choices=["raw", "xml"],
        default="raw",
        help="raw keeps the old free-form output; xml asks the model to return exactly <formula>...</formula>.",
    )
    parser.add_argument("--formula-missing-tag-penalty", type=float, default=0.02)
    parser.add_argument("--formula-extra-text-penalty", type=float, default=0.01)
    parser.add_argument("--formula-multiple-tag-penalty", type=float, default=0.01)
    parser.add_argument(
        "--formula-long-output-chars",
        type=int,
        default=256,
        help="When XML output is enabled, apply a small penalty to completions longer than this many characters.",
    )
    parser.add_argument("--formula-long-output-penalty", type=float, default=0.01)
    parser.add_argument(
        "--dynamic-zoo-prompt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render prompts from the live formula zoo at dataloader access time.",
    )
    parser.add_argument(
        "--prompt-zoo-size",
        type=int,
        default=12,
        help="Number of most recent zoo formulas shown in each prompt.",
    )
    parser.add_argument(
        "--family-aware-prompt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add a compact summary of overused formula families to the generation prompt.",
    )
    parser.add_argument(
        "--prompt-family-top-n",
        type=int,
        default=3,
        help="Maximum number of dominant formula families shown when --family-aware-prompt is enabled.",
    )
    parser.add_argument(
        "--prompt-family-min-count",
        type=int,
        default=4,
        help="Only show prompt family guidance for families with at least this many zoo formulas.",
    )
    parser.add_argument(
        "--prompt-family-min-share",
        type=float,
        default=0.20,
        help="Only show prompt family guidance for families with at least this zoo share.",
    )
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    parser.add_argument(
        "--split-mode",
        choices=["legacy_80_20", "pyhealth_80_10_10", "split_column"],
        default="legacy_80_20",
        help="Use split_column for parquet files exported with exact PyHealth train/val/test split.",
    )
    parser.add_argument(
        "--loss-reduction",
        choices=["sample_mean", "pyhealth_batch_mean"],
        default="sample_mean",
        help="Use pyhealth_batch_mean to match PyHealth Trainer.inference's mean over batch losses.",
    )
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument(
        "--reward-train-size",
        type=int,
        default=None,
        help="Optional stratified train subsample size used only for reward fitting. Final eval still uses full splits.",
    )
    parser.add_argument(
        "--reward-val-size",
        type=int,
        default=None,
        help="Optional stratified validation subsample size used only for reward fitting. Final eval still uses full splits.",
    )
    parser.add_argument("--complexity-penalty", type=float, default=0.00002)
    parser.add_argument("--invalid-penalty", type=float, default=0.1)
    parser.add_argument("--duplicate-penalty", type=float, default=0.05)
    parser.add_argument(
        "--batch-duplicate-penalty",
        type=float,
        default=0.05,
        help="Penalty for repeating a formula within the same GRPO generation batch.",
    )
    parser.add_argument(
        "--constant-penalty",
        type=float,
        default=0.1,
        help="Penalty for formulas that are constant on the reward train split.",
    )
    parser.add_argument(
        "--low-variance-penalty",
        type=float,
        default=0.05,
        help="Penalty for formulas dominated by one value on the reward train split.",
    )
    parser.add_argument(
        "--low-variance-dominance-threshold",
        type=float,
        default=0.99,
        help="Treat a formula as low-variance when one exact value covers at least this share of finite rows.",
    )
    parser.add_argument(
        "--constant-std-threshold",
        type=float,
        default=1e-12,
        help="Treat a formula as constant when its finite standard deviation is at most this value.",
    )
    parser.add_argument(
        "--max-mutual-correlation",
        type=float,
        default=0.98,
        help="Reject candidate formulas whose absolute Pearson correlation with any current zoo formula exceeds this value.",
    )
    parser.add_argument(
        "--mutual-correlation-penalty",
        type=float,
        default=0.05,
        help="Penalty for AlphaGen-style mutual-correlation gate failures.",
    )
    parser.add_argument(
        "--family-new-bonus",
        type=float,
        default=0.01,
        help="Small reward bonus for a useful formula from a previously unseen structural family.",
    )
    parser.add_argument(
        "--family-improvement-bonus",
        type=float,
        default=0.01,
        help="Small reward bonus when a same-family formula improves over that family's best historical raw improvement.",
    )
    parser.add_argument(
        "--family-repeat-penalty",
        type=float,
        default=0.02,
        help="Penalty for repeatedly sampling an overused structural family without improving it.",
    )
    parser.add_argument(
        "--family-repeat-threshold",
        type=int,
        default=8,
        help="Number of prior same-family attempts allowed before weak same-family repeats are penalized.",
    )
    parser.add_argument(
        "--family-improvement-epsilon",
        type=float,
        default=1e-5,
        help="Minimum raw-improvement gain over family best required to count as same-family optimization.",
    )
    parser.add_argument(
        "--family-zoo-free-count",
        type=int,
        default=0,
        help="Number of same-family formulas allowed in the zoo before family-zoo repeat shaping starts; 0 disables it.",
    )
    parser.add_argument(
        "--family-zoo-soft-count",
        type=int,
        default=0,
        help="Same-family zoo count above which the heavier family-zoo repeat penalty is used.",
    )
    parser.add_argument(
        "--family-zoo-repeat-penalty",
        type=float,
        default=0.0,
        help="Soft reward penalty for weak candidates from an over-represented formula family in the current zoo.",
    )
    parser.add_argument(
        "--family-zoo-heavy-repeat-penalty",
        type=float,
        default=0.0,
        help="Heavier reward penalty for weak candidates from a heavily over-represented formula family.",
    )
    parser.add_argument(
        "--family-zoo-repeat-min-improvement",
        type=float,
        default=0.001,
        help="Raw improvement required to waive family-zoo repeat penalties.",
    )
    parser.add_argument(
        "--cleanup-temp-columns-every",
        type=int,
        default=20,
        help="Drop non-zoo temporary formula columns every N reward calls; 1 matches the old every-step cleanup.",
    )
    parser.add_argument(
        "--full-fit-top-k",
        type=int,
        default=0,
        help=(
            "Only run the expensive full zoo loss fit for the top-K candidates ranked by a cheap target-association "
            "prescreen. 0 keeps the old behavior and full-fits every eligible candidate."
        ),
    )
    parser.add_argument(
        "--prescreen-reward-scale",
        type=float,
        default=0.01,
        help="Reward scale for eligible candidates that pass hard filters but are not selected for full zoo fitting.",
    )
    parser.add_argument(
        "--prescreen-min-score",
        type=float,
        default=0.0,
        help="Minimum cheap target-association score required before a candidate can be selected for full zoo fitting.",
    )
    parser.add_argument(
        "--residual-aware-reward",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add residual-alignment shaping to candidate ranking/reward while keeping zoo admission based on raw loss improvement.",
    )
    parser.add_argument(
        "--residual-reward-scale",
        type=float,
        default=0.01,
        help="Reward and ranking scale for abs correlation between candidate values and current zoo residuals.",
    )
    parser.add_argument(
        "--residual-corr-penalty-scale",
        type=float,
        default=0.005,
        help="Reward and ranking penalty scale for max correlation with existing zoo formulas.",
    )
    parser.add_argument("--min-zoo-improvement", type=float, default=1e-4)
    parser.add_argument(
        "--replacement-eval-min-improvement",
        type=float,
        default=None,
        help="Only run expensive replace_when_full search when the best candidate reaches this raw improvement. Defaults to min-zoo-improvement.",
    )
    parser.add_argument("--max-zoo-size", type=int, default=128)
    parser.add_argument("--zoo-path", default=None)
    parser.add_argument("--zoo-update", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--zoo-update-policy",
        choices=["append", "replace_when_full"],
        default="replace_when_full",
        help="append preserves the old add-only pool; replace_when_full greedily swaps out one formula when the zoo is full.",
    )
    parser.add_argument(
        "--zoo-replacement-strategy",
        choices=["coefficient_prune", "exhaustive"],
        default="coefficient_prune",
        help="coefficient_prune drops the smallest standardized linear-model coefficient, like AlphaGen weight pruning.",
    )
    parser.add_argument(
        "--eval-after-train",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run scripts/evaluate_formula_zoo_metrics.py after training finishes.",
    )
    parser.add_argument("--eval-split", choices=["val", "test"], default="test")
    parser.add_argument(
        "--eval-output",
        default=None,
        help="Evaluation JSON path. Defaults to <output-dir>/metrics_<eval-split>.json.",
    )
    parser.add_argument(
        "--eval-during-train-every-steps",
        type=int,
        default=0,
        help="If >0, run formula-zoo evaluation every N trainer steps during training.",
    )
    parser.add_argument(
        "--eval-during-train-split",
        choices=["val", "test"],
        default="val",
        help="Split used by periodic in-training formula-zoo evaluation.",
    )
    parser.add_argument(
        "--eval-during-train-output-dir",
        default=None,
        help="Directory for periodic evaluation JSON files. Defaults to output-dir.",
    )
    return parser.parse_args()


def safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    if not isinstance(a, pd.Series) and isinstance(b, pd.Series):
        a = pd.Series(float(a), index=b.index)
    if isinstance(a, pd.Series) and not isinstance(b, pd.Series):
        b = pd.Series(float(b), index=a.index)
    denom = b.mask(b.abs() < 1e-6)
    return a / denom


def safe_log1p_abs(x: pd.Series) -> pd.Series:
    return np.log1p(x.abs())


def safe_sqrt_abs(x: pd.Series) -> pd.Series:
    return np.sqrt(x.abs())


def safe_clip(x: pd.Series, lo: float, hi: float) -> pd.Series:
    return x.clip(lower=float(lo), upper=float(hi))


def safe_square(x: pd.Series) -> pd.Series:
    return x.clip(lower=-1e3, upper=1e3) ** 2


def safe_pow_abs(x: pd.Series, power: float) -> pd.Series:
    return x.abs().clip(upper=1e3) ** float(np.clip(power, 0.0, 4.0))


def safe_sigmoid(x: pd.Series) -> pd.Series:
    return 1.0 / (1.0 + np.exp(-x.clip(lower=-50, upper=50)))


def safe_fillna(x: pd.Series, value: float) -> pd.Series:
    return x.fillna(float(value))


def scalar_to_series(value, index: pd.Index) -> pd.Series:
    return value if isinstance(value, pd.Series) else pd.Series(float(value), index=index)


def safe_coalesce2(a: pd.Series, b: pd.Series) -> pd.Series:
    if isinstance(a, pd.Series):
        b = scalar_to_series(b, a.index)
    elif isinstance(b, pd.Series):
        a = scalar_to_series(a, b.index)
    return a.combine_first(b)


def safe_coalesce3(a: pd.Series, b: pd.Series, c: pd.Series) -> pd.Series:
    if isinstance(a, pd.Series):
        b = scalar_to_series(b, a.index)
        c = scalar_to_series(c, a.index)
    elif isinstance(b, pd.Series):
        a = scalar_to_series(a, b.index)
        c = scalar_to_series(c, b.index)
    elif isinstance(c, pd.Series):
        a = scalar_to_series(a, c.index)
        b = scalar_to_series(b, c.index)
    return a.combine_first(b).combine_first(c)


def as_mask(value) -> pd.Series:
    if isinstance(value, pd.Series):
        return value.fillna(False).astype(bool)
    return pd.Series(bool(value))


def safe_where(cond, a: pd.Series, b: pd.Series) -> pd.Series:
    if not isinstance(cond, pd.Series):
        return a if bool(cond) else b
    if not isinstance(a, pd.Series):
        a = pd.Series(float(a), index=cond.index)
    if not isinstance(b, pd.Series):
        b = pd.Series(float(b), index=cond.index)
    return a.where(as_mask(cond), b)


def safe_between(x: pd.Series, lo: float, hi: float) -> pd.Series:
    return ((x >= float(lo)) & (x <= float(hi))).astype(float)


ALLOWED_FUNCTIONS: dict[str, Callable] = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": safe_div,
    "ratio": safe_div,
    "inv": lambda x: safe_div(pd.Series(1.0, index=x.index), x),
    "abs": lambda x: x.abs(),
    "log1p_abs": safe_log1p_abs,
    "sqrt_abs": safe_sqrt_abs,
    "square": safe_square,
    "pow_abs": safe_pow_abs,
    "sigmoid": safe_sigmoid,
    "clip": safe_clip,
    "min2": lambda a, b: np.minimum(a, b),
    "max2": lambda a, b: np.maximum(a, b),
    "min3": lambda a, b, c: np.minimum(np.minimum(a, b), c),
    "max3": lambda a, b, c: np.maximum(np.maximum(a, b), c),
    "mean2": lambda a, b: (a + b) / 2.0,
    "mean3": lambda a, b, c: (a + b + c) / 3.0,
    "sum2": lambda a, b: a + b,
    "sum3": lambda a, b, c: a + b + c,
    "prod2": lambda a, b: a * b,
    "gt": lambda a, b: (a > b).astype(float),
    "ge": lambda a, b: (a >= b).astype(float),
    "lt": lambda a, b: (a < b).astype(float),
    "le": lambda a, b: (a <= b).astype(float),
    "between": safe_between,
    "where": safe_where,
    "ifelse": safe_where,
    "isnan": lambda x: x.isna().astype(float),
    "notnan": lambda x: x.notna().astype(float),
    "fillna": safe_fillna,
    "coalesce2": safe_coalesce2,
    "coalesce3": safe_coalesce3,
    "deficit": lambda x, threshold: (float(threshold) - x).clip(lower=0),
    "excess": lambda x, threshold: (x - float(threshold)).clip(lower=0),
}


@dataclass(frozen=True)
class ParsedFormula:
    text: str
    node: ast.Expression
    variables: tuple[str, ...]
    complexity: int


FUNCTION_FAMILY_ALIASES = {
    "ratio": "div",
    "ifelse": "where",
    "sum2": "add",
    "prod2": "mul",
}


def _formula_family(formula: str) -> dict[str, object]:
    """Coarse structural signature: exact values may change, structure stays."""
    try:
        node = ast.parse(formula.strip(), mode="eval")
    except SyntaxError:
        digest = hashlib.sha1(("invalid:" + " ".join(formula.split())).encode("utf-8")).hexdigest()[:16]
        return {"hash": digest, "canonical": "invalid"}

    class FamilyCanonicalizer(ast.NodeTransformer):
        def visit_Constant(self, child: ast.Constant) -> ast.AST:  # noqa: N802
            if isinstance(child.value, (int, float)):
                return ast.copy_location(ast.Constant(value="NUM"), child)
            return child

        def visit_Name(self, child: ast.Name) -> ast.AST:  # noqa: N802
            if child.id in FUNCTION_FAMILY_ALIASES:
                return ast.copy_location(ast.Name(id=FUNCTION_FAMILY_ALIASES[child.id], ctx=child.ctx), child)
            if child.id in ALLOWED_FUNCTIONS:
                return child
            return ast.copy_location(ast.Name(id="VAR", ctx=child.ctx), child)

        def visit_UnaryOp(self, child: ast.UnaryOp) -> ast.AST:  # noqa: N802
            if isinstance(child.op, (ast.USub, ast.UAdd)) and isinstance(child.operand, ast.Constant):
                if isinstance(child.operand.value, (int, float)):
                    return ast.copy_location(ast.Constant(value="NUM"), child)
            return self.generic_visit(child)

    canonical_node = FamilyCanonicalizer().visit(node)
    ast.fix_missing_locations(canonical_node)
    canonical = ast.dump(canonical_node, annotate_fields=False, include_attributes=False)
    digest = hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:16]
    return {"hash": digest, "canonical": canonical}


class FormulaParser:
    """Small clinical formula DSL backed by safe Python AST evaluation."""

    def __init__(
        self,
        variables: Iterable[str],
        max_nodes: int = 80,
        variable_aliases: dict[str, str] | None = None,
    ):
        self.variables = set(variables)
        self.max_nodes = max_nodes
        self.variable_aliases = dict(variable_aliases or {})

    def parse(self, text: str) -> ParsedFormula:
        formula = self._extract_formula(text)
        if not formula:
            raise ValueError("empty formula")
        try:
            node = ast.parse(formula, mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"syntax error: {exc.msg}") from exc
        if self.variable_aliases:
            node = replace_formula_names(node, self.variable_aliases)
            formula = ast.unparse(node).strip()

        variables: set[str] = set()
        complexity = 0
        for child in ast.walk(node):
            complexity += 1
            if complexity > self.max_nodes:
                raise ValueError("formula too complex")
            if isinstance(child, ast.Name):
                if child.id in ALLOWED_FUNCTIONS:
                    continue
                if child.id not in self.variables:
                    raise ValueError(f"unknown variable: {child.id}")
                variables.add(child.id)
            elif isinstance(child, ast.Call):
                if not isinstance(child.func, ast.Name) or child.func.id not in ALLOWED_FUNCTIONS:
                    raise ValueError("only whitelisted function calls are allowed")
            elif isinstance(child, ast.BinOp):
                if not isinstance(child.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.BitAnd, ast.BitOr)):
                    raise ValueError("unsupported binary operator")
            elif isinstance(child, ast.UnaryOp):
                if not isinstance(child.op, (ast.UAdd, ast.USub, ast.Invert)):
                    raise ValueError("unsupported unary operator")
            elif isinstance(child, ast.Compare):
                if len(child.ops) != 1 or not isinstance(
                    child.ops[0], (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
                ):
                    raise ValueError("unsupported comparison")
            elif isinstance(child, ast.Constant):
                if not isinstance(child.value, (int, float)):
                    raise ValueError("only numeric constants are allowed")
            elif isinstance(
                child,
                (
                    ast.Expression,
                    ast.Load,
                    ast.Add,
                    ast.Sub,
                    ast.Mult,
                    ast.Div,
                    ast.BitAnd,
                    ast.BitOr,
                    ast.UAdd,
                    ast.USub,
                    ast.Invert,
                    ast.Lt,
                    ast.LtE,
                    ast.Gt,
                    ast.GtE,
                    ast.Eq,
                    ast.NotEq,
                    ast.keyword,
                ),
            ):
                continue
            else:
                raise ValueError(f"unsupported syntax: {type(child).__name__}")
        if not variables:
            raise ValueError("formula must use at least one clinical variable")
        return ParsedFormula(text=formula, node=node, variables=tuple(sorted(variables)), complexity=complexity)

    def evaluate(
        self,
        parsed: ParsedFormula,
        frame: pd.DataFrame,
        min_finite_count: int | None = None,
    ) -> pd.Series:
        env = {name: frame[name].astype(float) for name in parsed.variables}
        env.update(ALLOWED_FUNCTIONS)
        value = eval(compile(parsed.node, "<clinical_formula>", "eval"), {"__builtins__": {}}, env)
        if not isinstance(value, pd.Series):
            value = pd.Series(float(value), index=frame.index)
        value = value.astype(float).replace([np.inf, -np.inf], np.nan)
        if min_finite_count is None:
            min_finite_count = max(10, int(0.05 * len(value)))
        if value.notna().sum() < min_finite_count:
            raise ValueError("formula produced too few finite values")
        return value.clip(lower=-1e6, upper=1e6)

    @staticmethod
    def _extract_formula(text: str) -> str:
        text = text.strip()
        text = re.sub(r"```(?:python)?|```", "", text).strip()
        tag_match = re.search(r"<formula>\s*(.*?)\s*</formula>", text, flags=re.IGNORECASE | re.DOTALL)
        if tag_match:
            return tag_match.group(1).strip().rstrip(";")
        extracted = FormulaParser._first_balanced_call(text)
        if extracted:
            return extracted
        for prefix in ("Formula:", "formula:", "Answer:", "answer:"):
            if prefix in text:
                text = text.split(prefix, 1)[1].strip()
                extracted = FormulaParser._first_balanced_call(text)
                if extracted:
                    return extracted
        return text.splitlines()[0].strip().rstrip(";")

    @staticmethod
    def _first_balanced_call(text: str) -> str | None:
        function_pattern = "|".join(re.escape(name) for name in sorted(ALLOWED_FUNCTIONS, key=len, reverse=True))
        for match in re.finditer(rf"\b({function_pattern})\s*\(", text):
            start = match.start()
            depth = 0
            for idx in range(match.end() - 1, len(text)):
                char = text[idx]
                if char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                    if depth == 0:
                        return text[start : idx + 1].strip().rstrip(";")
        return None


def replace_formula_names(node: ast.Expression, replacements: dict[str, str]) -> ast.Expression:
    class NameReplacer(ast.NodeTransformer):
        def visit_Name(self, child: ast.Name) -> ast.AST:  # noqa: N802
            replacement = replacements.get(child.id)
            if replacement is None:
                return child
            return ast.copy_location(ast.Name(id=replacement, ctx=child.ctx), child)

    replaced = NameReplacer().visit(node)
    ast.fix_missing_locations(replaced)
    return replaced  # type: ignore[return-value]


def render_formula_with_aliases(formula: str, variable_aliases: dict[str, str]) -> str:
    if not variable_aliases:
        return formula
    try:
        node = ast.parse(str(formula).strip(), mode="eval")
    except SyntaxError:
        return formula
    return ast.unparse(replace_formula_names(node, variable_aliases)).strip()


class FormulaZooReward:
    def __init__(
        self,
        evaluator: FactorZooEvaluator,
        formula_parser: FormulaParser,
        train: pd.DataFrame,
        val: pd.DataFrame,
        output_dir: Path,
        complexity_penalty: float,
        invalid_penalty: float,
        duplicate_penalty: float,
        batch_duplicate_penalty: float,
        constant_penalty: float,
        low_variance_penalty: float,
        low_variance_dominance_threshold: float,
        constant_std_threshold: float,
        max_mutual_correlation: float,
        mutual_correlation_penalty: float,
        family_new_bonus: float,
        family_improvement_bonus: float,
        family_repeat_penalty: float,
        family_repeat_threshold: int,
        family_improvement_epsilon: float,
        family_zoo_free_count: int,
        family_zoo_soft_count: int,
        family_zoo_repeat_penalty: float,
        family_zoo_heavy_repeat_penalty: float,
        family_zoo_repeat_min_improvement: float,
        min_zoo_improvement: float,
        replacement_eval_min_improvement: float | None,
        max_zoo_size: int,
        zoo_update: bool,
        zoo_update_policy: str,
        zoo_replacement_strategy: str,
        cleanup_temp_columns_every: int,
        full_fit_top_k: int,
        prescreen_reward_scale: float,
        prescreen_min_score: float,
        residual_aware_reward: bool,
        residual_reward_scale: float,
        residual_corr_penalty_scale: float,
        formula_output_format: str,
        formula_missing_tag_penalty: float,
        formula_extra_text_penalty: float,
        formula_multiple_tag_penalty: float,
        formula_long_output_chars: int,
        formula_long_output_penalty: float,
        zoo_path: Path | None = None,
    ):
        self.__name__ = "formula_zoo_loss_improvement_reward"
        self.evaluator = evaluator
        self.formula_parser = formula_parser
        self.train = train
        self.val = val
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.zoo_path = zoo_path or self.output_dir / "formula_zoo.json"
        self.history_path = self.output_dir / "formula_zoo_history.jsonl"
        self.complexity_penalty = complexity_penalty
        self.invalid_penalty = invalid_penalty
        self.duplicate_penalty = duplicate_penalty
        self.batch_duplicate_penalty = batch_duplicate_penalty
        self.constant_penalty = constant_penalty
        self.low_variance_penalty = low_variance_penalty
        self.low_variance_dominance_threshold = low_variance_dominance_threshold
        self.constant_std_threshold = constant_std_threshold
        self.max_mutual_correlation = max_mutual_correlation
        self.mutual_correlation_penalty = mutual_correlation_penalty
        self.family_new_bonus = family_new_bonus
        self.family_improvement_bonus = family_improvement_bonus
        self.family_repeat_penalty = family_repeat_penalty
        self.family_repeat_threshold = family_repeat_threshold
        self.family_improvement_epsilon = family_improvement_epsilon
        self.family_zoo_free_count = max(0, int(family_zoo_free_count))
        self.family_zoo_soft_count = max(self.family_zoo_free_count, int(family_zoo_soft_count))
        self.family_zoo_repeat_penalty = max(0.0, float(family_zoo_repeat_penalty))
        self.family_zoo_heavy_repeat_penalty = max(0.0, float(family_zoo_heavy_repeat_penalty))
        self.family_zoo_repeat_min_improvement = max(0.0, float(family_zoo_repeat_min_improvement))
        self.min_zoo_improvement = min_zoo_improvement
        self.replacement_eval_min_improvement = (
            min_zoo_improvement if replacement_eval_min_improvement is None else replacement_eval_min_improvement
        )
        self.max_zoo_size = max_zoo_size
        self.zoo_update = zoo_update
        self.zoo_update_policy = zoo_update_policy
        self.zoo_replacement_strategy = zoo_replacement_strategy
        self.cleanup_temp_columns_every = max(1, int(cleanup_temp_columns_every))
        self.full_fit_top_k = max(0, int(full_fit_top_k))
        self.prescreen_reward_scale = prescreen_reward_scale
        self.prescreen_min_score = prescreen_min_score
        self.residual_aware_reward = bool(residual_aware_reward)
        self.residual_reward_scale = max(0.0, float(residual_reward_scale))
        self.residual_corr_penalty_scale = max(0.0, float(residual_corr_penalty_scale))
        self.formula_output_format = str(formula_output_format)
        self.formula_missing_tag_penalty = max(0.0, float(formula_missing_tag_penalty))
        self.formula_extra_text_penalty = max(0.0, float(formula_extra_text_penalty))
        self.formula_multiple_tag_penalty = max(0.0, float(formula_multiple_tag_penalty))
        self.formula_long_output_chars = max(0, int(formula_long_output_chars))
        self.formula_long_output_penalty = max(0.0, float(formula_long_output_penalty))
        self.formulas: list[dict[str, object]] = self._load_zoo()
        self.family_archive_path = self.output_dir / "formula_family_archive.json"
        self.family_archive: dict[str, dict[str, object]] = self._load_family_archive()
        self.step = 0
        self.last_zoo_update_step = 0
        for item in self.formulas:
            self._materialize(str(item["name"]), str(item["formula"]))
            family = _formula_family(str(item["formula"]))
            item["family_hash"] = family["hash"]
            item["family_canonical"] = family["canonical"]
            entry = self._ensure_family_entry(str(family["hash"]), str(family["canonical"]))
            if int(entry.get("attempt_count", 0)) == 0:
                entry["attempt_count"] = 1
                entry["success_count"] = max(1, int(entry.get("success_count", 0)))
                entry["best_improvement"] = float(item.get("improvement_at_add", self.min_zoo_improvement))
                entry["best_formula"] = str(item["formula"])
        self._save_zoo()
        self._save_family_archive()

    @property
    def zoo_features(self) -> list[str]:
        return [str(item["name"]) for item in self.formulas]

    def current_loss(self) -> float:
        return self.evaluator.loss(self.zoo_features)

    def _load_zoo(self) -> list[dict[str, object]]:
        if not self.zoo_path.exists():
            return []
        payload = json.loads(self.zoo_path.read_text())
        formulas = payload.get("formulas", [])
        if not isinstance(formulas, list):
            raise ValueError(f"Invalid formula zoo: {self.zoo_path}")
        return [item for item in formulas if isinstance(item, dict) and "name" in item and "formula" in item]

    def _save_zoo(self, loss: float | None = None) -> None:
        payload = {
            "loss": self.current_loss() if loss is None else float(loss),
            "size": len(self.formulas),
            "formulas": self.formulas,
        }
        self.zoo_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def _append_history(self, records: list[dict[str, object]]) -> None:
        with self.history_path.open("a") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _load_family_archive(self) -> dict[str, dict[str, object]]:
        if not self.family_archive_path.exists():
            return {}
        payload = json.loads(self.family_archive_path.read_text())
        families = payload.get("families", {})
        return families if isinstance(families, dict) else {}

    def _save_family_archive(self) -> None:
        payload = {
            "size": len(self.family_archive),
            "families": self.family_archive,
        }
        self.family_archive_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def _ensure_family_entry(self, family_hash: str, canonical: str) -> dict[str, object]:
        entry = self.family_archive.get(family_hash)
        if entry is None:
            entry = {
                "family_hash": family_hash,
                "canonical": canonical,
                "attempt_count": 0,
                "success_count": 0,
                "best_improvement": None,
                "best_formula": None,
            }
            self.family_archive[family_hash] = entry
        elif canonical and not entry.get("canonical"):
            entry["canonical"] = canonical
        return entry

    def _zoo_family_count(self, family_hash: str) -> int:
        return sum(1 for item in self.formulas if str(item.get("family_hash", "")) == family_hash)

    def _family_stats(self, formula: str) -> dict[str, object]:
        family = _formula_family(formula)
        family_hash = str(family["hash"])
        canonical = str(family["canonical"])
        entry = self._ensure_family_entry(family_hash, canonical)
        best = entry.get("best_improvement")
        return {
            "family_hash": family_hash,
            "family_canonical": canonical,
            "attempt_count_before": int(entry.get("attempt_count", 0)),
            "success_count_before": int(entry.get("success_count", 0)),
            "best_improvement_before": None if best is None else float(best),
            "best_formula_before": entry.get("best_formula"),
            "zoo_family_count_before": self._zoo_family_count(family_hash),
        }

    def _family_shaping(self, stats: dict[str, object], raw_improvement: float) -> dict[str, object]:
        attempt_count = int(stats.get("attempt_count_before", 0))
        zoo_family_count = int(stats.get("zoo_family_count_before", 0))
        best_before = stats.get("best_improvement_before")
        best_value = -math.inf if best_before is None else float(best_before)
        improvement_over_family = float(raw_improvement) - best_value
        new_family = attempt_count == 0
        optimized_family = (not new_family) and improvement_over_family >= self.family_improvement_epsilon
        overused_weak_repeat = (
            (not new_family)
            and attempt_count >= self.family_repeat_threshold
            and improvement_over_family < self.family_improvement_epsilon
        )
        bonus = 0.0
        penalty = 0.0
        if new_family and raw_improvement >= self.min_zoo_improvement:
            bonus += self.family_new_bonus
        elif optimized_family:
            bonus += self.family_improvement_bonus
        elif overused_weak_repeat:
            penalty += self.family_repeat_penalty

        zoo_repeat_penalty = 0.0
        zoo_repeat_tier = "none"
        weak_zoo_repeat = (
            self.family_zoo_free_count > 0
            and zoo_family_count >= self.family_zoo_free_count
            and raw_improvement < self.family_zoo_repeat_min_improvement
        )
        if weak_zoo_repeat:
            if zoo_family_count >= self.family_zoo_soft_count:
                zoo_repeat_penalty = self.family_zoo_heavy_repeat_penalty
                zoo_repeat_tier = "heavy"
            else:
                zoo_repeat_penalty = self.family_zoo_repeat_penalty
                zoo_repeat_tier = "soft"
            penalty += zoo_repeat_penalty
        return {
            "new_family": bool(new_family),
            "optimized_family": bool(optimized_family),
            "overused_weak_repeat": bool(overused_weak_repeat),
            "weak_zoo_repeat": bool(weak_zoo_repeat),
            "zoo_repeat_tier": zoo_repeat_tier,
            "zoo_family_count_before": zoo_family_count,
            "zoo_repeat_min_improvement": self.family_zoo_repeat_min_improvement,
            "zoo_repeat_penalty": zoo_repeat_penalty,
            "improvement_over_family_best": None if best_before is None else improvement_over_family,
            "family_bonus": bonus,
            "family_penalty": penalty,
            "family_reward_delta": bonus - penalty,
        }

    def _record_family_attempt(self, stats: dict[str, object], formula: str, raw_improvement: float) -> None:
        family_hash = str(stats["family_hash"])
        canonical = str(stats.get("family_canonical") or "")
        entry = self._ensure_family_entry(family_hash, canonical)
        entry["attempt_count"] = int(entry.get("attempt_count", 0)) + 1
        best = entry.get("best_improvement")
        if best is None or raw_improvement > float(best) + self.family_improvement_epsilon:
            entry["best_improvement"] = float(raw_improvement)
            entry["best_formula"] = formula
        if raw_improvement >= self.min_zoo_improvement:
            entry["success_count"] = int(entry.get("success_count", 0)) + 1

    def _name_formula(self, formula: str) -> str:
        digest = hashlib.sha1(formula.encode("utf-8")).hexdigest()[:12]
        return f"llm_formula_{digest}"

    def _loss_for_formulas(self, formulas: Sequence[dict[str, object]]) -> float:
        return self.evaluator.loss([str(item["name"]) for item in formulas])

    def _best_fixed_size_subset(
        self, formulas: Sequence[dict[str, object]]
    ) -> tuple[list[dict[str, object]], dict[str, object], float]:
        if len(formulas) <= self.max_zoo_size:
            raise ValueError("replacement requires more formulas than max_zoo_size")
        best_items: list[dict[str, object]] | None = None
        dropped_item: dict[str, object] | None = None
        best_loss = math.inf
        for drop_idx, item in enumerate(formulas):
            trial = [dict(candidate) for idx, candidate in enumerate(formulas) if idx != drop_idx]
            if len(trial) > self.max_zoo_size:
                continue
            trial_loss = self._loss_for_formulas(trial)
            if trial_loss < best_loss:
                best_loss = trial_loss
                best_items = trial
                dropped_item = dict(item)
        if best_items is None or dropped_item is None:
            raise RuntimeError("failed to build replacement subset")
        return best_items, dropped_item, best_loss

    def _coefficient_pruned_subset(
        self, formulas: Sequence[dict[str, object]], base_loss: float
    ) -> tuple[list[dict[str, object]], dict[str, object], float]:
        if len(formulas) <= self.max_zoo_size:
            raise ValueError("replacement requires more formulas than max_zoo_size")
        features = [str(item["name"]) for item in formulas]
        importance = self.evaluator.coefficient_importance(features)
        if not importance:
            dropped_idx = len(formulas) - 1
        else:
            dropped_idx = min(
                range(len(formulas)),
                key=lambda idx: (importance.get(str(formulas[idx]["name"]), 0.0), idx),
            )
        dropped_item = dict(formulas[dropped_idx])
        pruned = [dict(item) for idx, item in enumerate(formulas) if idx != dropped_idx]
        if dropped_idx == len(formulas) - 1:
            return pruned, dropped_item, base_loss
        return pruned, dropped_item, self._loss_for_formulas(pruned)

    def _replacement_subset(
        self, formulas: Sequence[dict[str, object]], base_loss: float
    ) -> tuple[list[dict[str, object]], dict[str, object], float]:
        if self.zoo_replacement_strategy == "exhaustive":
            return self._best_fixed_size_subset(formulas)
        if self.zoo_replacement_strategy == "coefficient_prune":
            return self._coefficient_pruned_subset(formulas, base_loss)
        raise ValueError(f"Unknown zoo_replacement_strategy: {self.zoo_replacement_strategy}")

    def _drop_cache_keys_with_features(self, features: Iterable[str]) -> int:
        feature_set = set(features)
        if not feature_set:
            return 0
        before = len(self.evaluator.cache)
        if self.evaluator.cache:
            self.evaluator.cache = {
                key: value for key, value in self.evaluator.cache.items() if not feature_set.intersection(key)
            }
        if hasattr(self.evaluator, "prob_cache"):
            self.evaluator.prob_cache = {
                key: value
                for key, value in self.evaluator.prob_cache.items()
                if not feature_set.intersection(key[0])
            }
        return before - len(self.evaluator.cache)

    def _materialize(self, name: str, formula: str) -> ParsedFormula:
        parsed = self.formula_parser.parse(formula)
        if name in self.evaluator.train.columns or name in self.evaluator.val.columns:
            self._drop_cache_keys_with_features([name])
        self.evaluator.train[name] = self.formula_parser.evaluate(parsed, self.train)
        self.evaluator.val[name] = self.formula_parser.evaluate(parsed, self.val)
        return parsed

    def _drop_unused_formula_columns(self) -> int:
        keep = set(self.zoo_features)
        train_drop = [
            column for column in self.evaluator.train.columns if column.startswith("llm_formula_") and column not in keep
        ]
        val_drop = [
            column for column in self.evaluator.val.columns if column.startswith("llm_formula_") and column not in keep
        ]
        if train_drop:
            self.evaluator.train.drop(columns=train_drop, inplace=True, errors="ignore")
        if val_drop:
            self.evaluator.val.drop(columns=val_drop, inplace=True, errors="ignore")
        dropped = len(set(train_drop) | set(val_drop))
        if dropped:
            self.evaluator.train = self.evaluator.train.copy()
            self.evaluator.val = self.evaluator.val.copy()
            self._drop_cache_keys_with_features(set(train_drop) | set(val_drop))
        return dropped

    def _feature_quality(self, name: str) -> dict[str, object]:
        values = pd.to_numeric(self.evaluator.train[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
        finite = values.dropna()
        if finite.empty:
            return {
                "finite_count": 0,
                "std": None,
                "dominant_share": 1.0,
                "constant": True,
                "low_variance": True,
            }
        std = float(finite.std(ddof=0))
        counts = finite.value_counts(normalize=True, dropna=False)
        dominant_share = float(counts.iloc[0]) if len(counts) else 1.0
        constant = std <= self.constant_std_threshold or finite.nunique(dropna=False) <= 1
        low_variance = bool(constant or dominant_share >= self.low_variance_dominance_threshold)
        return {
            "finite_count": int(len(finite)),
            "std": std,
            "dominant_share": dominant_share,
            "constant": bool(constant),
            "low_variance": low_variance,
        }

    def _correlation_reference(self, features: Sequence[str]) -> dict[str, object]:
        available = [feature for feature in features if feature in self.evaluator.train.columns]
        if not available:
            return {"features": [], "matrix": np.empty((len(self.evaluator.train), 0), dtype=float)}
        matrix = self.evaluator.train.loc[:, available].to_numpy(dtype=float, copy=True)
        matrix[~np.isfinite(matrix)] = np.nan
        return {"features": available, "matrix": matrix}

    def _max_mutual_correlation(self, name: str, reference: dict[str, object]) -> dict[str, object]:
        features = list(reference.get("features", []))
        existing_matrix = np.asarray(reference.get("matrix"), dtype=float)
        if not features or existing_matrix.size == 0:
            return {
                "max_abs_corr": 0.0,
                "most_correlated_feature": None,
                "finite_pairs": 0,
                "high_correlation": False,
            }

        candidate = pd.to_numeric(self.evaluator.train[name], errors="coerce").to_numpy(dtype=float)
        candidate[~np.isfinite(candidate)] = np.nan
        candidate_matrix = candidate[:, None]
        valid = np.isfinite(candidate_matrix) & np.isfinite(existing_matrix)
        counts = valid.sum(axis=0)
        usable = counts >= 3
        if not bool(usable.any()):
            return {
                "max_abs_corr": 0.0,
                "most_correlated_feature": None,
                "finite_pairs": int(counts.max(initial=0)),
                "high_correlation": False,
            }

        cand_sum = np.nansum(np.where(valid, candidate_matrix, 0.0), axis=0)
        exist_sum = np.nansum(np.where(valid, existing_matrix, 0.0), axis=0)
        cand_mean = np.divide(cand_sum, counts, out=np.zeros_like(cand_sum, dtype=float), where=counts > 0)
        exist_mean = np.divide(exist_sum, counts, out=np.zeros_like(exist_sum, dtype=float), where=counts > 0)
        cand_centered = np.where(valid, candidate_matrix - cand_mean, 0.0)
        exist_centered = np.where(valid, existing_matrix - exist_mean, 0.0)
        cand_ss = np.sum(cand_centered * cand_centered, axis=0)
        exist_ss = np.sum(exist_centered * exist_centered, axis=0)
        denom = np.sqrt(cand_ss * exist_ss)
        corr = np.divide(
            np.sum(cand_centered * exist_centered, axis=0),
            denom,
            out=np.zeros_like(denom, dtype=float),
            where=(denom > 0) & usable,
        )
        corr[(cand_ss <= self.constant_std_threshold) | (exist_ss <= self.constant_std_threshold) | ~usable] = 0.0
        abs_corr = np.abs(corr)
        best_idx = int(np.nanargmax(abs_corr))
        best_corr = float(abs_corr[best_idx])
        best_feature = features[best_idx] if best_corr > 0 else None
        return {
            "max_abs_corr": best_corr,
            "most_correlated_feature": best_feature,
            "finite_pairs": int(counts.max(initial=0)),
            "high_correlation": bool(best_feature is not None and best_corr >= self.max_mutual_correlation),
        }

    def _max_mutual_correlation_pandas(self, name: str) -> dict[str, object]:
        candidate = pd.to_numeric(self.evaluator.train[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
        best_feature: str | None = None
        best_corr = 0.0
        finite_pairs = 0
        for feature in self.zoo_features:
            if feature not in self.evaluator.train.columns:
                continue
            existing = pd.to_numeric(self.evaluator.train[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
            pair = pd.concat([candidate, existing], axis=1).dropna()
            finite_pairs = max(finite_pairs, int(len(pair)))
            if len(pair) < 3:
                continue
            cand_std = float(pair.iloc[:, 0].std(ddof=0))
            exist_std = float(pair.iloc[:, 1].std(ddof=0))
            if cand_std <= self.constant_std_threshold or exist_std <= self.constant_std_threshold:
                continue
            corr = pair.iloc[:, 0].corr(pair.iloc[:, 1])
            if pd.isna(corr):
                continue
            abs_corr = abs(float(corr))
            if abs_corr > best_corr:
                best_corr = abs_corr
                best_feature = feature
        return {
            "max_abs_corr": best_corr,
            "most_correlated_feature": best_feature,
            "finite_pairs": finite_pairs,
            "high_correlation": bool(best_feature is not None and best_corr >= self.max_mutual_correlation),
        }

    def _target_association(self, name: str) -> dict[str, object]:
        """Cheap univariate relevance score used before expensive zoo loss fitting."""
        x = pd.to_numeric(self.evaluator.train[name], errors="coerce").to_numpy(dtype=float)
        if not hasattr(self.evaluator, "task") and hasattr(self.evaluator, "label_cols"):
            label_cols = list(self.evaluator.label_cols)
            if not label_cols:
                return {"score": 0.0, "method": "max_abs_pearson_multilabel", "finite_pairs": 0}
            y_matrix = self.evaluator.train[label_cols].to_numpy(dtype=float)
            valid = np.isfinite(x) & np.isfinite(y_matrix).all(axis=1)
            if int(valid.sum()) < 3:
                return {"score": 0.0, "method": "max_abs_pearson_multilabel", "finite_pairs": int(valid.sum())}

            x_valid = x[valid]
            x_std = float(np.std(x_valid))
            if x_std <= self.constant_std_threshold:
                return {"score": 0.0, "method": "max_abs_pearson_multilabel", "finite_pairs": int(valid.sum())}

            x_centered = x_valid - float(np.mean(x_valid))
            y_valid = y_matrix[valid]
            y_centered = y_valid - np.mean(y_valid, axis=0)
            x_ss = float(np.sum(x_centered * x_centered))
            y_ss = np.sum(y_centered * y_centered, axis=0)
            denom = np.sqrt(x_ss * y_ss)
            corr = np.divide(
                x_centered @ y_centered,
                denom,
                out=np.zeros_like(denom, dtype=float),
                where=denom > self.constant_std_threshold,
            )
            abs_corr = np.abs(corr)
            best_idx = int(np.nanargmax(abs_corr)) if abs_corr.size else 0
            score = float(abs_corr[best_idx]) if abs_corr.size else 0.0
            return {
                "score": score,
                "method": "max_abs_pearson_multilabel",
                "finite_pairs": int(valid.sum()),
                "label": label_cols[best_idx] if abs_corr.size and score > 0 else None,
            }

        y = self.evaluator.train[self.evaluator.task.target_col].to_numpy(dtype=int)
        valid = np.isfinite(x) & np.isfinite(y)
        if int(valid.sum()) < 3:
            return {"score": 0.0, "method": "target_association", "finite_pairs": int(valid.sum())}

        x_valid = x[valid]
        y_valid = y[valid]
        x_std = float(np.std(x_valid))
        if x_std <= self.constant_std_threshold:
            return {"score": 0.0, "method": "target_association", "finite_pairs": int(valid.sum())}

        classes = np.array(sorted(np.unique(y_valid)))
        if len(classes) == 2:
            y_binary = (y_valid == classes[-1]).astype(float)
            y_std = float(np.std(y_binary))
            if y_std <= self.constant_std_threshold:
                score = 0.0
            else:
                score = abs(float(np.corrcoef(x_valid, y_binary)[0, 1]))
            method = "abs_pearson_binary"
        else:
            x_mean = float(np.mean(x_valid))
            total_ss = float(np.sum((x_valid - x_mean) ** 2))
            if total_ss <= self.constant_std_threshold:
                score = 0.0
            else:
                between_ss = 0.0
                for klass in classes:
                    group = x_valid[y_valid == klass]
                    if len(group) == 0:
                        continue
                    between_ss += float(len(group) * (float(np.mean(group)) - x_mean) ** 2)
                score = math.sqrt(max(0.0, min(1.0, between_ss / total_ss)))
            method = "correlation_ratio_multiclass"

        if not math.isfinite(score):
            score = 0.0
        return {
            "score": float(score),
            "method": method,
            "finite_pairs": int(valid.sum()),
        }

    def _residual_reference(self, features: Sequence[str]) -> dict[str, object]:
        if not self.residual_aware_reward:
            return {"enabled": False, "matrix": np.empty((0, 0), dtype=float)}
        prob = self.evaluator.predict_proba(features, split="val")
        y = self.evaluator.val[self.evaluator.task.target_col].to_numpy(dtype=int)
        class_to_idx = {klass: idx for idx, klass in enumerate(self.evaluator.task.classes)}
        if len(self.evaluator.task.classes) == 2:
            positive_class = self.evaluator.task.classes[-1]
            target = (y == positive_class).astype(float)
            residual = target - prob[:, class_to_idx[positive_class]]
            matrix = residual[:, None]
        else:
            one_hot = np.zeros_like(prob, dtype=float)
            for row_idx, value in enumerate(y):
                class_idx = class_to_idx.get(int(value))
                if class_idx is not None:
                    one_hot[row_idx, class_idx] = 1.0
            matrix = one_hot - prob
        return {"enabled": True, "matrix": matrix}

    def _residual_alignment(self, name: str, reference: dict[str, object]) -> dict[str, object]:
        if not bool(reference.get("enabled")):
            return {
                "score": 0.0,
                "signed_corr": 0.0,
                "class_index": None,
                "finite_pairs": 0,
            }
        residual_matrix = np.asarray(reference.get("matrix"), dtype=float)
        if residual_matrix.size == 0:
            return {
                "score": 0.0,
                "signed_corr": 0.0,
                "class_index": None,
                "finite_pairs": 0,
            }
        candidate = pd.to_numeric(self.evaluator.val[name], errors="coerce").to_numpy(dtype=float)
        candidate[~np.isfinite(candidate)] = np.nan
        candidate_matrix = candidate[:, None]
        valid = np.isfinite(candidate_matrix) & np.isfinite(residual_matrix)
        counts = valid.sum(axis=0)
        usable = counts >= 3
        if not bool(usable.any()):
            return {
                "score": 0.0,
                "signed_corr": 0.0,
                "class_index": None,
                "finite_pairs": int(counts.max(initial=0)),
            }

        cand_sum = np.nansum(np.where(valid, candidate_matrix, 0.0), axis=0)
        resid_sum = np.nansum(np.where(valid, residual_matrix, 0.0), axis=0)
        cand_mean = np.divide(cand_sum, counts, out=np.zeros_like(cand_sum, dtype=float), where=counts > 0)
        resid_mean = np.divide(resid_sum, counts, out=np.zeros_like(resid_sum, dtype=float), where=counts > 0)
        cand_centered = np.where(valid, candidate_matrix - cand_mean, 0.0)
        resid_centered = np.where(valid, residual_matrix - resid_mean, 0.0)
        cand_ss = np.sum(cand_centered * cand_centered, axis=0)
        resid_ss = np.sum(resid_centered * resid_centered, axis=0)
        denom = np.sqrt(cand_ss * resid_ss)
        corr = np.divide(
            np.sum(cand_centered * resid_centered, axis=0),
            denom,
            out=np.zeros_like(denom, dtype=float),
            where=(denom > 0) & usable,
        )
        corr[(cand_ss <= self.constant_std_threshold) | (resid_ss <= self.constant_std_threshold) | ~usable] = 0.0
        abs_corr = np.abs(corr)
        best_idx = int(np.nanargmax(abs_corr))
        best_corr = float(abs_corr[best_idx])
        signed_corr = float(corr[best_idx]) if best_corr > 0 else 0.0
        class_value = None
        if residual_matrix.shape[1] > 1 and best_corr > 0:
            class_value = self.evaluator.task.classes[best_idx]
        return {
            "score": best_corr,
            "signed_corr": signed_corr,
            "class_index": class_value,
            "finite_pairs": int(counts.max(initial=0)),
        }

    def _residual_reward_delta(
        self,
        residual: dict[str, object],
        mutual_correlation: dict[str, object] | None,
    ) -> float:
        if not self.residual_aware_reward:
            return 0.0
        residual_score = float((residual or {}).get("score", 0.0) or 0.0)
        max_corr = float((mutual_correlation or {}).get("max_abs_corr", 0.0) or 0.0)
        return self.residual_reward_scale * residual_score - self.residual_corr_penalty_scale * max_corr

    def _candidate_selection_score(self, record: dict[str, object]) -> float:
        prescreen_score = float((record.get("prescreen") or {}).get("score", 0.0) or 0.0)
        return prescreen_score + self._residual_reward_delta(
            record.get("residual_alignment") or {},
            record.get("mutual_correlation") or {},
        )

    def _formula_output_penalty(self, completion: str) -> tuple[float, dict[str, object]]:
        if self.formula_output_format != "xml":
            return 0.0, {}
        text = str(completion).strip()
        matches = list(re.finditer(r"<formula>\s*(.*?)\s*</formula>", text, flags=re.IGNORECASE | re.DOTALL))
        penalty = 0.0
        info: dict[str, object] = {
            "tag_count": len(matches),
            "has_extra_text": False,
            "too_long": False,
            "char_count": len(text),
        }
        if not matches:
            penalty += self.formula_missing_tag_penalty
            info["missing_tag"] = True
        else:
            first = matches[0]
            before = text[: first.start()].strip()
            after = text[first.end() :].strip()
            has_extra_text = bool(before or after)
            info["missing_tag"] = False
            info["has_extra_text"] = has_extra_text
            if has_extra_text:
                penalty += self.formula_extra_text_penalty
            if len(matches) > 1:
                penalty += self.formula_multiple_tag_penalty * float(len(matches) - 1)
        if self.formula_long_output_chars > 0 and len(text) > self.formula_long_output_chars:
            penalty += self.formula_long_output_penalty
            info["too_long"] = True
        info["penalty"] = penalty
        return penalty, info

    def __call__(self, completions: List[str], **_: object) -> List[float]:
        call_start = time.perf_counter()
        timings = {
            "base_loss": 0.0,
            "corr_ref": 0.0,
            "parse_family": 0.0,
            "materialize": 0.0,
            "quality": 0.0,
            "corr": 0.0,
            "prescreen": 0.0,
            "residual": 0.0,
            "loss_fit": 0.0,
            "zoo_update": 0.0,
            "io": 0.0,
        }
        t0 = time.perf_counter()
        base_features = self.zoo_features
        base_cache_key = tuple(sorted(dict.fromkeys(base_features)))
        base_cache_hit = base_cache_key in self.evaluator.cache
        base_loss = self.evaluator.loss(base_features)
        timings["base_loss"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        correlation_reference = self._correlation_reference(base_features)
        timings["corr_ref"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        residual_reference = self._residual_reference(base_features)
        timings["residual"] += time.perf_counter() - t0
        known_formulas = {str(item["formula"]) for item in self.formulas}
        batch_seen: set[str] = set()
        records: list[dict[str, object]] = []
        best_record: dict[str, object] | None = None

        for completion in completions:
            format_penalty, format_info = self._formula_output_penalty(completion)
            record: dict[str, object] = {
                "step": self.step,
                "completion": completion.strip(),
                "zoo_before": base_features,
                "base_loss": base_loss,
                "format": format_info,
                "format_penalty": format_penalty,
            }
            try:
                t0 = time.perf_counter()
                parsed = self.formula_parser.parse(completion)
                family_stats = self._family_stats(parsed.text)
                timings["parse_family"] += time.perf_counter() - t0
                duplicate = parsed.text in known_formulas
                batch_duplicate = parsed.text in batch_seen
                batch_seen.add(parsed.text)
                name = self._name_formula(parsed.text)
                mutual_correlation: dict[str, object] = {}
                quality: dict[str, object] = {}
                prescreen: dict[str, object] = {}
                residual_alignment: dict[str, object] = {}
                hard_reject_reason: str | None = None
                if duplicate:
                    hard_reject_reason = "duplicate"
                elif batch_duplicate:
                    hard_reject_reason = "batch_duplicate"
                else:
                    t0 = time.perf_counter()
                    self._materialize(name, parsed.text)
                    timings["materialize"] += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    quality = self._feature_quality(name)
                    timings["quality"] += time.perf_counter() - t0
                    if bool(quality["constant"]):
                        hard_reject_reason = "constant"
                    elif bool(quality["low_variance"]):
                        hard_reject_reason = "low_variance"
                    else:
                        t0 = time.perf_counter()
                        mutual_correlation = self._max_mutual_correlation(name, correlation_reference)
                        timings["corr"] += time.perf_counter() - t0
                        if bool(mutual_correlation["high_correlation"]):
                            hard_reject_reason = "high_correlation"
                        else:
                            t0 = time.perf_counter()
                            prescreen = self._target_association(name)
                            timings["prescreen"] += time.perf_counter() - t0
                            t0 = time.perf_counter()
                            residual_alignment = self._residual_alignment(name, residual_reference)
                            timings["residual"] += time.perf_counter() - t0

                penalty_by_reason = {
                    "duplicate": self.duplicate_penalty,
                    "batch_duplicate": self.batch_duplicate_penalty,
                    "constant": self.constant_penalty,
                    "low_variance": self.low_variance_penalty,
                    "high_correlation": self.mutual_correlation_penalty,
                }
                selection_score = float(prescreen.get("score", 0.0)) + self._residual_reward_delta(
                    residual_alignment,
                    mutual_correlation,
                )
                eligible_for_full_fit = hard_reject_reason is None and selection_score >= self.prescreen_min_score
                reward = -float(penalty_by_reason.get(hard_reject_reason, 0.0)) if hard_reject_reason else None
                if reward is not None:
                    reward -= format_penalty
                raw_improvement = 0.0
                proposed_loss = base_loss
                family_shaping: dict[str, object] = {}

                record.update(
                    {
                        "formula": parsed.text,
                        "name": name,
                        "variables": list(parsed.variables),
                        "complexity": parsed.complexity,
                        "duplicate": duplicate,
                        "batch_duplicate": batch_duplicate,
                        "invalid": False,
                        "feature_quality": quality,
                        "mutual_correlation": mutual_correlation if not duplicate and not batch_duplicate else {},
                        "family": family_stats,
                        "family_shaping": family_shaping,
                        "prescreen": prescreen,
                        "residual_alignment": residual_alignment,
                        "selection_score": selection_score,
                        "hard_reject_reason": hard_reject_reason,
                        "full_fit": False,
                        "eligible_for_full_fit": eligible_for_full_fit,
                        "proposed_loss": proposed_loss,
                        "raw_improvement": raw_improvement,
                        "reward": reward,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - reward should convert parser/model errors to signal.
                reward = -self.invalid_penalty - format_penalty
                record.update(
                    {
                        "formula": None,
                        "invalid": True,
                        "error": str(exc),
                        "proposed_loss": base_loss,
                        "raw_improvement": 0.0,
                        "reward": reward,
                    }
                )
            records.append(record)

        eligible_records = [record for record in records if bool(record.get("eligible_for_full_fit"))]
        full_fit_limit = len(eligible_records) if self.full_fit_top_k <= 0 else min(self.full_fit_top_k, len(eligible_records))
        full_fit_ids = {
            id(record)
            for record in sorted(
                eligible_records,
                key=self._candidate_selection_score,
                reverse=True,
            )[:full_fit_limit]
        }
        family_attempts: list[tuple[dict[str, object], str, float]] = []

        for record in records:
            if record.get("invalid"):
                continue
            if record.get("formula") is None:
                continue
            if not bool(record.get("eligible_for_full_fit")):
                if record.get("reward") is None:
                    prescreen_score = float((record.get("prescreen") or {}).get("score", 0.0))
                    record["reward"] = (
                        self.prescreen_reward_scale * prescreen_score
                        + self._residual_reward_delta(
                            record.get("residual_alignment") or {},
                            record.get("mutual_correlation") or {},
                        )
                        - self.complexity_penalty * int(record.get("complexity", 0))
                        - float(record.get("format_penalty", 0.0) or 0.0)
                    )
                    record["prescreened_out"] = True
                family_attempts.append((record["family"], str(record["formula"]), 0.0))
                continue

            parsed_complexity = int(record.get("complexity", 0))
            if id(record) not in full_fit_ids:
                prescreen_score = float((record.get("prescreen") or {}).get("score", 0.0))
                reward = (
                    self.prescreen_reward_scale * prescreen_score
                    + self._residual_reward_delta(
                        record.get("residual_alignment") or {},
                        record.get("mutual_correlation") or {},
                    )
                    - self.complexity_penalty * parsed_complexity
                    - float(record.get("format_penalty", 0.0) or 0.0)
                )
                record["reward"] = reward
                record["prescreened_out"] = True
                family_attempts.append((record["family"], str(record["formula"]), 0.0))
                continue

            t0 = time.perf_counter()
            proposed_loss = self.evaluator.loss(base_features + [str(record["name"])])
            timings["loss_fit"] += time.perf_counter() - t0
            raw_improvement = base_loss - proposed_loss
            family_shaping = self._family_shaping(record["family"], raw_improvement)
            reward = (
                raw_improvement
                - self.complexity_penalty * parsed_complexity
                + float(family_shaping.get("family_reward_delta", 0.0))
                + self._residual_reward_delta(
                    record.get("residual_alignment") or {},
                    record.get("mutual_correlation") or {},
                )
                - float(record.get("format_penalty", 0.0) or 0.0)
            )
            record.update(
                {
                    "full_fit": True,
                    "prescreened_out": False,
                    "family_shaping": family_shaping,
                    "proposed_loss": proposed_loss,
                    "raw_improvement": raw_improvement,
                    "reward": reward,
                }
            )
            family_attempts.append((record["family"], str(record["formula"]), raw_improvement))
            if best_record is None or raw_improvement > float(best_record["raw_improvement"]):
                best_record = record

        rewards = [float(record.get("reward", -self.invalid_penalty)) for record in records]

        if self.zoo_update and best_record is not None:
            t0 = time.perf_counter()
            candidate_item = {
                "name": best_record["name"],
                "formula": best_record["formula"],
                "variables": best_record["variables"],
                "complexity": best_record["complexity"],
                "improvement_at_add": best_record["raw_improvement"],
                "max_mutual_correlation_at_add": (best_record.get("mutual_correlation") or {}).get("max_abs_corr"),
                "most_correlated_feature_at_add": (best_record.get("mutual_correlation") or {}).get(
                    "most_correlated_feature"
                ),
                "residual_alignment_at_add": (best_record.get("residual_alignment") or {}).get("score"),
                "residual_signed_corr_at_add": (best_record.get("residual_alignment") or {}).get("signed_corr"),
                "residual_class_at_add": (best_record.get("residual_alignment") or {}).get("class_index"),
                "family_hash": (best_record.get("family") or {}).get("family_hash"),
                "family_canonical": (best_record.get("family") or {}).get("family_canonical"),
            }
            raw_improvement = float(best_record["raw_improvement"])
            update_event: dict[str, object] | None = None
            saved_loss: float | None = None
            if len(self.formulas) < self.max_zoo_size and raw_improvement >= self.min_zoo_improvement:
                self.formulas.append(candidate_item)
                saved_loss = float(best_record["proposed_loss"])
                update_event = {
                    "step": self.step,
                    "event": "zoo_add",
                    "name": best_record["name"],
                    "formula": best_record["formula"],
                    "improvement": best_record["raw_improvement"],
                    "new_loss": saved_loss,
                }
            elif (
                self.zoo_update_policy == "replace_when_full"
                and len(self.formulas) >= self.max_zoo_size
                and raw_improvement >= self.replacement_eval_min_improvement
            ):
                replacement_items, dropped_item, replacement_loss = self._replacement_subset(
                    [*self.formulas, candidate_item], base_loss
                )
                replacement_improvement = base_loss - replacement_loss
                if replacement_improvement >= self.min_zoo_improvement:
                    self.formulas = replacement_items
                    update_event = {
                        "step": self.step,
                        "event": "zoo_replace",
                        "name": best_record["name"],
                        "formula": best_record["formula"],
                        "dropped_name": dropped_item.get("name"),
                        "dropped_formula": dropped_item.get("formula"),
                        "replacement_strategy": self.zoo_replacement_strategy,
                        "candidate_improvement": best_record["raw_improvement"],
                        "replacement_improvement": replacement_improvement,
                        "new_loss": replacement_loss,
                    }

            if update_event is not None:
                self.last_zoo_update_step = self.step
                records.append(update_event)
                self._save_zoo(loss=saved_loss if saved_loss is not None else update_event.get("new_loss"))
            timings["zoo_update"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        if family_attempts:
            for family_stats, formula, raw_improvement in family_attempts:
                self._record_family_attempt(family_stats, formula, float(raw_improvement))
            self._save_family_archive()

        if self.step % self.cleanup_temp_columns_every == 0:
            dropped_columns = self._drop_unused_formula_columns()
        else:
            dropped_columns = 0
        self._append_history(records)
        timings["io"] += time.perf_counter() - t0
        debug = [
            (
                record.get("formula"),
                round(float(record.get("raw_improvement", 0.0)), 5),
                round(float(record.get("reward", 0.0)), 5),
                record.get("batch_duplicate", False),
                (record.get("feature_quality") or {}).get("dominant_share"),
                (record.get("mutual_correlation") or {}).get("max_abs_corr"),
                (record.get("prescreen") or {}).get("score"),
                (record.get("residual_alignment") or {}).get("score"),
                record.get("selection_score"),
                round(float(record.get("format_penalty", 0.0) or 0.0), 5),
                record.get("full_fit", False),
                (record.get("family") or {}).get("attempt_count_before"),
                (record.get("family_shaping") or {}).get("family_reward_delta"),
                record.get("error"),
            )
            for record in records
            if "completion" in record
        ]
        candidate_records = [record for record in records if "completion" in record]
        valid_records = [record for record in candidate_records if not record.get("invalid")]
        unique_formulas = {record.get("formula") for record in valid_records if record.get("formula") is not None}
        batch_duplicate_count = sum(bool(record.get("batch_duplicate")) for record in valid_records)
        low_variance_count = sum(bool((record.get("feature_quality") or {}).get("low_variance")) for record in valid_records)
        constant_count = sum(bool((record.get("feature_quality") or {}).get("constant")) for record in valid_records)
        high_corr_count = sum(bool((record.get("mutual_correlation") or {}).get("high_correlation")) for record in valid_records)
        full_fit_count = sum(bool(record.get("full_fit")) for record in valid_records)
        prescreened_out_count = sum(bool(record.get("prescreened_out")) for record in valid_records)
        format_penalty_count = sum(float(record.get("format_penalty", 0.0) or 0.0) > 0 for record in candidate_records)
        format_missing_tag_count = sum(bool((record.get("format") or {}).get("missing_tag")) for record in candidate_records)
        format_extra_text_count = sum(bool((record.get("format") or {}).get("has_extra_text")) for record in candidate_records)
        format_too_long_count = sum(bool((record.get("format") or {}).get("too_long")) for record in candidate_records)
        family_new_count = sum(bool((record.get("family_shaping") or {}).get("new_family")) for record in valid_records)
        family_opt_count = sum(bool((record.get("family_shaping") or {}).get("optimized_family")) for record in valid_records)
        family_repeat_count = sum(
            bool((record.get("family_shaping") or {}).get("overused_weak_repeat")) for record in valid_records
        )
        family_zoo_repeat_count = sum(
            bool((record.get("family_shaping") or {}).get("weak_zoo_repeat")) for record in valid_records
        )
        residual_scores = [
            float((record.get("residual_alignment") or {}).get("score", 0.0) or 0.0)
            for record in valid_records
        ]
        residual_mean = float(np.mean(residual_scores)) if residual_scores else 0.0
        residual_max = float(np.max(residual_scores)) if residual_scores else 0.0
        reward_std = float(np.std(rewards)) if rewards else 0.0
        total_time = time.perf_counter() - call_start
        print(
            f"[reward] base_loss={base_loss:.5f} zoo={base_features} "
            f"valid={len(valid_records)}/{len(candidate_records)} unique={len(unique_formulas)} "
            f"batch_dup={batch_duplicate_count} low_var={low_variance_count} constant={constant_count} "
            f"high_corr={high_corr_count} family_new={family_new_count} family_opt={family_opt_count} "
            f"family_repeat={family_repeat_count} family_zoo_repeat={family_zoo_repeat_count} "
            f"full_fit={full_fit_count}/{len(eligible_records)} prescreened_out={prescreened_out_count} "
            f"format_penalty={format_penalty_count}/{len(candidate_records)} "
            f"format_missing_tag={format_missing_tag_count} format_extra_text={format_extra_text_count} "
            f"format_too_long={format_too_long_count} "
            f"residual_mean={residual_mean:.4g} residual_max={residual_max:.4g} "
            f"reward_std={reward_std:.6g} base_cache_hit={base_cache_hit} dropped_cols={dropped_columns} "
            f"timing_total={total_time:.3f}s "
            f"timing_base={timings['base_loss']:.3f}s timing_corr_ref={timings['corr_ref']:.3f}s "
            f"timing_materialize={timings['materialize']:.3f}s timing_quality={timings['quality']:.3f}s "
            f"timing_corr={timings['corr']:.3f}s timing_prescreen={timings['prescreen']:.3f}s "
            f"timing_residual={timings['residual']:.3f}s "
            f"timing_loss_fit={timings['loss_fit']:.3f}s "
            f"timing_update={timings['zoo_update']:.3f}s timing_io={timings['io']:.3f}s {debug}",
            flush=True,
        )
        self.step += 1
        return rewards


def numeric_feature_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    blocked = {"patient_id", "visit_id", "split", target_col, "los", "long_los", "mortality", "readmission"}
    return [column for column in df.columns if column not in blocked and pd.api.types.is_numeric_dtype(df[column])]


def select_variables(args: argparse.Namespace, df: pd.DataFrame, train: pd.DataFrame) -> list[str]:
    if args.variable_source == "default":
        variables = [feature for feature in DEFAULT_VARIABLES if feature in df.columns]
    else:
        variables = numeric_feature_columns(df, args.target_col)
        variances = train[variables].replace([np.inf, -np.inf], np.nan).var(numeric_only=True).sort_values(ascending=False)
        variables = [feature for feature in variances.index if float(variances[feature]) > 0]
    if args.variable_limit > 0:
        variables = variables[: args.variable_limit]
    if not variables:
        raise ValueError("No variables are available for formula generation.")
    return variables


def load_variable_descriptions(feature_map_path: str | None, variables: Sequence[str], max_chars: int) -> dict[str, str]:
    if not feature_map_path:
        return {}
    path = Path(feature_map_path)
    if not path.exists():
        raise FileNotFoundError(f"feature map not found: {path}")
    payload = json.loads(path.read_text())
    features = payload.get("features", {})
    if not isinstance(features, dict):
        return {}
    allowed = {str(variable) for variable in variables}
    descriptions: dict[str, str] = {}
    for key, item in features.items():
        if not isinstance(item, dict):
            continue
        names = [
            str(key),
            str(item.get("column") or ""),
            str(item.get("semantic_column") or ""),
            str(item.get("original_column") or ""),
        ]
        target_names = [name for name in names if name in allowed]
        if not target_names:
            continue
        text = item.get("description") or item.get("token") or ""
        text = re.sub(r"\s+", " ", str(text)).strip()
        if not text:
            continue
        if len(text) > max_chars:
            text = text[: max(0, max_chars - 1)].rstrip() + "..."
        for name in target_names:
            descriptions[name] = text
    return descriptions


def build_variable_aliases(variables: Sequence[str], prefix: str = "v") -> dict[str, str]:
    safe_prefix = re.sub(r"\W+", "", str(prefix)).strip("_") or "v"
    if not re.match(r"^[A-Za-z_]", safe_prefix):
        safe_prefix = "v" + safe_prefix
    width = max(3, len(str(len(variables))))
    reserved = {str(variable) for variable in variables}
    reserved.update(ALLOWED_FUNCTIONS)
    aliases: dict[str, str] = {}
    used: set[str] = set()
    for idx, variable in enumerate(variables, start=1):
        alias = f"{safe_prefix}{idx:0{width}d}"
        while alias in reserved or alias in used:
            alias = f"{safe_prefix}_{idx:0{width}d}_{len(used)}"
        aliases[str(variable)] = alias
        used.add(alias)
    return aliases


def compute_variable_task_scores(train: pd.DataFrame, target_col: str, variables: Sequence[str]) -> dict[str, float]:
    """Lightweight supervised column score used only for prompt visibility sampling."""
    y_raw = train[target_col]
    y_codes, _ = pd.factorize(y_raw, sort=True)
    y = np.asarray(y_codes, dtype=int)
    valid_y = y >= 0
    scores: dict[str, float] = {}

    for rank, variable in enumerate(variables):
        values = pd.to_numeric(train[variable], errors="coerce").replace([np.inf, -np.inf], np.nan)
        x = values.to_numpy(dtype=float)
        mask = np.isfinite(x) & valid_y
        if int(mask.sum()) < 10:
            scores[str(variable)] = 0.0
            continue

        x_valid = x[mask]
        y_valid = y[mask]
        total_var = float(np.var(x_valid))
        if total_var <= 1e-12:
            scores[str(variable)] = 0.0
            continue

        overall_mean = float(np.mean(x_valid))
        between = 0.0
        for cls in np.unique(y_valid):
            cls_values = x_valid[y_valid == cls]
            if len(cls_values) == 0:
                continue
            diff = float(np.mean(cls_values)) - overall_mean
            between += (len(cls_values) / len(x_valid)) * diff * diff
        eta2 = max(0.0, between / (total_var + 1e-12))

        # Keep a tiny rank prior so variance-ranked columns remain sampleable when scores tie at zero.
        scores[str(variable)] = eta2 + 1e-6 / float(rank + 1)

    max_score = max(scores.values(), default=0.0)
    if max_score <= 0.0:
        return {str(variable): 1.0 / float(rank + 1) for rank, variable in enumerate(variables)}
    return {name: float(value) / max_score for name, value in scores.items()}


def compute_variable_positive_scores(train: pd.DataFrame, target_col: str, variables: Sequence[str]) -> dict[str, float]:
    """Score columns by enrichment in the positive or rare target side.

    This is intentionally different from the global task score: it favors
    variables that cover hard/rare positive cases instead of broad disease
    burden proxies that can improve loss while leaving binary recall at zero.
    """
    y_raw = pd.Series(train[target_col])
    y_codes, classes = pd.factorize(y_raw, sort=True)
    y = np.asarray(y_codes, dtype=int)
    valid_y = y >= 0
    class_values, class_counts = np.unique(y[valid_y], return_counts=True)
    if len(class_values) <= 1:
        return {str(variable): 0.0 for variable in variables}

    if len(class_values) == 2:
        target_classes = [int(class_values[-1])]
    else:
        # For multiclass tasks, use the rarest half as one-vs-rest positive sides.
        order = [int(cls) for cls, _ in sorted(zip(class_values, class_counts), key=lambda item: item[1])]
        target_classes = order[: max(1, len(order) // 2)]

    scores: dict[str, float] = {}
    for rank, variable in enumerate(variables):
        values = pd.to_numeric(train[variable], errors="coerce").replace([np.inf, -np.inf], np.nan)
        x = values.to_numpy(dtype=float)
        finite = np.isfinite(x) & valid_y
        if int(finite.sum()) < 10:
            scores[str(variable)] = 0.0
            continue

        variable_score = 0.0
        for cls in target_classes:
            pos = finite & (y == cls)
            neg = finite & (y != cls)
            pos_count = int(pos.sum())
            neg_count = int(neg.sum())
            if pos_count < 2 or neg_count < 2:
                continue

            x_pos = x[pos]
            x_neg = x[neg]
            pooled_std = float(np.nanstd(x[finite]))
            direction = max(0.0, (float(np.nanmean(x_pos)) - float(np.nanmean(x_neg))) / (pooled_std + 1e-12))

            present = finite & (np.abs(x) > 1e-12)
            a = float(np.sum(present & (y == cls))) + 0.5
            b = float(np.sum(present & (y != cls))) + 0.5
            c = float(np.sum((~present) & finite & (y == cls))) + 0.5
            d = float(np.sum((~present) & finite & (y != cls))) + 0.5
            log_or = max(0.0, math.log((a * d) / (b * c)))
            pos_coverage = float((a - 0.5) / max(1.0, float(pos_count)))
            precision_lift = max(0.0, (a / (a + b)) / (pos_count / max(1.0, float(pos_count + neg_count))) - 1.0)

            class_score = 0.45 * direction + 0.35 * log_or * math.sqrt(pos_coverage) + 0.20 * precision_lift
            variable_score = max(variable_score, class_score)

        # Keep a tiny rank prior so every variable is sampleable if all scores tie.
        scores[str(variable)] = variable_score + 1e-8 / float(rank + 1)

    max_score = max(scores.values(), default=0.0)
    if max_score <= 0.0:
        return {str(variable): 1.0 / float(rank + 1) for rank, variable in enumerate(variables)}
    return {name: float(value) / max_score for name, value in scores.items()}


def compute_variable_prevalence(train: pd.DataFrame, variables: Sequence[str]) -> dict[str, float]:
    """Nonzero prevalence used to keep prompt variables distributionally diverse."""
    prevalence: dict[str, float] = {}
    for variable in variables:
        values = pd.to_numeric(train[variable], errors="coerce").replace([np.inf, -np.inf], np.nan)
        finite = values.notna()
        denom = int(finite.sum())
        if denom <= 0:
            prevalence[str(variable)] = 0.0
            continue
        prevalence[str(variable)] = float((values[finite].abs() > 1e-12).mean())
    return prevalence


def stratified_subsample(frame: pd.DataFrame, target_col: str, size: int | None, seed: int) -> pd.DataFrame:
    if size is None or size <= 0 or size >= len(frame):
        return frame.copy()

    counts = frame[target_col].value_counts().sort_index()
    raw = counts / len(frame) * size
    quotas = raw.astype(int)
    if size >= len(counts):
        quotas = quotas.mask(quotas == 0, 1)

    remaining = size - int(quotas.sum())
    if remaining > 0:
        remainders = (raw - np.floor(raw)).sort_values(ascending=False)
        for label in remainders.index:
            if remaining <= 0:
                break
            if quotas[label] < counts[label]:
                quotas[label] += 1
                remaining -= 1
    elif remaining < 0:
        for label in quotas.sort_values(ascending=False).index:
            if remaining == 0:
                break
            if quotas[label] > 1:
                quotas[label] -= 1
                remaining += 1

    parts = []
    for offset, (label, quota) in enumerate(quotas.items()):
        quota = int(min(quota, counts[label]))
        if quota <= 0:
            continue
        group = frame[frame[target_col] == label]
        parts.append(group.sample(n=quota, replace=False, random_state=seed + offset))
    if not parts:
        raise ValueError(f"reward subsample for {target_col!r} is empty")
    return pd.concat(parts, axis=0).sample(frac=1.0, random_state=seed).copy()


def build_prompt(
    variables: Sequence[str],
    task_description: str,
    current_formulas: Sequence[dict[str, object]],
    prompt_zoo_size: int = 12,
    compact_variables: bool = False,
    family_aware_prompt: bool = False,
    prompt_family_top_n: int = 3,
    prompt_family_min_count: int = 4,
    prompt_family_min_share: float = 0.20,
    variable_descriptions: dict[str, str] | None = None,
    variable_description_mode: str = "none",
    variable_description_max_chars: int = 120,
    prompt_variable_display: str = "raw",
    variable_aliases: dict[str, str] | None = None,
    formula_output_format: str = "raw",
) -> str:
    variable_aliases = variable_aliases or {}
    use_aliases = prompt_variable_display == "alias"
    formula_variables = [variable_aliases.get(str(variable), str(variable)) for variable in variables] if use_aliases else list(variables)
    examples = build_formula_examples(formula_variables, compact_variables)
    lines = [
        f"Generate one short clinical formula for predicting {task_description}.",
        "Use any allowed operator. Close every parenthesis.",
        "Prefer formulas that combine 2 to 4 variables.",
        "Avoid formulas that are almost always constant.",
        "Avoid simple presence checks such as gt(x_count, 0).",
        "Avoid repeating formulas already in the current formula zoo.",
        "Avoid formulas that are almost linear copies of current zoo formulas.",
        "Prefer ratios, interactions, normalized differences, thresholds, and nonlinear transforms.",
        "Allowed arithmetic: +, -, *, /.",
        "Allowed functions: " + ", ".join(sorted(ALLOWED_FUNCTIONS)) + ".",
    ]
    if formula_output_format == "xml":
        lines.extend(
            [
                "Return exactly one line in this format: <formula>FORMULA</formula>",
                "Do not write reasoning, explanations, Markdown, numbering, or extra text.",
                "Stop immediately after </formula>.",
            ]
        )
    else:
        lines.append("Return exactly one formula line. Do not explain.")
    if use_aliases:
        lines.extend(
            [
                "Variables are shown as short_alias = semantic_column_name.",
                "Use only the short aliases in the formula, not the semantic column names.",
            ]
        )
    if family_aware_prompt and current_formulas:
        lines.extend(
            build_family_prompt_lines(
                current_formulas,
                top_n=prompt_family_top_n,
                min_count=prompt_family_min_count,
                min_share=prompt_family_min_share,
            )
        )
    if current_formulas:
        lines.append(f"Current formula zoo, avoid repeating these recent {min(prompt_zoo_size, len(current_formulas))} formulas:")
        formula_aliases = {variable: alias for variable, alias in variable_aliases.items()} if use_aliases else {}
        for item in current_formulas[-prompt_zoo_size:]:
            lines.append(render_formula_with_aliases(str(item["formula"]), formula_aliases))
    else:
        lines.append("Current formula zoo: empty")
    if compact_variables:
        lines.extend(compact_variable_lines(variables))
    else:
        lines.append("Available variables:")
        lines.extend(
            variable_prompt_line(
                str(variable),
                variable_descriptions or {},
                variable_description_mode,
                variable_description_max_chars,
                prompt_variable_display,
                variable_aliases,
            )
            for variable in variables
        )
    lines.append("Examples:")
    if formula_output_format == "xml":
        lines.extend(f"<formula>{example}</formula>" for example in examples)
        lines.append("Output:")
    else:
        lines.extend(examples)
        lines.append("Formula:")
    return "\n".join(lines)


def variable_prompt_line(
    variable: str,
    descriptions: dict[str, str],
    mode: str,
    max_chars: int,
    display: str = "raw",
    aliases: dict[str, str] | None = None,
) -> str:
    alias = (aliases or {}).get(variable) if display == "alias" else None
    line = f"{alias} = {variable}" if alias else variable
    if mode != "inline":
        return line
    description = re.sub(r"\s+", " ", str(descriptions.get(variable, ""))).strip()
    if not description:
        return line
    if len(description) > max_chars:
        description = description[: max(0, max_chars - 1)].rstrip() + "..."
    return f"{line}  # {description}"


def build_family_prompt_lines(
    current_formulas: Sequence[dict[str, object]],
    top_n: int = 3,
    min_count: int = 4,
    min_share: float = 0.20,
) -> list[str]:
    if not current_formulas:
        return []
    counts: dict[str, list[dict[str, object]]] = {}
    for item in current_formulas:
        formula = str(item.get("formula") or "")
        family = readable_formula_family(formula)
        counts.setdefault(family, []).append(item)
    total = len(current_formulas)
    dominant = []
    for family, items in counts.items():
        share = len(items) / max(1, total)
        if len(items) >= max(1, int(min_count)) and share >= max(0.0, float(min_share)):
            best = max(items, key=lambda x: float(x.get("improvement_at_add", 0.0) or 0.0))
            dominant.append((len(items), share, family, str(best.get("formula") or "")))
    dominant.sort(reverse=True, key=lambda row: (row[0], row[1]))

    unique_count = len(counts)
    max_share = max((len(items) / max(1, total) for items in counts.values()), default=0.0)
    lines = [
        "Formula family coverage:",
        f"- current_zoo_size={total}, structural_family_count={unique_count}, largest_family_share={max_share:.2f}",
        "Generate a useful formula that is complementary to the current zoo.",
    ]
    if dominant:
        lines.append("Overused structures to avoid unless your formula is clearly complementary:")
        for count, share, family, example in dominant[: max(0, int(top_n))]:
            lines.append(f"- count={count}, share={share:.2f}, structure={family}")
            lines.append(f"  representative={example}")
    else:
        lines.append("No heavily overused structure yet; explore useful diverse formulas.")
    return lines


def readable_formula_family(formula: str) -> str:
    try:
        node = ast.parse(formula.strip(), mode="eval")
    except SyntaxError:
        return "invalid"
    return readable_family_node(node)


def readable_family_node(node: ast.AST) -> str:
    if isinstance(node, ast.Expression):
        return readable_family_node(node.body)
    if isinstance(node, ast.Call):
        func = node.func.id if isinstance(node.func, ast.Name) else "call"
        func = FUNCTION_FAMILY_ALIASES.get(func, func)
        args = ",".join(readable_family_node(arg) for arg in node.args)
        return f"{func}({args})"
    if isinstance(node, ast.Name):
        if node.id in FUNCTION_FAMILY_ALIASES:
            return FUNCTION_FAMILY_ALIASES[node.id]
        if node.id in ALLOWED_FUNCTIONS:
            return node.id
        return "VAR"
    if isinstance(node, ast.Constant):
        return "NUM" if isinstance(node.value, (int, float)) else "CONST"
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            return "neg(NUM)" if isinstance(node.operand, ast.Constant) else f"neg({readable_family_node(node.operand)})"
        if isinstance(node.op, ast.UAdd):
            return readable_family_node(node.operand)
        if isinstance(node.op, ast.Invert):
            return f"not({readable_family_node(node.operand)})"
    if isinstance(node, ast.BinOp):
        op_names = {
            ast.Add: "add",
            ast.Sub: "sub",
            ast.Mult: "mul",
            ast.Div: "div",
            ast.BitAnd: "and",
            ast.BitOr: "or",
        }
        op = op_names.get(type(node.op), type(node.op).__name__.lower())
        return f"{op}({readable_family_node(node.left)},{readable_family_node(node.right)})"
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        op_names = {
            ast.Gt: "gt",
            ast.GtE: "ge",
            ast.Lt: "lt",
            ast.LtE: "le",
            ast.Eq: "eq",
            ast.NotEq: "ne",
        }
        op = op_names.get(type(node.ops[0]), type(node.ops[0]).__name__.lower())
        return f"{op}({readable_family_node(node.left)},{readable_family_node(node.comparators[0])})"
    return type(node).__name__


def build_formula_examples(variables: Sequence[str], compact_variables: bool) -> list[str]:
    if not compact_variables:
        visible = [str(variable) for variable in variables]
        code_like = [
            variable
            for variable in visible
            if "_code_" in variable
            or variable.startswith(("dx_", "exam_", "drug_", "proc_", "phys_"))
        ]
        source = code_like or visible
        if len(source) >= 3:
            return [
                f"sum2({source[0]}, {source[1]})",
                f"ratio({source[0]}, add({source[1]}, 1))",
                f"ifelse(gt({source[0]}, 0), {source[1]}, 0)",
                f"mul(log1p_abs({source[0]}), log1p_abs({source[2]}))",
            ]
        if len(source) == 2:
            return [
                f"sum2({source[0]}, {source[1]})",
                f"ratio({source[0]}, add({source[1]}, 1))",
            ]
        if len(source) == 1:
            return [f"log1p_abs({source[0]})"]
        return [
            "div(lab_bun_labresult_mean, lab_creatinine_labresult_mean)",
            "excess(vp_heartrate_mean, 100)",
            "where(lt(va_noninvasivesystolic_min, 90), div(vp_heartrate_mean, va_noninvasivesystolic_min), 0)",
            "mul(log1p_abs(lab_lactate_labresult_mean), div(vp_heartrate_mean, va_noninvasivesystolic_mean))",
        ]

    by_prefix: dict[str, list[str]] = {"conditions": [], "procedures": [], "drugs": []}
    pattern = re.compile(r"^(conditions|procedures|drugs)_code_(\d+)_count$")
    for variable in variables:
        match = pattern.match(str(variable))
        if match:
            by_prefix[match.group(1)].append(str(variable))

    examples: list[str] = []
    if len(by_prefix["drugs"]) >= 3:
        examples.append(f"sum3({by_prefix['drugs'][0]}, {by_prefix['drugs'][1]}, {by_prefix['drugs'][2]})")
    if by_prefix["conditions"] and by_prefix["procedures"]:
        examples.append(f"ifelse(gt({by_prefix['conditions'][0]}, 0), {by_prefix['procedures'][0]}, 0)")
    if by_prefix["drugs"] and by_prefix["conditions"]:
        examples.append(f"mul({by_prefix['drugs'][0]}, {by_prefix['conditions'][0]})")
    if by_prefix["procedures"] and by_prefix["drugs"]:
        examples.append(f"where(gt({by_prefix['procedures'][0]}, 0), {by_prefix['drugs'][0]}, 0)")
    return examples or ["sum2(conditions_count, drugs_count)", "ratio(procedures_count, conditions_count)"]


def compact_variable_lines(variables: Sequence[str]) -> list[str]:
    grouped_ids: dict[str, list[int]] = {"conditions": [], "procedures": [], "drugs": []}
    scalar_variables: list[str] = []
    pattern = re.compile(r"^(conditions|procedures|drugs)_code_(\d+)_count$")

    for variable in variables:
        match = pattern.match(str(variable))
        if match:
            grouped_ids[match.group(1)].append(int(match.group(2)))
        else:
            scalar_variables.append(str(variable))

    lines = [
        "Available variables are listed compactly. To use a code variable, write the full variable name exactly as:",
        "conditions_code_<id>_count, procedures_code_<id>_count, or drugs_code_<id>_count.",
        "Prefer formulas that include at least one concrete code variable, not only scalar count variables.",
    ]
    if scalar_variables:
        lines.append("Available scalar variables:")
        lines.extend(scalar_variables)

    for prefix in ("conditions", "procedures", "drugs"):
        ids = sorted(set(grouped_ids[prefix]))
        if not ids:
            continue
        lines.append(f"Available {prefix}_code_<id>_count ids:")
        lines.append(format_id_ranges(ids))
    return lines


def format_id_ranges(values: Sequence[int]) -> str:
    if not values:
        return ""
    ranges: list[str] = []
    start = int(values[0])
    previous = start
    for raw_value in values[1:]:
        value = int(raw_value)
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


@dataclass(frozen=True)
class PromptReplayState:
    formulas: Sequence[dict[str, object]]
    step: int
    last_zoo_update_step: int


def prompt_replay_state_from_formulas(formulas: Sequence[dict[str, object]]) -> PromptReplayState:
    return PromptReplayState(formulas=formulas, step=0, last_zoo_update_step=0)


def adaptive_replay_ratio(args: argparse.Namespace, state: PromptReplayState) -> float:
    if args.prompt_variable_sampling != "adaptive_replay_random":
        return 0.0
    if len(state.formulas) < max(1, int(args.adaptive_replay_min_zoo_size)):
        return 0.0
    plateau_steps = max(1, int(args.adaptive_replay_plateau_steps))
    check_steps = max(1, int(args.adaptive_replay_check_steps))
    steps_since_update = max(0, int(state.step) - int(state.last_zoo_update_step))
    if steps_since_update < plateau_steps:
        return 0.0
    levels = 1 + (steps_since_update - plateau_steps) // check_steps
    ratio = float(levels) * max(0.0, float(args.adaptive_replay_step_ratio))
    return min(max(0.0, float(args.adaptive_replay_max_ratio)), ratio)


def zoo_variable_weights(formulas: Sequence[dict[str, object]], allowed_variables: set[str]) -> tuple[list[str], np.ndarray]:
    ranked = sorted(
        formulas,
        key=lambda item: float(item.get("improvement_at_add", 0.0) or 0.0),
        reverse=True,
    )
    weights: dict[str, float] = {}
    for rank, item in enumerate(ranked):
        variables = item.get("variables", [])
        if not isinstance(variables, list):
            continue
        rank_weight = 1.0 / float(rank + 1)
        improvement = max(0.0, float(item.get("improvement_at_add", 0.0) or 0.0))
        weight = rank_weight + improvement
        for variable in variables:
            name = str(variable)
            if name in allowed_variables:
                weights[name] = weights.get(name, 0.0) + weight
    names = list(weights)
    values = np.array([weights[name] for name in names], dtype=float)
    if len(values) and float(values.sum()) <= 0.0:
        values = np.ones(len(values), dtype=float)
    return names, values


ANCHOR_VARIABLE_PRIORITY = (
    "procedures_count",
    "conditions_count",
    "drugs_count",
    "procedures_unique_count",
    "conditions_unique_count",
    "drugs_unique_count",
    "procedures_code_96_count",
    "procedures_code_132_count",
    "procedures_code_14_count",
    "procedures_code_15_count",
    "procedures_code_4_count",
    "procedures_code_3_count",
)


def variable_modality(variable: str) -> str:
    if variable.startswith("conditions_code_"):
        return "conditions"
    if variable.startswith("dx_"):
        return "conditions"
    if variable.startswith("procedures_code_"):
        return "procedures"
    if variable.startswith(("exam_", "phys_", "proc_")):
        return "procedures"
    if variable.startswith("drugs_code_"):
        return "drugs"
    if variable.startswith("drug_"):
        return "drugs"
    return "scalar"


def is_global_burden_variable(variable: str) -> bool:
    return variable_modality(variable) == "scalar" or variable in ANCHOR_VARIABLE_PRIORITY


def global_burden_count(variables: Sequence[str]) -> int:
    return sum(1 for variable in variables if is_global_burden_variable(str(variable)))


def filter_by_global_cap(candidates: Sequence[str], selected: Sequence[str], cap: int) -> list[str]:
    cap = int(cap)
    if cap < 0 or global_burden_count(selected) < cap:
        return [str(variable) for variable in candidates]
    return [str(variable) for variable in candidates if not is_global_burden_variable(str(variable))]


def prevalence_bucket(variable: str, prevalence: float, args: argparse.Namespace) -> str:
    if is_global_burden_variable(variable):
        return "scalar"
    value = float(prevalence)
    if value >= float(args.prevalence_common_threshold):
        return "common"
    if value >= float(args.prevalence_rare_threshold):
        return "medium"
    if value >= float(args.prevalence_ultrarare_threshold):
        return "rare"
    return "ultra_rare"


def extend_unique(target: list[str], candidates: Sequence[str], count: int) -> int:
    if count <= 0:
        return 0
    existing = set(target)
    added = 0
    for variable in candidates:
        name = str(variable)
        if name in existing:
            continue
        target.append(name)
        existing.add(name)
        added += 1
        if added >= count:
            break
    return added


def sample_without_replacement(
    rng: np.random.Generator,
    candidates: Sequence[str],
    count: int,
    weights: np.ndarray | None = None,
) -> list[str]:
    count = max(0, min(int(count), len(candidates)))
    if count <= 0:
        return []
    probabilities = None
    if weights is not None:
        total = float(weights.sum())
        if total > 0.0:
            probabilities = weights / total
    return rng.choice(np.array(candidates), size=count, replace=False, p=probabilities).tolist()


def sample_bucketed_prompt_variables(
    variables: Sequence[str],
    args: argparse.Namespace,
    rng: np.random.Generator,
    state: PromptReplayState,
) -> tuple[list[str], float, int]:
    variable_list = [str(variable) for variable in variables]
    prompt_count = min(args.prompt_variable_count, len(variable_list))
    selected: list[str] = []

    anchor_count = max(0, int(args.bucket_anchor_count))
    top_count = max(0, int(args.bucket_top_count))
    modality_count = max(0, int(args.bucket_modality_count))
    replay_target = max(0, int(args.bucket_zoo_replay_count))

    anchors = [variable for variable in ANCHOR_VARIABLE_PRIORITY if variable in variable_list]
    if len(anchors) < anchor_count:
        scalar_candidates = [variable for variable in variable_list if variable_modality(variable) == "scalar"]
        extend_unique(anchors, scalar_candidates, anchor_count - len(anchors))
    extend_unique(selected, anchors, min(anchor_count, prompt_count))

    if len(selected) < prompt_count and top_count > 0:
        remaining_top = [variable for variable in variable_list if variable not in set(selected)]
        extend_unique(selected, remaining_top, min(top_count, prompt_count - len(selected)))

    replay_variables: list[str] = []
    if len(selected) < prompt_count and replay_target > 0:
        replay_candidates, replay_weights = zoo_variable_weights(state.formulas, set(variable_list) - set(selected))
        replay_variables = sample_without_replacement(
            rng,
            replay_candidates,
            min(replay_target, prompt_count - len(selected)),
            replay_weights,
        )
        extend_unique(selected, replay_variables, prompt_count - len(selected))

    if len(selected) < prompt_count and modality_count > 0:
        selected_set = set(selected)
        modality_buckets = {
            modality: [variable for variable in variable_list if variable_modality(variable) == modality and variable not in selected_set]
            for modality in ("conditions", "procedures", "drugs")
        }
        active_modalities = [modality for modality, bucket in modality_buckets.items() if bucket]
        quota_left = min(modality_count, prompt_count - len(selected))
        modality_samples: list[str] = []
        for offset, modality in enumerate(active_modalities):
            if quota_left <= 0:
                break
            remaining_modalities = len(active_modalities) - offset
            quota = int(math.ceil(quota_left / remaining_modalities))
            sampled = sample_without_replacement(rng, modality_buckets[modality], quota)
            modality_samples.extend(sampled)
            quota_left -= len(sampled)
        extend_unique(selected, modality_samples, prompt_count - len(selected))

    if len(selected) < prompt_count:
        remaining = [variable for variable in variable_list if variable not in set(selected)]
        selected.extend(sample_without_replacement(rng, remaining, prompt_count - len(selected)))

    rng.shuffle(selected)
    return selected[:prompt_count], 0.0, len(set(replay_variables).intersection(selected))


def formula_variable_usage(formulas: Sequence[dict[str, object]], allowed_variables: set[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in formulas:
        variables = item.get("variables", [])
        if not isinstance(variables, list):
            continue
        for variable in variables:
            name = str(variable)
            if name in allowed_variables:
                counts[name] = counts.get(name, 0) + 1
    return counts


def adaptive_mixture_quotas(args: argparse.Namespace, prompt_count: int, state: PromptReplayState) -> dict[str, int]:
    quotas = {
        "anchor": max(0, int(args.mixture_anchor_count)),
        "task": max(0, int(args.mixture_task_count)),
        "modality": max(0, int(args.mixture_modality_count)),
        "replay": max(0, int(args.mixture_replay_count)),
        "random": max(0, int(args.mixture_random_count)),
    }
    if len(state.formulas) < max(0, int(args.mixture_min_zoo_size)):
        quotas["random"] += quotas["replay"]
        quotas["replay"] = 0

    plateau_steps = max(1, int(args.mixture_plateau_steps))
    steps_since_update = max(0, int(state.step) - int(state.last_zoo_update_step))
    if steps_since_update >= plateau_steps:
        plateau_level = min(1.0, steps_since_update / float(plateau_steps * 2))
        shift = int(round(max(0, int(args.mixture_plateau_shift_count)) * plateau_level))
        shift = min(shift, quotas["random"])
        quotas["random"] -= shift
        quotas["task"] += shift

    total = sum(quotas.values())
    if total <= prompt_count:
        quotas["random"] += prompt_count - total
        return quotas

    # Scale non-random quotas first, then use random as the residual exploration budget.
    non_random = ["anchor", "task", "modality", "replay"]
    non_random_total = sum(quotas[key] for key in non_random)
    random_target = max(0, min(quotas["random"], prompt_count))
    remaining = max(0, prompt_count - random_target)
    if non_random_total > 0:
        scaled = {key: int(math.floor(quotas[key] * remaining / non_random_total)) for key in non_random}
        while sum(scaled.values()) < remaining:
            key = max(non_random, key=lambda item: quotas[item] * remaining / non_random_total - scaled[item])
            scaled[key] += 1
        quotas.update(scaled)
    quotas["random"] = prompt_count - sum(quotas[key] for key in non_random)
    return quotas


def score_weighted_candidates(
    candidates: Sequence[str],
    score_map: dict[str, float],
    usage_counts: dict[str, int],
    usage_penalty: float,
    temperature: float,
) -> tuple[list[str], np.ndarray]:
    names = [str(variable) for variable in candidates]
    if not names:
        return [], np.array([], dtype=float)
    exponent = 1.0 / max(0.05, float(temperature))
    penalty = max(0.0, float(usage_penalty))
    weights = []
    for name in names:
        score = max(1e-8, float(score_map.get(name, 0.0)))
        weight = score**exponent
        weight /= 1.0 + penalty * float(usage_counts.get(name, 0))
        weights.append(max(1e-12, weight))
    return names, np.asarray(weights, dtype=float)


def modality_quota_allocation(
    candidates_by_modality: dict[str, list[str]],
    score_map: dict[str, float],
    total_count: int,
) -> dict[str, int]:
    total_count = max(0, int(total_count))
    if total_count <= 0:
        return {modality: 0 for modality in candidates_by_modality}
    active = [modality for modality, values in candidates_by_modality.items() if values]
    if not active:
        return {modality: 0 for modality in candidates_by_modality}

    masses = {}
    for modality in active:
        mass = sum(float(score_map.get(variable, 0.0)) for variable in candidates_by_modality[modality])
        masses[modality] = math.sqrt(max(1e-8, mass))
    mass_total = sum(masses.values())
    raw = {modality: total_count * masses[modality] / mass_total for modality in active}
    quotas = {modality: min(len(candidates_by_modality[modality]), int(math.floor(raw[modality]))) for modality in active}
    while sum(quotas.values()) < total_count:
        available = [modality for modality in active if quotas[modality] < len(candidates_by_modality[modality])]
        if not available:
            break
        modality = max(available, key=lambda item: raw[item] - quotas[item])
        quotas[modality] += 1
    return {modality: quotas.get(modality, 0) for modality in candidates_by_modality}


def sample_adaptive_mixture_prompt_variables(
    variables: Sequence[str],
    args: argparse.Namespace,
    rng: np.random.Generator,
    state: PromptReplayState,
) -> tuple[list[str], float, int]:
    variable_list = [str(variable) for variable in variables]
    prompt_count = min(args.prompt_variable_count, len(variable_list))
    selected: list[str] = []
    allowed = set(variable_list)
    score_map = getattr(args, "variable_task_scores", None) or {
        variable: 1.0 / float(rank + 1) for rank, variable in enumerate(variable_list)
    }
    usage_counts = formula_variable_usage(state.formulas, allowed)
    quotas = adaptive_mixture_quotas(args, prompt_count, state)
    usage_penalty = float(args.mixture_usage_penalty)
    temperature = float(args.mixture_score_temperature)

    anchor_candidates = [variable for variable in ANCHOR_VARIABLE_PRIORITY if variable in allowed]
    if len(anchor_candidates) < quotas["anchor"]:
        scalar_candidates = [variable for variable in variable_list if variable_modality(variable) == "scalar"]
        extend_unique(anchor_candidates, scalar_candidates, quotas["anchor"] - len(anchor_candidates))
    anchor_names, anchor_weights = score_weighted_candidates(
        anchor_candidates, score_map, usage_counts, usage_penalty * 2.0, temperature
    )
    anchors = sample_without_replacement(rng, anchor_names, min(quotas["anchor"], prompt_count), anchor_weights)
    extend_unique(selected, anchors, prompt_count - len(selected))

    selected_set = set(selected)
    pool_size = max(1, int(args.mixture_score_pool_size))
    ranked_by_score = sorted(
        [variable for variable in variable_list if variable not in selected_set],
        key=lambda variable: float(score_map.get(variable, 0.0)),
        reverse=True,
    )
    task_pool = ranked_by_score[: min(pool_size, len(ranked_by_score))]
    task_names, task_weights = score_weighted_candidates(
        task_pool, score_map, usage_counts, usage_penalty, temperature
    )
    task_variables = sample_without_replacement(
        rng, task_names, min(quotas["task"], prompt_count - len(selected)), task_weights
    )
    extend_unique(selected, task_variables, prompt_count - len(selected))

    replay_variables: list[str] = []
    if len(selected) < prompt_count and quotas["replay"] > 0:
        replay_candidates, replay_weights = zoo_variable_weights(state.formulas, allowed - set(selected))
        replay_variables = sample_without_replacement(
            rng,
            replay_candidates,
            min(quotas["replay"], prompt_count - len(selected)),
            replay_weights,
        )
        extend_unique(selected, replay_variables, prompt_count - len(selected))

    if len(selected) < prompt_count and quotas["modality"] > 0:
        selected_set = set(selected)
        modality_buckets = {
            modality: [
                variable
                for variable in variable_list
                if variable_modality(variable) == modality and variable not in selected_set
            ]
            for modality in ("conditions", "procedures", "drugs")
        }
        modality_quotas = modality_quota_allocation(
            modality_buckets,
            score_map,
            min(quotas["modality"], prompt_count - len(selected)),
        )
        modality_samples: list[str] = []
        for modality, quota in modality_quotas.items():
            names, weights = score_weighted_candidates(
                modality_buckets[modality], score_map, usage_counts, usage_penalty, temperature
            )
            modality_samples.extend(sample_without_replacement(rng, names, quota, weights))
        extend_unique(selected, modality_samples, prompt_count - len(selected))

    if len(selected) < prompt_count:
        remaining = [variable for variable in variable_list if variable not in set(selected)]
        random_target = min(quotas["random"], prompt_count - len(selected))
        selected.extend(sample_without_replacement(rng, remaining, random_target))
    if len(selected) < prompt_count:
        remaining = [variable for variable in variable_list if variable not in set(selected)]
        selected.extend(sample_without_replacement(rng, remaining, prompt_count - len(selected)))

    rng.shuffle(selected)
    replay_ratio = float(len(set(replay_variables).intersection(selected))) / float(max(1, prompt_count))
    return selected[:prompt_count], replay_ratio, len(set(replay_variables).intersection(selected))


def positive_mixture_quotas(args: argparse.Namespace, prompt_count: int, state: PromptReplayState) -> dict[str, int]:
    quotas = {
        "anchor": max(0, int(args.positive_anchor_count)),
        "positive": max(0, int(args.positive_enriched_count)),
        "task": max(0, int(args.positive_task_count)),
        "replay": max(0, int(args.positive_replay_count)),
        "random": max(0, int(args.positive_random_count)),
    }
    if len(state.formulas) < max(0, int(args.positive_min_zoo_size)):
        quotas["random"] += quotas["replay"]
        quotas["replay"] = 0

    total = sum(quotas.values())
    if total <= prompt_count:
        quotas["random"] += prompt_count - total
        return quotas

    # Preserve the exploration floor first; scale guided quotas into the remaining slots.
    guided = ["anchor", "positive", "task", "replay"]
    random_target = max(0, min(quotas["random"], prompt_count))
    remaining = max(0, prompt_count - random_target)
    guided_total = sum(quotas[key] for key in guided)
    if guided_total > 0:
        scaled = {key: int(math.floor(quotas[key] * remaining / guided_total)) for key in guided}
        while sum(scaled.values()) < remaining:
            key = max(guided, key=lambda item: quotas[item] * remaining / guided_total - scaled[item])
            scaled[key] += 1
        quotas.update(scaled)
    quotas["random"] = prompt_count - sum(quotas[key] for key in guided)
    return quotas


def sample_positive_mixture_prompt_variables(
    variables: Sequence[str],
    args: argparse.Namespace,
    rng: np.random.Generator,
    state: PromptReplayState,
) -> tuple[list[str], float, int]:
    variable_list = [str(variable) for variable in variables]
    prompt_count = min(args.prompt_variable_count, len(variable_list))
    selected: list[str] = []
    allowed = set(variable_list)
    positive_scores = getattr(args, "variable_positive_scores", None) or {
        variable: 1.0 / float(rank + 1) for rank, variable in enumerate(variable_list)
    }
    task_scores = getattr(args, "variable_task_scores", None) or positive_scores
    usage_counts = formula_variable_usage(state.formulas, allowed)
    quotas = positive_mixture_quotas(args, prompt_count, state)
    usage_penalty = float(args.positive_usage_penalty)
    temperature = float(args.positive_score_temperature)
    global_cap = int(args.positive_global_cap)

    anchor_candidates = [variable for variable in ANCHOR_VARIABLE_PRIORITY if variable in allowed]
    anchor_names, anchor_weights = score_weighted_candidates(
        anchor_candidates,
        positive_scores,
        usage_counts,
        usage_penalty * 2.0,
        temperature,
    )
    anchors = sample_without_replacement(
        rng,
        anchor_names,
        min(quotas["anchor"], prompt_count),
        anchor_weights,
    )
    extend_unique(selected, anchors, prompt_count - len(selected))

    selected_set = set(selected)
    pool_size = max(1, int(args.positive_score_pool_size))
    ranked_positive = sorted(
        [
            variable
            for variable in variable_list
            if variable not in selected_set and not is_global_burden_variable(variable)
        ],
        key=lambda variable: float(positive_scores.get(variable, 0.0)),
        reverse=True,
    )
    positive_pool = ranked_positive[: min(pool_size, len(ranked_positive))]
    positive_names, positive_weights = score_weighted_candidates(
        positive_pool,
        positive_scores,
        usage_counts,
        usage_penalty,
        temperature,
    )
    positive_variables = sample_without_replacement(
        rng,
        positive_names,
        min(quotas["positive"], prompt_count - len(selected)),
        positive_weights,
    )
    extend_unique(selected, positive_variables, prompt_count - len(selected))

    selected_set = set(selected)
    ranked_task = sorted(
        [variable for variable in variable_list if variable not in selected_set],
        key=lambda variable: float(task_scores.get(variable, 0.0)),
        reverse=True,
    )
    ranked_task = filter_by_global_cap(ranked_task[: min(pool_size, len(ranked_task))], selected, global_cap)
    task_names, task_weights = score_weighted_candidates(
        ranked_task,
        task_scores,
        usage_counts,
        usage_penalty,
        temperature,
    )
    task_variables = sample_without_replacement(
        rng,
        task_names,
        min(quotas["task"], prompt_count - len(selected)),
        task_weights,
    )
    extend_unique(selected, task_variables, prompt_count - len(selected))

    replay_variables: list[str] = []
    if len(selected) < prompt_count and quotas["replay"] > 0:
        replay_candidates, replay_weights = zoo_variable_weights(state.formulas, allowed - set(selected))
        replay_pairs = [
            (name, float(weight))
            for name, weight in zip(replay_candidates, replay_weights)
            if name in set(filter_by_global_cap([name], selected, global_cap))
        ]
        replay_candidates = [name for name, _ in replay_pairs]
        replay_weights = np.asarray([weight for _, weight in replay_pairs], dtype=float)
        replay_variables = sample_without_replacement(
            rng,
            replay_candidates,
            min(quotas["replay"], prompt_count - len(selected)),
            replay_weights,
        )
        extend_unique(selected, replay_variables, prompt_count - len(selected))

    if len(selected) < prompt_count:
        remaining = [variable for variable in variable_list if variable not in set(selected)]
        capped_remaining = filter_by_global_cap(remaining, selected, global_cap)
        random_target = min(quotas["random"], prompt_count - len(selected))
        sampled = sample_without_replacement(rng, capped_remaining, random_target)
        selected.extend(sampled)

    if len(selected) < prompt_count:
        remaining = [variable for variable in variable_list if variable not in set(selected)]
        selected.extend(sample_without_replacement(rng, remaining, prompt_count - len(selected)))

    rng.shuffle(selected)
    replay_ratio = float(len(set(replay_variables).intersection(selected))) / float(max(1, prompt_count))
    return selected[:prompt_count], replay_ratio, len(set(replay_variables).intersection(selected))


def prevalence_mixture_quotas(args: argparse.Namespace, prompt_count: int, state: PromptReplayState) -> dict[str, int]:
    quotas = {
        "anchor": max(0, int(args.prevalence_anchor_count)),
        "task": max(0, int(args.prevalence_task_count)),
        "positive": max(0, int(args.prevalence_positive_count)),
        "bucket": max(0, int(args.prevalence_bucket_count)),
        "replay": max(0, int(args.prevalence_replay_count)),
        "random": max(0, int(args.prevalence_random_count)),
    }
    if len(state.formulas) < max(0, int(args.prevalence_min_zoo_size)):
        quotas["random"] += quotas["replay"]
        quotas["replay"] = 0

    total = sum(quotas.values())
    if total <= prompt_count:
        quotas["random"] += prompt_count - total
        return quotas

    guided = ["anchor", "task", "positive", "bucket", "replay"]
    random_target = max(0, min(quotas["random"], prompt_count))
    remaining = max(0, prompt_count - random_target)
    guided_total = sum(quotas[key] for key in guided)
    if guided_total > 0:
        scaled = {key: int(math.floor(quotas[key] * remaining / guided_total)) for key in guided}
        while sum(scaled.values()) < remaining:
            key = max(guided, key=lambda item: quotas[item] * remaining / guided_total - scaled[item])
            scaled[key] += 1
        quotas.update(scaled)
    quotas["random"] = prompt_count - sum(quotas[key] for key in guided)
    return quotas


def mixed_variable_score(variable: str, task_scores: dict[str, float], positive_scores: dict[str, float]) -> float:
    return 0.5 * float(task_scores.get(variable, 0.0)) + 0.5 * float(positive_scores.get(variable, 0.0))


def sample_prevalence_bucket_variables(
    variable_list: Sequence[str],
    args: argparse.Namespace,
    rng: np.random.Generator,
    selected: Sequence[str],
    count: int,
    task_scores: dict[str, float],
    positive_scores: dict[str, float],
    prevalence_map: dict[str, float],
    usage_counts: dict[str, int],
) -> list[str]:
    count = max(0, int(count))
    if count <= 0:
        return []
    selected_set = set(selected)
    bucket_names = ("scalar", "common", "medium", "rare")
    buckets: dict[str, list[str]] = {name: [] for name in bucket_names}
    for variable in variable_list:
        if variable in selected_set:
            continue
        bucket = prevalence_bucket(variable, prevalence_map.get(variable, 0.0), args)
        if bucket in buckets:
            buckets[bucket].append(variable)

    active = [name for name in bucket_names if buckets[name]]
    if not active:
        return []
    quotas = {name: 0 for name in bucket_names}
    remaining = count
    for offset, name in enumerate(active):
        quota = int(math.ceil(remaining / float(len(active) - offset)))
        quota = min(quota, len(buckets[name]))
        quotas[name] = quota
        remaining -= quota
    while remaining > 0:
        available = [name for name in active if quotas[name] < len(buckets[name])]
        if not available:
            break
        name = max(available, key=lambda item: len(buckets[item]) - quotas[item])
        quotas[name] += 1
        remaining -= 1

    sampled: list[str] = []
    score_map = {variable: mixed_variable_score(variable, task_scores, positive_scores) for variable in variable_list}
    for name in bucket_names:
        quota = quotas.get(name, 0)
        if quota <= 0:
            continue
        candidates = filter_by_global_cap(buckets[name], list(selected) + sampled, int(args.prevalence_global_cap))
        names, weights = score_weighted_candidates(
            candidates,
            score_map,
            usage_counts,
            float(args.prevalence_usage_penalty),
            float(args.prevalence_score_temperature),
        )
        sampled.extend(sample_without_replacement(rng, names, quota, weights))
    return sampled[:count]


def sample_prevalence_mixture_prompt_variables(
    variables: Sequence[str],
    args: argparse.Namespace,
    rng: np.random.Generator,
    state: PromptReplayState,
) -> tuple[list[str], float, int]:
    variable_list = [str(variable) for variable in variables]
    prompt_count = min(args.prompt_variable_count, len(variable_list))
    selected: list[str] = []
    allowed = set(variable_list)
    task_scores = getattr(args, "variable_task_scores", None) or {
        variable: 1.0 / float(rank + 1) for rank, variable in enumerate(variable_list)
    }
    positive_scores = getattr(args, "variable_positive_scores", None) or task_scores
    prevalence_map = getattr(args, "variable_prevalence", None) or {variable: 1.0 for variable in variable_list}
    usage_counts = formula_variable_usage(state.formulas, allowed)
    quotas = prevalence_mixture_quotas(args, prompt_count, state)
    usage_penalty = float(args.prevalence_usage_penalty)
    temperature = float(args.prevalence_score_temperature)
    global_cap = int(args.prevalence_global_cap)
    pool_size = max(1, int(args.prevalence_score_pool_size))

    anchor_candidates = [variable for variable in ANCHOR_VARIABLE_PRIORITY if variable in allowed]
    anchor_score_map = {
        variable: mixed_variable_score(variable, task_scores, positive_scores) for variable in anchor_candidates
    }
    anchor_names, anchor_weights = score_weighted_candidates(
        anchor_candidates, anchor_score_map, usage_counts, usage_penalty * 2.0, temperature
    )
    anchors = sample_without_replacement(rng, anchor_names, min(quotas["anchor"], prompt_count), anchor_weights)
    extend_unique(selected, anchors, prompt_count - len(selected))

    selected_set = set(selected)
    task_ranked = sorted(
        [
            variable
            for variable in variable_list
            if variable not in selected_set
            and prevalence_bucket(variable, prevalence_map.get(variable, 0.0), args) != "ultra_rare"
        ],
        key=lambda variable: float(task_scores.get(variable, 0.0)),
        reverse=True,
    )
    task_pool = filter_by_global_cap(task_ranked[: min(pool_size, len(task_ranked))], selected, global_cap)
    task_names, task_weights = score_weighted_candidates(
        task_pool, task_scores, usage_counts, usage_penalty, temperature
    )
    task_variables = sample_without_replacement(
        rng, task_names, min(quotas["task"], prompt_count - len(selected)), task_weights
    )
    extend_unique(selected, task_variables, prompt_count - len(selected))

    selected_set = set(selected)
    positive_ranked = sorted(
        [
            variable
            for variable in variable_list
            if variable not in selected_set
            and not is_global_burden_variable(variable)
            and prevalence_bucket(variable, prevalence_map.get(variable, 0.0), args) != "ultra_rare"
        ],
        key=lambda variable: float(positive_scores.get(variable, 0.0)),
        reverse=True,
    )
    positive_pool = positive_ranked[: min(pool_size, len(positive_ranked))]
    positive_names, positive_weights = score_weighted_candidates(
        positive_pool, positive_scores, usage_counts, usage_penalty, temperature
    )
    positive_variables = sample_without_replacement(
        rng, positive_names, min(quotas["positive"], prompt_count - len(selected)), positive_weights
    )
    extend_unique(selected, positive_variables, prompt_count - len(selected))

    if len(selected) < prompt_count and quotas["bucket"] > 0:
        bucket_variables = sample_prevalence_bucket_variables(
            variable_list,
            args,
            rng,
            selected,
            min(quotas["bucket"], prompt_count - len(selected)),
            task_scores,
            positive_scores,
            prevalence_map,
            usage_counts,
        )
        extend_unique(selected, bucket_variables, prompt_count - len(selected))

    replay_variables: list[str] = []
    if len(selected) < prompt_count and quotas["replay"] > 0:
        replay_candidates, replay_weights = zoo_variable_weights(state.formulas, allowed - set(selected))
        replay_pairs = []
        for name, weight in zip(replay_candidates, replay_weights):
            if prevalence_bucket(name, prevalence_map.get(name, 0.0), args) == "ultra_rare":
                continue
            if name not in set(filter_by_global_cap([name], selected, global_cap)):
                continue
            replay_pairs.append((name, float(weight)))
        replay_candidates = [name for name, _ in replay_pairs]
        replay_weights = np.asarray([weight for _, weight in replay_pairs], dtype=float)
        replay_variables = sample_without_replacement(
            rng,
            replay_candidates,
            min(quotas["replay"], prompt_count - len(selected)),
            replay_weights,
        )
        extend_unique(selected, replay_variables, prompt_count - len(selected))

    if len(selected) < prompt_count:
        remaining = [variable for variable in variable_list if variable not in set(selected)]
        capped_remaining = filter_by_global_cap(remaining, selected, global_cap)
        random_target = min(quotas["random"], prompt_count - len(selected))
        selected.extend(sample_without_replacement(rng, capped_remaining, random_target))

    if len(selected) < prompt_count:
        remaining = [variable for variable in variable_list if variable not in set(selected)]
        selected.extend(sample_without_replacement(rng, remaining, prompt_count - len(selected)))

    rng.shuffle(selected)
    replay_ratio = float(len(set(replay_variables).intersection(selected))) / float(max(1, prompt_count))
    return selected[:prompt_count], replay_ratio, len(set(replay_variables).intersection(selected))


def sample_prompt_variables(
    variables: Sequence[str],
    args: argparse.Namespace,
    rng: np.random.Generator,
    idx: int,
    state: PromptReplayState,
) -> tuple[list[str], float, int]:
    prompt_count = min(args.prompt_variable_count, len(variables))
    if prompt_count <= 0:
        return [], 0.0, 0

    if args.prompt_variable_sampling == "alternating_top_random" and idx % 2 == 0:
        return list(variables[:prompt_count]), 0.0, 0

    if args.prompt_variable_sampling == "bucketed":
        return sample_bucketed_prompt_variables(variables, args, rng, state)

    if args.prompt_variable_sampling == "adaptive_mixture":
        return sample_adaptive_mixture_prompt_variables(variables, args, rng, state)

    if args.prompt_variable_sampling == "positive_mixture":
        return sample_positive_mixture_prompt_variables(variables, args, rng, state)

    if args.prompt_variable_sampling == "prevalence_mixture":
        return sample_prevalence_mixture_prompt_variables(variables, args, rng, state)

    variable_list = [str(variable) for variable in variables]
    replay_ratio = adaptive_replay_ratio(args, state)
    replay_count = int(round(prompt_count * replay_ratio))
    replay_variables: list[str] = []

    if replay_count > 0:
        replay_candidates, replay_weights = zoo_variable_weights(state.formulas, set(variable_list))
        replay_variables = sample_without_replacement(rng, replay_candidates, replay_count, replay_weights)

    replay_set = set(replay_variables)
    random_candidates = [variable for variable in variable_list if variable not in replay_set]
    random_count = prompt_count - len(replay_variables)
    random_variables = sample_without_replacement(rng, random_candidates, random_count)
    prompt_variables = replay_variables + random_variables
    if len(prompt_variables) < prompt_count:
        remaining = [variable for variable in variable_list if variable not in set(prompt_variables)]
        prompt_variables.extend(sample_without_replacement(rng, remaining, prompt_count - len(prompt_variables)))
    rng.shuffle(prompt_variables)
    return prompt_variables, replay_ratio, len(replay_variables)


class DynamicFormulaPromptDataset(TorchDataset):
    def __init__(
        self,
        variables: Sequence[str],
        args: argparse.Namespace,
        formula_provider: Callable[[], Sequence[dict[str, object]]],
        state_provider: Callable[[], PromptReplayState] | None = None,
    ):
        self.variables = [str(variable) for variable in variables]
        self.args = args
        self.task_description = args.task_description
        self.prompt_zoo_size = args.prompt_zoo_size
        self.compact_variables = args.compact_variable_prompt
        self.variable_descriptions = getattr(args, "variable_descriptions", {}) or {}
        self.variable_description_mode = args.variable_description_mode
        self.variable_description_max_chars = args.variable_description_max_chars
        self.prompt_variable_display = args.prompt_variable_display
        self.variable_aliases = getattr(args, "variable_aliases", {}) or {}
        self.formula_output_format = args.formula_output_format
        self.formula_provider = formula_provider
        self.state_provider = state_provider or (lambda: prompt_replay_state_from_formulas(self.formula_provider()))
        self.rng = np.random.default_rng(args.seed)
        self._last_logged_replay: tuple[int, int] | None = None

    def __len__(self) -> int:
        return int(self.args.num_prompts)

    def __getitem__(self, idx: int) -> dict[str, str]:
        state = self.state_provider()
        prompt_variables, replay_ratio, replay_count = sample_prompt_variables(
            self.variables,
            self.args,
            self.rng,
            idx,
            state,
        )
        replay_key = (int(round(replay_ratio * 1000)), replay_count)
        if self.args.prompt_variable_sampling == "adaptive_replay_random" and replay_key != self._last_logged_replay:
            steps_since_update = max(0, int(state.step) - int(state.last_zoo_update_step))
            print(
                f"[prompt_replay] step={state.step} steps_since_zoo_update={steps_since_update} "
                f"zoo_size={len(state.formulas)} replay_ratio={replay_ratio:.3f} "
                f"replay_vars={replay_count}/{len(prompt_variables)}",
                flush=True,
            )
            self._last_logged_replay = replay_key
        return {
            "prompt": build_prompt(
                prompt_variables,
                self.task_description,
                self.formula_provider(),
                self.prompt_zoo_size,
                self.compact_variables,
                self.args.family_aware_prompt,
                self.args.prompt_family_top_n,
                self.args.prompt_family_min_count,
                self.args.prompt_family_min_share,
                self.variable_descriptions,
                self.variable_description_mode,
                self.variable_description_max_chars,
                self.prompt_variable_display,
                self.variable_aliases,
                self.formula_output_format,
            )
        }


def build_dataset(variables: Sequence[str], args: argparse.Namespace, current_formulas: Sequence[dict[str, object]]) -> Dataset:
    rng = np.random.default_rng(args.seed)
    prompts = []
    state = prompt_replay_state_from_formulas(current_formulas)
    for idx in range(args.num_prompts):
        prompt_vars, _, _ = sample_prompt_variables(variables, args, rng, idx, state)
        prompts.append(
            build_prompt(
                prompt_vars,
                args.task_description,
                current_formulas,
                args.prompt_zoo_size,
                args.compact_variable_prompt,
                args.family_aware_prompt,
                args.prompt_family_top_n,
                args.prompt_family_min_count,
                args.prompt_family_min_share,
                getattr(args, "variable_descriptions", {}) or {},
                args.variable_description_mode,
                args.variable_description_max_chars,
                args.prompt_variable_display,
                getattr(args, "variable_aliases", {}) or {},
                args.formula_output_format,
            )
        )
    return Dataset.from_dict({"prompt": prompts})


def build_tokenizer(variables: List[str]) -> PreTrainedTokenizerFast:
    base_tokens = [
        "<pad>",
        "<eos>",
        "<unk>",
        "(",
        ")",
        ",",
        "+",
        "-",
        "*",
        "/",
    ] + sorted(ALLOWED_FUNCTIONS)
    vocab = {token: idx for idx, token in enumerate(dict.fromkeys(base_tokens + variables))}
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )


def make_tiny_model(tokenizer: PreTrainedTokenizerFast) -> GPT2LMHeadModel:
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=2048,
        n_ctx=2048,
        n_embd=64,
        n_layer=1,
        n_head=2,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return GPT2LMHeadModel(config)


def build_model_and_tokenizer(args: argparse.Namespace, variables: List[str]):
    if args.model_id == "tiny":
        tokenizer_variables = list(variables)
        if getattr(args, "variable_aliases", None):
            tokenizer_variables.extend(str(alias) for alias in args.variable_aliases.values())
        tokenizer = build_tokenizer(tokenizer_variables)
        return make_tiny_model(tokenizer), tokenizer, None, None

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model_init_kwargs = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
    }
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


def build_formula_zoo_eval_cmd(
    args: argparse.Namespace,
    formula_zoo_path: Path,
    output_path: Path,
    eval_split: str,
) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "scripts" / "evaluate_formula_zoo_metrics.py"),
        "--labeled-cache",
        str(args.labeled_cache),
        "--formula-zoo",
        str(formula_zoo_path),
        "--target-col",
        str(args.target_col),
        "--seed",
        str(args.seed),
        "--split-mode",
        str(args.split_mode),
        "--eval-split",
        str(eval_split),
        "--eval-batch-size",
        str(args.eval_batch_size),
        "--output",
        str(output_path),
    ]


def run_formula_zoo_eval(
    args: argparse.Namespace,
    formula_zoo_path: Path,
    output_path: Path,
    eval_split: str,
    label: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    eval_cmd = build_formula_zoo_eval_cmd(args, formula_zoo_path, output_path, eval_split)
    print(f"[{label}] " + " ".join(eval_cmd), flush=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    eval_env = os.environ.copy()
    eval_env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(eval_cmd, check=True, env=eval_env)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class FormulaZooPeriodicEvalCallback(TrainerCallback):
    def __init__(self, args: argparse.Namespace, reward_func: FormulaZooReward):
        self.run_args = args
        self.reward_func = reward_func
        self.every_steps = max(0, int(args.eval_during_train_every_steps))
        self.eval_split = str(args.eval_during_train_split)
        self.output_dir = Path(args.eval_during_train_output_dir or args.output_dir)
        self._last_eval_step = 0

    def on_step_end(self, args, state, control, **kwargs):
        del args, control, kwargs
        if self.every_steps <= 0:
            return
        if not bool(getattr(state, "is_world_process_zero", True)):
            return
        step = int(getattr(state, "global_step", 0) or 0)
        if step <= 0 or step == self._last_eval_step or step % self.every_steps != 0:
            return

        self.reward_func._save_zoo()
        output_path = self.output_dir / f"metrics_{self.eval_split}_step{step:04d}.json"
        run_formula_zoo_eval(
            self.run_args,
            self.reward_func.zoo_path,
            output_path,
            self.eval_split,
            label=f"eval_during_train_step{step:04d}",
        )
        self._last_eval_step = step


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.labeled_cache)
    if args.target_col not in df.columns:
        raise ValueError(f"target column {args.target_col!r} not found in {args.labeled_cache}")

    test = None
    if args.split_mode == "split_column":
        train, val, test = split_by_existing_column(df)
    elif args.split_mode == "pyhealth_80_10_10":
        train, val, test = split_by_patient_three_way_pyhealth(df, seed=args.seed)
    else:
        train, val = split_by_patient(df, seed=args.seed)
    task: TaskSpec = infer_task(df, args.target_col)
    variables = select_variables(args, df, train)
    if args.prompt_variable_display == "alias" and args.compact_variable_prompt:
        raise ValueError("--prompt-variable-display alias is not compatible with --compact-variable-prompt")
    args.variable_aliases = (
        build_variable_aliases(variables, args.prompt_alias_prefix)
        if args.prompt_variable_display == "alias"
        else {}
    )
    args.alias_variables = {alias: variable for variable, alias in args.variable_aliases.items()}
    args.variable_descriptions = load_variable_descriptions(
        args.feature_map,
        variables,
        max(16, int(args.variable_description_max_chars)),
    )
    args.variable_task_scores = compute_variable_task_scores(train, args.target_col, variables)
    args.variable_positive_scores = compute_variable_positive_scores(train, args.target_col, variables)
    args.variable_prevalence = compute_variable_prevalence(train, variables)
    reward_train = stratified_subsample(train, args.target_col, args.reward_train_size, args.seed + 101)
    reward_val = stratified_subsample(val, args.target_col, args.reward_val_size, args.seed + 202)
    evaluator = FactorZooEvaluator(
        train=reward_train.copy(),
        val=reward_val.copy(),
        task=task,
        class_weight=args.class_weight,
        loss_reduction=args.loss_reduction,
        eval_batch_size=args.eval_batch_size,
    )
    parser = FormulaParser(variables=variables, variable_aliases=args.alias_variables)
    output_dir = Path(args.output_dir)
    reward_func = FormulaZooReward(
        evaluator=evaluator,
        formula_parser=parser,
        train=reward_train,
        val=reward_val,
        output_dir=output_dir,
        complexity_penalty=args.complexity_penalty,
        invalid_penalty=args.invalid_penalty,
        duplicate_penalty=args.duplicate_penalty,
        batch_duplicate_penalty=args.batch_duplicate_penalty,
        constant_penalty=args.constant_penalty,
        low_variance_penalty=args.low_variance_penalty,
        low_variance_dominance_threshold=args.low_variance_dominance_threshold,
        constant_std_threshold=args.constant_std_threshold,
        max_mutual_correlation=args.max_mutual_correlation,
        mutual_correlation_penalty=args.mutual_correlation_penalty,
        family_new_bonus=args.family_new_bonus,
        family_improvement_bonus=args.family_improvement_bonus,
        family_repeat_penalty=args.family_repeat_penalty,
        family_repeat_threshold=args.family_repeat_threshold,
        family_improvement_epsilon=args.family_improvement_epsilon,
        family_zoo_free_count=args.family_zoo_free_count,
        family_zoo_soft_count=args.family_zoo_soft_count,
        family_zoo_repeat_penalty=args.family_zoo_repeat_penalty,
        family_zoo_heavy_repeat_penalty=args.family_zoo_heavy_repeat_penalty,
        family_zoo_repeat_min_improvement=args.family_zoo_repeat_min_improvement,
        min_zoo_improvement=args.min_zoo_improvement,
        replacement_eval_min_improvement=args.replacement_eval_min_improvement,
        max_zoo_size=args.max_zoo_size,
        zoo_update=args.zoo_update,
        zoo_update_policy=args.zoo_update_policy,
        zoo_replacement_strategy=args.zoo_replacement_strategy,
        cleanup_temp_columns_every=args.cleanup_temp_columns_every,
        full_fit_top_k=args.full_fit_top_k,
        prescreen_reward_scale=args.prescreen_reward_scale,
        prescreen_min_score=args.prescreen_min_score,
        residual_aware_reward=args.residual_aware_reward,
        residual_reward_scale=args.residual_reward_scale,
        residual_corr_penalty_scale=args.residual_corr_penalty_scale,
        formula_output_format=args.formula_output_format,
        formula_missing_tag_penalty=args.formula_missing_tag_penalty,
        formula_extra_text_penalty=args.formula_extra_text_penalty,
        formula_multiple_tag_penalty=args.formula_multiple_tag_penalty,
        formula_long_output_chars=args.formula_long_output_chars,
        formula_long_output_penalty=args.formula_long_output_penalty,
        zoo_path=Path(args.zoo_path) if args.zoo_path else None,
    )

    print(
        f"[data] rows={len(df)} train={len(train)} val={len(val)} "
        f"test={0 if test is None else len(test)} target={args.target_col} kind={task.kind} "
        f"classes={task.classes} variables={len(variables)} split_mode={args.split_mode} "
        f"loss_reduction={args.loss_reduction}",
        flush=True,
    )
    print(
        f"[reward_data] train={len(reward_train)} val={len(reward_val)} "
        f"full_train={len(train)} full_val={len(val)}",
        flush=True,
    )
    print(
        f"[reward_config] full_fit_top_k={args.full_fit_top_k} "
        f"prescreen_reward_scale={args.prescreen_reward_scale} prescreen_min_score={args.prescreen_min_score} "
        f"residual_aware_reward={args.residual_aware_reward} "
        f"residual_reward_scale={args.residual_reward_scale} "
        f"residual_corr_penalty_scale={args.residual_corr_penalty_scale} "
        f"formula_output_format={args.formula_output_format} "
        f"formula_missing_tag_penalty={args.formula_missing_tag_penalty} "
        f"formula_extra_text_penalty={args.formula_extra_text_penalty} "
        f"formula_multiple_tag_penalty={args.formula_multiple_tag_penalty} "
        f"formula_long_output_chars={args.formula_long_output_chars} "
        f"formula_long_output_penalty={args.formula_long_output_penalty} "
        f"cleanup_temp_columns_every={args.cleanup_temp_columns_every} "
        f"family_zoo_free_count={args.family_zoo_free_count} family_zoo_soft_count={args.family_zoo_soft_count} "
        f"family_zoo_repeat_penalty={args.family_zoo_repeat_penalty} "
        f"family_zoo_heavy_repeat_penalty={args.family_zoo_heavy_repeat_penalty} "
        f"family_zoo_repeat_min_improvement={args.family_zoo_repeat_min_improvement}",
        flush=True,
    )
    print(f"[zoo] initial_loss={reward_func.current_loss():.5f} formulas={len(reward_func.formulas)}", flush=True)
    preview_count = min(args.prompt_variable_count, 80, len(variables))
    suffix = "" if preview_count == len(variables) else f", ... ({len(variables)} total)"
    print("[variables] " + ", ".join(variables[:preview_count]) + suffix, flush=True)
    if args.variable_description_mode != "none" or args.feature_map:
        print(
            f"[feature_map] path={args.feature_map} description_mode={args.variable_description_mode} "
            f"described_variables={len(args.variable_descriptions)}/{len(variables)}",
            flush=True,
        )
    if args.prompt_variable_display == "alias":
        alias_preview = list(args.variable_aliases.items())[:5]
        alias_preview_text = ", ".join(f"{alias}={variable}" for variable, alias in alias_preview)
        print(
            f"[prompt_alias] enabled prefix={args.prompt_alias_prefix} aliases={len(args.variable_aliases)} "
            f"preview={alias_preview_text}",
            flush=True,
        )

    model, tokenizer, peft_config, model_init_kwargs = build_model_and_tokenizer(args, variables)
    if args.dynamic_zoo_prompt:
        dataset = DynamicFormulaPromptDataset(
            variables,
            args,
            formula_provider=lambda: reward_func.formulas,
            state_provider=lambda: PromptReplayState(
                formulas=reward_func.formulas,
                step=reward_func.step,
                last_zoo_update_step=reward_func.last_zoo_update_step,
            ),
        )
    else:
        dataset = build_dataset(variables, args, current_formulas=reward_func.formulas)
    print(
        f"[prompt] dynamic_zoo={args.dynamic_zoo_prompt} prompt_zoo_size={args.prompt_zoo_size} "
        f"num_prompts={len(dataset)} sampling={args.prompt_variable_sampling}",
        flush=True,
    )
    if args.prompt_variable_sampling == "adaptive_replay_random":
        print(
            f"[prompt_replay_config] plateau_steps={args.adaptive_replay_plateau_steps} "
            f"check_steps={args.adaptive_replay_check_steps} step_ratio={args.adaptive_replay_step_ratio} "
            f"max_ratio={args.adaptive_replay_max_ratio} min_zoo_size={args.adaptive_replay_min_zoo_size}",
            flush=True,
        )
    if args.prompt_variable_sampling == "bucketed":
        print(
            f"[prompt_bucket_config] anchor={args.bucket_anchor_count} top={args.bucket_top_count} "
            f"modality={args.bucket_modality_count} zoo_replay={args.bucket_zoo_replay_count} "
            f"random_fill={max(0, args.prompt_variable_count - args.bucket_anchor_count - args.bucket_top_count - args.bucket_modality_count - args.bucket_zoo_replay_count)}",
            flush=True,
        )
    if args.prompt_variable_sampling == "adaptive_mixture":
        top_scored = sorted(args.variable_task_scores.items(), key=lambda item: item[1], reverse=True)[:12]
        print(
            f"[prompt_mixture_config] random={args.mixture_random_count} task={args.mixture_task_count} "
            f"modality={args.mixture_modality_count} anchor={args.mixture_anchor_count} "
            f"replay={args.mixture_replay_count} score_pool={args.mixture_score_pool_size} "
            f"min_zoo={args.mixture_min_zoo_size} usage_penalty={args.mixture_usage_penalty} "
            f"score_temperature={args.mixture_score_temperature} plateau_steps={args.mixture_plateau_steps} "
            f"plateau_shift={args.mixture_plateau_shift_count}",
            flush=True,
        )
        print(
            "[prompt_mixture_top_scores] "
            + ", ".join(f"{name}:{score:.3g}" for name, score in top_scored),
            flush=True,
        )
    if args.prompt_variable_sampling == "positive_mixture":
        top_positive = sorted(args.variable_positive_scores.items(), key=lambda item: item[1], reverse=True)[:12]
        top_task = sorted(args.variable_task_scores.items(), key=lambda item: item[1], reverse=True)[:8]
        print(
            f"[prompt_positive_config] random={args.positive_random_count} "
            f"positive={args.positive_enriched_count} task={args.positive_task_count} "
            f"anchor={args.positive_anchor_count} replay={args.positive_replay_count} "
            f"score_pool={args.positive_score_pool_size} min_zoo={args.positive_min_zoo_size} "
            f"usage_penalty={args.positive_usage_penalty} "
            f"score_temperature={args.positive_score_temperature} global_cap={args.positive_global_cap}",
            flush=True,
        )
        print(
            "[prompt_positive_top_scores] "
            + ", ".join(f"{name}:{score:.3g}" for name, score in top_positive),
            flush=True,
        )
        print(
            "[prompt_positive_task_scores] "
            + ", ".join(f"{name}:{score:.3g}" for name, score in top_task),
            flush=True,
        )
    if args.prompt_variable_sampling == "prevalence_mixture":
        top_task = sorted(args.variable_task_scores.items(), key=lambda item: item[1], reverse=True)[:8]
        top_positive = sorted(args.variable_positive_scores.items(), key=lambda item: item[1], reverse=True)[:8]
        bucket_counts: dict[str, int] = {}
        for variable in variables:
            bucket = prevalence_bucket(variable, args.variable_prevalence.get(variable, 0.0), args)
            bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1
        print(
            f"[prompt_prevalence_config] random={args.prevalence_random_count} "
            f"task={args.prevalence_task_count} positive={args.prevalence_positive_count} "
            f"bucket={args.prevalence_bucket_count} anchor={args.prevalence_anchor_count} "
            f"replay={args.prevalence_replay_count} score_pool={args.prevalence_score_pool_size} "
            f"min_zoo={args.prevalence_min_zoo_size} usage_penalty={args.prevalence_usage_penalty} "
            f"score_temperature={args.prevalence_score_temperature} global_cap={args.prevalence_global_cap} "
            f"ultrarare={args.prevalence_ultrarare_threshold} rare={args.prevalence_rare_threshold} "
            f"common={args.prevalence_common_threshold}",
            flush=True,
        )
        print(
            "[prompt_prevalence_bucket_counts] "
            + ", ".join(f"{name}:{count}" for name, count in sorted(bucket_counts.items())),
            flush=True,
        )
        print(
            "[prompt_prevalence_task_scores] "
            + ", ".join(f"{name}:{score:.3g}" for name, score in top_task),
            flush=True,
        )
        print(
            "[prompt_prevalence_positive_scores] "
            + ", ".join(f"{name}:{score:.3g}" for name, score in top_positive),
            flush=True,
        )
    training_args = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        max_steps=args.max_steps,
        report_to="none",
        logging_steps=1,
        save_strategy="no",
        bf16=args.model_id != "tiny",
        gradient_checkpointing=args.model_id != "tiny",
        optim="paged_adamw_8bit" if args.model_id != "tiny" else "adamw_torch",
        model_init_kwargs=model_init_kwargs,
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_func,
        args=training_args,
        train_dataset=dataset,
        peft_config=peft_config,
    )
    if args.eval_during_train_every_steps > 0:
        trainer.add_callback(FormulaZooPeriodicEvalCallback(args, reward_func))
        print(
            f"[eval_during_train_config] every_steps={args.eval_during_train_every_steps} "
            f"split={args.eval_during_train_split} "
            f"output_dir={args.eval_during_train_output_dir or args.output_dir}",
            flush=True,
        )
    result = trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    metrics = {
        key: (float(value) if isinstance(value, (int, float)) and math.isfinite(value) else value)
        for key, value in result.metrics.items()
    }
    print("[train_metrics]", metrics, flush=True)
    print("[last_log]", trainer.state.log_history[-1], flush=True)
    print(f"[zoo] final_loss={reward_func.current_loss():.5f} formulas={reward_func.formulas}", flush=True)
    if args.eval_after_train:
        eval_output = Path(args.eval_output) if args.eval_output else Path(args.output_dir) / f"metrics_{args.eval_split}.json"
        run_formula_zoo_eval(
            args,
            Path(args.output_dir) / "formula_zoo.json",
            eval_output,
            args.eval_split,
            label="eval_after_train",
        )
    print("TRL_PYHEALTH_FORMULA_ZOO_OK", flush=True)


if __name__ == "__main__":
    main()
