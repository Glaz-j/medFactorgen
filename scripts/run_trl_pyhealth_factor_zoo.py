#!/usr/bin/env python3
"""Train a TRL GRPO feature selector with an AlphaGen-style factor zoo reward."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoTokenizer, BitsAndBytesConfig, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from trl import GRPOConfig, GRPOTrainer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELED_CACHE = ROOT / "datasets" / "cache" / "trl_pyhealth_los" / "eicu_los_continuous24_labeled.parquet"

DEFAULT_CANDIDATES = [
    "formula_bun_creatinine_ratio",
    "formula_shock_index_hr_over_sbp",
    "formula_pf_ratio",
    "formula_partial_sofa_like",
    "formula_news2_vitals_like",
    "lab_lactate_labresult_mean",
    "vp_heartrate_mean",
    "apache_creatinine",
]


@dataclass(frozen=True)
class TaskSpec:
    target_col: str
    classes: tuple[int, ...]
    kind: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled-cache", default=str(DEFAULT_LABELED_CACHE))
    parser.add_argument("--target-col", default="long_los")
    parser.add_argument("--task-description", default="long ICU length of stay")
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "trl_pyhealth_factor_zoo"))
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--model-id", default="tiny")
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-peft", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--max-completion-length", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-prompts", type=int, default=24)
    parser.add_argument("--candidate-pool-size", type=int, default=8)
    parser.add_argument("--candidate-source", choices=["default", "all_numeric"], default="default")
    parser.add_argument("--candidate-limit", type=int, default=64)
    parser.add_argument(
        "--class-weight",
        choices=["balanced", "none"],
        default="none",
        help="Default is none so the surrogate model optimizes the same unweighted task log-loss used by reward.",
    )
    parser.add_argument("--complexity-penalty", type=float, default=0.001)
    parser.add_argument("--duplicate-penalty", type=float, default=0.05)
    parser.add_argument("--invalid-penalty", type=float, default=0.1)
    parser.add_argument(
        "--format-reward-weight",
        type=float,
        default=0.0,
        help="Optional small shaping term for concise letter answers. Keep 0.0 for pure task-loss reward.",
    )
    parser.add_argument("--zoo-update", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-zoo-improvement", type=float, default=1e-4)
    parser.add_argument("--max-zoo-size", type=int, default=128)
    parser.add_argument(
        "--zoo-update-policy",
        choices=["append", "replace_when_full"],
        default="replace_when_full",
        help="append preserves the old add-only pool; replace_when_full greedily swaps out one factor when the zoo is full.",
    )
    parser.add_argument("--zoo-path", default=None)
    return parser.parse_args()


def split_by_patient(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    patients = np.array(sorted(df["patient_id"].astype(str).unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    split = max(1, int(0.8 * len(patients)))
    train_patients = set(patients[:split])
    train = df[df["patient_id"].astype(str).isin(train_patients)].copy()
    val = df[~df["patient_id"].astype(str).isin(train_patients)].copy()
    return train, val


def split_by_patient_three_way_pyhealth(
    df: pd.DataFrame,
    seed: int,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Match PyHealth's patient split: preserve first-seen patient order, shuffle, then 80/10/10."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("ratios must sum to 1.0")
    patients = list(dict.fromkeys(df["patient_id"].astype(str).tolist()))
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)
    n = len(patients)
    train_patients = set(patients[: int(n * ratios[0])])
    val_patients = set(patients[int(n * ratios[0]) : int(n * (ratios[0] + ratios[1]))])
    test_patients = set(patients[int(n * (ratios[0] + ratios[1])) :])

    patient_ids = df["patient_id"].astype(str)
    train = df[patient_ids.isin(train_patients)].copy()
    val = df[patient_ids.isin(val_patients)].copy()
    test = df[patient_ids.isin(test_patients)].copy()
    return train, val, test


def split_by_existing_column(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if "split" not in df.columns:
        raise ValueError("split column not found")
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("split column must contain non-empty train/val/test rows")
    return train, val, test


def binary_cross_entropy_from_prob(y_true: np.ndarray, prob: np.ndarray) -> np.ndarray:
    prob = np.clip(prob.astype(float), 1e-7, 1.0 - 1e-7)
    y_true = y_true.astype(float)
    return -(y_true * np.log(prob) + (1.0 - y_true) * np.log(1.0 - prob))


def pyhealth_batch_mean_loss(
    y_true: np.ndarray,
    prob: np.ndarray,
    classes: Sequence[int],
    batch_size: int,
) -> float:
    """Approximate PyHealth Trainer.inference loss: mean of per-batch torch loss.item()."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    losses = []
    if len(classes) == 2:
        per_sample_loss = binary_cross_entropy_from_prob(y_true, prob[:, 1])
    else:
        class_to_idx = {klass: idx for idx, klass in enumerate(classes)}
        target_idx = np.array([class_to_idx[int(value)] for value in y_true])
        clipped = np.clip(prob.astype(float), 1e-7, 1.0)
        per_sample_loss = -np.log(clipped[np.arange(len(y_true)), target_idx])

    for start in range(0, len(per_sample_loss), batch_size):
        losses.append(float(per_sample_loss[start : start + batch_size].mean()))
    return float(np.mean(losses))


def infer_task(df: pd.DataFrame, target_col: str) -> TaskSpec:
    classes = tuple(int(value) for value in sorted(pd.Series(df[target_col]).dropna().unique()))
    if len(classes) < 2:
        raise ValueError(f"target column {target_col!r} has fewer than two classes")
    return TaskSpec(target_col=target_col, classes=classes, kind="binary" if len(classes) == 2 else "multiclass")


def clean_matrix(frame: pd.DataFrame, features: Sequence[str]) -> np.ndarray:
    values = frame.loc[:, list(features)].to_numpy(dtype=float)
    values[~np.isfinite(values)] = np.nan
    return values


class FactorZooEvaluator:
    """Evaluate validation task loss for a current factor zoo plus a proposed factor."""

    def __init__(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        task: TaskSpec,
        class_weight: str = "none",
        loss_reduction: str = "sample_mean",
        eval_batch_size: int = 64,
    ):
        self.train = train
        self.val = val
        self.task = task
        self.class_weight = None if class_weight == "none" else class_weight
        self.loss_reduction = loss_reduction
        self.eval_batch_size = eval_batch_size
        self.cache: dict[tuple[str, ...], float] = {}
        self.prob_cache: dict[tuple[tuple[str, ...], str], np.ndarray] = {}

    def loss(self, features: Sequence[str]) -> float:
        key = tuple(sorted(dict.fromkeys(features)))
        if key in self.cache:
            return self.cache[key]

        y_train = self.train[self.task.target_col].to_numpy(dtype=int)
        y_val = self.val[self.task.target_col].to_numpy(dtype=int)
        if len(key) == 0:
            model = DummyClassifier(strategy="prior")
            model.fit(np.zeros((len(y_train), 1)), y_train)
            prob = model.predict_proba(np.zeros((len(y_val), 1)))
            model_classes = tuple(int(value) for value in model.classes_)
        else:
            model = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=500,
                            class_weight=self.class_weight,
                            solver="lbfgs",
                        ),
                    ),
                ]
            )
            model.fit(clean_matrix(self.train, key), y_train)
            prob = model.predict_proba(clean_matrix(self.val, key))
            model_classes = tuple(int(value) for value in model.named_steps["clf"].classes_)

        aligned = np.zeros((len(y_val), len(self.task.classes)), dtype=float)
        class_to_idx = {klass: idx for idx, klass in enumerate(self.task.classes)}
        for prob_idx, klass in enumerate(model_classes):
            if klass in class_to_idx:
                aligned[:, class_to_idx[klass]] = prob[:, prob_idx]
        row_sum = aligned.sum(axis=1, keepdims=True)
        aligned = np.divide(
            aligned,
            row_sum,
            out=np.full_like(aligned, 1.0 / len(self.task.classes)),
            where=row_sum > 0,
        )
        if self.loss_reduction == "pyhealth_batch_mean":
            value = pyhealth_batch_mean_loss(y_val, aligned, self.task.classes, self.eval_batch_size)
        elif self.loss_reduction == "sample_mean":
            value = float(log_loss(y_val, aligned, labels=list(self.task.classes)))
        else:
            raise ValueError(f"Unknown loss_reduction: {self.loss_reduction}")
        self.cache[key] = value
        return value

    def predict_proba(self, features: Sequence[str], split: str = "val") -> np.ndarray:
        key = tuple(sorted(dict.fromkeys(features)))
        cache_key = (key, split)
        if cache_key in self.prob_cache:
            return self.prob_cache[cache_key]

        y_train = self.train[self.task.target_col].to_numpy(dtype=int)
        if split == "train":
            frame = self.train
        elif split == "val":
            frame = self.val
        else:
            raise ValueError(f"Unknown prediction split: {split}")

        if len(key) == 0:
            model = DummyClassifier(strategy="prior")
            model.fit(np.zeros((len(y_train), 1)), y_train)
            prob = model.predict_proba(np.zeros((len(frame), 1)))
            model_classes = tuple(int(value) for value in model.classes_)
        else:
            model = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=500,
                            class_weight=self.class_weight,
                            solver="lbfgs",
                        ),
                    ),
                ]
            )
            model.fit(clean_matrix(self.train, key), y_train)
            prob = model.predict_proba(clean_matrix(frame, key))
            model_classes = tuple(int(value) for value in model.named_steps["clf"].classes_)

        aligned = np.zeros((len(frame), len(self.task.classes)), dtype=float)
        class_to_idx = {klass: idx for idx, klass in enumerate(self.task.classes)}
        for prob_idx, klass in enumerate(model_classes):
            if klass in class_to_idx:
                aligned[:, class_to_idx[klass]] = prob[:, prob_idx]
        row_sum = aligned.sum(axis=1, keepdims=True)
        aligned = np.divide(
            aligned,
            row_sum,
            out=np.full_like(aligned, 1.0 / len(self.task.classes)),
            where=row_sum > 0,
        )
        self.prob_cache[cache_key] = aligned
        return aligned

    def coefficient_importance(self, features: Sequence[str]) -> dict[str, float]:
        """Fit the current linear surrogate once and return per-feature coefficient norms.

        Features are imputed and standardized before fitting, so coefficient magnitudes are
        comparable across formulas. For multiclass tasks, use the L2 norm across class heads.
        """
        key = tuple(dict.fromkeys(features))
        if not key:
            return {}
        y_train = self.train[self.task.target_col].to_numpy(dtype=int)
        model = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=500,
                        class_weight=self.class_weight,
                        solver="lbfgs",
                    ),
                ),
            ]
        )
        model.fit(clean_matrix(self.train, key), y_train)
        coef = np.asarray(model.named_steps["clf"].coef_, dtype=float)
        if coef.ndim == 1:
            values = np.abs(coef)
        else:
            values = np.linalg.norm(coef, axis=0)
        return {feature: float(value) for feature, value in zip(key, values)}


class FactorZooReward:
    """Reward = validation loss improvement from adding a factor to the current zoo."""

    def __init__(
        self,
        evaluator: FactorZooEvaluator,
        candidates: Iterable[str],
        output_dir: Path,
        complexity_penalty: float,
        duplicate_penalty: float,
        invalid_penalty: float,
        format_reward_weight: float,
        zoo_update: bool,
        min_zoo_improvement: float,
        max_zoo_size: int,
        zoo_update_policy: str,
        zoo_path: Path | None = None,
    ):
        self.__name__ = "factor_zoo_loss_improvement_reward"
        self.evaluator = evaluator
        self.candidates = list(dict.fromkeys(candidates))
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.zoo_path = zoo_path or self.output_dir / "factor_zoo.json"
        self.history_path = self.output_dir / "factor_zoo_history.jsonl"
        self.complexity_penalty = complexity_penalty
        self.duplicate_penalty = duplicate_penalty
        self.invalid_penalty = invalid_penalty
        self.format_reward_weight = format_reward_weight
        self.zoo_update = zoo_update
        self.min_zoo_improvement = min_zoo_improvement
        self.max_zoo_size = max_zoo_size
        self.zoo_update_policy = zoo_update_policy
        self.zoo: list[str] = self._load_zoo()
        self.step = 0
        self._save_zoo()

    def current_loss(self) -> float:
        return self.evaluator.loss(self.zoo)

    def _best_fixed_size_zoo(self, zoo: Sequence[str]) -> tuple[list[str], str, float]:
        if len(zoo) <= self.max_zoo_size:
            raise ValueError("replacement requires more factors than max_zoo_size")
        best_zoo: list[str] | None = None
        dropped_feature: str | None = None
        best_loss = math.inf
        for drop_idx, feature in enumerate(zoo):
            trial = [candidate for idx, candidate in enumerate(zoo) if idx != drop_idx]
            if len(trial) > self.max_zoo_size:
                continue
            trial_loss = self.evaluator.loss(trial)
            if trial_loss < best_loss:
                best_loss = trial_loss
                best_zoo = trial
                dropped_feature = str(feature)
        if best_zoo is None or dropped_feature is None:
            raise RuntimeError("failed to build replacement zoo")
        return best_zoo, dropped_feature, best_loss

    def _load_zoo(self) -> list[str]:
        if not self.zoo_path.exists():
            return []
        payload = json.loads(self.zoo_path.read_text())
        loaded = payload.get("zoo", [])
        if not isinstance(loaded, list):
            raise ValueError(f"Invalid zoo file: {self.zoo_path}")
        candidate_set = set(self.candidates)
        return [str(feature) for feature in loaded if str(feature) in candidate_set]

    def _extract_feature(self, completion: str, choice_features: Sequence[str]) -> tuple[str | None, bool, bool]:
        text = completion.strip()
        match = re.search(r"\b([A-Z])\b", text.upper())
        if match:
            idx = ord(match.group(1)) - ord("A")
            if 0 <= idx < len(choice_features):
                concise = len(text.split()) <= 3
                return choice_features[idx], True, concise

        for feature in choice_features:
            if feature in text:
                return feature, False, False
        tokens = set(re.findall(r"[A-Za-z0-9_]+", text))
        for feature in choice_features:
            if feature in tokens:
                return feature, False, False
        return None, False, False

    def _complexity(self, feature: str) -> float:
        return max(1.0, float(feature.count("_") + 1))

    def _save_zoo(self) -> None:
        payload = {
            "zoo": self.zoo,
            "loss": self.evaluator.loss(self.zoo),
            "size": len(self.zoo),
        }
        self.zoo_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def _append_history(self, records: list[dict]) -> None:
        with self.history_path.open("a") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

    def __call__(self, completions: List[str], choice_features: List[List[str]], **_: object) -> List[float]:
        base_zoo = list(self.zoo)
        base_loss = self.evaluator.loss(base_zoo)
        rewards: list[float] = []
        records: list[dict] = []
        best_record: dict | None = None

        for completion, choices in zip(completions, choice_features):
            feature, used_letter, concise = self._extract_feature(completion, choices)
            invalid = feature is None
            duplicate = bool(feature in base_zoo) if feature is not None else False
            proposed_zoo = base_zoo if invalid or duplicate else base_zoo + [feature]
            proposed_loss = self.evaluator.loss(proposed_zoo)
            raw_improvement = base_loss - proposed_loss

            reward = raw_improvement
            if feature is None:
                reward -= self.invalid_penalty
            elif duplicate:
                reward -= self.duplicate_penalty
            else:
                reward -= self.complexity_penalty * self._complexity(feature)
            reward += self.format_reward_weight * float(used_letter and concise)

            record = {
                "step": self.step,
                "completion": completion.strip(),
                "feature": feature,
                "zoo_before": base_zoo,
                "base_loss": base_loss,
                "proposed_loss": proposed_loss,
                "raw_improvement": raw_improvement,
                "reward": reward,
                "duplicate": duplicate,
                "invalid": invalid,
            }
            records.append(record)
            rewards.append(float(reward))

            if not invalid and not duplicate:
                if best_record is None or raw_improvement > float(best_record["raw_improvement"]):
                    best_record = record

        if self.zoo_update and best_record is not None:
            candidate_feature = str(best_record["feature"])
            raw_improvement = float(best_record["raw_improvement"])
            update_event: dict | None = None
            if len(self.zoo) < self.max_zoo_size and raw_improvement >= self.min_zoo_improvement:
                self.zoo.append(candidate_feature)
                update_event = {
                    "step": self.step,
                    "event": "zoo_add",
                    "feature": best_record["feature"],
                    "improvement": best_record["raw_improvement"],
                    "new_zoo": self.zoo,
                    "new_loss": self.evaluator.loss(self.zoo),
                }
            elif self.zoo_update_policy == "replace_when_full" and len(self.zoo) >= self.max_zoo_size:
                replacement_zoo, dropped_feature, replacement_loss = self._best_fixed_size_zoo(
                    [*self.zoo, candidate_feature]
                )
                replacement_improvement = base_loss - replacement_loss
                if replacement_improvement >= self.min_zoo_improvement:
                    self.zoo = replacement_zoo
                    update_event = {
                        "step": self.step,
                        "event": "zoo_replace",
                        "feature": best_record["feature"],
                        "dropped_feature": dropped_feature,
                        "candidate_improvement": best_record["raw_improvement"],
                        "replacement_improvement": replacement_improvement,
                        "new_zoo": self.zoo,
                        "new_loss": replacement_loss,
                    }

            if update_event is not None:
                records.append(update_event)
                self._save_zoo()

        self._append_history(records)
        debug = [
            (
                record["completion"],
                record["feature"],
                round(float(record["raw_improvement"]), 5),
                round(float(record["reward"]), 5),
            )
            for record in records
            if "completion" in record
        ]
        print(f"[reward] base_loss={base_loss:.5f} zoo={base_zoo} {debug}", flush=True)
        self.step += 1
        return rewards


def numeric_feature_columns(df: pd.DataFrame, target_col: str) -> list[str]:
    blocked = {"patient_id", "visit_id", "split", target_col, "los", "long_los", "mortality", "readmission"}
    features = []
    for column in df.columns:
        if column in blocked:
            continue
        if pd.api.types.is_numeric_dtype(df[column]):
            features.append(column)
    return features


def select_candidates(args: argparse.Namespace, df: pd.DataFrame, train: pd.DataFrame) -> list[str]:
    if args.candidate_source == "default":
        candidates = [feature for feature in DEFAULT_CANDIDATES if feature in df.columns]
    else:
        candidates = numeric_feature_columns(df, args.target_col)
        variances = train[candidates].replace([np.inf, -np.inf], np.nan).var(numeric_only=True).sort_values(ascending=False)
        candidates = [feature for feature in variances.index if float(variances[feature]) > 0]

    if args.candidate_limit > 0:
        candidates = candidates[: args.candidate_limit]
    if not candidates:
        raise ValueError("No candidate features are available for this task.")
    return candidates


def build_prompt(choice_features: Sequence[str], task_description: str, current_zoo: Sequence[str] | None = None) -> str:
    lines = [
        f"Choose the clinical factor that most improves validation task loss for predicting {task_description}.",
        "Answer with exactly one capital letter and no explanation.",
    ]
    if current_zoo:
        lines.append("Current factor zoo: " + ", ".join(current_zoo))
    else:
        lines.append("Current factor zoo: empty")
    for idx, feature in enumerate(choice_features):
        lines.append(f"{chr(ord('A') + idx)}. {feature}")
    lines.append("Answer:")
    return "\n".join(lines)


def build_dataset(candidates: Sequence[str], args: argparse.Namespace, current_zoo: Sequence[str]) -> Dataset:
    rng = np.random.default_rng(args.seed)
    prompts = []
    choice_features = []
    pool_size = min(args.candidate_pool_size, len(candidates), 26)
    for _ in range(args.num_prompts):
        choices = rng.choice(np.array(candidates), size=pool_size, replace=False).tolist()
        prompts.append(build_prompt(choices, args.task_description, current_zoo=current_zoo))
        choice_features.append(choices)
    return Dataset.from_dict({"prompt": prompts, "choice_features": choice_features})


def build_tokenizer(candidates: List[str]) -> PreTrainedTokenizerFast:
    base_tokens = [
        "<pad>",
        "<eos>",
        "<unk>",
        "Choose",
        "clinical",
        "factor",
        "loss",
        "Answer",
        ":",
    ] + [chr(ord("A") + idx) for idx in range(26)]
    vocab = {token: idx for idx, token in enumerate(dict.fromkeys(base_tokens + candidates))}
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
        n_positions=256,
        n_ctx=256,
        n_embd=64,
        n_layer=1,
        n_head=2,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return GPT2LMHeadModel(config)


def build_model_and_tokenizer(args: argparse.Namespace, candidates: List[str]):
    if args.model_id == "tiny":
        tokenizer = build_tokenizer(candidates)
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
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
    return args.model_id, tokenizer, peft_config, model_init_kwargs


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.labeled_cache)
    if args.target_col not in df.columns:
        raise ValueError(f"target column {args.target_col!r} not found in {args.labeled_cache}")
    train, val = split_by_patient(df, seed=args.seed)
    task = infer_task(df, args.target_col)
    candidates = select_candidates(args, df, train)
    evaluator = FactorZooEvaluator(train=train, val=val, task=task, class_weight=args.class_weight)
    output_dir = Path(args.output_dir)
    reward_func = FactorZooReward(
        evaluator=evaluator,
        candidates=candidates,
        output_dir=output_dir,
        complexity_penalty=args.complexity_penalty,
        duplicate_penalty=args.duplicate_penalty,
        invalid_penalty=args.invalid_penalty,
        format_reward_weight=args.format_reward_weight,
        zoo_update=args.zoo_update,
        min_zoo_improvement=args.min_zoo_improvement,
        max_zoo_size=args.max_zoo_size,
        zoo_update_policy=args.zoo_update_policy,
        zoo_path=Path(args.zoo_path) if args.zoo_path else None,
    )

    print(
        f"[data] rows={len(df)} train={len(train)} val={len(val)} "
        f"target={args.target_col} kind={task.kind} classes={task.classes} candidates={len(candidates)}",
        flush=True,
    )
    print(f"[zoo] initial_loss={reward_func.current_loss():.5f} zoo={reward_func.zoo}", flush=True)
    for feature in candidates[: min(16, len(candidates))]:
        improvement = evaluator.loss([]) - evaluator.loss([feature])
        print(f"[candidate] {feature} loss_delta={improvement:.5f}", flush=True)

    model, tokenizer, peft_config, model_init_kwargs = build_model_and_tokenizer(args, candidates)
    dataset = build_dataset(candidates, args, current_zoo=reward_func.zoo)
    training_args = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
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
    result = trainer.train()
    metrics = {
        key: (float(value) if isinstance(value, (int, float)) and math.isfinite(value) else value)
        for key, value in result.metrics.items()
    }
    print("[train_metrics]", metrics, flush=True)
    print("[last_log]", trainer.state.log_history[-1], flush=True)
    print(f"[zoo] final_loss={reward_func.current_loss():.5f} zoo={reward_func.zoo}", flush=True)
    print("TRL_PYHEALTH_FACTOR_ZOO_OK", flush=True)


if __name__ == "__main__":
    main()
