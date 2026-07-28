#!/usr/bin/env python3
"""Train TRL GRPO formulas for PyHealth multilabel tasks such as MIMIC-IV drug recommendation."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, hamming_loss, jaccard_score
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.utils.data import Dataset as TorchDataset
from transformers import AutoTokenizer, BitsAndBytesConfig, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from trl import GRPOConfig, GRPOTrainer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_trl_pyhealth_factor_zoo import split_by_existing_column, split_by_patient_three_way_pyhealth  # noqa: E402
from scripts.run_trl_pyhealth_formula_zoo import (  # noqa: E402
    ALLOWED_FUNCTIONS,
    FormulaParser,
    FormulaZooReward,
    build_model_and_tokenizer,
)


DEFAULT_LABELED_CACHE = ROOT / "datasets" / "cache" / "trl_pyhealth_mimic4" / "drug_recommendation_split_full.parquet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled-cache", default=str(DEFAULT_LABELED_CACHE))
    parser.add_argument("--label-prefix", default="drug_label_")
    parser.add_argument("--task-description", default="MIMIC-IV drug recommendation")
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "table12_mimic4_drug_formula_zoo"))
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
    parser.add_argument("--variable-limit", type=int, default=64)
    parser.add_argument("--prompt-variable-count", type=int, default=16)
    parser.add_argument("--dynamic-zoo-prompt", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prompt-zoo-size", type=int, default=12)
    parser.add_argument("--split-mode", choices=["split_column", "pyhealth_80_10_10"], default="split_column")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--reward-train-size", type=int, default=None)
    parser.add_argument("--reward-val-size", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--linear-model", choices=["sgd", "logistic"], default="sgd")
    parser.add_argument("--sgd-max-iter", type=int, default=300)
    parser.add_argument("--complexity-penalty", type=float, default=0.00002)
    parser.add_argument("--invalid-penalty", type=float, default=0.1)
    parser.add_argument("--duplicate-penalty", type=float, default=0.05)
    parser.add_argument("--batch-duplicate-penalty", type=float, default=0.05)
    parser.add_argument("--constant-penalty", type=float, default=0.1)
    parser.add_argument("--low-variance-penalty", type=float, default=0.05)
    parser.add_argument("--low-variance-dominance-threshold", type=float, default=0.99)
    parser.add_argument("--constant-std-threshold", type=float, default=1e-12)
    parser.add_argument("--max-mutual-correlation", type=float, default=0.98)
    parser.add_argument("--mutual-correlation-penalty", type=float, default=0.05)
    parser.add_argument("--family-new-bonus", type=float, default=0.01)
    parser.add_argument("--family-improvement-bonus", type=float, default=0.01)
    parser.add_argument("--family-repeat-penalty", type=float, default=0.02)
    parser.add_argument("--family-repeat-threshold", type=int, default=8)
    parser.add_argument("--family-improvement-epsilon", type=float, default=1e-5)
    parser.add_argument("--family-zoo-free-count", type=int, default=0)
    parser.add_argument("--family-zoo-soft-count", type=int, default=0)
    parser.add_argument("--family-zoo-repeat-penalty", type=float, default=0.0)
    parser.add_argument("--family-zoo-heavy-repeat-penalty", type=float, default=0.0)
    parser.add_argument("--family-zoo-repeat-min-improvement", type=float, default=0.001)
    parser.add_argument("--cleanup-temp-columns-every", type=int, default=20)
    parser.add_argument("--full-fit-top-k", type=int, default=0)
    parser.add_argument("--prescreen-reward-scale", type=float, default=0.01)
    parser.add_argument("--prescreen-min-score", type=float, default=0.0)
    parser.add_argument("--residual-aware-reward", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--residual-reward-scale", type=float, default=0.01)
    parser.add_argument("--residual-corr-penalty-scale", type=float, default=0.005)
    parser.add_argument("--min-zoo-improvement", type=float, default=1e-5)
    parser.add_argument("--replacement-eval-min-improvement", type=float, default=None)
    parser.add_argument("--max-zoo-size", type=int, default=64)
    parser.add_argument("--zoo-path", default=None)
    parser.add_argument("--zoo-update", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zoo-update-policy", choices=["append", "replace_when_full"], default="replace_when_full")
    parser.add_argument("--zoo-replacement-strategy", choices=["coefficient_prune", "exhaustive"], default="coefficient_prune")
    parser.add_argument("--eval-after-train", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--eval-split", choices=["val", "test"], default="test")
    parser.add_argument("--eval-output", default=None)
    return parser.parse_args()


def label_columns(df: pd.DataFrame, label_prefix: str) -> list[str]:
    labels = [column for column in df.columns if column.startswith(label_prefix)]
    if not labels:
        raise ValueError(f"No label columns found with prefix {label_prefix!r}")
    return labels


def numeric_feature_columns(df: pd.DataFrame, label_cols: Sequence[str]) -> list[str]:
    blocked = {"patient_id", "visit_id", "split", *label_cols}
    return [column for column in df.columns if column not in blocked and pd.api.types.is_numeric_dtype(df[column])]


def select_variables(df: pd.DataFrame, train: pd.DataFrame, label_cols: Sequence[str], variable_limit: int) -> list[str]:
    variables = numeric_feature_columns(df, label_cols)
    variances = train[variables].replace([np.inf, -np.inf], np.nan).var(numeric_only=True).sort_values(ascending=False)
    variables = [feature for feature in variances.index if float(variances[feature]) > 0]
    if variable_limit > 0:
        variables = variables[:variable_limit]
    if not variables:
        raise ValueError("No numeric variables are available for formula generation.")
    return variables


def multilabel_subsample(frame: pd.DataFrame, label_cols: Sequence[str], size: int | None, seed: int) -> pd.DataFrame:
    if size is None or size <= 0 or size >= len(frame):
        return frame.copy()
    y_count = frame.loc[:, list(label_cols)].sum(axis=1)
    bins = pd.cut(y_count, bins=[-1, 0, 1, 2, 4, np.inf], labels=False)
    parts = []
    rng = np.random.default_rng(seed)
    for group_value in sorted(pd.Series(bins).dropna().unique()):
        group = frame[bins == group_value]
        quota = max(1, int(round(len(group) / len(frame) * size)))
        quota = min(quota, len(group))
        parts.append(group.sample(n=quota, random_state=int(rng.integers(0, 1_000_000))))
    sampled = pd.concat(parts, axis=0)
    if len(sampled) > size:
        sampled = sampled.sample(n=size, random_state=seed)
    return sampled.sample(frac=1.0, random_state=seed).copy()


def clean_matrix(frame: pd.DataFrame, features: Sequence[str]) -> np.ndarray:
    values = frame.loc[:, list(features)].to_numpy(dtype=float)
    values[~np.isfinite(values)] = np.nan
    return values


def multilabel_bce(y_true: np.ndarray, prob: np.ndarray) -> float:
    prob = np.clip(prob.astype(float), 1e-7, 1.0 - 1e-7)
    y_true = y_true.astype(float)
    loss = -(y_true * np.log(prob) + (1.0 - y_true) * np.log(1.0 - prob))
    return float(loss.mean())


def multilabel_bce_batch_mean(y_true: np.ndarray, prob: np.ndarray, batch_size: int) -> float:
    losses = []
    for start in range(0, len(y_true), batch_size):
        losses.append(multilabel_bce(y_true[start : start + batch_size], prob[start : start + batch_size]))
    return float(np.mean(losses))


class MultilabelZooEvaluator:
    def __init__(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        label_cols: Sequence[str],
        eval_batch_size: int = 64,
        linear_model: str = "sgd",
        seed: int = 7,
        sgd_max_iter: int = 300,
    ):
        self.train = train
        self.val = val
        self.label_cols = list(label_cols)
        self.eval_batch_size = eval_batch_size
        self.linear_model = linear_model
        self.seed = seed
        self.sgd_max_iter = sgd_max_iter
        self.cache: dict[tuple[str, ...], float] = {}

    def predict(self, features: Sequence[str], eval_df: pd.DataFrame | None = None) -> np.ndarray:
        eval_df = self.val if eval_df is None else eval_df
        y_train = self.train[self.label_cols].to_numpy(dtype=int)
        if not features:
            prior = np.clip(y_train.mean(axis=0), 1e-7, 1.0 - 1e-7)
            return np.tile(prior.reshape(1, -1), (len(eval_df), 1))

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        x_train = scaler.fit_transform(imputer.fit_transform(clean_matrix(self.train, features)))
        x_eval = scaler.transform(imputer.transform(clean_matrix(eval_df, features)))
        prob = np.zeros((len(eval_df), len(self.label_cols)), dtype=float)

        for label_idx in range(len(self.label_cols)):
            y = y_train[:, label_idx]
            positive_rate = float(y.mean())
            if len(np.unique(y)) < 2:
                prob[:, label_idx] = np.clip(positive_rate, 1e-7, 1.0 - 1e-7)
                continue
            if self.linear_model == "logistic":
                model = LogisticRegression(max_iter=300, solver="lbfgs", class_weight=None)
            else:
                model = SGDClassifier(
                    loss="log_loss",
                    penalty="l2",
                    alpha=1e-4,
                    max_iter=self.sgd_max_iter,
                    tol=1e-3,
                    class_weight=None,
                    random_state=self.seed + label_idx,
                )
            model.fit(x_train, y)
            label_prob = model.predict_proba(x_eval)
            class_to_idx = {int(label): idx for idx, label in enumerate(model.classes_)}
            prob[:, label_idx] = label_prob[:, class_to_idx.get(1, 0)] if 1 in class_to_idx else positive_rate
        return np.clip(prob, 1e-7, 1.0 - 1e-7)

    def loss(self, features: Sequence[str]) -> float:
        key = tuple(sorted(dict.fromkeys(features)))
        if key not in self.cache:
            y_val = self.val[self.label_cols].to_numpy(dtype=int)
            self.cache[key] = multilabel_bce_batch_mean(y_val, self.predict(key), self.eval_batch_size)
        return self.cache[key]

    def coefficient_importance(self, features: Sequence[str]) -> dict[str, float]:
        key = tuple(dict.fromkeys(features))
        if not key:
            return {}
        y_train = self.train[self.label_cols].to_numpy(dtype=int)
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        x_train = scaler.fit_transform(imputer.fit_transform(clean_matrix(self.train, key)))
        scores = np.zeros(len(key), dtype=float)

        for label_idx in range(len(self.label_cols)):
            y = y_train[:, label_idx]
            if len(np.unique(y)) < 2:
                continue
            if self.linear_model == "logistic":
                model = LogisticRegression(max_iter=300, solver="lbfgs", class_weight=None)
            else:
                model = SGDClassifier(
                    loss="log_loss",
                    penalty="l2",
                    alpha=1e-4,
                    max_iter=self.sgd_max_iter,
                    tol=1e-3,
                    class_weight=None,
                    random_state=self.seed + label_idx,
                )
            model.fit(x_train, y)
            coef = np.asarray(model.coef_, dtype=float)
            scores += np.ravel(coef) ** 2
        return {feature: float(np.sqrt(value)) for feature, value in zip(key, scores)}


def build_prompt(
    variables: Sequence[str],
    task_description: str,
    current_formulas: Sequence[dict[str, object]],
    prompt_zoo_size: int = 12,
) -> str:
    examples = [
        "add(conditions_count, procedures_count)",
        "div(drugs_hist_count, add(conditions_count, 1))",
        "where(gt(drugs_hist_unique_count, 5), drugs_hist_unique_count, 0)",
        "mul(log1p_abs(conditions_unique_count), log1p_abs(procedures_unique_count))",
    ]
    lines = [
        f"Generate one short clinical formula for predicting {task_description}.",
        "Return exactly one formula line. Do not explain.",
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
    if current_formulas:
        lines.append(f"Current formula zoo, avoid repeating these recent {min(prompt_zoo_size, len(current_formulas))} formulas:")
        lines.extend(str(item["formula"]) for item in current_formulas[-prompt_zoo_size:])
    else:
        lines.append("Current formula zoo: empty")
    lines.append("Available variables:")
    lines.extend(str(variable) for variable in variables)
    lines.append("Examples:")
    lines.extend(examples)
    lines.append("Formula:")
    return "\n".join(lines)


class DynamicFormulaPromptDataset(TorchDataset):
    def __init__(
        self,
        variables: Sequence[str],
        args: argparse.Namespace,
        formula_provider,
    ):
        self.task_description = args.task_description
        self.prompt_zoo_size = args.prompt_zoo_size
        self.formula_provider = formula_provider
        rng = np.random.default_rng(args.seed)
        prompt_count = min(args.prompt_variable_count, len(variables))
        self.prompt_variables = [
            rng.choice(np.asarray(variables), size=prompt_count, replace=False).tolist()
            for _ in range(args.num_prompts)
        ]

    def __len__(self) -> int:
        return len(self.prompt_variables)

    def __getitem__(self, idx: int) -> dict[str, str]:
        return {
            "prompt": build_prompt(
                self.prompt_variables[idx],
                self.task_description,
                self.formula_provider(),
                self.prompt_zoo_size,
            )
        }


def build_dataset(variables: Sequence[str], args: argparse.Namespace, current_formulas: Sequence[dict[str, object]]) -> Dataset:
    rng = np.random.default_rng(args.seed)
    prompt_count = min(args.prompt_variable_count, len(variables))
    prompts = []
    for _ in range(args.num_prompts):
        prompt_vars = rng.choice(np.asarray(variables), size=prompt_count, replace=False).tolist()
        prompts.append(build_prompt(prompt_vars, args.task_description, current_formulas, args.prompt_zoo_size))
    return Dataset.from_dict({"prompt": prompts})


def multilabel_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float, eval_batch_size: int) -> dict[str, float | None]:
    pred = (prob >= threshold).astype(int)
    metrics: dict[str, float | None] = {
        "loss": multilabel_bce_batch_mean(y_true, prob, eval_batch_size),
        "loss_sample_mean": multilabel_bce(y_true, prob),
        "jaccard_samples": float(jaccard_score(y_true, pred, average="samples", zero_division=0)),
        "f1_samples": float(f1_score(y_true, pred, average="samples", zero_division=0)),
        "f1_micro": float(f1_score(y_true, pred, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "accuracy_flat": float(accuracy_score(y_true.reshape(-1), pred.reshape(-1))),
        "hamming_loss": float(hamming_loss(y_true, pred)),
        "positive_labels_per_sample_true": float(y_true.sum(axis=1).mean()),
        "positive_labels_per_sample_pred": float(pred.sum(axis=1).mean()),
    }
    try:
        metrics["pr_auc_samples"] = float(average_precision_score(y_true, prob, average="samples"))
    except ValueError:
        metrics["pr_auc_samples"] = None
    return metrics


def evaluate_formula_zoo(
    train: pd.DataFrame,
    eval_df: pd.DataFrame,
    label_cols: Sequence[str],
    formula_zoo_path: Path,
    variables: Sequence[str],
    args: argparse.Namespace,
) -> dict[str, object]:
    parser = FormulaParser(variables=variables)
    payload = json.loads(formula_zoo_path.read_text()) if formula_zoo_path.exists() else {"formulas": []}
    features = []
    for item in payload.get("formulas", []):
        name = str(item["name"])
        parsed = parser.parse(str(item["formula"]))
        train[name] = parser.evaluate(parsed, train, min_finite_count=0)
        eval_df[name] = parser.evaluate(parsed, eval_df, min_finite_count=0)
        features.append(name)

    y_eval = eval_df[list(label_cols)].to_numpy(dtype=int)
    baseline_evaluator = MultilabelZooEvaluator(
        train=train,
        val=eval_df,
        label_cols=label_cols,
        eval_batch_size=args.eval_batch_size,
        linear_model=args.linear_model,
        seed=args.seed,
        sgd_max_iter=args.sgd_max_iter,
    )
    formula_evaluator = MultilabelZooEvaluator(
        train=train,
        val=eval_df,
        label_cols=label_cols,
        eval_batch_size=args.eval_batch_size,
        linear_model=args.linear_model,
        seed=args.seed,
        sgd_max_iter=args.sgd_max_iter,
    )
    return {
        "task_kind": "multilabel",
        "label_count": len(label_cols),
        "threshold": args.threshold,
        "eval_split": args.eval_split,
        "train_rows": len(train),
        "eval_rows": len(eval_df),
        "zoo_size": len(features),
        "zoo_loss_recorded": payload.get("loss"),
        "baseline": multilabel_metrics(y_eval, baseline_evaluator.predict([]), args.threshold, args.eval_batch_size),
        "formula_zoo": multilabel_metrics(
            y_eval,
            formula_evaluator.predict(features),
            args.threshold,
            args.eval_batch_size,
        ),
    }


def main() -> None:
    args = parse_args()
    df = pd.read_parquet(args.labeled_cache)
    label_cols = label_columns(df, args.label_prefix)
    if args.split_mode == "split_column":
        train, val, test = split_by_existing_column(df)
    else:
        train, val, test = split_by_patient_three_way_pyhealth(df, seed=args.seed)

    variables = select_variables(df, train, label_cols, args.variable_limit)
    keep_cols = list(
        dict.fromkeys(
            [column for column in ("patient_id", "visit_id", "split") if column in df.columns]
            + list(label_cols)
            + list(variables)
        )
    )
    df = df.loc[:, keep_cols].copy()
    train = train.loc[:, keep_cols].copy()
    val = val.loc[:, keep_cols].copy()
    test = test.loc[:, keep_cols].copy()
    reward_train = multilabel_subsample(train, label_cols, args.reward_train_size, args.seed + 101)
    reward_val = multilabel_subsample(val, label_cols, args.reward_val_size, args.seed + 202)
    evaluator = MultilabelZooEvaluator(
        train=reward_train.copy(),
        val=reward_val.copy(),
        label_cols=label_cols,
        eval_batch_size=args.eval_batch_size,
        linear_model=args.linear_model,
        seed=args.seed,
        sgd_max_iter=args.sgd_max_iter,
    )
    output_dir = Path(args.output_dir)
    parser = FormulaParser(variables=variables)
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
        zoo_path=Path(args.zoo_path) if args.zoo_path else None,
    )
    print(
        f"[data] rows={len(df)} train={len(train)} val={len(val)} test={len(test)} "
        f"labels={len(label_cols)} variables={len(variables)} split_mode={args.split_mode} "
        f"linear_model={args.linear_model}",
        flush=True,
    )
    print(f"[reward_data] train={len(reward_train)} val={len(reward_val)} full_train={len(train)} full_val={len(val)}", flush=True)
    print(f"[zoo] initial_loss={reward_func.current_loss():.5f} formulas={len(reward_func.formulas)}", flush=True)
    print("[variables] " + ", ".join(variables[: args.prompt_variable_count]), flush=True)

    model, tokenizer, peft_config, model_init_kwargs = build_model_and_tokenizer(args, variables)
    if args.dynamic_zoo_prompt:
        dataset = DynamicFormulaPromptDataset(variables, args, formula_provider=lambda: reward_func.formulas)
    else:
        dataset = build_dataset(variables, args, reward_func.formulas)
    print(
        f"[prompt] dynamic_zoo={args.dynamic_zoo_prompt} prompt_zoo_size={args.prompt_zoo_size} "
        f"num_prompts={len(dataset)}",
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
    result = trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("[train_metrics]", result.metrics, flush=True)
    print("[last_log]", trainer.state.log_history[-1], flush=True)
    print(f"[zoo] final_loss={reward_func.current_loss():.5f} formulas={reward_func.formulas}", flush=True)

    if args.eval_after_train:
        eval_df = val if args.eval_split == "val" else test
        eval_output = Path(args.eval_output) if args.eval_output else Path(args.output_dir) / f"metrics_{args.eval_split}.json"
        result_payload = evaluate_formula_zoo(
            train=train.copy(),
            eval_df=eval_df.copy(),
            label_cols=label_cols,
            formula_zoo_path=Path(args.output_dir) / "formula_zoo.json",
            variables=variables,
            args=args,
        )
        text = json.dumps(result_payload, indent=2, sort_keys=True) + "\n"
        print(text, end="", flush=True)
        eval_output.parent.mkdir(parents=True, exist_ok=True)
        eval_output.write_text(text)
    print("TRL_PYHEALTH_MULTILABEL_FORMULA_ZOO_OK", flush=True)


if __name__ == "__main__":
    main()
