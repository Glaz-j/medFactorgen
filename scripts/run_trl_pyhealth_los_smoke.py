#!/usr/bin/env python3
"""Run a tiny TRL GRPO smoke test using PyHealth eICU LOS-derived rewards."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labeled-cache", default=str(DEFAULT_LABELED_CACHE))
    parser.add_argument("--target-col", default="long_los")
    parser.add_argument("--task-description", default="long ICU length of stay")
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "trl_pyhealth_los_smoke"))
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--model-id",
        default="tiny",
        help="Use 'tiny' for the offline test model, or a Hugging Face model id such as Qwen/Qwen3-4B-Instruct-2507.",
    )
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-peft", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--per-device-train-batch-size", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=2)
    parser.add_argument("--max-completion-length", type=int, default=24)
    parser.add_argument(
        "--prompt-style",
        choices=["feature_name", "letter"],
        default="feature_name",
        help="feature_name asks for a raw feature name; letter asks for an A-H choice and maps it to a feature.",
    )
    parser.add_argument(
        "--format-reward-weight",
        type=float,
        default=0.2,
        help="Extra reward weight for concise valid outputs in letter mode.",
    )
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


class LosFeatureReward:
    """Scores generated feature names by single-feature validation AUROC."""

    def __init__(
        self,
        train: pd.DataFrame,
        val: pd.DataFrame,
        candidates: Iterable[str],
        target_col: str = "long_los",
        prompt_style: str = "feature_name",
        format_reward_weight: float = 0.2,
    ):
        self.__name__ = "los_feature_auc_reward"
        self.train = train
        self.val = val
        self.target_col = target_col
        self.candidates = [candidate for candidate in candidates if candidate in train.columns]
        if not self.candidates:
            raise ValueError("No candidate features are present in the labeled table.")
        self.cache: Dict[str, float] = {}
        self.prompt_style = prompt_style
        self.format_reward_weight = format_reward_weight
        self.choice_to_feature = {chr(ord("A") + idx): feature for idx, feature in enumerate(self.candidates)}

    def _extract_feature(self, completion: str) -> tuple[str | None, bool]:
        text = completion.strip()
        if self.prompt_style == "letter":
            match = re.search(r"\b([A-H])\b", text.upper())
            if match:
                return self.choice_to_feature.get(match.group(1)), True

        for feature in self.candidates:
            if feature in completion:
                return feature, False
        tokens = set(re.findall(r"[A-Za-z0-9_]+", completion))
        for feature in self.candidates:
            if feature in tokens:
                return feature, False
        return None, False

    def _score_feature(self, feature: str) -> float:
        if feature in self.cache:
            return self.cache[feature]

        x_train = self.train[[feature]].to_numpy(dtype=float)
        y_train = self.train[self.target_col].to_numpy(dtype=int)
        x_val = self.val[[feature]].to_numpy(dtype=float)
        y_val = self.val[self.target_col].to_numpy(dtype=int)
        if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
            score = 0.0
        else:
            model = LogisticRegression(max_iter=200, class_weight="balanced")
            model.fit(x_train, y_train)
            prob = model.predict_proba(x_val)[:, 1]
            auc = float(roc_auc_score(y_val, prob))
            score = max(auc, 1.0 - auc)

        score = float(np.clip(score, 0.0, 1.0))
        self.cache[feature] = score
        return score

    def __call__(self, completions: List[str], **_: object) -> List[float]:
        rewards = []
        debug = []
        for completion in completions:
            feature, used_letter = self._extract_feature(completion)
            if feature is None:
                reward = 0.0
            else:
                score = self._score_feature(feature)
                if self.prompt_style == "letter":
                    auc_values = [self._score_feature(candidate) for candidate in self.candidates]
                    lo = min(auc_values)
                    hi = max(auc_values)
                    if hi > lo:
                        score = (score - lo) / (hi - lo)
                    else:
                        score = 0.0
                    concise = len(completion.strip().split()) <= 3
                    format_reward = float(used_letter and concise)
                    reward = (1.0 - self.format_reward_weight) * score + self.format_reward_weight * format_reward
                else:
                    reward = score
                    reward -= min(0.05, 0.002 * max(0, len(completion.split()) - 1))
                reward = max(0.0, reward)
            rewards.append(float(reward))
            debug.append((completion.strip(), feature, round(float(reward), 4)))
        print("[reward]", debug, flush=True)
        return rewards


def build_tokenizer(candidates: List[str]) -> PreTrainedTokenizerFast:
    base_tokens = [
        "<pad>",
        "<eos>",
        "<unk>",
        "choose",
        "one",
        "clinical",
        "feature",
        "for",
        "long",
        "LOS",
        ":",
    ]
    vocab = {token: idx for idx, token in enumerate(base_tokens + candidates)}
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
        n_positions=64,
        n_ctx=64,
        n_embd=48,
        n_layer=1,
        n_head=2,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return GPT2LMHeadModel(config)


def build_prompt(candidates: List[str], prompt_style: str, task_description: str) -> str:
    if prompt_style == "letter":
        lines = [
            f"Choose the single best clinical feature for predicting {task_description}.",
            "Answer with exactly one capital letter and no explanation.",
        ]
        for idx, candidate in enumerate(candidates):
            lines.append(f"{chr(ord('A') + idx)}. {candidate}")
        lines.append("Answer:")
        return "\n".join(lines)

    return (
        f"Select exactly one clinical feature name for predicting {task_description}. "
        "Return only the feature name. Candidates: "
        + ", ".join(candidates)
        + "\nFeature:"
    )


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
    candidates = [feature for feature in DEFAULT_CANDIDATES if feature in df.columns]
    reward_func = LosFeatureReward(
        train=train,
        val=val,
        candidates=candidates,
        target_col=args.target_col,
        prompt_style=args.prompt_style,
        format_reward_weight=args.format_reward_weight,
    )

    print(
        f"[data] rows={len(df)} train={len(train)} val={len(val)} "
        f"{args.target_col}_rate={df[args.target_col].mean():.3f} candidates={len(candidates)}",
        flush=True,
    )
    for feature in candidates:
        print(f"[candidate] {feature} reward={reward_func._score_feature(feature):.4f}", flush=True)

    model, tokenizer, peft_config, model_init_kwargs = build_model_and_tokenizer(args, candidates)
    prompt = (
        "choose one clinical feature for long LOS :"
        if args.model_id == "tiny"
        else build_prompt(candidates, prompt_style=args.prompt_style, task_description=args.task_description)
    )
    dataset = Dataset.from_dict(
        {
            "prompt": [
                prompt,
                prompt,
                prompt,
                prompt,
                prompt,
                prompt,
            ]
        }
    )

    training_args = GRPOConfig(
        output_dir=args.output_dir,
        learning_rate=1e-4,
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
    print("TRL_PYHEALTH_LOS_SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
