#!/usr/bin/env python3
"""Run a minimal AlphaGen PPO training loop on medFactorgen medical data."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib.ppo_mask import MaskablePPO


ROOT = Path(__file__).resolve().parents[1]
ALPHAGEN_ROOT = ROOT / "alphagen"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ALPHAGEN_ROOT))

from alphagen.data.expression import (  # noqa: E402
    Abs,
    Add,
    Delta,
    Div,
    Greater,
    Less,
    Log,
    Max,
    Mean,
    Min,
    Mul,
    Ref,
    Slope,
    Std,
    Sub,
)
from alphagen.models.linear_alpha_pool import MseAlphaPool  # noqa: E402
from alphagen.rl.policy import LSTMSharedNet  # noqa: E402
from alphagen.utils.random import reseed_everything  # noqa: E402
from medfactorgen.alphagen_adapter import MedicalAlphaCalculator, MedicalTensorData  # noqa: E402
from medfactorgen.medical_env import MedicalAlphaEnv  # noqa: E402


AHE_OPERATORS = [
    Abs,
    Log,
    Add,
    Sub,
    Mul,
    Div,
    Greater,
    Less,
    Ref,
    Mean,
    Std,
    Max,
    Min,
    Delta,
    Slope,
]

STATIC_OPERATORS = [
    Abs,
    Log,
    Add,
    Sub,
    Mul,
    Div,
    Greater,
    Less,
]


class PoolCheckpointCallback(BaseCallback):
    def __init__(self, save_dir: Path, print_every_rollouts: int = 1):
        super().__init__(verbose=0)
        self.save_dir = save_dir
        self.print_every_rollouts = max(1, print_every_rollouts)
        self.history = []
        self.best_state: Optional[Dict[str, Any]] = None
        self.best_obj = float("-inf")
        self.rollout_count = 0
        self.start_time = time.monotonic()
        self.save_dir.mkdir(parents=True, exist_ok=True)

    @property
    def pool(self) -> MseAlphaPool:
        return self.training_env.envs[0].unwrapped.pool  # type: ignore[return-value]

    def _on_step(self) -> bool:
        return True

    def _make_best_state(self, pool: MseAlphaPool, state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "checkpoint_timesteps": int(state["timesteps"]),
            "best_pool_eval_cnt": int(pool.best_pool_eval_cnt),
            "best_ic_ret": float(pool.best_ic_ret),
            "best_obj": float(pool.best_obj),
            "elapsed_sec": float(state["elapsed_sec"]),
            "fps": float(state["fps"]),
            "pool": pool.best_to_json_dict(),
        }

    def _on_rollout_end(self) -> None:
        self.rollout_count += 1
        pool = self.pool
        elapsed = max(time.monotonic() - self.start_time, 1e-6)
        state = {
            "timesteps": int(self.num_timesteps),
            "pool_size": int(pool.size),
            "best_ic_ret": float(pool.best_ic_ret),
            "best_obj": float(pool.best_obj),
            "eval_cnt": int(pool.eval_cnt),
            "elapsed_sec": float(elapsed),
            "fps": float(self.num_timesteps / elapsed),
            "pool": pool.to_json_dict(),
        }
        self.history.append(state)
        (self.save_dir / "latest_pool.json").write_text(json.dumps(state, indent=2))
        if state["best_obj"] > self.best_obj:
            self.best_obj = float(state["best_obj"])
            self.best_state = self._make_best_state(pool, state)
            (self.save_dir / "best_pool.json").write_text(json.dumps(self.best_state, indent=2))
        if self.rollout_count % self.print_every_rollouts == 0:
            print(
                f"[rollout] steps={self.num_timesteps} pool={pool.size} "
                f"best_ic={pool.best_ic_ret:.4f} best_obj={pool.best_obj:.4f} "
                f"evals={pool.eval_cnt} fps={self.num_timesteps / elapsed:.1f}",
                flush=True,
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["ahe", "static"], default="ahe")
    parser.add_argument("--target", default=None)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--pool-capacity", type=int, default=5)
    parser.add_argument("--max-entities", type=int, default=800)
    parser.add_argument("--max-features", type=int, default=20)
    parser.add_argument("--max-hour", type=int, default=48)
    parser.add_argument("--max-backtrack", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--lstm-layers", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "alphagen_medical")
    parser.add_argument("--print-expr", action="store_true")
    parser.add_argument("--sb3-verbose", type=int, default=1)
    parser.add_argument("--print-every-rollouts", type=int, default=1)
    return parser.parse_args()


def build_data(args: argparse.Namespace, device: torch.device) -> MedicalTensorData:
    if args.dataset == "ahe":
        path = ROOT / "datasets" / "derived" / "mimiciv_ahe_like_hourly.parquet"
        return MedicalTensorData.from_ahe_parquet(
            path,
            target_col=args.target or "target_low_map_next_6h",
            max_entities=args.max_entities,
            max_hour=args.max_hour,
            max_backtrack=args.max_backtrack,
            seed=args.seed,
            device=device,
        )
    path = ROOT / "datasets" / "derived" / "mimiciv_static_icu_first24h.parquet"
    return MedicalTensorData.from_static_parquet(
        path,
        target_col=args.target or "target_hospital_mortality",
        max_entities=args.max_entities,
        max_features=args.max_features,
        seed=args.seed,
        device=device,
    )


def main() -> None:
    args = parse_args()
    reseed_everything(args.seed)
    device = torch.device(args.device)
    data = build_data(args, device=device)
    calculator = MedicalAlphaCalculator(data)

    operators = AHE_OPERATORS if args.dataset == "ahe" else STATIC_OPERATORS
    pool = MseAlphaPool(
        capacity=args.pool_capacity,
        calculator=calculator,
        ic_lower_bound=None,
        l1_alpha=0.0,
        device=device,
    )
    env = MedicalAlphaEnv(
        pool=pool,
        feature_enum=data.feature_enum,
        operators=operators,
        device=device,
        print_expr=args.print_expr,
    )

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    run_dir = args.output_dir / f"{args.dataset}_{args.seed}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    callback = PoolCheckpointCallback(run_dir, print_every_rollouts=args.print_every_rollouts)

    model = MaskablePPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(
            features_extractor_class=LSTMSharedNet,
            features_extractor_kwargs=dict(
                n_layers=args.lstm_layers,
                d_model=args.d_model,
                dropout=0.0,
                device=device,
            ),
        ),
        gamma=1.0,
        ent_coef=0.01,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        device=device,
        verbose=args.sb3_verbose,
    )

    metadata: Dict[str, Any] = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "data_shape": list(data.data.shape),
        "target_shape": list(data.target.shape),
        "feature_names": data.feature_names,
        "operators": [op.__name__ for op in operators],
        "run_dir": str(run_dir),
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(
        f"[start] dataset={args.dataset} steps={args.steps} data={tuple(data.data.shape)} "
        f"target={tuple(data.target.shape)} features={len(data.feature_names)} entities={len(data.entity_ids)}",
        flush=True,
    )
    model.learn(total_timesteps=args.steps, callback=callback)
    model.save(run_dir / "model.zip")

    elapsed = max(time.monotonic() - callback.start_time, 1e-6)
    if callback.best_state is None and pool.best_to_json_dict()["exprs"]:
        callback.best_state = {
            "checkpoint_timesteps": int(args.steps),
            "best_pool_eval_cnt": int(pool.best_pool_eval_cnt),
            "best_ic_ret": float(pool.best_ic_ret),
            "best_obj": float(pool.best_obj),
            "elapsed_sec": float(elapsed),
            "fps": float(args.steps / elapsed),
            "pool": pool.best_to_json_dict(),
        }
        (run_dir / "best_pool.json").write_text(json.dumps(callback.best_state, indent=2))

    final_state = {
        "timesteps": int(args.steps),
        "pool_size": int(pool.size),
        "best_ic_ret": float(pool.best_ic_ret),
        "best_obj": float(pool.best_obj),
        "eval_cnt": int(pool.eval_cnt),
        "pool": pool.to_json_dict(),
        "best_pool": callback.best_state,
        "history": callback.history,
    }
    (run_dir / "final_pool.json").write_text(json.dumps(final_state, indent=2))
    print(f"[done] saved to {run_dir}", flush=True)
    print(json.dumps(final_state["pool"], indent=2), flush=True)


if __name__ == "__main__":
    main()
