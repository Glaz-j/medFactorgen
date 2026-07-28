"""PyHealth-style wrapper for the full AlphaGen symbolic search loop."""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib.ppo_mask import MaskablePPO

from pyhealth.models import BaseModel

ROOT = Path(__file__).resolve().parents[2]
ALPHAGEN_ROOT = ROOT / "alphagen"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ALPHAGEN_ROOT))

from alphagen.data.expression import (  # noqa: E402
    Abs,
    Add,
    Div,
    Greater,
    Less,
    Log,
    Mul,
    Sub,
)
from alphagen.models.linear_alpha_pool import MseAlphaPool  # noqa: E402
from alphagen.rl.policy import LSTMSharedNet  # noqa: E402
from alphagen.utils.random import reseed_everything  # noqa: E402
from medfactorgen.alphagen_adapter import (  # noqa: E402
    MedicalAlphaCalculator,
    MedicalTensorData,
    make_feature_enum,
)
from medfactorgen.medical_env import MedicalAlphaEnv  # noqa: E402


STATIC_OPERATORS = [Abs, Log, Add, Sub, Mul, Div, Greater, Less]


def _safe_feature_name(value: Any, max_len: int = 96) -> str:
    text = str(value)
    text = re.sub(r"[^0-9a-zA-Z_]+", "_", text).strip("_").lower()
    if not text:
        text = "value"
    if text[0].isdigit():
        text = f"f_{text}"
    return text[:max_len]


@dataclass(frozen=True)
class FeatureSpec:
    field: str
    name: str
    kind: str
    token_id: Optional[int] = None
    flat_index: Optional[int] = None


class PyHealthAlphaTensorizer:
    """Converts PyHealth batches into AlphaGen's static entity tensor format."""

    def __init__(
        self,
        dataset,
        specs: Sequence[FeatureSpec],
        token_feature_mode: str = "binary",
    ):
        self.dataset = dataset
        self.specs = list(specs)
        self.token_feature_mode = token_feature_mode
        self.feature_names = [spec.name for spec in self.specs]
        self.feature_enum = make_feature_enum(self.feature_names)

    @classmethod
    def from_dataloader(
        cls,
        dataset,
        dataloader,
        max_tokens_per_field: Optional[int] = None,
        token_feature_mode: str = "binary",
    ) -> "PyHealthAlphaTensorizer":
        token_counts: Dict[str, Dict[int, int]] = {}
        tensor_sizes: Dict[str, int] = {}

        for batch in dataloader:
            for field in dataset.input_processors.keys():
                value = cls._value_from_batch(batch[field])
                processor = dataset.input_processors[field]
                if hasattr(processor, "code_vocab"):
                    flat = value.reshape(value.shape[0], -1).detach().cpu()
                    counts = token_counts.setdefault(field, {})
                    ids, freqs = torch.unique(flat[flat != 0], return_counts=True)
                    for token_id, freq in zip(ids.tolist(), freqs.tolist()):
                        counts[int(token_id)] = counts.get(int(token_id), 0) + int(freq)
                else:
                    tensor_sizes[field] = int(value.reshape(value.shape[0], -1).shape[1])

        specs: List[FeatureSpec] = []
        for field, processor in dataset.input_processors.items():
            if hasattr(processor, "code_vocab"):
                inverse_vocab = {idx: token for token, idx in processor.code_vocab.items()}
                ids = sorted(idx for idx in inverse_vocab.keys() if idx != 0)
                if max_tokens_per_field is not None:
                    counts = token_counts.get(field, {})
                    ids = sorted(ids, key=lambda idx: counts.get(idx, 0), reverse=True)
                    ids = ids[:max_tokens_per_field]
                    ids = sorted(ids)
                for token_id in ids:
                    token = inverse_vocab.get(token_id, f"id_{token_id}")
                    name = f"{field}__{_safe_feature_name(token)}"
                    specs.append(FeatureSpec(field=field, name=name, kind="token", token_id=token_id))
            else:
                n_flat = tensor_sizes.get(field)
                if n_flat is None:
                    continue
                for idx in range(n_flat):
                    name = field if n_flat == 1 else f"{field}__value_{idx}"
                    specs.append(FeatureSpec(field=field, name=name, kind="tensor", flat_index=idx))

        if not specs:
            raise ValueError("No AlphaGen-compatible PyHealth input features were found.")
        return cls(dataset=dataset, specs=specs, token_feature_mode=token_feature_mode)

    @staticmethod
    def _value_from_batch(value: Any) -> torch.Tensor:
        if isinstance(value, tuple):
            value = value[-1]
        if not isinstance(value, torch.Tensor):
            value = torch.tensor(value)
        return value

    @staticmethod
    def _batch_size(batch: Dict[str, Any]) -> int:
        for value in batch.values():
            if isinstance(value, list):
                return len(value)
            if isinstance(value, tuple):
                return int(value[-1].shape[0])
            if isinstance(value, torch.Tensor):
                return int(value.shape[0]) if value.dim() > 0 else 1
        raise ValueError("Cannot infer batch size.")

    def transform_batch(self, batch: Dict[str, Any]) -> torch.Tensor:
        batch_size = self._batch_size(batch)
        columns: List[torch.Tensor] = []
        value_cache: Dict[str, torch.Tensor] = {}

        for spec in self.specs:
            if spec.field not in value_cache:
                value_cache[spec.field] = self._value_from_batch(batch[spec.field]).detach().cpu()
            value = value_cache[spec.field]

            if spec.kind == "token":
                flat = value.reshape(batch_size, -1)
                matches = (flat == int(spec.token_id)).float()
                if self.token_feature_mode == "count":
                    col = matches.sum(dim=1)
                else:
                    col = (matches.sum(dim=1) > 0).float()
            elif spec.kind == "tensor":
                flat = value.float().reshape(batch_size, -1)
                col = flat[:, int(spec.flat_index)]
            else:
                raise ValueError(f"Unknown feature spec kind: {spec.kind}")
            columns.append(col)

        matrix = torch.stack(columns, dim=1).float()
        matrix = torch.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        return matrix

    def collect_matrix_and_labels(
        self,
        dataloader,
        label_key: str,
        max_entities: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        xs: List[torch.Tensor] = []
        ys: List[torch.Tensor] = []
        ids: List[str] = []

        for batch in dataloader:
            x = self.transform_batch(batch)
            y = batch[label_key]
            if not isinstance(y, torch.Tensor):
                y = torch.tensor(y)
            y = y.detach().cpu()
            if y.dim() > 1 and y.shape[-1] == 1:
                y = y.reshape(-1)

            xs.append(x)
            ys.append(y)
            batch_ids = batch.get("visit_id", batch.get("record_id", batch.get("patient_id")))
            if isinstance(batch_ids, list):
                ids.extend([str(item) for item in batch_ids])
            else:
                start = len(ids)
                ids.extend([str(i) for i in range(start, start + x.shape[0])])

        matrix = torch.cat(xs, dim=0)
        labels = torch.cat(ys, dim=0)
        if max_entities is not None and matrix.shape[0] > max_entities:
            matrix = matrix[:max_entities]
            labels = labels[:max_entities]
            ids = ids[:max_entities]
        return matrix, labels, ids

    def matrix_to_data(
        self,
        matrix: torch.Tensor,
        device: torch.device,
        target: Optional[torch.Tensor] = None,
    ) -> MedicalTensorData:
        matrix = matrix.float()
        n_entities = matrix.shape[0]
        if target is None:
            target = torch.zeros(n_entities, dtype=torch.float32)
        target = target.float().reshape(1, n_entities)
        data = matrix.T.reshape(1, matrix.shape[1], n_entities)
        return MedicalTensorData(
            data=data.to(device),
            target=target.to(device),
            feature_names=list(self.feature_names),
            entity_ids=list(range(n_entities)),
            time_index=[0],
            feature_enum=self.feature_enum,
            max_backtrack_days=0,
            max_future_days=0,
        )


class PoolCheckpointCallback(BaseCallback):
    def __init__(self, save_dir: Path, print_every_rollouts: int = 1):
        super().__init__(verbose=0)
        self.save_dir = save_dir
        self.print_every_rollouts = max(1, print_every_rollouts)
        self.history: List[Dict[str, Any]] = []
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
                f"[alphagen] steps={self.num_timesteps} pool={pool.size} "
                f"best_ic={pool.best_ic_ret:.4f} best_obj={pool.best_obj:.4f} "
                f"evals={pool.eval_cnt} fps={self.num_timesteps / elapsed:.1f}",
                flush=True,
            )


class AlphaGenSymbolicModel(BaseModel):
    """Full AlphaGen symbolic search exposed through a PyHealth model interface."""

    def __init__(
        self,
        dataset,
        steps: int = 4096,
        seed: int = 7,
        pool_capacity: int = 20,
        max_entities: Optional[int] = None,
        max_tokens_per_field: Optional[int] = None,
        token_feature_mode: str = "binary",
        learning_rate: float = 3e-4,
        n_steps: int = 128,
        batch_size: int = 64,
        d_model: int = 64,
        lstm_layers: int = 1,
        l1_alpha: float = 0.0,
        normalize_input_features: bool = False,
        device: str = "cuda:1",
        output_dir: Optional[Path | str] = None,
        exp_name: Optional[str] = None,
        print_every_rollouts: int = 1,
        sb3_verbose: int = 0,
    ):
        super().__init__(dataset=dataset)
        assert len(self.label_keys) == 1, "AlphaGenSymbolicModel currently supports one label key."
        self.label_key = self.label_keys[0]
        self.mode = self._resolve_mode(self.dataset.output_schema[self.label_key])
        self.output_size = self.get_output_size()

        self.steps = steps
        self.seed = seed
        self.pool_capacity = pool_capacity
        self.max_entities = max_entities
        self.max_tokens_per_field = max_tokens_per_field
        self.token_feature_mode = token_feature_mode
        self.learning_rate = learning_rate
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.d_model = d_model
        self.lstm_layers = lstm_layers
        self.l1_alpha = l1_alpha
        self.normalize_input_features = normalize_input_features
        self.search_device = torch.device(device)
        self.output_dir = Path(output_dir) if output_dir is not None else ROOT / "results" / "pyhealth_alphagen"
        self.exp_name = exp_name
        self.print_every_rollouts = print_every_rollouts
        self.sb3_verbose = sb3_verbose

        self.tensorizer: Optional[PyHealthAlphaTensorizer] = None
        self.pool: Optional[MseAlphaPool] = None
        self.best_exprs = []
        self.best_weights = np.zeros(0)
        self.score_mean = 0.0
        self.score_std = 1.0
        self.input_mean: Optional[torch.Tensor] = None
        self.input_std: Optional[torch.Tensor] = None
        self.calibrator = None
        self.constant_class: Optional[int] = None
        self.ridge = None
        self.run_dir: Optional[Path] = None
        self.is_fitted = False

    def fit(self, train_loader, val_loader=None) -> "AlphaGenSymbolicModel":
        reseed_everything(self.seed)
        self.tensorizer = PyHealthAlphaTensorizer.from_dataloader(
            self.dataset,
            train_loader,
            max_tokens_per_field=self.max_tokens_per_field,
            token_feature_mode=self.token_feature_mode,
        )
        train_x, train_y, entity_ids = self.tensorizer.collect_matrix_and_labels(
            train_loader,
            label_key=self.label_key,
            max_entities=self.max_entities,
        )
        raw_train_x = train_x
        train_x = self._normalize_input_matrix(raw_train_x, update_stats=True)
        train_data = self.tensorizer.matrix_to_data(train_x, self.search_device, train_y.float())
        calculator = MedicalAlphaCalculator(train_data)

        self.pool = MseAlphaPool(
            capacity=self.pool_capacity,
            calculator=calculator,
            ic_lower_bound=None,
            l1_alpha=self.l1_alpha,
            device=self.search_device,
        )
        env = MedicalAlphaEnv(
            pool=self.pool,
            feature_enum=train_data.feature_enum,
            operators=STATIC_OPERATORS,
            device=self.search_device,
            print_expr=False,
        )

        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        exp_name = self.exp_name or f"alphagen_pyhealth_{self.dataset.task_name}_{self.seed}_{timestamp}"
        self.run_dir = self.output_dir / exp_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        callback = PoolCheckpointCallback(self.run_dir, self.print_every_rollouts)

        metadata = {
            "task_name": self.dataset.task_name,
            "label_key": self.label_key,
            "mode": self.mode,
            "steps": self.steps,
            "seed": self.seed,
            "pool_capacity": self.pool_capacity,
            "max_entities": self.max_entities,
            "max_tokens_per_field": self.max_tokens_per_field,
            "token_feature_mode": self.token_feature_mode,
            "normalize_input_features": self.normalize_input_features,
            "data_shape": list(train_data.data.shape),
            "target_shape": list(train_data.target.shape),
            "feature_names": train_data.feature_names,
            "entity_ids": entity_ids,
            "operators": [op.__name__ for op in STATIC_OPERATORS],
            "device": str(self.search_device),
        }
        (self.run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

        print(
            f"[alphagen] task={self.dataset.task_name} steps={self.steps} "
            f"data={tuple(train_data.data.shape)} target={tuple(train_data.target.shape)} "
            f"device={self.search_device}",
            flush=True,
        )

        ppo = MaskablePPO(
            "MlpPolicy",
            env,
            policy_kwargs=dict(
                features_extractor_class=LSTMSharedNet,
                features_extractor_kwargs=dict(
                    n_layers=self.lstm_layers,
                    d_model=self.d_model,
                    dropout=0.0,
                    device=self.search_device,
                ),
            ),
            gamma=1.0,
            ent_coef=0.01,
            learning_rate=self.learning_rate,
            n_steps=self.n_steps,
            batch_size=self.batch_size,
            device=self.search_device,
            verbose=self.sb3_verbose,
        )
        # Torch 2.7's distribution validation can reject large masked categorical
        # softmax outputs due to tiny floating point simplex residuals. SB3 still
        # trains from the logits, so disable the extra validation around PPO.
        previous_validate_args = torch.distributions.Distribution._validate_args
        torch.distributions.Distribution.set_default_validate_args(False)
        try:
            ppo.learn(total_timesteps=self.steps, callback=callback)
        finally:
            torch.distributions.Distribution.set_default_validate_args(previous_validate_args)
        ppo.save(self.run_dir / "model.zip")

        self.best_exprs, self.best_weights = self.pool.best_exprs_and_weights()
        if len(self.best_exprs) == 0:
            self.best_exprs = [expr for expr in self.pool.exprs[: self.pool.size] if expr is not None]
            self.best_weights = self.pool.weights.copy()

        final_state = {
            "timesteps": int(self.steps),
            "pool_size": int(self.pool.size),
            "best_ic_ret": float(self.pool.best_ic_ret),
            "best_obj": float(self.pool.best_obj),
            "eval_cnt": int(self.pool.eval_cnt),
            "pool": self.pool.to_json_dict(),
            "best_pool": callback.best_state,
            "history": callback.history,
        }
        (self.run_dir / "final_pool.json").write_text(json.dumps(final_state, indent=2))

        raw_scores = self._score_matrix(raw_train_x, update_stats=True).detach().cpu().numpy().reshape(-1, 1)
        y_np = train_y.detach().cpu().numpy().reshape(-1)
        self._fit_calibrator(raw_scores, y_np)
        self.is_fitted = True
        return self

    def _fit_calibrator(self, scores: np.ndarray, labels: np.ndarray) -> None:
        if self.mode in {"binary", "multiclass"}:
            unique = np.unique(labels)
            if len(unique) == 1:
                self.constant_class = int(unique[0])
                self.calibrator = None
            else:
                self.constant_class = None
                self.calibrator = LogisticRegression(max_iter=1000, random_state=self.seed)
                self.calibrator.fit(scores, labels.astype(int))
        elif self.mode == "regression":
            self.ridge = Ridge(alpha=1.0)
            self.ridge.fit(scores, labels.astype(float))
        else:
            raise ValueError(f"Unsupported PyHealth mode for AlphaGen: {self.mode}")

    def _score_data(self, data: MedicalTensorData) -> torch.Tensor:
        n_entities = data.data.shape[-1]
        score = torch.zeros(n_entities, dtype=torch.float32, device=data.data.device)
        if len(self.best_exprs) == 0:
            return score
        weights = self.best_weights if len(self.best_weights) else np.ones(len(self.best_exprs))
        for expr, weight in zip(self.best_exprs, weights):
            try:
                value = expr.evaluate(data).reshape(-1)
            except Exception:
                continue
            value = torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)
            score = score + float(weight) * value
        return score

    def _score_matrix(self, matrix: torch.Tensor, update_stats: bool = False) -> torch.Tensor:
        if self.tensorizer is None:
            raise RuntimeError("AlphaGenSymbolicModel must be fitted before scoring.")
        matrix = self._normalize_input_matrix(matrix, update_stats=False)
        data = self.tensorizer.matrix_to_data(matrix, self.search_device)
        score = self._score_data(data)
        if update_stats:
            self.score_mean = float(score.mean().detach().cpu())
            self.score_std = float(score.std(unbiased=False).detach().cpu())
            if self.score_std < 1e-6:
                self.score_std = 1.0
        score = (score - self.score_mean) / self.score_std
        return torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)

    def _normalize_input_matrix(self, matrix: torch.Tensor, update_stats: bool = False) -> torch.Tensor:
        matrix = torch.nan_to_num(matrix.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if not self.normalize_input_features:
            return matrix
        if update_stats or self.input_mean is None or self.input_std is None:
            self.input_mean = matrix.mean(dim=0, keepdim=True)
            self.input_std = matrix.std(dim=0, keepdim=True, unbiased=False)
            self.input_std = torch.where(self.input_std < 1e-6, torch.ones_like(self.input_std), self.input_std)
        return (matrix - self.input_mean) / self.input_std

    def _predict_from_scores(self, scores: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        eps = 1e-6
        n = scores.shape[0]
        if self.mode == "binary":
            if self.constant_class is not None:
                p1 = np.full((n, 1), float(self.constant_class), dtype=np.float32)
            else:
                probs = self.calibrator.predict_proba(scores)
                class_to_col = {int(c): i for i, c in enumerate(self.calibrator.classes_)}
                p1 = probs[:, class_to_col.get(1, 0)].reshape(-1, 1)
                if 1 not in class_to_col:
                    p1 = np.zeros((n, 1), dtype=np.float32)
            p1 = np.clip(p1, eps, 1 - eps)
            logits = np.log(p1 / (1 - p1))
            return (
                torch.tensor(logits, dtype=torch.float32, device=self.device),
                torch.tensor(p1, dtype=torch.float32, device=self.device),
            )

        if self.mode == "multiclass":
            probs_full = np.full((n, self.output_size), eps, dtype=np.float32)
            if self.constant_class is not None:
                probs_full[:, self.constant_class] = 1.0
            else:
                probs = self.calibrator.predict_proba(scores)
                for col, cls in enumerate(self.calibrator.classes_):
                    cls = int(cls)
                    if 0 <= cls < self.output_size:
                        probs_full[:, cls] = probs[:, col]
            probs_full = probs_full / probs_full.sum(axis=1, keepdims=True)
            logits = np.log(np.clip(probs_full, eps, 1.0))
            return (
                torch.tensor(logits, dtype=torch.float32, device=self.device),
                torch.tensor(probs_full, dtype=torch.float32, device=self.device),
            )

        if self.mode == "regression":
            pred = self.ridge.predict(scores).reshape(-1, 1)
            logits = torch.tensor(pred, dtype=torch.float32, device=self.device)
            return logits, logits

        raise ValueError(f"Unsupported mode: {self.mode}")

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        if not self.is_fitted or self.tensorizer is None:
            raise RuntimeError("Call AlphaGenSymbolicModel.fit(train_loader) before forward/evaluation.")
        matrix = self.tensorizer.transform_batch(kwargs)
        scores = self._score_matrix(matrix).detach().cpu().numpy().reshape(-1, 1)
        logits, y_prob = self._predict_from_scores(scores)
        y_true = kwargs[self.label_key].to(self.device)
        loss = self.get_loss_function()(logits, y_true)
        return {
            "loss": loss,
            "y_prob": y_prob,
            "y_true": y_true,
            "logit": logits,
        }
