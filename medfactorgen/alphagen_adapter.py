"""Minimal medical-data adapter for AlphaGen expressions/calculators.

This module deliberately keeps the first bridge small:

- A medical dataset is represented as a tensor with AlphaGen's expected shape:
  `(time, features, entities)`.
- For AHE-like data, `time` is ICU-relative hour and `entities` are ICU stays.
- For static FEAT-like data, `time` has length 1 and `entities` are ICU stays.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor


ROOT = Path(__file__).resolve().parents[1]
ALPHAGEN_ROOT = ROOT / "alphagen"
sys.path.insert(0, str(ALPHAGEN_ROOT))

from alphagen.data.calculator import TensorAlphaCalculator  # noqa: E402
from alphagen.data.expression import Expression  # noqa: E402
from alphagen.utils.pytorch_utils import masked_mean_std  # noqa: E402


DEFAULT_AHE_FEATURES = [
    "map_mean",
    "map_min",
    "map_invasive_mean",
    "map_noninvasive_mean",
    "heart_rate_mean",
    "resp_rate_mean",
    "spo2_mean",
    "temp_c_combined_mean",
    "sbp_noninvasive_mean",
    "dbp_noninvasive_mean",
]

STATIC_EXCLUDE_PREFIXES = ("target_", "future_", "dx_")
STATIC_EXCLUDE_COLS = {
    "subject_id",
    "hadm_id",
    "stay_id",
    "intime",
    "outtime",
    "hospital_expire_flag",
}


def _safe_enum_name(name: str) -> str:
    value = re.sub(r"[^0-9a-zA-Z_]+", "_", name).strip("_").upper()
    if not value:
        value = "FEATURE"
    if value[0].isdigit():
        value = f"F_{value}"
    return value[:80]


def make_feature_enum(feature_names: Sequence[str]) -> IntEnum:
    seen: Dict[str, int] = {}
    members: Dict[str, int] = {}
    for i, name in enumerate(feature_names):
        enum_name = _safe_enum_name(name)
        count = seen.get(enum_name, 0)
        seen[enum_name] = count + 1
        if count:
            enum_name = f"{enum_name}_{count}"
        members[enum_name] = i
    return IntEnum("MedicalFeature", members)  # type: ignore[return-value]


def normalize_by_time(value: Tensor) -> Tensor:
    """Normalize each time row across entities, safely handling constants."""
    mean, std = masked_mean_std(value)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    out = (value - mean[:, None]) / std[:, None]
    out[torch.isnan(out)] = 0.0
    return out


@dataclass
class MedicalTensorData:
    data: Tensor
    target: Tensor
    feature_names: List[str]
    entity_ids: List[int]
    time_index: List[int]
    feature_enum: IntEnum
    max_backtrack_days: int = 0
    max_future_days: int = 0

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    @property
    def n_stocks(self) -> int:
        # AlphaGen calls the cross-sectional axis "stocks"; here it means entities/stays.
        return self.data.shape[-1]

    @property
    def n_days(self) -> int:
        # AlphaGen calls the time axis "days"; here it can be ICU-relative hours.
        return len(self.time_index)

    @classmethod
    def from_ahe_parquet(
        cls,
        path: Path,
        target_col: str = "target_low_map_next_6h",
        feature_cols: Optional[Sequence[str]] = None,
        max_entities: Optional[int] = 5000,
        max_hour: int = 48,
        max_backtrack: int = 10,
        seed: int = 7,
        device: torch.device = torch.device("cpu"),
    ) -> "MedicalTensorData":
        df = pd.read_parquet(path)
        if feature_cols is None:
            feature_cols = [c for c in DEFAULT_AHE_FEATURES if c in df.columns]
        missing = [c for c in feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing AHE feature columns: {missing}")
        if target_col not in df.columns:
            raise ValueError(f"Missing target column: {target_col}")

        df = df[(df["hour"] >= 0) & (df["hour"] <= max_hour)].copy()
        usable_stays = df.loc[df[target_col].notna(), "stay_id"].drop_duplicates().to_numpy()
        if max_entities is not None and len(usable_stays) > max_entities:
            rng = np.random.RandomState(seed)
            usable_stays = rng.choice(usable_stays, size=max_entities, replace=False)
        usable_stays = np.sort(usable_stays)
        df = df[df["stay_id"].isin(usable_stays)].copy()

        target_hours = list(range(0, max_hour + 1))
        data_hours = list(range(-max_backtrack, max_hour + 1))
        n_time = len(data_hours)
        n_features = len(feature_cols)
        n_entities = len(usable_stays)
        entity_pos = {stay_id: i for i, stay_id in enumerate(usable_stays)}
        hour_pos = {hour: i + max_backtrack for i, hour in enumerate(target_hours)}

        arr = np.full((n_time, n_features, n_entities), np.nan, dtype=np.float32)
        target = np.full((len(target_hours), n_entities), np.nan, dtype=np.float32)

        for feature_i, col in enumerate(feature_cols):
            sub = df[["stay_id", "hour", col]].dropna()
            rows = sub["hour"].map(hour_pos).to_numpy()
            cols = sub["stay_id"].map(entity_pos).to_numpy()
            arr[rows, feature_i, cols] = sub[col].to_numpy(dtype=np.float32)

        sub_target = df[["stay_id", "hour", target_col]].dropna()
        rows = sub_target["hour"].map({h: i for i, h in enumerate(target_hours)}).to_numpy()
        cols = sub_target["stay_id"].map(entity_pos).to_numpy()
        target[rows, cols] = sub_target[target_col].to_numpy(dtype=np.float32)

        enum_cls = make_feature_enum(feature_cols)
        return cls(
            data=torch.tensor(arr, dtype=torch.float32, device=device),
            target=torch.tensor(target, dtype=torch.float32, device=device),
            feature_names=list(feature_cols),
            entity_ids=[int(x) for x in usable_stays],
            time_index=target_hours,
            feature_enum=enum_cls,
            max_backtrack_days=max_backtrack,
            max_future_days=0,
        )

    @classmethod
    def from_static_parquet(
        cls,
        path: Path,
        target_col: str = "target_hospital_mortality",
        feature_cols: Optional[Sequence[str]] = None,
        max_entities: Optional[int] = 10000,
        max_features: int = 80,
        seed: int = 7,
        device: torch.device = torch.device("cpu"),
    ) -> "MedicalTensorData":
        df = pd.read_parquet(path)
        if target_col not in df.columns:
            raise ValueError(f"Missing target column: {target_col}")
        df = df[df[target_col].notna()].copy()
        if max_entities is not None and len(df) > max_entities:
            df = df.sample(n=max_entities, random_state=seed)
        df = df.sort_values("stay_id")

        if feature_cols is None:
            numeric_cols = list(df.select_dtypes(include=[np.number, "bool"]).columns)
            feature_cols = [
                c
                for c in numeric_cols
                if c not in STATIC_EXCLUDE_COLS
                and c != target_col
                and not any(c.startswith(prefix) for prefix in STATIC_EXCLUDE_PREFIXES)
            ]
            # Lightweight univariate screening so AlphaGen's action space starts manageable.
            scores = []
            y = df[target_col].astype(float)
            for col in feature_cols:
                x = df[col]
                if x.notna().sum() < 20 or x.nunique(dropna=True) <= 1:
                    score = -np.inf
                else:
                    score = abs(np.corrcoef(x.fillna(x.median()), y)[0, 1])
                scores.append(0.0 if np.isnan(score) else score)
            order = np.argsort(scores)[-max_features:][::-1]
            feature_cols = [feature_cols[i] for i in order]

        values = df[list(feature_cols)].astype(float)
        values = values.fillna(values.median())
        arr = values.to_numpy(dtype=np.float32).T[None, :, :]
        target = df[target_col].astype(float).to_numpy(dtype=np.float32)[None, :]
        enum_cls = make_feature_enum(feature_cols)
        return cls(
            data=torch.tensor(arr, dtype=torch.float32, device=device),
            target=torch.tensor(target, dtype=torch.float32, device=device),
            feature_names=list(feature_cols),
            entity_ids=[int(x) for x in df["stay_id"].to_numpy()],
            time_index=[0],
            feature_enum=enum_cls,
            max_backtrack_days=0,
            max_future_days=0,
        )


class MedicalAlphaCalculator(TensorAlphaCalculator):
    """AlphaGen calculator over medical tensors.

    The inherited IC methods compute cross-entity Pearson/Spearman correlations
    for each time row and average over time.
    """

    def __init__(self, data: MedicalTensorData, normalize_target: bool = True):
        target = normalize_by_time(data.target) if normalize_target else data.target
        super().__init__(target)
        self.medical_data = data

    @property
    def n_days(self) -> int:
        return self.medical_data.n_days

    def evaluate_alpha(self, expr: Expression) -> Tensor:
        return normalize_by_time(expr.evaluate(self.medical_data))

