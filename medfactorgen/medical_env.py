"""Feature-enum-aware AlphaGen environment wrapper for medical datasets."""

from __future__ import annotations

import sys
from enum import IntEnum
from pathlib import Path
from typing import List, Optional, Sequence, Type

import gymnasium as gym
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ALPHAGEN_ROOT = ROOT / "alphagen"
sys.path.insert(0, str(ALPHAGEN_ROOT))

from alphagen.config import CONSTANTS, DELTA_TIMES, MAX_EXPR_LENGTH, OPERATORS, REWARD_PER_STEP  # noqa: E402
from alphagen.data.expression import Expression, Operator, PairRollingOperator, RollingOperator  # noqa: E402
from alphagen.data.tokens import (  # noqa: E402
    ConstantToken,
    DeltaTimeToken,
    ExpressionToken,
    FeatureToken,
    OperatorToken,
    SequenceIndicatorToken,
    SequenceIndicatorType,
    Token,
)
from alphagen.models.alpha_pool import AlphaPoolBase  # noqa: E402
from alphagen.rl.env.core import AlphaEnvCore  # noqa: E402


SIZE_NULL = 1
SIZE_CONSTANT = len(CONSTANTS)
SIZE_DELTA_TIME = len(DELTA_TIMES)
SIZE_SEP = 1


class MedicalAlphaEnvWrapper(gym.Wrapper):
    """AlphaGen action wrapper that uses a dataset-specific medical feature enum."""

    env: AlphaEnvCore

    def __init__(
        self,
        env: AlphaEnvCore,
        feature_enum: Type[IntEnum],
        operators: Optional[Sequence[Type[Operator]]] = None,
        subexprs: Optional[List[Expression]] = None,
    ):
        super().__init__(env)
        self.feature_enum = feature_enum
        self.operators = list(operators or OPERATORS)
        self.subexprs = subexprs or []
        self.has_rolling_operator = any(
            issubclass(op, (RollingOperator, PairRollingOperator)) for op in self.operators
        )

        self.size_op = len(self.operators)
        self.size_feature = len(feature_enum)
        self.size_action = (
            self.size_op
            + self.size_feature
            + SIZE_CONSTANT
            + SIZE_DELTA_TIME
            + len(self.subexprs)
            + SIZE_SEP
        )
        self.obs_dtype = np.uint16 if self.size_action + SIZE_NULL <= np.iinfo(np.uint16).max else np.int32
        self.action_space = gym.spaces.Discrete(self.size_action)
        self.observation_space = gym.spaces.Box(
            low=0,
            high=self.size_action + SIZE_NULL - 1,
            shape=(MAX_EXPR_LENGTH,),
            dtype=self.obs_dtype,
        )

    def reset(self, **kwargs):
        self.counter = 0
        self.state = np.zeros(MAX_EXPR_LENGTH, dtype=self.obs_dtype)
        self.env.reset()
        return self.state, {}

    def step(self, action: int):
        _, reward, done, truncated, info = self.env.step(self.action_to_token(action))
        if not done:
            self.state[self.counter] = action
            self.counter += 1
        return self.state, reward + REWARD_PER_STEP, done, truncated, info

    def action_masks(self) -> np.ndarray:
        res = np.zeros(self.size_action, dtype=bool)
        valid = self.env.valid_action_types()

        offset = 0
        for i, op in enumerate(self.operators):
            if valid["op"][op.category_type()]:
                res[offset + i] = True
        offset += self.size_op

        if valid["select"][1]:
            res[offset : offset + self.size_feature] = True
        offset += self.size_feature

        if valid["select"][2]:
            res[offset : offset + SIZE_CONSTANT] = True
        offset += SIZE_CONSTANT

        if self.has_rolling_operator and valid["select"][3]:
            res[offset : offset + SIZE_DELTA_TIME] = True
        offset += SIZE_DELTA_TIME

        if valid["select"][1]:
            res[offset : offset + len(self.subexprs)] = True
        offset += len(self.subexprs)

        if valid["select"][4]:
            res[offset] = True
        return res

    def action_to_token(self, action: int) -> Token:
        if action < 0:
            raise ValueError(action)

        if action < self.size_op:
            return OperatorToken(self.operators[action])
        action -= self.size_op

        if action < self.size_feature:
            return FeatureToken(self.feature_enum(action))
        action -= self.size_feature

        if action < SIZE_CONSTANT:
            return ConstantToken(CONSTANTS[action])
        action -= SIZE_CONSTANT

        if action < SIZE_DELTA_TIME:
            return DeltaTimeToken(DELTA_TIMES[action])
        action -= SIZE_DELTA_TIME

        if action < len(self.subexprs):
            return ExpressionToken(self.subexprs[action])
        action -= len(self.subexprs)

        if action == 0:
            return SequenceIndicatorToken(SequenceIndicatorType.SEP)
        raise ValueError(action)


def MedicalAlphaEnv(
    pool: AlphaPoolBase,
    feature_enum: Type[IntEnum],
    operators: Optional[Sequence[Type[Operator]]] = None,
    subexprs: Optional[List[Expression]] = None,
    **kwargs,
):
    core = AlphaEnvCore(pool=pool, **kwargs)
    return MedicalAlphaEnvWrapper(core, feature_enum=feature_enum, operators=operators, subexprs=subexprs)
