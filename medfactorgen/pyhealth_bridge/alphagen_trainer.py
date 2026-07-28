"""Trainer wrapper for PyHealth-style AlphaGen models."""

from __future__ import annotations

from typing import Dict, Optional

from pyhealth.trainer import Trainer


class AlphaGenTrainer:
    """Thin trainer that delegates search to `model.fit` and evaluation to PyHealth."""

    def __init__(
        self,
        model,
        device: str = "cuda:1",
        metrics: Optional[list[str]] = None,
    ):
        self.model = model
        self.device = device
        self.metrics = metrics
        self._eval_trainer = Trainer(
            model=self.model,
            metrics=metrics,
            device=device,
            enable_logging=False,
        )

    def train(self, train_dataloader, val_dataloader=None):
        self.model.fit(train_dataloader, val_dataloader)
        self.model.to(self.device)
        return self.model

    def evaluate(self, dataloader) -> Dict[str, float]:
        return self._eval_trainer.evaluate(dataloader)
