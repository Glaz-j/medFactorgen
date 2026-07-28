"""PyHealth integration utilities for medFactorgen."""

__all__ = ["AlphaGenSymbolicModel", "AlphaGenTrainer"]


def __getattr__(name: str):
    if name == "AlphaGenSymbolicModel":
        from .alphagen_model import AlphaGenSymbolicModel

        return AlphaGenSymbolicModel
    if name == "AlphaGenTrainer":
        from .alphagen_trainer import AlphaGenTrainer

        return AlphaGenTrainer
    raise AttributeError(name)
