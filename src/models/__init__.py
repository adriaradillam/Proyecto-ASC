"""Models package — Baseline, Classical ML, PyTorch MLP, and EEGNet."""
from .baseline import LogisticRegressionBaseline, RandomChancePredictor
from .classical import (
    PyTorchMLPSeizurePredictor,
    RandomForestSeizurePredictor,
    SVMSeizurePredictor,
    set_seed,
)
from .eegnet import EEGNet, EEGNetTrainer

__all__ = [
    "LogisticRegressionBaseline",
    "RandomChancePredictor",
    "RandomForestSeizurePredictor",
    "SVMSeizurePredictor",
    "PyTorchMLPSeizurePredictor",
    "EEGNet",
    "EEGNetTrainer",
    "set_seed",
]
