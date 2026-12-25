"""Evaluation package — symmetric alarm metrics, multi-seed LOSO harness, block bootstrap."""
from .loso import compare_models_bootstrap, run_loso_cv, run_loso_multiseed
from .metrics import (
    compute_seizure_level_metrics,
    compute_standard_metrics,
    paired_bootstrap_test,
    tune_alarm_threshold,
)

__all__ = [
    "compute_standard_metrics",
    "compute_seizure_level_metrics",
    "tune_alarm_threshold",
    "paired_bootstrap_test",
    "run_loso_cv",
    "run_loso_multiseed",
    "compare_models_bootstrap",
]
