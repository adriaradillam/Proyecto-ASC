"""Visualization package — honest data-driven plots for Checkpoints 1, 2, and 3."""
from .plots import (
    plot_biomarker_trajectories,
    plot_dataset_overview,
    plot_eeg_signals_comparison,
    plot_per_patient_summary,
    plot_random_predictor_comparison,
    plot_roc_and_pr_curves,
)

__all__ = [
    "plot_dataset_overview",
    "plot_eeg_signals_comparison",
    "plot_biomarker_trajectories",
    "plot_roc_and_pr_curves",
    "plot_per_patient_summary",
    "plot_random_predictor_comparison",
]
