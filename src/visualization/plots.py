"""
Publication-Quality Visualization Suite for EEG Seizure Prediction (Checkpoint 1 & Shared).
Applications of Soft Computing (ASC).

All plots consume REAL preprocessed data and REAL cross-validated metrics (zero synthetic curves).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 11.5,
    'axes.titlesize': 12.5,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 9.5,
    'figure.titlesize': 13.5,
    'figure.dpi': 150,
    'savefig.dpi': 300,
})


def _save_or_show(fig: plt.Figure, output_path: Optional[Path]) -> None:
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
    else:
        plt.show()


def plot_dataset_overview(
    patient_stats: List[Dict[str, Any]],
    output_path: Optional[Path] = None,
) -> None:
    """Bar charts of valid seizures, preictal windows, and >=4h interictal hours per patient."""
    pids = [p['patient_id'] for p in patient_stats]
    n_sz = [p['n_seizures'] for p in patient_stats]
    ii_h = [p['interictal_hours'] for p in patient_stats]
    pre_w = [p['preictal_windows'] for p in patient_stats]
    ii_w = [p['interictal_windows'] for p in patient_stats]

    x = np.arange(len(pids))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    fig.suptitle("CHB-MIT Cohort Overview (Strict >= 4 h Interictal Separation)", fontweight='bold')

    b0 = axes[0].bar(x, n_sz, width=0.55, color='#2b6cb0', alpha=0.9)
    axes[0].set_title("Annotated Seizures Evaluated", fontweight='bold')
    axes[0].set_ylabel("Count")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pids, fontweight='bold')
    axes[0].set_ylim(0, max(n_sz) + 2)
    for bar, v in zip(b0, n_sz):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.15, str(v), ha='center', fontweight='bold')

    b1 = axes[1].bar(x, ii_h, width=0.55, color='#2f855a', alpha=0.9)
    axes[1].set_title("Interictal Recording Hours (>= 4 h)", fontweight='bold')
    axes[1].set_ylabel("Hours")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pids, fontweight='bold')
    axes[1].set_ylim(0, max(ii_h) * 1.25)
    for bar, v in zip(b1, ii_h):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.1f} h", ha='center', fontweight='bold')

    w = 0.36
    axes[2].bar(x - w / 2, pre_w, width=w, color='#c53030', alpha=0.88, label='Preictal (5 s step)')
    axes[2].bar(x + w / 2, ii_w, width=w, color='#3182ce', alpha=0.88, label='Interictal (10 s step)')
    axes[2].set_title("Extracted 10 s Windows by Class", fontweight='bold')
    axes[2].set_ylabel("Windows")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(pids, fontweight='bold')
    axes[2].legend(frameon=True, facecolor='white')

    for ax in axes:
        ax.grid(True, linestyle='--', alpha=0.4, axis='y')

    plt.tight_layout()
    _save_or_show(fig, output_path)


def plot_eeg_signals_comparison(
    interictal_window: np.ndarray,
    preictal_window: np.ndarray,
    channels: List[str],
    sfreq: float,
    patient_id: str = "",
    preictal_tto_min: Optional[float] = None,
    output_path: Optional[Path] = None,
) -> None:
    """
    Side-by-side comparison of REAL filtered scalp EEG (uV, 0.5-45 Hz + 60 Hz notch, 128 Hz)
    on identical y-axis scales: interictal (>=4 h) vs preictal window.
    """
    n_channels = min(8, interictal_window.shape[0])
    n_samples = interictal_window.shape[1]
    time_sec = np.arange(n_samples) / sfreq

    fig, axes = plt.subplots(n_channels, 2, figsize=(13.5, 9.5), sharex=True, sharey=True)
    title_pid = f" ({patient_id})" if patient_id else ""
    fig.suptitle(
        f"Filtered Scalp EEG Comparison{title_pid}: 10 s @ {sfreq:.0f} Hz (µV, Identical Scale)",
        fontsize=13.5, fontweight='bold', y=0.985,
    )

    combined = np.concatenate([interictal_window[:n_channels], preictal_window[:n_channels]], axis=1)
    y_max = max(50.0, float(np.percentile(np.abs(combined), 99.5)) * 1.15)

    for i in range(n_channels):
        ch_name = channels[i] if i < len(channels) else f"Ch {i+1}"
        axes[i, 0].plot(time_sec, interictal_window[i], color='#1f77b4', lw=0.85)
        axes[i, 0].set_ylabel(ch_name, rotation=0, labelpad=32, va='center', fontweight='bold', fontsize=9.5)
        axes[i, 0].set_ylim(-y_max, y_max)
        axes[i, 0].grid(True, linestyle=':', alpha=0.5)

        axes[i, 1].plot(time_sec, preictal_window[i], color='#d62728', lw=0.85)
        axes[i, 1].set_ylim(-y_max, y_max)
        axes[i, 1].grid(True, linestyle=':', alpha=0.5)

    tto_txt = f" ({preictal_tto_min:.1f} min before onset)" if preictal_tto_min is not None else ""
    axes[0, 0].set_title("Interictal Baseline (≥ 4 h from any seizure)", color='#1f77b4', fontweight='bold')
    axes[0, 1].set_title(f"Preictal Window{tto_txt}", color='#d62728', fontweight='bold')
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    _save_or_show(fig, output_path)


def plot_biomarker_trajectories(
    bin_centers_min: np.ndarray,
    stats_dict: Dict[str, Dict[str, Any]],
    sph_min: float = 5.0,
    patient_id: str = "",
    n_seizures: int = 0,
    output_path: Optional[Path] = None,
) -> None:
    """
    Plot REAL mean ± SD biomarker trajectories binned over preictal time [-35, -5] min
    across all seizures of a patient, alongside the REAL interictal mean baseline.

    `stats_dict` keys: feature label -> {
        'pre_mean': array, 'pre_std': array,
        'ii_mean': float, 'ii_std': float,
        'ylabel': str, 'color': str
    }
    """
    items = list(stats_dict.items())
    n_rows = len(items)
    fig, axes = plt.subplots(n_rows, 1, figsize=(10.5, 2.75 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    sub = f"Patient {patient_id} ({n_seizures} seizures, channel-averaged)" if patient_id else ""
    fig.suptitle(
        f"Real Preictal Biomarker Trajectories vs. Interictal Baseline\n{sub}",
        fontsize=13, fontweight='bold',
    )

    for ax, (label, d) in zip(axes, items):
        pm = np.asarray(d['pre_mean'], dtype=float)
        ps = np.asarray(d['pre_std'], dtype=float)
        ii_m = float(d['ii_mean'])
        ii_s = float(d['ii_std'])
        color = d.get('color', '#2b6cb0')

        valid = ~np.isnan(pm)
        ax.plot(bin_centers_min[valid], pm[valid], color=color, lw=2.2, marker='o', markersize=4,
                label=f'Preictal mean ± SD ({label})')
        ax.fill_between(
            bin_centers_min[valid], pm[valid] - ps[valid], pm[valid] + ps[valid],
            color=color, alpha=0.18
        )

        # Real interictal baseline reference
        ax.axhline(ii_m, color='#2d3748', linestyle='--', lw=1.6,
                   label=f'Interictal mean ({ii_m:.3f} ± {ii_s:.3f})')
        ax.axhspan(ii_m - ii_s, ii_m + ii_s, color='#718096', alpha=0.10)

        # Excluded SPH zone
        ax.axvspan(-sph_min, 0, color='#dd6b20', alpha=0.22, label='SPH (5 min excluded)')
        ax.axvline(-sph_min, color='#c53030', linestyle=':', lw=1.6)
        ax.set_ylabel(d.get('ylabel', label), fontsize=10)
        ax.legend(loc='upper left', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.5, ncol=2)
        ax.grid(True, linestyle='--', alpha=0.5)

    axes[-1].set_xlabel("Time to Seizure Onset (minutes)")
    axes[-1].set_xlim(-36, 0)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    _save_or_show(fig, output_path)


def plot_roc_and_pr_curves(
    eval_results: Dict[str, Dict[str, Any]],
    title_suffix: str = "",
    output_path: Optional[Path] = None,
) -> None:
    """Comparative ROC and Precision-Recall curves across all evaluated models."""
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    fig.suptitle(f"Out-of-Fold ROC & Precision-Recall Curves{title_suffix}", fontweight='bold')

    colors = {
        'Baseline (BandPower LogReg)': '#4a5568',
        'LogReg (Complexity Biomarkers)': '#38b2ac',
        'LogReg (Full Biomarkers)': '#805ad5',
        'Random Forest': '#2f855a',
        'SVM (RBF)': '#2b6cb0',
        'PyTorch MLP (ANN)': '#dd6b20',
        'EEGNet (Raw EEG)': '#c53030',
    }

    prevalence_ref = None
    for model_name, res in eval_results.items():
        y_true = np.asarray(res['y_true'])
        y_prob = np.asarray(res['y_prob'])
        if prevalence_ref is None:
            prevalence_ref = float(np.mean(y_true == 1))

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = float(res.get('roc_auc', auc(fpr, tpr)))
        c = colors.get(model_name, '#333333')
        ls = '--' if 'Baseline' in model_name else '-'
        lw = 2.4 if 'Baseline' in model_name else 1.9

        axes[0].plot(fpr, tpr, color=c, lw=lw, linestyle=ls, label=f"{model_name} (AUC = {roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = float(res.get('pr_auc', auc(rec, prec)))
        axes[1].plot(rec, prec, color=c, lw=lw, linestyle=ls, label=f"{model_name} (PR = {pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], 'k:', lw=1.2, alpha=0.7, label='Random (AUC = 0.500)')
    axes[0].set_title("Receiver Operating Characteristic (ROC)", fontweight='bold')
    axes[0].set_xlabel("False Positive Rate (1 − Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.5)
    axes[0].grid(True, linestyle='--', alpha=0.5)

    if prevalence_ref is not None:
        axes[1].axhline(prevalence_ref, color='k', linestyle=':', lw=1.2, alpha=0.7,
                        label=f'No-skill baseline ({prevalence_ref:.2f})')
    axes[1].set_title("Precision-Recall (PR) Curve", fontweight='bold')
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.5)
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    _save_or_show(fig, output_path)


def plot_per_patient_summary(
    patient_model_metrics: Dict[str, Dict[str, Dict[str, float]]],
    sop_min: float = 30.0,
    output_path: Optional[Path] = None,
) -> None:
    """
    Grouped bar plot comparing models per patient on:
      (1) Pooled ROC-AUC, (2) Seizure Sensitivity (%) vs. Poisson chance line, (3) FPR/h.
    """
    patients = list(patient_model_metrics.keys())
    models = list(next(iter(patient_model_metrics.values())).keys())
    n_p = len(patients)
    n_m = len(models)

    colors = ['#4a5568', '#38b2ac', '#805ad5', '#2f855a', '#2b6cb0', '#dd6b20', '#c53030']
    x = np.arange(n_p)
    w = 0.80 / max(n_m, 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    fig.suptitle("Per-Patient LOSO Performance Across Models (Mean ± SD over 3 Seeds)", fontweight='bold')

    for mi, m in enumerate(models):
        offset = (mi - (n_m - 1) / 2.0) * w
        aucs = [patient_model_metrics[p][m]['auc'] for p in patients]
        auc_sd = [patient_model_metrics[p][m].get('auc_std', 0.0) for p in patients]
        sens = [patient_model_metrics[p][m]['sens'] * 100.0 for p in patients]
        sens_sd = [patient_model_metrics[p][m].get('sens_std', 0.0) * 100.0 for p in patients]
        fprs = [patient_model_metrics[p][m]['fpr_h'] for p in patients]
        fpr_sd = [patient_model_metrics[p][m].get('fpr_h_std', 0.0) for p in patients]

        c = colors[mi % len(colors)]
        axes[0].bar(x + offset, aucs, width=w, yerr=auc_sd, capsize=2, color=c, alpha=0.88, label=m)
        axes[1].bar(x + offset, sens, width=w, yerr=sens_sd, capsize=2, color=c, alpha=0.88, label=m)
        axes[2].bar(x + offset, fprs, width=w, yerr=fpr_sd, capsize=2, color=c, alpha=0.88, label=m)

    axes[0].axhline(0.5, color='k', linestyle=':', lw=1.2, alpha=0.7)
    axes[0].set_title("Pooled ROC-AUC (↑ better)", fontweight='bold')
    axes[0].set_ylabel("AUC-ROC")
    axes[0].set_ylim(0.3, 1.05)

    axes[1].set_title("Seizure Sensitivity % (↑ better)", fontweight='bold')
    axes[1].set_ylabel("Sensitivity (%)")
    axes[1].set_ylim(0, 112)

    axes[2].set_title("False Predictions / Hour (↓ better)", fontweight='bold')
    axes[2].set_ylabel("FPR/h")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(patients, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.4, axis='y')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=min(4, n_m),
               bbox_to_anchor=(0.5, -0.06), frameon=True, facecolor='white', fontsize=9)

    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    _save_or_show(fig, output_path)


def plot_random_predictor_comparison(
    model_points: Dict[str, Dict[str, float]],
    sop_min: float = 30.0,
    title_suffix: str = "",
    output_path: Optional[Path] = None,
) -> None:
    """
    Plots Sensitivity vs. FPR/h operating points against the analytical
    Poisson random predictor curve: P_chance = 1 - exp(-FPR/h * SOP_hours).
    """
    max_fpr = max([0.8] + [v['fpr_h'] for v in model_points.values()]) * 1.2
    fpr_range = np.linspace(0.0, max_fpr, 200)
    chance_sens = (1.0 - np.exp(-fpr_range * (sop_min / 60.0))) * 100.0

    colors = {
        'Baseline (BandPower LogReg)': '#4a5568',
        'LogReg (Complexity Biomarkers)': '#38b2ac',
        'LogReg (Full Biomarkers)': '#805ad5',
        'Random Forest': '#2f855a',
        'SVM (RBF)': '#2b6cb0',
        'PyTorch MLP (ANN)': '#dd6b20',
        'EEGNet (Raw EEG)': '#c53030',
    }
    markers = ['s', '^', 'D', 'o', 'P', 'X', '*']

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ax.plot(fpr_range, chance_sens, 'k--', lw=2.0,
            label=f"Poisson Random Predictor (SOP = {sop_min:.0f} min)")
    ax.fill_between(fpr_range, 0, chance_sens, color='gray', alpha=0.10, label='Chance zone (at/below random)')

    for i, (name, pt) in enumerate(model_points.items()):
        c = colors.get(name, '#333333')
        mk = markers[i % len(markers)]
        ax.scatter(
            pt['fpr_h'], pt['sens'] * 100.0,
            color=c, marker=mk, s=115, zorder=5, edgecolor='white', linewidth=0.8,
            label=f"{name} ({pt['sens']*100:.1f}%, {pt['fpr_h']:.2f}/h)",
        )

    ax.set_title(f"Model Operating Points vs. Analytical Poisson Chance{title_suffix}", fontweight='bold')
    ax.set_xlabel("False Predictions per Hour (FPR/h)")
    ax.set_ylabel("Seizure-Level Sensitivity (%)")
    ax.set_xlim(-0.02 * max_fpr, max_fpr)
    ax.set_ylim(-3, 108)
    ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.5)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    _save_or_show(fig, output_path)
