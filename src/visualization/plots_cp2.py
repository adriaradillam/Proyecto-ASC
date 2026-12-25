"""
Extended Visualization Suite for Checkpoint 2.
Applications of Soft Computing (ASC).

Includes:
  1. plot_learning_curves       — Train vs. Val Loss and Train vs. Val AUC (mean ± SD across runs).
  2. plot_model_comparison_bars — Pooled AUC, Sensitivity, and FPR/h across models (mean ± SD over seeds).
  3. plot_bootstrap_ci          — Block-bootstrap forest plot with 3-state significance (better/worse/n.s.).
  4. plot_feature_importance    — Top-N Random Forest MDI importances (exact 18-channel names).
  5. plot_confusion_matrices    — Confusion matrices showing BOTH raw counts and row-normalized %.
  6. plot_alarm_timeline        — Real fold-aligned alarm timeline (zero hardcoded counts).
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10.5,
    'axes.labelsize': 11.5,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 13.5,
    'figure.dpi': 150,
    'savefig.dpi': 300,
})

_PALETTE = {
    'Baseline (BandPower LogReg)': '#4a5568',
    'LogReg (Complexity Biomarkers)': '#38b2ac',
    'LogReg (Full Biomarkers)': '#805ad5',
    'Random Forest': '#2f855a',
    'SVM (RBF)': '#2b6cb0',
    'PyTorch MLP (ANN)': '#dd6b20',
    'EEGNet (Raw EEG)': '#c53030',
}


def _save_or_show(fig: plt.Figure, output_path: Optional[Path]) -> None:
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
    else:
        plt.show()


def _pad_and_stats(series_list: List[List[float]]) -> tuple:
    """Pad variable-length early-stopped curves with NaN to compute mean ± SD per epoch."""
    if not series_list:
        return np.array([]), np.array([]), np.array([])
    max_len = max(len(s) for s in series_list)
    mat = np.full((len(series_list), max_len), np.nan, dtype=float)
    for i, s in enumerate(series_list):
        mat[i, :len(s)] = s
    with np.errstate(all='ignore'):
        mean = np.nanmean(mat, axis=0)
        std = np.nanstd(mat, axis=0)
    epochs = np.arange(1, max_len + 1)
    return epochs, mean, std


def plot_learning_curves(
    curves_list: List[Dict[str, List[float]]],
    model_name: str = "Deep Model",
    output_path: Optional[Path] = None,
) -> None:
    """
    Plot Train vs. Validation Loss and Train vs. Validation AUC (mean ± 1 SD across folds/seeds).
    Accepts either a single curve dict or a list of curve dicts.
    """
    if isinstance(curves_list, dict):
        curves_list = [curves_list]
    if not curves_list:
        return

    tr_loss_s = [c['train_loss'] for c in curves_list if c.get('train_loss')]
    va_loss_s = [c['val_loss'] for c in curves_list if c.get('val_loss')]
    tr_auc_s = [c['train_auc'] for c in curves_list if c.get('train_auc')]
    va_auc_s = [c['val_auc'] for c in curves_list if c.get('val_auc')]

    ep, tr_l_m, tr_l_s = _pad_and_stats(tr_loss_s)
    _, va_l_m, va_l_s = _pad_and_stats(va_loss_s)
    _, tr_a_m, tr_a_s = _pad_and_stats(tr_auc_s)
    _, va_a_m, va_a_s = _pad_and_stats(va_auc_s)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    fig.suptitle(
        f"{model_name} Training Dynamics (Mean ± SD across {len(tr_loss_s)} LOSO Folds × Seeds)",
        fontweight='bold',
    )

    axes[0].plot(ep, tr_l_m, color='#2b6cb0', lw=2.0, label='Train Loss')
    axes[0].fill_between(ep, tr_l_m - tr_l_s, tr_l_m + tr_l_s, color='#2b6cb0', alpha=0.16)
    if len(va_l_m):
        axes[0].plot(ep, va_l_m, color='#c53030', lw=2.0, linestyle='--', label='Val Loss (Early Stop)')
        axes[0].fill_between(ep, va_l_m - va_l_s, va_l_m + va_l_s, color='#c53030', alpha=0.16)
        best_ep = int(np.nanargmin(va_l_m)) + 1
        axes[0].axvline(best_ep, color='gray', linestyle=':', lw=1.4, label=f'Min mean val loss (ep {best_ep})')
    axes[0].set_title("Weighted BCEWithLogits Loss", fontweight='bold')
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(frameon=True, facecolor='white', fontsize=8.8)
    axes[0].grid(True, linestyle='--', alpha=0.45)

    if len(tr_a_m):
        axes[1].plot(ep, tr_a_m, color='#2b6cb0', lw=2.0, label='Train AUC')
        axes[1].fill_between(ep, np.clip(tr_a_m - tr_a_s, 0, 1), np.clip(tr_a_m + tr_a_s, 0, 1),
                             color='#2b6cb0', alpha=0.16)
    if len(va_a_m):
        axes[1].plot(ep, va_a_m, color='#2f855a', lw=2.0, linestyle='--', label='Val AUC')
        axes[1].fill_between(ep, np.clip(va_a_m - va_a_s, 0, 1), np.clip(va_a_m + va_a_s, 0, 1),
                             color='#2f855a', alpha=0.16)
    axes[1].set_title("ROC-AUC Learning Curve", fontweight='bold')
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC-ROC")
    axes[1].set_ylim(0.35, 1.04)
    axes[1].legend(loc='lower right', frameon=True, facecolor='white', fontsize=8.8)
    axes[1].grid(True, linestyle='--', alpha=0.45)

    plt.tight_layout()
    _save_or_show(fig, output_path)


def plot_model_comparison_bars(
    results: Dict[str, Dict[str, float]],
    title_suffix: str = "",
    output_path: Optional[Path] = None,
) -> None:
    """Bar charts of pooled AUC-ROC, Seizure Sensitivity, and FPR/h (mean ± SD across seeds)."""
    models = list(results.keys())
    x = np.arange(len(models))
    colors = [_PALETTE.get(m, '#333333') for m in models]

    aucs = np.array([results[m]['auc'] for m in models], dtype=float)
    auc_sd = np.array([results[m].get('auc_std', 0.0) for m in models], dtype=float)
    sens = np.array([results[m]['sens'] * 100.0 for m in models], dtype=float)
    sens_sd = np.array([results[m].get('sens_std', 0.0) * 100.0 for m in models], dtype=float)
    fprs = np.array([results[m]['fpr_h'] for m in models], dtype=float)
    fpr_sd = np.array([results[m].get('fpr_h_std', 0.0) for m in models], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    fig.suptitle(f"Model Comparison — Leak-Free LOSO (Mean ± SD over 3 Seeds){title_suffix}", fontweight='bold', y=1.02)

    max_fpr = max(0.5, float(np.max(fprs + fpr_sd))) * 1.25
    specs = [
        (axes[0], aucs, auc_sd, 1.0, 'Pooled ROC-AUC', 'ROC-AUC (↑ better)', (0.0, 1.12), '{:.3f}'),
        (axes[1], sens, sens_sd, 100.0, 'Seizure Sensitivity (%)', 'Sensitivity (↑ better)', (0.0, 118.0), '{:.1f}%'),
        (axes[2], fprs, fpr_sd, None, 'False Predictions / Hour', 'FPR/h (↓ better)', (0.0, max_fpr), '{:.2f}'),
    ]

    for ax, vals, sds, cap, ylabel, title, ylim, fmt in specs:
        low_e = np.minimum(vals, sds)
        up_e = np.minimum(sds, np.maximum(0.0, cap - vals)) if cap is not None else sds
        bars = ax.bar(
            x, vals, width=0.62, color=colors,
            yerr=[low_e, up_e], capsize=3.5, alpha=0.88, edgecolor='white',
            error_kw={'elinewidth': 1.2, 'ecolor': '#222222'},
        )
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=24, ha='right', fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold')
        ax.set_ylim(ylim)
        ax.grid(True, linestyle='--', alpha=0.4, axis='y')
        for bar, v, ue in zip(bars, vals, up_e):
            ax.text(
                bar.get_x() + bar.get_width() / 2, v + ue + 0.02 * ylim[1],
                fmt.format(v), ha='center', va='bottom', fontsize=8.2, fontweight='bold'
            )

    plt.tight_layout()
    _save_or_show(fig, output_path)


def plot_bootstrap_ci(
    bootstrap_results: Dict[str, Dict[str, Any]],
    baseline_name: str = "Baseline (BandPower LogReg)",
    title_suffix: str = "",
    output_path: Optional[Path] = None,
) -> None:
    """Block/episode paired bootstrap forest plot showing better / worse / not significant."""
    models = list(bootstrap_results.keys())
    obs = [bootstrap_results[m].get('observed_difference', bootstrap_results[m]['mean_difference']) for m in models]
    lowers = [bootstrap_results[m]['ci_lower'] for m in models]
    uppers = [bootstrap_results[m]['ci_upper'] for m in models]
    pvals = [bootstrap_results[m]['p_value'] for m in models]
    dirs = [bootstrap_results[m].get('direction', 'no_diff') for m in models]

    y_pos = np.arange(len(models))
    dir_color = {'better': '#2f855a', 'worse': '#c53030', 'no_diff': '#4a5568'}
    dir_marker = {'better': 'D', 'worse': 's', 'no_diff': 'o'}
    dir_tag = {'better': 'better', 'worse': 'worse', 'no_diff': 'n.s.'}

    fig, ax = plt.subplots(figsize=(10.2, max(4.6, len(models) * 0.85)))
    fig.suptitle(
        f"Paired Block-Bootstrap ΔAUC (Model − {baseline_name}){title_suffix}\n"
        "95% CI across 1,000 resamples of seizure episodes & 10-min interictal blocks",
        fontweight='bold', fontsize=12,
    )

    for i, (m, d, lo, hi, p, dr) in enumerate(zip(models, obs, lowers, uppers, pvals, dirs)):
        c = dir_color.get(dr, '#4a5568')
        mk = dir_marker.get(dr, 'o')
        ax.errorbar(d, i, xerr=[[max(0.0, d - lo)], [max(0.0, hi - d)]],
                    fmt=mk, color=c, markersize=7.5, capsize=4.5, lw=2.0, elinewidth=2.0)
        ax.text(
            d, i + 0.22,
            f"Δ={d:+.3f} (p={p:.3f}, {dir_tag[dr]})",
            va='bottom', ha='center', fontsize=8.3, fontweight='bold', color=c,
        )

    ax.axvline(0.0, color='black', linestyle='--', lw=1.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(models, fontsize=9.5)
    ax.set_ylim(-0.6, len(models) - 0.15)
    span = max(0.02, max(uppers) - min(lowers))
    ax.set_xlim(min(min(lowers) - 0.18 * span, -0.02), max(max(uppers) + 0.18 * span, 0.02))
    ax.set_xlabel("ΔAUC-ROC (positive = model outperforms baseline)")
    ax.grid(True, linestyle='--', alpha=0.45, axis='x')

    handles = [
        plt.Line2D([0], [0], marker='D', color='w', markerfacecolor='#2f855a', markersize=8, label='Sig. better (CI > 0)'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='#c53030', markersize=8, label='Sig. worse (CI < 0)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#4a5568', markersize=8, label='Not significant (includes 0)'),
        plt.Line2D([0], [0], color='black', linestyle='--', lw=1.6, label='Baseline (ΔAUC = 0)'),
    ]
    ax.legend(handles=handles, loc='lower right', frameon=True, facecolor='white', framealpha=0.92, fontsize=8.5)

    plt.tight_layout()
    _save_or_show(fig, output_path)


def plot_feature_importance(
    importances: np.ndarray,
    feature_names: List[str],
    top_n: int = 20,
    title_suffix: str = "",
    output_path: Optional[Path] = None,
) -> None:
    """Horizontal bar chart of top-N Random Forest MDI importances."""
    top_n = min(top_n, len(importances))
    sorted_idx = np.argsort(importances)[::-1][:top_n]
    top_names = [feature_names[i] for i in sorted_idx]
    top_vals = importances[sorted_idx]

    fig, ax = plt.subplots(figsize=(9.5, max(5, top_n * 0.36)))
    y_pos = np.arange(top_n)[::-1]
    ax.barh(y_pos, top_vals, color='#2f855a', alpha=0.88, edgecolor='white')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_names, fontsize=9)
    ax.set_xlabel("Mean Decrease in Impurity (MDI)")
    ax.set_title(
        f"Random Forest Feature Importances — Top {top_n} Biomarkers{title_suffix}",
        fontweight='bold',
    )
    ax.grid(True, linestyle='--', alpha=0.4, axis='x')

    plt.tight_layout()
    _save_or_show(fig, output_path)


def plot_confusion_matrices(
    model_preds: Dict[str, Dict[str, np.ndarray]],
    title_suffix: str = "",
    output_path: Optional[Path] = None,
) -> None:
    """
    Side-by-side confusion matrices displaying BOTH raw window counts AND row-normalized recall/specificity
    (per ASC1_CNN_CIFAR10_Guide.pdf p. 14).
    """
    from sklearn.metrics import confusion_matrix

    n = len(model_preds)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.65 * cols, 3.35 * rows))
    axes_flat = np.atleast_1d(axes).flatten()

    fig.suptitle(f"Confusion Matrices (Raw Counts & Row-Normalized %){title_suffix}", fontweight='bold', y=1.01)

    for ax, (name, d) in zip(axes_flat, model_preds.items()):
        cm_raw = confusion_matrix(d['y_true'], d['y_pred'], labels=[0, 1])
        cm_norm = cm_raw.astype(float) / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1)
        annot = np.empty_like(cm_raw, dtype=object)
        for r in range(2):
            for c in range(2):
                annot[r, c] = f"{cm_raw[r, c]}\n({cm_norm[r, c]*100:.1f}%)"

        sns.heatmap(
            cm_norm, annot=annot, fmt='', ax=ax,
            cmap='Blues', vmin=0, vmax=1,
            xticklabels=['Interictal', 'Preictal'],
            yticklabels=['Interictal', 'Preictal'],
            linewidths=0.6, cbar=False, annot_kws={'fontsize': 9.5, 'fontweight': 'bold'},
        )
        ax.set_title(name, fontsize=9.5, fontweight='bold')
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")

    for ax in axes_flat[n:]:
        ax.axis('off')

    plt.tight_layout()
    _save_or_show(fig, output_path)


def plot_alarm_timeline(
    y_true: np.ndarray,
    alarm_probs: np.ndarray,
    seizure_ids: List[str],
    thresholds: np.ndarray,
    sop_min: float = 30.0,
    sph_min: float = 5.0,
    model_name: str = "Model",
    patient_id: str = "",
    output_path: Optional[Path] = None,
) -> None:
    """
    Real fold-aligned alarm timeline built directly from OOF seizure_ids & per-fold validation thresholds.
    Zero hardcoded sample counts.
    """
    y_true = np.asarray(y_true, dtype=int)
    alarm_probs = np.asarray(alarm_probs, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    sids_arr = np.asarray(seizure_ids)

    n_win = len(y_true)
    t_cursor = 0.0
    t_plot: List[float] = []
    p_plot: List[float] = []
    thr_plot: List[float] = []
    sop_spans, sph_spans, onset_times = [], [], []
    sz_labels = []

    idx = 0
    while idx < n_win:
        sid = sids_arr[idx]
        j = idx
        while j < n_win and sids_arr[j] == sid:
            j += 1
        block_len = j - idx
        step_h = (5.0 / 3600.0) if sid != "interictal" else (10.0 / 3600.0)
        block_t = t_cursor + np.arange(block_len) * step_h
        t_plot.extend(block_t.tolist())
        p_plot.extend(alarm_probs[idx:j].tolist())
        thr_plot.extend(thresholds[idx:j].tolist())

        block_end = float(block_t[-1] + step_h)
        if sid != "interictal":
            sop_spans.append((t_cursor, block_end))
            sph_s = block_end
            sph_e = sph_s + sph_min / 60.0
            sph_spans.append((sph_s, sph_e))
            onset_times.append(sph_e)
            sz_labels.append(sid.replace("_s0", ""))
            t_plot.append(np.nan)
            p_plot.append(np.nan)
            thr_plot.append(np.nan)
            t_cursor = sph_e + 0.04
        else:
            t_cursor = block_end
        idx = j

    t_arr = np.asarray(t_plot, dtype=float)
    p_arr = np.asarray(p_plot, dtype=float)
    thr_arr = np.asarray(thr_plot, dtype=float)

    fig, ax = plt.subplots(figsize=(14.5, 5.0))
    ax.plot(t_arr, p_arr, color='#2b6cb0', lw=1.0, alpha=0.88, label='Preictal probability')
    ax.plot(t_arr, thr_arr, color='black', linestyle='--', lw=1.3, label='Val-tuned threshold')

    valid = (~np.isnan(p_arr)) & (p_arr >= thr_arr)
    ax.fill_between(t_arr, p_arr, thr_arr, where=valid, color='#c53030', alpha=0.28, label='Window >= threshold')

    for k, ((s0, s1), (h0, h1), onset, slbl) in enumerate(zip(sop_spans, sph_spans, onset_times, sz_labels), start=1):
        ax.axvspan(s0, s1, color='#c53030', alpha=0.10)
        ax.axvspan(h0, h1, color='#dd6b20', alpha=0.28)
        ax.axvline(onset, color='#c53030', linestyle=':', lw=1.8)
        ax.text(onset, 1.03, f"Sz {k}", color='#9b2c2c', fontsize=8, fontweight='bold', ha='center', va='bottom')

    handles, labels = ax.get_legend_handles_labels()
    handles.extend([
        mpatches.Patch(color='#c53030', alpha=0.18, label=f'Preictal SOP ({sop_min:.0f} min)'),
        mpatches.Patch(color='#dd6b20', alpha=0.35, label=f'SPH ({sph_min:.0f} min excluded)'),
        plt.Line2D([0], [0], color='#c53030', linestyle=':', lw=1.8, label='Seizure onset'),
    ])
    ax.legend(handles=handles, loc='lower left', ncol=3, frameon=True, facecolor='white', framealpha=0.92, fontsize=8.5)
    ax.set_xlabel("Cumulative Out-of-Fold Timeline Across LOSO Folds (hours)")
    ax.set_ylabel("Preictal Probability")
    ax.set_ylim(-0.02, 1.13)
    ax.set_xlim(0, max(t_cursor, 0.5))
    ax.set_title(
        f"Out-of-Fold Alarm Probability Timeline — {model_name} ({patient_id}, {len(onset_times)} seizures)",
        fontweight='bold',
    )
    ax.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    _save_or_show(fig, output_path)
