"""
Visualization Suite for Checkpoint 3 — Error Analysis.
Applications of Soft Computing (ASC).
Zero hardcoded metrics; supports MISSes, multiple patients, and exact 18-channel labels.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import expon

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10.5,
    'axes.labelsize': 11.5,
    'axes.titlesize': 12,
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


def plot_per_seizure_breakdown(
    per_seizure_results: List[Dict[str, Any]],
    model_name: str = "Best Model",
    output_path: Optional[Path] = None,
) -> None:
    """Bar chart of per-seizure HIT/MISS peak probability and real lead time to onset."""
    if not per_seizure_results:
        return

    n = len(per_seizure_results)
    labels = [
        f"{r['patient_id']}\n{r['seizure_id'].replace('_s0', '')}"
        if r.get('patient_id') else r['seizure_id'].replace('_s0', '')
        for r in per_seizure_results
    ]
    peak_probs = [r['peak_preictal_prob'] for r in per_seizure_results]
    lead_times = [r['lead_time_min'] if r['predicted'] else 0.0 for r in per_seizure_results]
    predicted = [r['predicted'] for r in per_seizure_results]
    colors = ['#2f855a' if p else '#c53030' for p in predicted]
    x = np.arange(n)

    fig, axes = plt.subplots(2, 1, figsize=(max(10.5, n * 0.65), 7.6), sharex=True)
    fig.suptitle(f"Per-Seizure Error Audit — {model_name} (All Patients, Leak-Free LOSO)", fontweight='bold')

    b1 = axes[0].bar(x, peak_probs, width=0.68, color=colors, alpha=0.88, edgecolor='white')
    axes[0].set_ylabel("Peak Preictal Prob.")
    axes[0].set_title("Peak Preictal Probability per Held-Out Seizure", fontweight='bold')
    axes[0].set_ylim(0, 1.15)
    axes[0].grid(True, linestyle='--', alpha=0.4, axis='y')
    for bar, v in zip(b1, peak_probs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}",
                     ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    axes[0].legend(
        handles=[mpatches.Patch(color='#2f855a', label='Predicted (HIT)'),
                 mpatches.Patch(color='#c53030', label='Missed (MISS)')],
        loc='lower right', frameon=True, facecolor='white', fontsize=9,
    )

    b2 = axes[1].bar(x, lead_times, width=0.68, color=colors, alpha=0.88, edgecolor='white')
    axes[1].axhline(5.0, color='#dd6b20', linestyle='--', lw=1.8, label='SPH = 5.0 min (minimum intervention)')
    axes[1].axhspan(0, 5.0, color='#dd6b20', alpha=0.14, label='SPH zone (< 5 min)')
    axes[1].set_ylabel("Lead Time (min to onset)")
    axes[1].set_title("Real Alarm Lead Time (First k=3 Consecutive Trigger to Seizure Onset)", fontweight='bold')
    axes[1].set_ylim(0, max(38.0, max(lead_times) * 1.15))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=38, ha='right', fontsize=7.5)
    axes[1].grid(True, linestyle='--', alpha=0.4, axis='y')
    axes[1].legend(loc='upper right', frameon=True, facecolor='white', fontsize=9)
    for bar, v, hit in zip(b2, lead_times, predicted):
        txt = f"{v:.1f}" if hit else "MISS"
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.7, txt,
                     ha='center', va='bottom', fontsize=7.2, fontweight='bold',
                     color='#1a202c' if hit else '#c53030')

    plt.tight_layout()
    _save_or_show(fig, output_path)


def plot_lead_time_histogram(
    lead_time_stats: Dict[str, Any],
    sph_min: float = 5.0,
    output_path: Optional[Path] = None,
) -> None:
    """Histogram of real lead times across predicted seizures relative to SPH (5 min) and SOP+SPH (35 min)."""
    lead_times = lead_time_stats.get('lead_times_min', [])
    if not lead_times:
        return

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    bins = np.arange(0.0, 37.5, 2.5)
    ax.hist(lead_times, bins=bins, rwidth=0.86, color='#2f855a', alpha=0.86,
            edgecolor='white', label='Predicted seizures')
    ax.axvspan(0, sph_min, color='#c53030', alpha=0.12, label=f'SPH excluded (< {sph_min:.0f} min)')
    ax.axvline(sph_min, color='#c53030', linestyle='--', lw=2.0, label=f'SPH = {sph_min:.0f} min')
    mean_lt = float(lead_time_stats.get('mean_lead_time_min', np.mean(lead_times)))
    med_lt = float(lead_time_stats.get('median_lead_time_min', np.median(lead_times)))
    ax.axvline(mean_lt, color='#2b6cb0', linestyle=':', lw=2.0, label=f'Mean = {mean_lt:.1f} min')
    ax.axvline(med_lt, color='#805ad5', linestyle='-.', lw=1.6, label=f'Median = {med_lt:.1f} min')

    ax.set_xlim(0, 36.5)
    ax.set_xlabel("Alarm Lead Time Before Seizure Onset (minutes)")
    ax.set_ylabel("Number of Seizures")
    ax.set_title(
        f"Alarm Lead-Time Distribution — {lead_time_stats.get('n_predicted', 0)}/"
        f"{lead_time_stats.get('n_total', 0)} Seizures Predicted "
        f"({lead_time_stats.get('frac_above_sph', 0)*100:.0f}% >= SPH)",
        fontweight='bold',
    )
    ax.legend(loc='upper left', frameon=True, facecolor='white', fontsize=8.8)
    ax.grid(True, linestyle='--', alpha=0.45)

    plt.tight_layout()
    _save_or_show(fig, output_path)


def plot_false_alarm_iai(
    fa_clustering: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> None:
    """Histogram of inter-alarm intervals (IAI) with exponential (Poisson) fit when n >= 5."""
    iai = fa_clustering.get('iai_values_sec', [])
    if fa_clustering.get('n_false_alarm_events', 0) < 5 or len(iai) < 4:
        return

    iai_min = np.asarray(iai, dtype=float) / 60.0
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.hist(iai_min, bins=min(12, len(iai_min)), density=True, color='#2b6cb0',
            alpha=0.80, edgecolor='white', label='Observed IAI')
    loc, scale = expon.fit(iai_min, floc=0)
    x_r = np.linspace(0, max(iai_min.max(), 1.0), 200)
    ax.plot(x_r, expon.pdf(x_r, loc=loc, scale=scale), color='#c53030', lw=2.0,
            linestyle='--', label='Exponential fit (Poisson null)')

    ax.set_xlabel("Inter-Alarm Interval (minutes)")
    ax.set_ylabel("Density")
    ax.set_title(
        f"False Alarm IAI Distribution (n={fa_clustering['n_false_alarm_events']} events)\n"
        f"CV={fa_clustering['iai_cv']:.2f} | Fano={fa_clustering['fano_factor']:.2f}",
        fontweight='bold',
    )
    ax.legend(frameon=True, facecolor='white')
    ax.grid(True, linestyle='--', alpha=0.45)

    plt.tight_layout()
    _save_or_show(fig, output_path)


_ABLATION_LABELS = {
    'band_power_only': 'Band Powers Only (90d)',
    'complexity_only': 'Complexity + Ratio Only (90d)',
    'ablate_band_power': 'Drop All Band Powers (δ–γ)',
    'ablate_delta': 'Drop Delta (0.5–4 Hz)',
    'ablate_theta': 'Drop Theta (4–8 Hz)',
    'ablate_alpha': 'Drop Alpha (8–13 Hz)',
    'ablate_beta': 'Drop Beta (13–30 Hz)',
    'ablate_gamma': 'Drop Gamma (30–45 Hz)',
    'ablate_slow_fast': 'Drop Slow/Fast Ratio',
    'ablate_entropy': 'Drop Spectral Entropy',
    'ablate_hjorth': 'Drop Hjorth (Act/Mob/Comp)',
}


def plot_ablation_study(
    ablation_results: Dict[str, Dict[str, float]],
    title_suffix: str = "",
    output_path: Optional[Path] = None,
) -> None:
    """Horizontal bar chart of Δ pooled AUC vs. full 180d feature vector."""
    base_auc = ablation_results.get('all_features', {}).get('pooled_auc', 0.0)
    items = [(k, float(v['delta_auc'])) for k, v in ablation_results.items() if k != 'all_features']
    if not items:
        return

    items.sort(key=lambda t: t[1])
    names = [_ABLATION_LABELS.get(k, k) for k, _ in items]
    deltas = [d for _, d in items]
    colors = ['#c53030' if d < 0 else '#4a5568' for d in deltas]

    fig, ax = plt.subplots(figsize=(9.8, max(4.8, len(items) * 0.48)))
    y_pos = np.arange(len(items))
    ax.barh(y_pos, deltas, height=0.66, color=colors, alpha=0.88, edgecolor='white')
    ax.axvline(0, color='black', lw=1.5, linestyle='--')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlabel("Δ Pooled ROC-AUC vs. Full 180d Biomarkers (negative = drop when removed)")
    ax.set_title(
        f"Biomarker Ablation Study{title_suffix}\n"
        f"Full 180d Baseline Pooled AUC = {base_auc:.4f}",
        fontweight='bold',
    )
    ax.grid(True, linestyle='--', alpha=0.4, axis='x')

    max_abs = max(max(abs(d) for d in deltas), 0.005)
    ax.set_xlim(min(min(deltas) - 0.25 * max_abs, -0.005), max(max(deltas) + 0.25 * max_abs, 0.005))
    off = 0.03 * max_abs
    for i, d in enumerate(deltas):
        ax.text(
            d - off if d < 0 else d + off, i, f"{d:+.4f}",
            va='center', ha='right' if d < 0 else 'left',
            fontsize=8.6, fontweight='bold', color='#9b2c2c' if d < 0 else '#2d3748',
        )

    ax.legend(
        handles=[
            mpatches.Patch(color='#c53030', alpha=0.88, label='AUC drop (informative group)'),
            mpatches.Patch(color='#4a5568', alpha=0.88, label='AUC unchanged/higher (redundant/noisy)'),
        ],
        loc='lower right', frameon=True, facecolor='white', fontsize=8.5,
    )
    plt.tight_layout()
    _save_or_show(fig, output_path)


def plot_channel_heatmap(
    channel_results: Dict[str, Dict[str, float]],
    full_model_auc: Optional[float] = None,
    title_suffix: str = "",
    output_path: Optional[Path] = None,
) -> None:
    """Single-channel LOSO pooled AUC across all 18 retained bipolar channels (zero hardcoding)."""
    channels = list(channel_results.keys())
    aucs = np.array([channel_results[ch].get('pooled_auc', channel_results[ch]['auc_mean']) for ch in channels], dtype=float)

    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    vmin, vmax = float(aucs.min()), float(aucs.max())
    if abs(vmax - vmin) < 1e-6:
        vmax = vmin + 1e-3
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.cm.RdYlGn
    colors = cmap(norm(aucs))

    x = np.arange(len(channels))
    bars = ax.bar(x, aucs, width=0.72, color=colors, alpha=0.92, edgecolor='#333333', linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(channels, rotation=32, ha='right', fontsize=9, fontweight='bold')
    ax.set_ylabel("Single-Channel Pooled LOSO AUC-ROC")
    ax.set_title(
        f"Spatial Channel Importance — Single-Channel Biomarkers ({len(channels)} Channels){title_suffix}",
        fontweight='bold',
    )

    y_low = max(0.35, min(0.5, vmin - 0.05))
    y_high = min(1.06, max(1.02, vmax + 0.06))
    ax.set_ylim(y_low, y_high)

    if full_model_auc is not None:
        ax.axhline(full_model_auc, color='#2b6cb0', linestyle='--', lw=1.7,
                   label=f'Full {len(channels)}-Channel Model (AUC = {full_model_auc:.3f})')
    ax.axhline(0.5, color='k', linestyle=':', lw=1.1, alpha=0.6, label='Random (AUC = 0.500)')

    for bar, v in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}",
                ha='center', va='bottom', fontsize=7.5, fontweight='bold')

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.015, aspect=25)
    cbar.set_label("Single-Channel AUC-ROC", fontsize=9.5)

    ax.legend(loc='lower right', frameon=True, facecolor='white', fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.4, axis='y')

    plt.tight_layout()
    _save_or_show(fig, output_path)
