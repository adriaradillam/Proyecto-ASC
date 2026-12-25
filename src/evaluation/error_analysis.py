"""
Checkpoint 3: In-Depth Clinical Error Analysis for EEG Seizure Prediction.
Applications of Soft Computing (ASC).

Implements:
1. Per-seizure HIT/MISS breakdown using REAL `time_to_onset_sec` and symmetric k-consecutive rule.
2. Lead-time distribution relative to SPH (5 min) and SOP+SPH (35 min).
3. Honest false-alarm temporal clustering on REAL `timeline_sec` (only infers CV/Fano when n >= 5).
4. Biomarker group comparison & ablation study (all vs band-power-only vs complexity-only vs leave-group-out).
5. Spatial single-channel importance using EXACT retained 18 bipolar channel names.
"""

import logging
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from src.config import EEGConfig, default_config
from src.evaluation.loso import run_loso_cv
from src.evaluation.metrics import _find_consecutive_trigger, compute_seizure_level_metrics
from src.features.biomarkers import BiomarkerExtractor

logger = logging.getLogger(__name__)


def per_seizure_breakdown(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    seizure_ids: List[str],
    time_to_onset_sec: np.ndarray,
    config: Optional[EEGConfig] = None,
    y_pred: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    patient_id: str = "",
) -> List[Dict[str, Any]]:
    """
    Compute per-seizure prediction outcome using REAL time-to-onset timestamps
    and the exact symmetric k-consecutive alarm rule.
    """
    cfg = config or default_config
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred_arr = (
        np.asarray(y_pred, dtype=int)
        if y_pred is not None
        else (y_prob >= threshold).astype(int)
    )
    tto = np.asarray(time_to_onset_sec, dtype=float)
    sids_arr = np.asarray(seizure_ids)

    unique_seizures = sorted(set(s for s in seizure_ids if s != "interictal"))
    results: List[Dict[str, Any]] = []

    for s_id in unique_seizures:
        mask = sids_arr == s_id
        preds_sz = y_pred_arr[mask]
        probs_sz = y_prob[mask]
        tto_sz = tto[mask]

        # Sort chronologically (most negative time_to_onset first)
        order = np.argsort(tto_sz)
        preds_sz = preds_sz[order]
        probs_sz = probs_sz[order]
        tto_sz = tto_sz[order]

        trigger_idx = _find_consecutive_trigger(preds_sz, cfg.alarm_k_consecutive)
        alarm_triggered = trigger_idx is not None

        if alarm_triggered:
            # tto_sz is negative seconds before seizure onset (window END to onset)
            lead_time_sec = max(0.0, float(-tto_sz[trigger_idx]))
        else:
            lead_time_sec = 0.0

        results.append({
            "patient_id": patient_id,
            "seizure_id": s_id,
            "n_preictal_windows": int(mask.sum()),
            "predicted": bool(alarm_triggered),
            "lead_time_sec": float(lead_time_sec),
            "lead_time_min": float(lead_time_sec / 60.0),
            "n_positive_windows": int(np.sum(preds_sz == 1)),
            "frac_positive_windows": float(np.mean(preds_sz == 1)),
            "peak_preictal_prob": float(probs_sz.max()),
            "mean_preictal_prob": float(probs_sz.mean()),
            "min_window_tto_min": float(-tto_sz.min() / 60.0),
            "max_window_tto_min": float(-tto_sz.max() / 60.0),
        })

    return results


def compute_lead_time_distribution(
    per_seizure_results: List[Dict[str, Any]],
    sph_min: float = 5.0,
) -> Dict[str, Any]:
    """Summarize real alarm lead-time distribution across predicted seizures."""
    predicted = [r for r in per_seizure_results if r["predicted"]]
    n_total = len(per_seizure_results)
    if not predicted:
        return {
            "n_predicted": 0,
            "n_total": n_total,
            "sensitivity": 0.0,
            "lead_times_min": [],
            "mean_lead_time_min": 0.0,
            "median_lead_time_min": 0.0,
            "std_lead_time_min": 0.0,
            "min_lead_time_min": 0.0,
            "max_lead_time_min": 0.0,
            "frac_above_sph": 0.0,
        }

    lead_times = np.array([r["lead_time_min"] for r in predicted], dtype=float)
    return {
        "n_predicted": len(predicted),
        "n_total": n_total,
        "sensitivity": float(len(predicted) / max(n_total, 1)),
        "lead_times_min": lead_times.tolist(),
        "mean_lead_time_min": float(lead_times.mean()),
        "median_lead_time_min": float(np.median(lead_times)),
        "std_lead_time_min": float(lead_times.std()),
        "min_lead_time_min": float(lead_times.min()),
        "max_lead_time_min": float(lead_times.max()),
        "frac_above_sph": float(np.mean(lead_times >= sph_min)),
    }


def analyze_false_alarm_clustering(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    seizure_ids: List[str],
    timeline_sec: np.ndarray,
    config: Optional[EEGConfig] = None,
    y_pred: Optional[np.ndarray] = None,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Analyze inter-alarm intervals (IAI) of FALSE ALARM EVENTS (after symmetric
    k-consecutive + 30-min refractory rule) using REAL interictal timeline timestamps.
    Only interprets CV and Fano factor when n_false_alarms >= 5.
    """
    cfg = config or default_config
    y_pred_arr = (
        np.asarray(y_pred, dtype=int)
        if y_pred is not None
        else (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    )
    sids_arr = np.asarray(seizure_ids)
    ii_mask = sids_arr == "interictal"
    ii_times = np.asarray(timeline_sec, dtype=float)[ii_mask]
    ii_order = np.argsort(ii_times)
    ii_times = ii_times[ii_order]
    ii_preds = y_pred_arr[ii_mask][ii_order]
    ii_probs = np.asarray(y_prob, dtype=float)[ii_mask][ii_order]
    ii_sids = ["interictal"] * len(ii_preds)

    sz_m = compute_seizure_level_metrics(
        y_true=np.zeros(len(ii_preds), dtype=int),
        y_prob=ii_probs,
        seizure_ids=ii_sids,
        window_length_sec=cfg.window_length_sec,
        min_consecutive_alarms=cfg.alarm_k_consecutive,
        refractory_min=cfg.refractory_min,
        y_pred_override=ii_preds,
    )
    n_fa = sz_m["false_alarms"]
    fa_idx = sz_m["false_alarm_local_indices"]
    fa_times = ii_times[fa_idx] if fa_idx else np.array([], dtype=float)
    total_hours = sz_m["total_interictal_hours"]
    n_fp_windows = int(np.sum(ii_preds == 1))

    if n_fa < 5:
        return {
            "n_false_alarm_events": int(n_fa),
            "n_false_positive_windows": n_fp_windows,
            "total_interictal_hours": float(total_hours),
            "fpr_per_hour": float(sz_m["fpr_per_hour"]),
            "iai_mean_sec": None,
            "iai_std_sec": None,
            "iai_cv": None,
            "fano_factor": None,
            "iai_values_sec": np.diff(np.sort(fa_times)).tolist() if len(fa_times) >= 2 else [],
            "interpretation": f"Insufficient false alarm events (n={n_fa} < 5) for statistical clustering inference",
        }

    fa_times_sorted = np.sort(fa_times)
    iai = np.diff(fa_times_sorted)
    iai_mean = float(iai.mean())
    iai_std = float(iai.std())
    cv = float(iai_std / iai_mean) if iai_mean > 0 else 0.0

    # Fano factor across 1-hour bins spanning the observed interictal timeline
    t_span_h = max(1.0, (ii_times.max() - ii_times.min()) / 3600.0)
    n_bins = max(2, int(round(t_span_h)))
    counts, _ = np.histogram(fa_times_sorted, bins=n_bins, range=(ii_times.min(), ii_times.max()))
    fano = float(counts.var() / counts.mean()) if counts.mean() > 0 else 0.0

    if fano > 1.3 and cv > 1.2:
        interp = "Clustered (Fano > 1.3, CV > 1.2 — bursty false alarms)"
    elif 0.7 <= fano <= 1.3:
        interp = "Consistent with Poisson-like rate (0.7 <= Fano <= 1.3)"
    else:
        interp = "Underdispersed (Fano < 0.7 — sparse/regular false alarms)"

    return {
        "n_false_alarm_events": int(n_fa),
        "n_false_positive_windows": n_fp_windows,
        "total_interictal_hours": float(total_hours),
        "fpr_per_hour": float(sz_m["fpr_per_hour"]),
        "iai_mean_sec": iai_mean,
        "iai_std_sec": iai_std,
        "iai_cv": cv,
        "fano_factor": fano,
        "iai_values_sec": iai.tolist(),
        "interpretation": interp,
    }


def biomarker_ablation_study(
    X: np.ndarray,
    y: np.ndarray,
    seizure_ids: List[str],
    model_factory_fn: Callable[[], Any],
    timeline_sec: Optional[np.ndarray] = None,
    config: Optional[EEGConfig] = None,
) -> Dict[str, Dict[str, float]]:
    """
    True feature-drop ablation (drops columns instead of zeroing) comparing
    the full 180d feature vector against subsets and leave-one-group-out variants.
    """
    cfg = config or default_config
    n_fpc = BiomarkerExtractor.FEATURES_PER_CHANNEL
    n_channels = X.shape[1] // n_fpc

    feature_subsets: Dict[str, List[int]] = {
        "all_features": list(range(10)),
        "band_power_only": [0, 1, 2, 3, 4],
        "complexity_only": [5, 6, 7, 8, 9],
        "ablate_delta": [i for i in range(10) if i != 0],
        "ablate_theta": [i for i in range(10) if i != 1],
        "ablate_alpha": [i for i in range(10) if i != 2],
        "ablate_beta": [i for i in range(10) if i != 3],
        "ablate_gamma": [i for i in range(10) if i != 4],
        "ablate_band_power": [5, 6, 7, 8, 9],
        "ablate_slow_fast": [i for i in range(10) if i != 5],
        "ablate_entropy": [i for i in range(10) if i != 6],
        "ablate_hjorth": [i for i in range(10) if i not in (7, 8, 9)],
    }

    results: Dict[str, Dict[str, float]] = {}
    base_res = run_loso_cv(
        X, y, seizure_ids, model_factory_fn, cfg,
        timeline_sec=timeline_sec, verbose=False
    )
    base_auc = base_res["aggregated"]["pooled_roc_auc"]
    results["all_features"] = {
        "pooled_auc": float(base_auc),
        "fold_auc_mean": float(base_res["aggregated"]["roc_auc_mean"]),
        "fold_auc_std": float(base_res["aggregated"]["roc_auc_std"]),
        "delta_auc": 0.0,
    }
    logger.info(f"  Ablation baseline (all 180d): pooled AUC={base_auc:.4f}")

    for name, local_idx in feature_subsets.items():
        if name == "all_features":
            continue
        X_sub = BiomarkerExtractor.select_feature_subset(X, local_idx, n_channels=n_channels)
        res = run_loso_cv(
            X_sub, y, seizure_ids, model_factory_fn, cfg,
            timeline_sec=timeline_sec, verbose=False
        )
        p_auc = res["aggregated"]["pooled_roc_auc"]
        delta = float(p_auc - base_auc)
        results[name] = {
            "pooled_auc": float(p_auc),
            "fold_auc_mean": float(res["aggregated"]["roc_auc_mean"]),
            "fold_auc_std": float(res["aggregated"]["roc_auc_std"]),
            "delta_auc": delta,
        }
        logger.info(f"    [{name:<20}] pooled AUC={p_auc:.4f} (dAUC={delta:+.4f})")

    return results


def channel_importance_analysis(
    X: np.ndarray,
    y: np.ndarray,
    seizure_ids: List[str],
    channel_names: List[str],
    model_factory_fn: Callable[[], Any],
    timeline_sec: Optional[np.ndarray] = None,
    config: Optional[EEGConfig] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Train single-channel models under strict LOSO CV using EXACT retained channel names.
    """
    cfg = config or default_config
    n_fpc = BiomarkerExtractor.FEATURES_PER_CHANNEL
    n_channels = X.shape[1] // n_fpc
    assert len(channel_names) == n_channels, (
        f"channel_names length ({len(channel_names)}) != feature channels ({n_channels})"
    )

    results: Dict[str, Dict[str, float]] = {}
    for ch_idx, ch_name in enumerate(channel_names):
        start = ch_idx * n_fpc
        X_ch = X[:, start:start + n_fpc]
        res = run_loso_cv(
            X_ch, y, seizure_ids, model_factory_fn, cfg,
            timeline_sec=timeline_sec, verbose=False
        )
        agg = res["aggregated"]
        results[ch_name] = {
            "pooled_auc": float(agg["pooled_roc_auc"]),
            "auc_mean": float(agg["roc_auc_mean"]),
            "auc_std": float(agg["roc_auc_std"]),
        }
        logger.info(f"    [{ch_name:<7}] pooled AUC={agg['pooled_roc_auc']:.4f} (fold mean={agg['roc_auc_mean']:.4f})")

    return results
