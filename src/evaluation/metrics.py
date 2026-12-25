"""
Evaluation Metrics & Statistical Testing for Seizure Prediction.
Applications of Soft Computing (ASC).

Implements:
1. Standard window-level binary classification metrics (AUC-ROC, PR-AUC, Precision, Recall, F1, Specificity).
2. Symmetric seizure-level alarm metrics: BOTH sensitivity and FPR/h require k consecutive
   positive windows, with refractory period = SOP (30 min).
3. Validation-only threshold tuning (never touches test data).
4. Block/group paired bootstrap test with TRUE two-sided empirical p-value.

References:
- Kuhlmann et al. (2018), Nat Rev Neurol (DOI: 10.1038/s41582-018-0055-2)
- Ren et al. (2022), Front Neurol (DOI: 10.3389/fneur.2022.1016224)
- Schelter et al. (2006), Chaos (DOI: 10.1063/1.2137623)
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    roc_auc_score,
)


def compute_standard_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    y_pred_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute window-level binary classification metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (
        np.asarray(y_pred_override, dtype=int)
        if y_pred_override is not None
        else (y_prob >= threshold).astype(int)
    )

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        roc_auc = 0.5

    try:
        precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = float(auc(recall_curve, precision_curve))
    except ValueError:
        pr_auc = 0.0

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred))

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1_score": f1,
        "accuracy": accuracy,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def _find_consecutive_trigger(preds: np.ndarray, k: int) -> Optional[int]:
    """Return index where k consecutive positive predictions complete, or None."""
    consecutive = 0
    for i, p in enumerate(preds):
        if p == 1:
            consecutive += 1
            if consecutive >= k:
                return i
        else:
            consecutive = 0
    return None


def compute_seizure_level_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    seizure_ids: List[str],
    window_length_sec: float,
    threshold: float = 0.5,
    min_consecutive_alarms: int = 3,
    refractory_min: float = 30.0,
    y_pred_override: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Symmetric clinical event-level seizure prediction metrics:
      - Preictal HIT: >= `min_consecutive_alarms` consecutive positive windows inside SOP.
      - Interictal False Alarm: >= `min_consecutive_alarms` consecutive positive windows,
        followed by a refractory block of `refractory_min` minutes (= SOP).
    """
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (
        np.asarray(y_pred_override, dtype=int)
        if y_pred_override is not None
        else (y_prob >= threshold).astype(int)
    )
    seizure_ids_arr = np.asarray(seizure_ids)

    # 1. Seizure-level Sensitivity
    unique_seizures = sorted(set(s for s in seizure_ids if s != "interictal"))
    predicted_seizures = 0
    for s_id in unique_seizures:
        preds_in_sz = y_pred[seizure_ids_arr == s_id]
        if _find_consecutive_trigger(preds_in_sz, min_consecutive_alarms) is not None:
            predicted_seizures += 1

    seizure_sensitivity = (
        float(predicted_seizures / len(unique_seizures))
        if len(unique_seizures) > 0 else 0.0
    )

    # 2. Symmetric Interictal False Alarm Rate (FPR/h)
    interictal_preds = y_pred[seizure_ids_arr == "interictal"]
    n_interictal_windows = len(interictal_preds)
    total_interictal_hours = (n_interictal_windows * window_length_sec) / 3600.0

    refractory_windows = max(1, int(round((refractory_min * 60.0) / window_length_sec)))
    false_alarms = 0
    false_alarm_local_indices: List[int] = []
    consecutive = 0
    refractory_remaining = 0

    for idx, p in enumerate(interictal_preds):
        if refractory_remaining > 0:
            refractory_remaining -= 1
            consecutive = 0
            continue
        if p == 1:
            consecutive += 1
            if consecutive >= min_consecutive_alarms:
                false_alarms += 1
                false_alarm_local_indices.append(idx)
                consecutive = 0
                refractory_remaining = refractory_windows
        else:
            consecutive = 0

    fpr_per_hour = (
        float(false_alarms / total_interictal_hours)
        if total_interictal_hours > 0 else 0.0
    )

    return {
        "seizure_sensitivity": seizure_sensitivity,
        "predicted_seizures": int(predicted_seizures),
        "total_seizures": int(len(unique_seizures)),
        "false_alarms": int(false_alarms),
        "false_alarm_local_indices": false_alarm_local_indices,
        "total_interictal_hours": float(total_interictal_hours),
        "fpr_per_hour": fpr_per_hour,
        "min_consecutive_alarms": int(min_consecutive_alarms),
        "refractory_min": float(refractory_min),
    }


def tune_alarm_threshold(
    y_val: np.ndarray,
    y_val_prob: np.ndarray,
    val_seizure_ids: List[str],
    window_length_sec: float,
    min_consecutive_alarms: int = 3,
    refractory_min: float = 30.0,
) -> float:
    """
    Tune the binary alarm threshold STRICTLY on the inner validation set.
    Objective: maximize (seizure_sensitivity - 0.1 * fpr_per_hour),
    breaking ties with window-level Youden's J = (TPR - FPR).
    """
    y_val = np.asarray(y_val, dtype=int)
    y_val_prob = np.asarray(y_val_prob, dtype=float)

    grid = np.linspace(0.15, 0.90, 31)
    if len(y_val_prob) >= 10:
        quants = np.quantile(y_val_prob, np.linspace(0.10, 0.90, 17))
        candidates = np.unique(np.clip(np.concatenate([grid, quants]), 0.05, 0.95))
    else:
        candidates = grid

    best_score: Tuple[float, float, float] = (-1e9, -1e9, -1e9)
    best_thr = 0.5

    for thr in candidates:
        thr_f = float(thr)
        sz_m = compute_seizure_level_metrics(
            y_val, y_val_prob, val_seizure_ids,
            window_length_sec=window_length_sec,
            threshold=thr_f,
            min_consecutive_alarms=min_consecutive_alarms,
            refractory_min=refractory_min,
        )
        std_m = compute_standard_metrics(y_val, y_val_prob, threshold=thr_f)
        clinical_obj = sz_m["seizure_sensitivity"] - 0.1 * sz_m["fpr_per_hour"]
        youden_j = std_m["sensitivity"] + std_m["specificity"] - 1.0
        # Prefer thresholds closer to 0.5 if everything else ties exactly
        center_pref = -abs(thr_f - 0.5)
        score = (round(clinical_obj, 6), round(youden_j, 6), center_pref)
        if score > best_score:
            best_score = score
            best_thr = thr_f

    return best_thr


def paired_bootstrap_test(
    y_true: np.ndarray,
    probs_model: np.ndarray,
    probs_baseline: np.ndarray,
    metric_fn: Callable = roc_auc_score,
    n_bootstraps: int = 1000,
    confidence_level: float = 0.95,
    random_state: int = 42,
    group_ids: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Paired bootstrap test for Delta = Metric(model) - Metric(baseline).

    - When `group_ids` is provided, performs BLOCK/GROUP bootstrap (resampling
      seizure episodes and contiguous interictal blocks with replacement) to
      avoid understating uncertainty due to overlapping/autocorrelated windows.
    - Computes a TRUE TWO-SIDED empirical p-value:
          p = 2 * min(P(Delta <= 0), P(Delta >= 0))
    """
    y_true = np.asarray(y_true)
    probs_model = np.asarray(probs_model)
    probs_baseline = np.asarray(probs_baseline)

    rng = np.random.RandomState(random_state)
    diffs: List[float] = []

    if group_ids is not None:
        g_arr = np.asarray(group_ids)
        unique_groups = np.unique(g_arr)
        group_to_idx = {g: np.where(g_arr == g)[0] for g in unique_groups}
        n_groups = len(unique_groups)
        for _ in range(n_bootstraps):
            sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
            idx = np.concatenate([group_to_idx[g] for g in sampled_groups])
            if len(np.unique(y_true[idx])) < 2:
                continue
            diffs.append(float(metric_fn(y_true[idx], probs_model[idx]) - metric_fn(y_true[idx], probs_baseline[idx])))
        unit = "block/episode"
    else:
        n = len(y_true)
        for _ in range(n_bootstraps):
            idx = rng.choice(n, size=n, replace=True)
            if len(np.unique(y_true[idx])) < 2:
                continue
            diffs.append(float(metric_fn(y_true[idx], probs_model[idx]) - metric_fn(y_true[idx], probs_baseline[idx])))
        unit = "window"

    if not diffs:
        return {
            "mean_difference": 0.0,
            "observed_difference": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "p_value": 1.0,
            "is_significant": False,
            "direction": "no_diff",
            "n_bootstraps": 0,
            "resampling_unit": unit,
        }

    diffs_arr = np.asarray(diffs, dtype=float)
    obs_diff = float(metric_fn(y_true, probs_model) - metric_fn(y_true, probs_baseline))
    alpha = (1.0 - confidence_level) / 2.0
    ci_lower = float(np.percentile(diffs_arr, alpha * 100.0))
    ci_upper = float(np.percentile(diffs_arr, (1.0 - alpha) * 100.0))
    mean_diff = float(np.mean(diffs_arr))

    # True two-sided empirical p-value
    p_le = float(np.mean(diffs_arr <= 0.0))
    p_ge = float(np.mean(diffs_arr >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_le, p_ge)))

    if ci_lower > 0.0:
        direction = "better"
        is_sig = True
    elif ci_upper < 0.0:
        direction = "worse"
        is_sig = True
    else:
        direction = "no_diff"
        is_sig = False

    return {
        "observed_difference": obs_diff,
        "mean_difference": mean_diff,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_two_sided,
        "is_significant": bool(is_sig),
        "direction": direction,
        "n_bootstraps": int(len(diffs_arr)),
        "resampling_unit": unit,
    }
