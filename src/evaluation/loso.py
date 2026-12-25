"""
Leave-One-Seizure-Out (LOSO) Cross-Validation Harness (Multi-Seed, Zero-Leakage).
Applications of Soft Computing (ASC).

Strictly enforces:
  1. 3-way disjoint split inside EVERY fold:
       - Test:       held-out seizure k + contiguous interictal block k.
       - Validation: inner seizure (k+1) % K + contiguous interictal block (k+1) % K.
       - Train:      all remaining (K-2) seizures + remaining (K-2) interictal blocks.
     Explicit assertions verify zero index and seizure overlap.
  2. Fresh model instantiation per fold ("Reset Model / Erase memories").
  3. Alarm threshold tuned EXCLUSIVELY on the inner validation fold, then frozen for test.
  4. Multi-seed runner reporting mean ± SD across independent seeds.
  5. Block/group paired bootstrap against the simple baseline on pooled OOF predictions.
"""

import inspect
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

from src.config import EEGConfig, default_config
from src.evaluation.metrics import (
    compute_seizure_level_metrics,
    compute_standard_metrics,
    paired_bootstrap_test,
    tune_alarm_threshold,
)

logger = logging.getLogger(__name__)


def _partition_interictal_blocks(
    interictal_idx: np.ndarray,
    K: int,
    timeline_sec: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Deterministically split interictal indices into K contiguous chronological blocks."""
    if timeline_sec is not None:
        order = np.argsort(timeline_sec[interictal_idx])
        ordered = interictal_idx[order]
    else:
        ordered = interictal_idx
    chunks = np.array_split(ordered, K)
    return [c for c in chunks if len(c) > 0]


def _build_bootstrap_groups(
    seizure_ids: List[str],
    timeline_sec: Optional[np.ndarray],
    block_sec: float = 600.0,
) -> np.ndarray:
    """
    Assign each out-of-fold test window to a group ID for block bootstrap:
      - Preictal windows: grouped by seizure ID (each seizure is one episode).
      - Interictal windows: grouped into contiguous 10-minute (600 s) blocks.
    """
    groups: List[str] = []
    ii_counter = 0
    for i, sid in enumerate(seizure_ids):
        if sid != "interictal":
            groups.append(f"sz::{sid}")
        else:
            if timeline_sec is not None and not np.isnan(timeline_sec[i]):
                b_id = int(timeline_sec[i] // block_sec)
            else:
                b_id = ii_counter // max(1, int(block_sec // 10.0))
            groups.append(f"ii::{b_id}")
            ii_counter += 1
    return np.asarray(groups)


def _fit_model_with_optional_val(
    model: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
) -> None:
    """Call model.fit(X_tr, y_tr, X_val=X_va, y_val=y_va) if supported, else model.fit(X_tr, y_tr)."""
    sig = inspect.signature(model.fit)
    if "X_val" in sig.parameters and "y_val" in sig.parameters:
        model.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
    else:
        model.fit(X_tr, y_tr)


def run_loso_cv(
    X: np.ndarray,
    y: np.ndarray,
    seizure_ids: List[str],
    model_or_factory: Any,
    config: Optional[EEGConfig] = None,
    time_to_onset_sec: Optional[np.ndarray] = None,
    timeline_sec: Optional[np.ndarray] = None,
    window_start_sec: Optional[np.ndarray] = None,
    file_names: Optional[List[str]] = None,
    save_checkpoint_fn: Optional[Callable[[Any, int, str], None]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run leak-free Leave-One-Seizure-Out CV with an inner held-out validation seizure.
    """
    cfg = config or default_config
    X = np.asarray(X)
    y = np.asarray(y, dtype=int)
    seizure_ids_list = list(seizure_ids)
    sids_arr = np.asarray(seizure_ids_list)

    unique_seizures = sorted(set(s for s in seizure_ids_list if s != "interictal"))
    K = len(unique_seizures)
    if K < 3:
        raise ValueError(
            f"Leak-free 3-way LOSO (train/val/test by seizure) requires >= 3 seizures; found {K}."
        )

    is_factory = callable(model_or_factory) and not hasattr(model_or_factory, "fit")
    interictal_idx = np.where(sids_arr == "interictal")[0]
    ii_blocks = _partition_interictal_blocks(interictal_idx, K, timeline_sec)
    assert len(ii_blocks) == K, "Expected K contiguous interictal blocks."

    fold_results: List[Dict[str, Any]] = []
    learning_curves: List[Dict[str, List[float]]] = []
    fold_thresholds: List[float] = []
    n_params_list: List[int] = []

    all_y_true: List[np.ndarray] = []
    all_y_prob: List[np.ndarray] = []
    all_y_pred: List[np.ndarray] = []
    all_sids: List[str] = []
    all_tto: List[np.ndarray] = []
    all_tl: List[np.ndarray] = []
    all_wst: List[np.ndarray] = []
    all_fn: List[str] = []
    all_thr: List[np.ndarray] = []

    model_label = None
    for k in range(K):
        test_sz = unique_seizures[k]
        val_sz = unique_seizures[(k + 1) % K]

        test_sz_idx = np.where(sids_arr == test_sz)[0]
        val_sz_idx = np.where(sids_arr == val_sz)[0]
        train_sz_idx = np.where((y == 1) & (sids_arr != test_sz) & (sids_arr != val_sz))[0]

        test_ii_idx = ii_blocks[k]
        val_ii_idx = ii_blocks[(k + 1) % K]
        train_ii_idx = np.concatenate([ii_blocks[j] for j in range(K) if j not in (k, (k + 1) % K)])

        train_idx = np.sort(np.concatenate([train_sz_idx, train_ii_idx]))
        val_idx = np.sort(np.concatenate([val_sz_idx, val_ii_idx]))
        test_idx = np.sort(np.concatenate([test_sz_idx, test_ii_idx]))

        # Strict disjointness assertions (zero leakage guarantee)
        tr_set, va_set, te_set = set(train_idx.tolist()), set(val_idx.tolist()), set(test_idx.tolist())
        assert tr_set.isdisjoint(va_set), f"Fold {k}: train/val index overlap!"
        assert tr_set.isdisjoint(te_set), f"Fold {k}: train/test index overlap!"
        assert va_set.isdisjoint(te_set), f"Fold {k}: val/test index overlap!"
        assert test_sz not in set(sids_arr[train_idx]) and test_sz not in set(sids_arr[val_idx])
        assert val_sz not in set(sids_arr[train_idx]) and val_sz not in set(sids_arr[test_idx])

        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va, y_va = X[val_idx], y[val_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        sids_va = [seizure_ids_list[i] for i in val_idx]
        sids_te = [seizure_ids_list[i] for i in test_idx]

        # Fresh model instantiation per fold
        if is_factory:
            model = model_or_factory()
        else:
            from sklearn.base import clone
            if hasattr(model_or_factory, "get_params") and not callable(getattr(model_or_factory, "set_params", None)):
                cls = model_or_factory.__class__
                kw = dict(model_or_factory.get_params())
                kw.pop("model", None)
                kw.pop("n_params", None)
                model = cls(**kw)
            else:
                model = clone(model_or_factory)

        if model_label is None:
            model_label = type(model).__name__

        _fit_model_with_optional_val(model, X_tr, y_tr, X_va, y_va)

        if hasattr(model, "count_parameters"):
            n_params_list.append(int(model.count_parameters()))

        if hasattr(model, "get_learning_curves"):
            lc = model.get_learning_curves()
            if lc and lc.get("train_loss"):
                learning_curves.append(lc)

        # Tune decision threshold strictly on validation fold
        y_va_prob = model.predict_proba(X_va)[:, 1]
        thr = tune_alarm_threshold(
            y_val=y_va,
            y_val_prob=y_va_prob,
            val_seizure_ids=sids_va,
            window_length_sec=cfg.window_length_sec,
            min_consecutive_alarms=cfg.alarm_k_consecutive,
            refractory_min=cfg.refractory_min,
        )
        fold_thresholds.append(float(thr))

        # Evaluate ONCE on untouched test fold
        y_te_prob = model.predict_proba(X_te)[:, 1]
        y_te_pred = (y_te_prob >= thr).astype(int)

        if save_checkpoint_fn is not None:
            save_checkpoint_fn(model, k, test_sz)

        std_m = compute_standard_metrics(y_te, y_te_prob, threshold=thr, y_pred_override=y_te_pred)
        sz_m = compute_seizure_level_metrics(
            y_te, y_te_prob, sids_te,
            window_length_sec=cfg.window_length_sec,
            threshold=thr,
            min_consecutive_alarms=cfg.alarm_k_consecutive,
            refractory_min=cfg.refractory_min,
            y_pred_override=y_te_pred,
        )

        # Also evaluate at default 0.5 threshold for transparent comparison
        sz_m_05 = compute_seizure_level_metrics(
            y_te, y_te_prob, sids_te,
            window_length_sec=cfg.window_length_sec,
            threshold=0.5,
            min_consecutive_alarms=cfg.alarm_k_consecutive,
            refractory_min=cfg.refractory_min,
        )

        fold_metrics = {
            "fold": k,
            "held_out_seizure": test_sz,
            "val_seizure": val_sz,
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "n_test": int(len(test_idx)),
            "threshold_val_tuned": float(thr),
            **std_m,
            "seizure_sensitivity": sz_m["seizure_sensitivity"],
            "predicted_seizures": sz_m["predicted_seizures"],
            "total_seizures": sz_m["total_seizures"],
            "false_alarms": sz_m["false_alarms"],
            "total_interictal_hours": sz_m["total_interictal_hours"],
            "fpr_per_hour": sz_m["fpr_per_hour"],
            "seizure_sensitivity_thr05": sz_m_05["seizure_sensitivity"],
            "fpr_per_hour_thr05": sz_m_05["fpr_per_hour"],
        }
        fold_results.append(fold_metrics)

        all_y_true.append(y_te)
        all_y_prob.append(y_te_prob)
        all_y_pred.append(y_te_pred)
        all_sids.extend(sids_te)
        all_thr.append(np.full(len(test_idx), thr, dtype=float))
        if time_to_onset_sec is not None:
            all_tto.append(time_to_onset_sec[test_idx])
        if timeline_sec is not None:
            all_tl.append(timeline_sec[test_idx])
        if window_start_sec is not None:
            all_wst.append(window_start_sec[test_idx])
        if file_names is not None:
            all_fn.extend([file_names[i] for i in test_idx])

        if verbose:
            logger.info(
                f"  Fold {k+1}/{K} [{model_label}] test={test_sz} val={val_sz} thr={thr:.2f} | "
                f"AUC={std_m['roc_auc']:.4f} PR={std_m['pr_auc']:.4f} "
                f"F1={std_m['f1_score']:.3f} Sens={sz_m['seizure_sensitivity']*100:.0f}% "
                f"FPR/h={sz_m['fpr_per_hour']:.3f}"
            )

    y_true_arr = np.concatenate(all_y_true)
    y_prob_arr = np.concatenate(all_y_prob)
    y_pred_arr = np.concatenate(all_y_pred)
    thr_arr = np.concatenate(all_thr)
    tto_arr = np.concatenate(all_tto) if all_tto else None
    tl_arr = np.concatenate(all_tl) if all_tl else None
    wst_arr = np.concatenate(all_wst) if all_wst else None

    pooled_std = compute_standard_metrics(y_true_arr, y_prob_arr, y_pred_override=y_pred_arr)
    pooled_sz = compute_seizure_level_metrics(
        y_true_arr, y_prob_arr, all_sids,
        window_length_sec=cfg.window_length_sec,
        min_consecutive_alarms=cfg.alarm_k_consecutive,
        refractory_min=cfg.refractory_min,
        y_pred_override=y_pred_arr,
    )
    pooled_sz_05 = compute_seizure_level_metrics(
        y_true_arr, y_prob_arr, all_sids,
        window_length_sec=cfg.window_length_sec,
        threshold=0.5,
        min_consecutive_alarms=cfg.alarm_k_consecutive,
        refractory_min=cfg.refractory_min,
    )

    aggregated = _aggregate_fold_results(fold_results)
    aggregated["pooled_roc_auc"] = pooled_std["roc_auc"]
    aggregated["pooled_pr_auc"] = pooled_std["pr_auc"]
    aggregated["pooled_precision"] = pooled_std["precision"]
    aggregated["pooled_recall"] = pooled_std["sensitivity"]
    aggregated["pooled_specificity"] = pooled_std["specificity"]
    aggregated["pooled_f1"] = pooled_std["f1_score"]
    aggregated["pooled_accuracy"] = pooled_std["accuracy"]
    aggregated["pooled_seizure_sensitivity"] = pooled_sz["seizure_sensitivity"]
    aggregated["pooled_predicted_seizures"] = pooled_sz["predicted_seizures"]
    aggregated["pooled_total_seizures"] = pooled_sz["total_seizures"]
    aggregated["pooled_false_alarms"] = pooled_sz["false_alarms"]
    aggregated["pooled_total_interictal_hours"] = pooled_sz["total_interictal_hours"]
    aggregated["pooled_fpr_per_hour"] = pooled_sz["fpr_per_hour"]
    aggregated["pooled_seizure_sensitivity_thr05"] = pooled_sz_05["seizure_sensitivity"]
    aggregated["pooled_fpr_per_hour_thr05"] = pooled_sz_05["fpr_per_hour"]
    aggregated["n_params"] = int(n_params_list[0]) if n_params_list else None
    aggregated["mean_threshold"] = float(np.mean(fold_thresholds))

    group_ids = _build_bootstrap_groups(all_sids, tl_arr, block_sec=600.0)

    return {
        "fold_results": fold_results,
        "aggregated": aggregated,
        "all_y_true": y_true_arr,
        "all_y_prob": y_prob_arr,
        "all_y_pred": y_pred_arr,
        "all_seizure_ids": all_sids,
        "all_thresholds": thr_arr,
        "all_time_to_onset_sec": tto_arr,
        "all_timeline_sec": tl_arr,
        "all_window_start_sec": wst_arr,
        "all_file_names": all_fn if all_fn else None,
        "all_group_ids": group_ids,
        "fold_thresholds": fold_thresholds,
        "learning_curves": learning_curves,
    }


def run_loso_multiseed(
    X: np.ndarray,
    y: np.ndarray,
    seizure_ids: List[str],
    model_factory_fn: Callable[[int], Callable[[], Any]],
    seeds: Optional[List[int]] = None,
    config: Optional[EEGConfig] = None,
    time_to_onset_sec: Optional[np.ndarray] = None,
    timeline_sec: Optional[np.ndarray] = None,
    window_start_sec: Optional[np.ndarray] = None,
    file_names: Optional[List[str]] = None,
    save_checkpoint_fn: Optional[Callable[[Any, int, int, str], None]] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Execute complete leak-free LOSO CV across multiple random seeds and aggregate
    mean ± SD across SEEDS (as required by the ASC report template).
    """
    cfg = config or default_config
    seed_list = seeds if seeds is not None else cfg.random_seeds

    per_seed_results: Dict[int, Dict[str, Any]] = {}
    for seed in seed_list:
        ckpt_cb = (
            (lambda m, f, sz, _s=seed: save_checkpoint_fn(m, _s, f, sz))
            if save_checkpoint_fn is not None else None
        )
        res = run_loso_cv(
            X=X,
            y=y,
            seizure_ids=seizure_ids,
            model_or_factory=model_factory_fn(seed),
            config=cfg,
            time_to_onset_sec=time_to_onset_sec,
            timeline_sec=timeline_sec,
            window_start_sec=window_start_sec,
            file_names=file_names,
            save_checkpoint_fn=ckpt_cb,
            verbose=verbose,
        )
        per_seed_results[seed] = res

    # Aggregate across seeds
    seed_keys = [
        "pooled_roc_auc", "pooled_pr_auc", "pooled_precision", "pooled_recall",
        "pooled_specificity", "pooled_f1", "pooled_accuracy",
        "pooled_seizure_sensitivity", "pooled_fpr_per_hour",
        "pooled_seizure_sensitivity_thr05", "pooled_fpr_per_hour_thr05",
        "roc_auc_mean", "pr_auc_mean", "mean_threshold",
    ]
    agg_across_seeds: Dict[str, Any] = {"seeds": list(seed_list)}
    for key in seed_keys:
        vals = [per_seed_results[s]["aggregated"].get(key) for s in seed_list]
        vals = [float(v) for v in vals if v is not None]
        if vals:
            agg_across_seeds[f"{key}_seed_mean"] = float(np.mean(vals))
            agg_across_seeds[f"{key}_seed_std"] = float(np.std(vals))

    # Store reference counts from first seed (deterministic splits are identical across seeds)
    ref = per_seed_results[seed_list[0]]
    agg_across_seeds["total_seizures"] = ref["aggregated"]["pooled_total_seizures"]
    agg_across_seeds["total_interictal_hours"] = ref["aggregated"]["pooled_total_interictal_hours"]
    agg_across_seeds["n_params"] = ref["aggregated"].get("n_params")
    agg_across_seeds["per_seed_pooled_auc"] = {
        str(s): per_seed_results[s]["aggregated"]["pooled_roc_auc"] for s in seed_list
    }
    agg_across_seeds["per_seed_seizure_sensitivity"] = {
        str(s): per_seed_results[s]["aggregated"]["pooled_seizure_sensitivity"] for s in seed_list
    }
    agg_across_seeds["per_seed_fpr_per_hour"] = {
        str(s): per_seed_results[s]["aggregated"]["pooled_fpr_per_hour"] for s in seed_list
    }

    # Mean out-of-fold probability across seeds (for ROC/PR & paired bootstrap)
    mean_probs = np.mean([per_seed_results[s]["all_y_prob"] for s in seed_list], axis=0)
    mean_thr = np.mean([per_seed_results[s]["all_thresholds"] for s in seed_list], axis=0)
    # Majority-vote prediction across seeds using each seed's val-tuned threshold
    seed_preds = np.stack([per_seed_results[s]["all_y_pred"] for s in seed_list], axis=0)
    maj_pred = (np.mean(seed_preds, axis=0) >= 0.5).astype(int)

    # All learning curves across seeds & folds
    all_curves = [lc for s in seed_list for lc in per_seed_results[s]["learning_curves"]]

    return {
        "seeds": list(seed_list),
        "per_seed": {
            str(s): {
                "aggregated": per_seed_results[s]["aggregated"],
                "fold_results": per_seed_results[s]["fold_results"],
            }
            for s in seed_list
        },
        "aggregated": agg_across_seeds,
        "all_y_true": ref["all_y_true"],
        "all_y_prob": mean_probs,
        "all_y_pred": maj_pred,
        "all_thresholds": mean_thr,
        "all_seizure_ids": ref["all_seizure_ids"],
        "all_time_to_onset_sec": ref["all_time_to_onset_sec"],
        "all_timeline_sec": ref["all_timeline_sec"],
        "all_window_start_sec": ref["all_window_start_sec"],
        "all_file_names": ref["all_file_names"],
        "all_group_ids": ref["all_group_ids"],
        "fold_results_ref": ref["fold_results"],
        "learning_curves": all_curves,
    }


def _aggregate_fold_results(fold_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not fold_results:
        return {}
    scalar_keys = [
        "roc_auc", "pr_auc", "sensitivity", "specificity", "precision",
        "f1_score", "accuracy", "seizure_sensitivity", "fpr_per_hour",
        "predicted_seizures", "total_seizures", "false_alarms",
        "total_interictal_hours", "threshold_val_tuned",
    ]
    agg: Dict[str, Any] = {}
    for k in scalar_keys:
        vals = [f[k] for f in fold_results if k in f]
        if vals:
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
    return agg


def compare_models_bootstrap(
    y_true: np.ndarray,
    model_probs: Dict[str, np.ndarray],
    baseline_name: str = "Baseline (BandPower LogReg)",
    group_ids: Optional[np.ndarray] = None,
    n_bootstraps: int = 1000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Block/group paired bootstrap 95% CI for Delta pooled AUC = Model - Baseline.
    Consistent with pooled ROC-AUC reported in main comparison tables.
    """
    if baseline_name not in model_probs:
        raise ValueError(f"Baseline '{baseline_name}' not found in {list(model_probs.keys())}")

    baseline_probs = model_probs[baseline_name]
    results: Dict[str, Any] = {}

    for name, probs in model_probs.items():
        if name == baseline_name:
            continue
        res = paired_bootstrap_test(
            y_true=y_true,
            probs_model=probs,
            probs_baseline=baseline_probs,
            metric_fn=roc_auc_score,
            n_bootstraps=n_bootstraps,
            random_state=random_state,
            group_ids=group_ids,
        )
        results[name] = res
        logger.info(
            f"  Bootstrap [{name} vs {baseline_name}]: "
            f"dAUC={res['observed_difference']:+.4f} "
            f"95%CI=[{res['ci_lower']:+.4f}, {res['ci_upper']:+.4f}] "
            f"p={res['p_value']:.4f} ({res['direction']}, unit={res['resampling_unit']})"
        )
    return results
