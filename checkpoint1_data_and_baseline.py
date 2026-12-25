"""
Checkpoint 1: Leak-Free Multi-Patient Data Pipeline & Baseline Evaluation
=========================================================================
Applications of Soft Computing (ASC) — Track A: EEG Seizure Prediction

1. Downloads (if absent) and verifies CHB-MIT patients (chb01, chb05, chb10)
   with exact 18-channel alignment and strict >= 4 h interictal separation.
2. Applies zero-phase IIR notch (60 Hz, Q=30), 4th-order Butterworth bandpass
   (0.5-45 Hz), and 128 Hz polyphase resampling (NO per-file z-score leakage).
3. Generates REAL diagnostic figures (no synthetic curves):
     - multi_patient_dataset_overview.png
     - chb01_eeg_waveform_comparison.png (filtered uV, identical scale)
     - chb01_biomarker_trajectory.png (real binned mean ± SD vs interictal)
4. Evaluates the FAIR simple baseline (L2 Logistic Regression on 90d relative
   band powers only) under leak-free 3-way LOSO across 3 seeds, and benchmarks
   against the analytical Poisson random predictor (Schelter et al., 2006).
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import FIGURES_DIR, RAW_DATA_DIR, TABLES_DIR, default_config
from src.data.dataset import SeizurePredictionDataset
from src.data.download_chbmit import download_patient_data
from src.evaluation.loso import run_loso_multiseed
from src.features.biomarkers import BiomarkerExtractor
from src.models.baseline import LogisticRegressionBaseline, RandomChancePredictor
from src.visualization.plots import (
    plot_biomarker_trajectories,
    plot_dataset_overview,
    plot_eeg_signals_comparison,
    plot_random_predictor_comparison,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("Checkpoint1")


def _np_encoder(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def ensure_patient_downloaded(patient_id: str) -> None:
    meta_path = RAW_DATA_DIR / patient_id / f"{patient_id}_metadata.json"
    if not meta_path.exists():
        download_patient_data(
            patient_id=patient_id,
            seizure_files_only=True,
            interictal_hours_needed=default_config.interictal_hours_target,
            config=default_config,
        )
        return
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    needed = (
        meta.get("selected_seizure_files", [])
        + meta.get("selected_context_files", [])
        + meta.get("selected_interictal_files", [])
    )
    missing = [fn for fn in needed if not (RAW_DATA_DIR / patient_id / fn).exists()]
    if "is_valid_interictal" not in next(iter(meta.get("records", {}).values()), {}) or missing:
        download_patient_data(
            patient_id=patient_id,
            seizure_files_only=True,
            interictal_hours_needed=default_config.interictal_hours_target,
            config=default_config,
        )


def compute_real_biomarker_trajectory(
    X_feats: np.ndarray,
    y: np.ndarray,
    time_to_onset_sec: np.ndarray,
    n_channels: int,
    bin_width_min: float = 3.0,
) -> Dict[str, Any]:
    """
    Compute real channel-averaged biomarker trajectories binned across preictal
    time [-35, -5] min alongside the real interictal mean ± SD baseline.
    """
    n_fpc = BiomarkerExtractor.FEATURES_PER_CHANNEL
    # Local indices within each channel block: 0=delta, 4=gamma, 5=slow_fast, 6=entropy, 8=mobility
    feature_specs = {
        "Relative Delta Power (0.5–4 Hz)": (0, "Rel. Power", "#2f855a"),
        "Relative Gamma Power (30–45 Hz)": (4, "Rel. Power", "#dd6b20"),
        "Spectral Entropy (Normalized)": (6, "Norm. Entropy", "#805ad5"),
        "Hjorth Mobility": (8, "Mobility", "#2b6cb0"),
    }

    bin_edges = np.arange(-35.0, -5.0 + 1e-6, bin_width_min)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    tto_min = time_to_onset_sec / 60.0

    pre_mask = y == 1
    ii_mask = y == 0

    stats_dict: Dict[str, Dict[str, Any]] = {}
    for label, (local_idx, ylabel, color) in feature_specs.items():
        cols = [ch * n_fpc + local_idx for ch in range(n_channels)]
        # Mean across all 18 channels per window
        vals = np.mean(X_feats[:, cols], axis=1)
        ii_vals = vals[ii_mask]
        pre_means, pre_stds = [], []
        for b0, b1 in zip(bin_edges[:-1], bin_edges[1:]):
            bm = pre_mask & (tto_min >= b0) & (tto_min < b1)
            if np.any(bm):
                pre_means.append(float(np.mean(vals[bm])))
                pre_stds.append(float(np.std(vals[bm])))
            else:
                pre_means.append(float("nan"))
                pre_stds.append(float("nan"))
        stats_dict[label] = {
            "pre_mean": pre_means,
            "pre_std": pre_stds,
            "ii_mean": float(np.mean(ii_vals)),
            "ii_std": float(np.std(ii_vals)),
            "ylabel": ylabel,
            "color": color,
        }

    return {"bin_centers_min": bin_centers, "stats_dict": stats_dict}


def run_checkpoint1(patients: List[str]) -> Dict[str, Any]:
    default_config.ensure_directories()
    logger.info("=" * 68)
    logger.info("CHECKPOINT 1: LEAK-FREE MULTI-PATIENT DATA & BAND-POWER BASELINE")
    logger.info(f"Patients: {patients} | Seeds: {default_config.random_seeds}")
    logger.info("=" * 68)

    extractor = BiomarkerExtractor(default_config)
    chance_pred = RandomChancePredictor(sop_min=default_config.sop_min)

    patient_stats: List[Dict[str, Any]] = []
    per_patient_results: Dict[str, Any] = {}
    operating_points: Dict[str, Dict[str, float]] = {}

    for pid in patients:
        logger.info(f"\n--- Patient {pid} ---")
        ensure_patient_downloaded(pid)
        ds = SeizurePredictionDataset(pid, RAW_DATA_DIR, default_config)
        data = ds.build_patient_dataset()

        X = data["X"]
        y = data["y"]
        sids = data["seizure_ids"]
        tto = data["time_to_onset_sec"]
        tl = data["timeline_sec"]
        ch_names = data["channel_names"]
        unique_sz = sorted(set(s for s in sids if s != "interictal"))
        subj_info = data["metadata"].get("subject_info", {})

        X_full = extractor.extract_dataset_features(X)
        X_bp = BiomarkerExtractor.select_band_power_features(X_full, n_channels=len(ch_names))

        # Check minimum interictal distance across actually loaded interictal files
        used_ii_files = sorted(set(fn for fn, s in zip(data["file_names"], sids) if s == "interictal"))
        dists = [
            data["metadata"]["records"][fn]["min_dist_to_seizure_hours"]
            for fn in used_ii_files
            if data["metadata"]["records"][fn].get("min_dist_to_seizure_hours") is not None
        ]
        min_ii_dist = min(dists) if dists else None

        p_stat = {
            "patient_id": pid,
            "gender": subj_info.get("gender", "unknown"),
            "age_years": subj_info.get("age_years"),
            "n_channels": len(ch_names),
            "channels": ch_names,
            "n_seizures": len(unique_sz),
            "seizure_ids": unique_sz,
            "total_windows": int(len(y)),
            "preictal_windows": int(np.sum(y == 1)),
            "interictal_windows": int(np.sum(y == 0)),
            "interictal_hours": float(data["interictal_hours"]),
            "interictal_files_used": used_ii_files,
            "min_interictal_dist_hours": float(min_ii_dist) if min_ii_dist is not None else None,
        }
        patient_stats.append(p_stat)

        # Diagnostic figures for chb01 (representative waveform + real trajectory)
        if pid == "chb01":
            ii_idx = int(np.where(y == 0)[0][len(np.where(y == 0)[0]) // 3])
            pre_indices = np.where((y == 1) & (tto >= -16 * 60) & (tto <= -14 * 60))[0]
            pre_idx = int(pre_indices[0]) if len(pre_indices) else int(np.where(y == 1)[0][0])
            plot_eeg_signals_comparison(
                interictal_window=X[ii_idx],
                preictal_window=X[pre_idx],
                channels=ch_names,
                sfreq=data["sfreq"],
                patient_id=pid,
                preictal_tto_min=float(-tto[pre_idx] / 60.0),
                output_path=FIGURES_DIR / f"{pid}_eeg_waveform_comparison.png",
            )
            traj = compute_real_biomarker_trajectory(X_full, y, tto, n_channels=len(ch_names))
            plot_biomarker_trajectories(
                bin_centers_min=traj["bin_centers_min"],
                stats_dict=traj["stats_dict"],
                sph_min=default_config.sph_min,
                patient_id=pid,
                n_seizures=len(unique_sz),
                output_path=FIGURES_DIR / f"{pid}_biomarker_trajectory.png",
            )

        # Run leak-free multi-seed LOSO baseline (90d relative band powers)
        logger.info(f"Running 3-seed LOSO Baseline (BandPower LogReg, {X_bp.shape[1]}d) for {pid}...")
        base_res = run_loso_multiseed(
            X=X_bp,
            y=y,
            seizure_ids=sids,
            model_factory_fn=lambda seed: (lambda s=seed: LogisticRegressionBaseline(C=1.0, random_state=s)),
            seeds=default_config.random_seeds,
            config=default_config,
            time_to_onset_sec=tto,
            timeline_sec=tl,
            window_start_sec=data["window_start_sec"],
            file_names=data["file_names"],
            verbose=False,
        )
        agg = base_res["aggregated"]
        sens = agg["pooled_seizure_sensitivity_seed_mean"]
        fpr_h = agg["pooled_fpr_per_hour_seed_mean"]
        chance_eval = chance_pred.evaluate_significance(
            observed_sensitivity=sens,
            observed_fpr_per_hour=fpr_h,
            n_seizures=len(unique_sz),
        )
        operating_points[f"Baseline ({pid})"] = {"sens": sens, "fpr_h": fpr_h}

        p_summary = {
            "patient": pid,
            "checkpoint": 1,
            "dataset_summary": p_stat,
            "baseline_model": "LogisticRegressionBaseline (L2, C=1.0, 90d relative band power)",
            "baseline_metrics": agg,
            "poisson_chance_benchmark": chance_eval,
        }
        per_patient_results[pid] = p_summary

        out_p = TABLES_DIR / f"{pid}_checkpoint1_summary.json"
        with open(out_p, 'w', encoding='utf-8') as f:
            json.dump(p_summary, f, indent=2, default=_np_encoder)

        logger.info(
            f"  [{pid}] Baseline BP-LogReg: AUC={agg['pooled_roc_auc_seed_mean']:.4f} "
            f"± {agg['pooled_roc_auc_seed_std']:.4f} | "
            f"PR={agg['pooled_pr_auc_seed_mean']:.4f} | "
            f"Sens={sens*100:.1f}% ({int(round(sens*len(unique_sz)))}/{len(unique_sz)}) | "
            f"FPR/h={fpr_h:.3f} | Chance={chance_eval['p_chance']*100:.1f}% "
            f"(p={chance_eval['p_value']:.4f})"
        )

    # Cohort overview figure
    plot_dataset_overview(patient_stats, output_path=FIGURES_DIR / "multi_patient_dataset_overview.png")
    plot_random_predictor_comparison(
        model_points=operating_points,
        sop_min=default_config.sop_min,
        title_suffix=" — Band-Power Baseline per Patient",
        output_path=FIGURES_DIR / "cp1_baseline_vs_poisson.png",
    )

    # Overall summary
    multi_summary = {
        "checkpoint": "Checkpoint 1: Leak-Free Multi-Patient Data & Band-Power Baseline",
        "dataset": "CHB-MIT Scalp EEG Database (PhysioNet, DOI: 10.13026/C2K01R, ODC-By v1.0)",
        "protocol": {
            "sfreq_hz": default_config.target_sfreq,
            "bandpass_hz": [default_config.l_freq, default_config.h_freq],
            "butter_order": default_config.butter_order,
            "notch_hz": default_config.notch_freq,
            "notch_q": default_config.notch_q,
            "window_length_sec": default_config.window_length_sec,
            "preictal_overlap": default_config.window_overlap,
            "interictal_overlap": default_config.interictal_overlap,
            "sph_min": default_config.sph_min,
            "sop_min": default_config.sop_min,
            "interictal_sep_hours": default_config.interictal_lead_hours,
            "alarm_k_consecutive": default_config.alarm_k_consecutive,
            "refractory_min": default_config.refractory_min,
            "seeds": default_config.random_seeds,
            "per_file_zscore": False,
        },
        "patients": per_patient_results,
        "cohort_mean_auc": float(np.mean([
            r["baseline_metrics"]["pooled_roc_auc_seed_mean"] for r in per_patient_results.values()
        ])),
        "cohort_mean_sensitivity": float(np.mean([
            r["baseline_metrics"]["pooled_seizure_sensitivity_seed_mean"] for r in per_patient_results.values()
        ])),
        "cohort_mean_fpr_h": float(np.mean([
            r["baseline_metrics"]["pooled_fpr_per_hour_seed_mean"] for r in per_patient_results.values()
        ])),
    }
    out_all = TABLES_DIR / "multi_patient_checkpoint1_summary.json"
    with open(out_all, 'w', encoding='utf-8') as f:
        json.dump(multi_summary, f, indent=2, default=_np_encoder)
    logger.info(f"\nSaved Checkpoint 1 summary -> {out_all}")
    return multi_summary


if __name__ == "__main__":
    pats = sys.argv[1:] if len(sys.argv) > 1 else default_config.target_patients
    run_checkpoint1(pats)
