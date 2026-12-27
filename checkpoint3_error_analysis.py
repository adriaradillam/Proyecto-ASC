"""
Checkpoint 3: Multi-Patient Error Analysis
==========================================
Applications of Soft Computing (ASC) — Track A: EEG Seizure Prediction

Selects the top biomarker model from Checkpoint 2 (by cohort pooled AUC) and
runs per-seizure breakdown, lead-time statistics, false-alarm clustering,
column-drop biomarker ablation, and 18-channel spatial importance.
"""

import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import FIGURES_DIR, PROJECT_ROOT, RAW_DATA_DIR, TABLES_DIR, default_config
from src.data.dataset import SeizurePredictionDataset
from src.evaluation.error_analysis import (
    analyze_false_alarm_clustering,
    biomarker_ablation_study,
    channel_importance_analysis,
    compute_lead_time_distribution,
    per_seizure_breakdown,
)
from src.evaluation.loso import run_loso_cv
from src.features.biomarkers import BiomarkerExtractor
from src.models.baseline import LogisticRegressionBaseline
from src.models.classical import RandomForestSeizurePredictor, SVMSeizurePredictor
from src.visualization.plots_cp3 import (
    plot_ablation_study,
    plot_channel_heatmap,
    plot_false_alarm_iai,
    plot_lead_time_histogram,
    plot_per_seizure_breakdown,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("Checkpoint3")


def _serialise(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _serialise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialise(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _make_factory(model_name: str, seed: int = 42, for_ablation: bool = False):
    if "Random Forest" in model_name:
        n_est = 100 if for_ablation else 300
        return lambda: RandomForestSeizurePredictor(n_estimators=n_est, min_samples_leaf=2, random_state=seed)
    if "SVM" in model_name:
        return lambda: SVMSeizurePredictor(C=1.0, gamma='scale', random_state=seed)
    return lambda: LogisticRegressionBaseline(C=1.0, random_state=seed)


def run_checkpoint3(patients: List[str]) -> Dict[str, Any]:
    default_config.ensure_directories()

    # Load CP2 summary to select the top classical/biomarker model objectively
    cp2_path = TABLES_DIR / "multi_patient_checkpoint2_summary.json"
    selected_model = "LogReg (Full Biomarkers)"
    if cp2_path.exists():
        with open(cp2_path, 'r', encoding='utf-8') as f:
            cp2 = json.load(f)
        candidates = {
            k: v["cohort_pooled_roc_auc"]
            for k, v in cp2["cohort_summary"].items()
            if "EEGNet" not in k and "PyTorch MLP" not in k
        }
        if candidates:
            selected_model = max(candidates.items(), key=lambda kv: kv[1])[0]

    logger.info("=" * 72)
    logger.info(f"CHECKPOINT 3: MULTI-PATIENT ERROR ANALYSIS | Model: {selected_model}")
    logger.info(f"Patients: {patients}")
    logger.info("=" * 72)

    extractor = BiomarkerExtractor(default_config)
    all_sz_breakdown: List[Dict[str, Any]] = []
    per_patient_audit: Dict[str, Any] = {}
    ablation_per_patient: Dict[str, Dict[str, Dict[str, float]]] = {}
    channel_per_patient: Dict[str, Dict[str, Dict[str, float]]] = {}
    channel_names_ref: List[str] = []
    full_aucs: List[float] = []

    for pid in patients:
        logger.info(f"\n--- Auditing Patient {pid} ---")
        ds = SeizurePredictionDataset(pid, RAW_DATA_DIR, default_config)
        data = ds.build_patient_dataset()
        X_full = extractor.extract_dataset_features(data["X"])
        y = data["y"]
        sids = data["seizure_ids"]
        tto = data["time_to_onset_sec"]
        tl = data["timeline_sec"]
        ch_names = data["channel_names"]
        channel_names_ref = ch_names

        # Use matching feature view if Baseline (BandPower) was selected
        if "BandPower" in selected_model:
            X_model = BiomarkerExtractor.select_band_power_features(X_full, len(ch_names))
        elif "Complexity" in selected_model:
            X_model = BiomarkerExtractor.select_complexity_features(X_full, len(ch_names))
        else:
            X_model = X_full

        res = run_loso_cv(
            X=X_model, y=y, seizure_ids=sids,
            model_or_factory=_make_factory(selected_model, seed=42, for_ablation=False),
            config=default_config,
            time_to_onset_sec=tto, timeline_sec=tl,
            window_start_sec=data["window_start_sec"],
            file_names=data["file_names"], verbose=False,
        )
        full_auc = float(res["aggregated"]["pooled_roc_auc"])
        full_aucs.append(full_auc)

        sz_bk = per_seizure_breakdown(
            y_true=res["all_y_true"],
            y_prob=res["all_y_prob"],
            seizure_ids=res["all_seizure_ids"],
            time_to_onset_sec=res["all_time_to_onset_sec"],
            config=default_config,
            y_pred=res["all_y_pred"],
            patient_id=pid,
        )
        all_sz_breakdown.extend(sz_bk)

        lt_stats = compute_lead_time_distribution(sz_bk, sph_min=default_config.sph_min)
        fa_clust = analyze_false_alarm_clustering(
            y_true=res["all_y_true"],
            y_prob=res["all_y_prob"],
            seizure_ids=res["all_seizure_ids"],
            timeline_sec=res["all_timeline_sec"],
            config=default_config,
            y_pred=res["all_y_pred"],
        )

        logger.info(
            f"  [{pid}] Full AUC={full_auc:.4f} | Predicted={lt_stats['n_predicted']}/{lt_stats['n_total']} | "
            f"Mean lead={lt_stats['mean_lead_time_min']:.1f} min | "
            f"False alarms={fa_clust['n_false_alarm_events']} ({fa_clust['fpr_per_hour']:.3f}/h)"
        )

        # Column-drop ablation on full 180d biomarkers using RF or LogReg
        abl_factory = _make_factory("LogReg (Full Biomarkers)" if "LogReg" in selected_model else "Random Forest",
                                    seed=42, for_ablation=True)
        abl_res = biomarker_ablation_study(
            X=X_full, y=y, seizure_ids=sids,
            model_factory_fn=abl_factory, timeline_sec=tl, config=default_config,
        )
        ablation_per_patient[pid] = abl_res

        # Single-channel spatial importance across 18 channels
        ch_res = channel_importance_analysis(
            X=X_full, y=y, seizure_ids=sids, channel_names=ch_names,
            model_factory_fn=abl_factory, timeline_sec=tl, config=default_config,
        )
        channel_per_patient[pid] = ch_res

        per_patient_audit[pid] = {
            "patient": pid,
            "model": selected_model,
            "full_pooled_auc": full_auc,
            "per_seizure_breakdown": sz_bk,
            "lead_time_analysis": lt_stats,
            "false_alarm_clustering": fa_clust,
            "ablation_study": abl_res,
            "channel_importance": ch_res,
        }

        with open(TABLES_DIR / f"{pid}_checkpoint3_error_analysis.json", 'w', encoding='utf-8') as f:
            json.dump(_serialise(per_patient_audit[pid]), f, indent=2)

    # Aggregate cohort ablation & channel importance
    abl_keys = list(ablation_per_patient[patients[0]].keys())
    cohort_ablation: Dict[str, Dict[str, float]] = {}
    for k in abl_keys:
        p_aucs = [ablation_per_patient[p][k]["pooled_auc"] for p in patients]
        deltas = [ablation_per_patient[p][k]["delta_auc"] for p in patients]
        cohort_ablation[k] = {
            "pooled_auc": float(np.mean(p_aucs)),
            "delta_auc": float(np.mean(deltas)),
            "delta_auc_std": float(np.std(deltas)),
        }

    cohort_channels: Dict[str, Dict[str, float]] = {}
    for ch in channel_names_ref:
        c_aucs = [channel_per_patient[p][ch]["pooled_auc"] for p in patients]
        cohort_channels[ch] = {
            "pooled_auc": float(np.mean(c_aucs)),
            "auc_mean": float(np.mean(c_aucs)),
            "auc_std": float(np.std(c_aucs)),
        }

    cohort_lt = compute_lead_time_distribution(all_sz_breakdown, sph_min=default_config.sph_min)
    cohort_fa_events = sum(per_patient_audit[p]["false_alarm_clustering"]["n_false_alarm_events"] for p in patients)
    cohort_ii_hours = sum(per_patient_audit[p]["false_alarm_clustering"]["total_interictal_hours"] for p in patients)
    cohort_fpr_h = float(cohort_fa_events / cohort_ii_hours) if cohort_ii_hours > 0 else 0.0

    # Generate cohort CP3 figures
    plot_per_seizure_breakdown(
        all_sz_breakdown,
        model_name=selected_model,
        output_path=FIGURES_DIR / "cp3_per_seizure_breakdown.png",
    )
    plot_lead_time_histogram(
        cohort_lt,
        sph_min=default_config.sph_min,
        output_path=FIGURES_DIR / "cp3_lead_time_histogram.png",
    )
    plot_ablation_study(
        cohort_ablation,
        title_suffix=f" — Mean Across Cohort ({', '.join(patients)})",
        output_path=FIGURES_DIR / "cp3_ablation_study.png",
    )
    plot_channel_heatmap(
        cohort_channels,
        full_model_auc=float(np.mean(full_aucs)),
        title_suffix=f" — Cohort Mean ({', '.join(patients)})",
        output_path=FIGURES_DIR / "cp3_channel_heatmap.png",
    )

    # Generate IAI plot if any patient had >= 5 false alarm events
    for pid in patients:
        fa = per_patient_audit[pid]["false_alarm_clustering"]
        if fa["n_false_alarm_events"] >= 5:
            plot_false_alarm_iai(fa, output_path=FIGURES_DIR / f"{pid}_cp3_false_alarm_iai.png")

    summary = {
        "checkpoint": 3,
        "selected_model": selected_model,
        "patients": patients,
        "cohort_lead_time": cohort_lt,
        "cohort_false_alarms": {
            "total_events": int(cohort_fa_events),
            "total_interictal_hours": float(cohort_ii_hours),
            "fpr_per_hour": cohort_fpr_h,
        },
        "cohort_ablation_study": cohort_ablation,
        "cohort_channel_importance": cohort_channels,
        "per_patient": per_patient_audit,
    }
    out_all = TABLES_DIR / "multi_patient_checkpoint3_error_analysis.json"
    with open(out_all, 'w', encoding='utf-8') as f:
        json.dump(_serialise(summary), f, indent=2)

    # Sync only the figures referenced by the reports and presentation slides
    report_figures = (
        "chb01_biomarker_trajectory.png",
        "chb01_cp2_alarm_timeline_baseline.png",
        "chb01_eeg_waveform_comparison.png",
        "chb05_cp3_false_alarm_iai.png",
        "chb10_cp3_false_alarm_iai.png",
        "cp2_bootstrap_ci.png",
        "cp2_confusion_matrices.png",
        "cp2_eegnet_learning_curves.png",
        "cp2_mlp_learning_curves.png",
        "cp2_models_vs_poisson.png",
        "cp2_per_patient_comparison.png",
        "cp2_roc_pr_curves.png",
        "cp3_ablation_study.png",
        "cp3_channel_heatmap.png",
        "cp3_lead_time_histogram.png",
        "cp3_per_seizure_breakdown.png",
        "multi_patient_dataset_overview.png",
    )
    report_figs = PROJECT_ROOT / "report" / "figures"
    report_figs.mkdir(parents=True, exist_ok=True)
    for name in report_figures:
        src_png = FIGURES_DIR / name
        if src_png.exists():
            shutil.copy2(src_png, report_figs / name)

    logger.info(f"\nSaved Checkpoint 3 summary -> {out_all}")
    return summary


if __name__ == "__main__":
    pats = sys.argv[1:] if len(sys.argv) > 1 else default_config.target_patients
    run_checkpoint3(pats)
