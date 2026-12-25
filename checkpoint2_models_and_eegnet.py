"""
Checkpoint 2: Multi-Patient, 3-Seed, Leak-Free Model & Representation Benchmark
===============================================================================
Applications of Soft Computing (ASC) — Track A: EEG Seizure Prediction

Evaluates 7 models across 2 representations (+ analytical Poisson chance) under
identical 3-way disjoint LOSO splits with inner-seizure validation and 3 seeds:

  Representation 1 (Handcrafted Biomarkers, 18 channels):
    1. Baseline (BandPower LogReg)     [90d: delta..gamma relative band powers]
    2. LogReg (Complexity Biomarkers)  [90d: slow/fast + entropy + Hjorth]
    3. LogReg (Full Biomarkers)        [180d: band power + complexity]
    4. Random Forest                   [180d: 300 trees, balanced]
    5. SVM (RBF)                       [180d: C=1.0, Platt scaling]
    6. PyTorch MLP (ANN)               [180d: 128->64 BN+ReLU+Dropout, BCEWithLogits]

  Representation 2 (Raw Filtered Scalp EEG, uV, train-only per-channel z-score):
    7. EEGNet (Raw EEG)                [18 x 1280 compact CNN, Lawhern et al. 2018]

  Statistical Validation:
    - Analytical Poisson random chance predictor (Schelter et al., 2006)
    - Block/episode paired bootstrap vs Baseline (BandPower LogReg), two-sided p-value
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import FIGURES_DIR, MODELS_DIR, RAW_DATA_DIR, TABLES_DIR, default_config
from src.data.dataset import SeizurePredictionDataset
from src.evaluation.loso import compare_models_bootstrap, run_loso_multiseed
from src.features.biomarkers import BiomarkerExtractor
from src.models.baseline import LogisticRegressionBaseline, RandomChancePredictor
from src.models.classical import (
    PyTorchMLPSeizurePredictor,
    RandomForestSeizurePredictor,
    SVMSeizurePredictor,
)
from src.models.eegnet import EEGNetTrainer
from src.visualization.plots import (
    plot_per_patient_summary,
    plot_random_predictor_comparison,
    plot_roc_and_pr_curves,
)
from src.visualization.plots_cp2 import (
    plot_alarm_timeline,
    plot_bootstrap_ci,
    plot_confusion_matrices,
    plot_feature_importance,
    plot_learning_curves,
    plot_model_comparison_bars,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("Checkpoint2")

BASELINE_NAME = "Baseline (BandPower LogReg)"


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


def _build_model_specs(
    X_bp: np.ndarray,
    X_comp: np.ndarray,
    X_full: np.ndarray,
    X_raw: np.ndarray,
) -> List[Dict[str, Any]]:
    n_ch, n_samp = X_raw.shape[1], X_raw.shape[2]
    return [
        {
            "name": BASELINE_NAME,
            "rep": "Band power (90d)",
            "X": X_bp,
            "factory": lambda seed: (lambda s=seed: LogisticRegressionBaseline(C=1.0, random_state=s)),
            "save_pt": False,
        },
        {
            "name": "LogReg (Complexity Biomarkers)",
            "rep": "Complexity + ratio (90d)",
            "X": X_comp,
            "factory": lambda seed: (lambda s=seed: LogisticRegressionBaseline(C=1.0, random_state=s)),
            "save_pt": False,
        },
        {
            "name": "LogReg (Full Biomarkers)",
            "rep": "Biomarkers (180d)",
            "X": X_full,
            "factory": lambda seed: (lambda s=seed: LogisticRegressionBaseline(C=1.0, random_state=s)),
            "save_pt": False,
        },
        {
            "name": "Random Forest",
            "rep": "Biomarkers (180d)",
            "X": X_full,
            "factory": lambda seed: (lambda s=seed: RandomForestSeizurePredictor(
                n_estimators=300, min_samples_leaf=2, random_state=s
            )),
            "save_pt": False,
        },
        {
            "name": "SVM (RBF)",
            "rep": "Biomarkers (180d)",
            "X": X_full,
            "factory": lambda seed: (lambda s=seed: SVMSeizurePredictor(
                C=1.0, gamma='scale', random_state=s
            )),
            "save_pt": False,
        },
        {
            "name": "PyTorch MLP (ANN)",
            "rep": "Biomarkers (180d)",
            "X": X_full,
            "factory": lambda seed: (lambda s=seed: PyTorchMLPSeizurePredictor(
                hidden_dims=(128, 64), dropout_rate=0.4, lr=1e-3,
                weight_decay=1e-4, batch_size=32, n_epochs=80, patience=15, random_state=s
            )),
            "save_pt": True,
        },
        {
            "name": "EEGNet (Raw EEG)",
            "rep": f"Raw EEG ({n_ch}×{n_samp})",
            "X": X_raw,
            "factory": lambda seed: (lambda s=seed: EEGNetTrainer(
                n_channels=n_ch, n_samples=n_samp, n_epochs=50,
                lr=1e-3, weight_decay=1e-4, batch_size=64,
                dropout_rate=0.5, patience=12, random_state=s
            )),
            "save_pt": True,
        },
    ]


def run_checkpoint2(patients: List[str]) -> Dict[str, Any]:
    import torch

    default_config.ensure_directories()
    device_str = "cuda (" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "cpu"
    logger.info("=" * 72)
    logger.info("CHECKPOINT 2: MULTI-PATIENT 3-SEED LEAK-FREE BENCHMARK")
    logger.info(f"Patients: {patients} | Seeds: {default_config.random_seeds} | Device: {device_str}")
    logger.info("=" * 72)

    extractor = BiomarkerExtractor(default_config)
    chance_pred = RandomChancePredictor(sop_min=default_config.sop_min)

    all_patients_out: Dict[str, Any] = {}
    cohort_model_oof: Dict[str, Dict[str, List]] = {}
    cohort_per_patient_bars: Dict[str, Dict[str, Dict[str, float]]] = {}
    mlp_all_curves: List[Dict[str, List[float]]] = []
    eegnet_all_curves: List[Dict[str, List[float]]] = []

    for pid in patients:
        logger.info(f"\n==================== PATIENT {pid} ====================")
        ds = SeizurePredictionDataset(pid, RAW_DATA_DIR, default_config)
        data = ds.build_patient_dataset()
        X_raw = data["X"]
        y = data["y"]
        sids = data["seizure_ids"]
        tto = data["time_to_onset_sec"]
        tl = data["timeline_sec"]
        wst = data["window_start_sec"]
        fnames = data["file_names"]
        ch_names = data["channel_names"]

        X_full = extractor.extract_dataset_features(X_raw)
        X_bp = BiomarkerExtractor.select_band_power_features(X_full, n_channels=len(ch_names))
        X_comp = BiomarkerExtractor.select_complexity_features(X_full, n_channels=len(ch_names))
        feat_names = extractor.get_feature_names(ch_names)

        specs = _build_model_specs(X_bp, X_comp, X_full, X_raw)
        patient_model_res: Dict[str, Dict[str, Any]] = {}
        model_probs_for_boot: Dict[str, np.ndarray] = {}
        ref_y_true = None
        ref_group_ids = None
        cohort_per_patient_bars[pid] = {}

        for spec in specs:
            name = spec["name"]
            t0 = time.time()

            def _ckpt_cb(model, seed, fold_idx, sz_id, _name=name, _pid=pid):
                if spec["save_pt"] and seed == default_config.default_seed and fold_idx == 0:
                    tag = "mlp" if "MLP" in _name else "eegnet"
                    out_pt = MODELS_DIR / f"{_pid}_{tag}_seed{seed}_fold{fold_idx}.pt"
                    model.save_checkpoint(out_pt, metadata={"patient": _pid, "held_out": sz_id, "channels": ch_names})

            res = run_loso_multiseed(
                X=spec["X"],
                y=y,
                seizure_ids=sids,
                model_factory_fn=spec["factory"],
                seeds=default_config.random_seeds,
                config=default_config,
                time_to_onset_sec=tto,
                timeline_sec=tl,
                window_start_sec=wst,
                file_names=fnames,
                save_checkpoint_fn=_ckpt_cb if spec["save_pt"] else None,
                verbose=False,
            )
            elapsed = time.time() - t0
            agg = res["aggregated"]
            n_sz = int(agg["total_seizures"])
            sens_m = agg["pooled_seizure_sensitivity_seed_mean"]
            sens_s = agg["pooled_seizure_sensitivity_seed_std"]
            fpr_m = agg["pooled_fpr_per_hour_seed_mean"]
            fpr_s = agg["pooled_fpr_per_hour_seed_std"]
            auc_m = agg["pooled_roc_auc_seed_mean"]
            auc_s = agg["pooled_roc_auc_seed_std"]
            pr_m = agg["pooled_pr_auc_seed_mean"]

            chance_eval = chance_pred.evaluate_significance(sens_m, fpr_m, n_sz)

            logger.info(
                f"  [{name:<30}] AUC={auc_m:.4f}±{auc_s:.4f} | PR={pr_m:.4f} | "
                f"Sens={sens_m*100:.1f}%±{sens_s*100:.1f}% | FPR/h={fpr_m:.3f}±{fpr_s:.3f} | "
                f"Chance={chance_eval['p_chance']*100:.1f}% (p={chance_eval['p_value']:.4f}) | "
                f"{elapsed:.1f}s"
            )

            patient_model_res[name] = {
                "representation": spec["rep"],
                "aggregated": agg,
                "poisson_chance": chance_eval,
                "per_seed": res["per_seed"],
                "runtime_sec": round(elapsed, 2),
                "n_params": agg.get("n_params"),
            }
            cohort_per_patient_bars[pid][name] = {
                "auc": auc_m, "auc_std": auc_s,
                "sens": sens_m, "sens_std": sens_s,
                "fpr_h": fpr_m, "fpr_h_std": fpr_s,
            }

            if ref_y_true is None:
                ref_y_true = res["all_y_true"]
                ref_group_ids = res["all_group_ids"]
            model_probs_for_boot[name] = res["all_y_prob"]

            # Collect for cohort-wide pooled evaluation & bootstrap
            bucket = cohort_model_oof.setdefault(name, {
                "y_true": [], "y_prob": [], "y_pred": [], "group_ids": [],
                "seizure_ids": [], "auc_seeds": [], "sens_seeds": [], "fpr_seeds": [],
                "pr_seeds": [], "f1_seeds": [], "prec_seeds": [], "rec_seeds": [],
            })
            bucket["y_true"].append(res["all_y_true"])
            bucket["y_prob"].append(res["all_y_prob"])
            bucket["y_pred"].append(res["all_y_pred"])
            bucket["group_ids"].append(np.array([f"{pid}::{g}" for g in res["all_group_ids"]]))
            bucket["seizure_ids"].extend([f"{pid}::{s}" if s != "interictal" else "interictal" for s in res["all_seizure_ids"]])
            bucket["auc_seeds"].append(auc_m)
            bucket["pr_seeds"].append(pr_m)
            bucket["sens_seeds"].append(sens_m)
            bucket["fpr_seeds"].append(fpr_m)
            bucket["f1_seeds"].append(agg["pooled_f1_seed_mean"])
            bucket["prec_seeds"].append(agg["pooled_precision_seed_mean"])
            bucket["rec_seeds"].append(agg["pooled_recall_seed_mean"])

            if "PyTorch MLP" in name:
                mlp_all_curves.extend(res["learning_curves"])
            if "EEGNet" in name:
                eegnet_all_curves.extend(res["learning_curves"])

            # Save representative alarm timeline for chb01 Baseline & RF
            if pid == "chb01" and name in (BASELINE_NAME, "Random Forest"):
                tag = "baseline" if "Baseline" in name else "rf"
                plot_alarm_timeline(
                    y_true=res["all_y_true"],
                    alarm_probs=res["all_y_prob"],
                    seizure_ids=res["all_seizure_ids"],
                    thresholds=res["all_thresholds"],
                    sop_min=default_config.sop_min,
                    sph_min=default_config.sph_min,
                    model_name=name,
                    patient_id=pid,
                    output_path=FIGURES_DIR / f"{pid}_cp2_alarm_timeline_{tag}.png",
                )

            # Free raw ref if finished
            if name == "Random Forest":
                rf_vis = RandomForestSeizurePredictor(n_estimators=300, min_samples_leaf=2, random_state=42)
                rf_vis.fit(X_full, y)
                if pid == "chb01":
                    plot_feature_importance(
                        importances=rf_vis.feature_importances_,
                        feature_names=feat_names,
                        top_n=20,
                        title_suffix=f" ({pid}, 18 channels)",
                        output_path=FIGURES_DIR / f"{pid}_cp2_feature_importance_rf.png",
                    )

        # Patient-level paired block bootstrap
        logger.info(f"  Block-bootstrap paired comparisons for {pid} (vs {BASELINE_NAME}):")
        boot_p = compare_models_bootstrap(
            y_true=ref_y_true,
            model_probs=model_probs_for_boot,
            baseline_name=BASELINE_NAME,
            group_ids=ref_group_ids,
            n_bootstraps=1000,
            random_state=42,
        )

        # Patient-level JSON
        p_out = {
            "patient": pid,
            "checkpoint": 2,
            "n_channels": len(ch_names),
            "channels": ch_names,
            "n_seizures": int(patient_model_res[BASELINE_NAME]["aggregated"]["total_seizures"]),
            "interictal_hours": float(data["interictal_hours"]),
            "models": _serialise(patient_model_res),
            "bootstrap_paired_comparison": _serialise(boot_p),
        }
        all_patients_out[pid] = p_out
        with open(TABLES_DIR / f"{pid}_checkpoint2_summary.json", 'w', encoding='utf-8') as f:
            json.dump(p_out, f, indent=2)

    # ── Cohort-wide pooled bootstrap & visualizations ──────────────────────
    logger.info("\n==================== COHORT SUMMARY ====================")
    eval_roc_cohort = {}
    cm_preds_cohort = {}
    cohort_bars = {}
    cohort_boot_probs = {}
    cohort_op_points = {}
    cohort_summary_models = {}

    ref_cohort_y = np.concatenate(cohort_model_oof[BASELINE_NAME]["y_true"])
    ref_cohort_g = np.concatenate(cohort_model_oof[BASELINE_NAME]["group_ids"])

    for name, b in cohort_model_oof.items():
        y_t = np.concatenate(b["y_true"])
        y_p = np.concatenate(b["y_prob"])
        y_hat = np.concatenate(b["y_pred"])
        from sklearn.metrics import auc, precision_recall_curve, roc_auc_score
        p_auc = float(roc_auc_score(y_t, y_p))
        prec_c, rec_c, _ = precision_recall_curve(y_t, y_p)
        p_pr = float(auc(rec_c, prec_c))

        m_auc = float(np.mean(b["auc_seeds"]))
        s_auc = float(np.std(b["auc_seeds"]))
        m_sens = float(np.mean(b["sens_seeds"]))
        s_sens = float(np.std(b["sens_seeds"]))
        m_fpr = float(np.mean(b["fpr_seeds"]))
        s_fpr = float(np.std(b["fpr_seeds"]))
        total_sz = sum(all_patients_out[p]["n_seizures"] for p in patients)
        chance_c = chance_pred.evaluate_significance(m_sens, m_fpr, total_sz)

        cohort_summary_models[name] = {
            "cohort_pooled_roc_auc": p_auc,
            "cohort_pooled_pr_auc": p_pr,
            "patient_mean_roc_auc": m_auc,
            "patient_std_roc_auc": s_auc,
            "patient_mean_pr_auc": float(np.mean(b["pr_seeds"])),
            "patient_mean_f1": float(np.mean(b["f1_seeds"])),
            "patient_mean_precision": float(np.mean(b["prec_seeds"])),
            "patient_mean_recall": float(np.mean(b["rec_seeds"])),
            "patient_mean_seizure_sensitivity": m_sens,
            "patient_std_seizure_sensitivity": s_sens,
            "patient_mean_fpr_per_hour": m_fpr,
            "patient_std_fpr_per_hour": s_fpr,
            "poisson_chance_cohort": chance_c,
            "n_params": all_patients_out[patients[0]]["models"][name].get("n_params"),
        }

        eval_roc_cohort[name] = {"y_true": y_t, "y_prob": y_p, "roc_auc": p_auc, "pr_auc": p_pr}
        cm_preds_cohort[name] = {"y_true": y_t, "y_pred": y_hat}
        cohort_bars[name] = {
            "auc": p_auc, "auc_std": s_auc,
            "sens": m_sens, "sens_std": s_sens,
            "fpr_h": m_fpr, "fpr_h_std": s_fpr,
        }
        cohort_boot_probs[name] = y_p
        cohort_op_points[name] = {"sens": m_sens, "fpr_h": m_fpr}

    cohort_boot = compare_models_bootstrap(
        y_true=ref_cohort_y,
        model_probs=cohort_boot_probs,
        baseline_name=BASELINE_NAME,
        group_ids=ref_cohort_g,
        n_bootstraps=1000,
        random_state=42,
    )

    # Save cohort figures
    plot_roc_and_pr_curves(
        eval_roc_cohort,
        title_suffix=f" — Pooled Cohort ({', '.join(patients)})",
        output_path=FIGURES_DIR / "cp2_roc_pr_curves.png",
    )
    plot_model_comparison_bars(
        cohort_bars,
        title_suffix=f" ({', '.join(patients)})",
        output_path=FIGURES_DIR / "cp2_model_comparison_bars.png",
    )
    plot_per_patient_summary(
        cohort_per_patient_bars,
        sop_min=default_config.sop_min,
        output_path=FIGURES_DIR / "cp2_per_patient_comparison.png",
    )
    plot_random_predictor_comparison(
        cohort_op_points,
        sop_min=default_config.sop_min,
        title_suffix=f" — Cohort Mean ({', '.join(patients)})",
        output_path=FIGURES_DIR / "cp2_models_vs_poisson.png",
    )
    plot_bootstrap_ci(
        cohort_boot,
        baseline_name=BASELINE_NAME,
        title_suffix=f" — Cohort ({', '.join(patients)})",
        output_path=FIGURES_DIR / "cp2_bootstrap_ci.png",
    )
    plot_confusion_matrices(
        cm_preds_cohort,
        title_suffix=f" — Cohort Pooled ({', '.join(patients)})",
        output_path=FIGURES_DIR / "cp2_confusion_matrices.png",
    )
    if mlp_all_curves:
        plot_learning_curves(
            mlp_all_curves,
            model_name="PyTorch MLP (ANN)",
            output_path=FIGURES_DIR / "cp2_mlp_learning_curves.png",
        )
    if eegnet_all_curves:
        plot_learning_curves(
            eegnet_all_curves,
            model_name="EEGNet (Raw EEG CNN)",
            output_path=FIGURES_DIR / "cp2_eegnet_learning_curves.png",
        )

    # Keep compatibility alias for chb01 alarm timeline name
    summary = {
        "checkpoint": 2,
        "device": device_str,
        "patients": patients,
        "seeds": default_config.random_seeds,
        "baseline_name": BASELINE_NAME,
        "protocol": {
            "cv_method": "3-way disjoint LOSO (test=sz k, val=sz k+1, train=remaining)",
            "sfreq_hz": default_config.target_sfreq,
            "window_length_sec": default_config.window_length_sec,
            "sph_min": default_config.sph_min,
            "sop_min": default_config.sop_min,
            "interictal_sep_hours": default_config.interictal_lead_hours,
            "alarm_k_consecutive": default_config.alarm_k_consecutive,
            "refractory_min": default_config.refractory_min,
            "threshold_tuning": "validation fold only",
            "per_file_zscore": False,
            "bootstrap_unit": "seizure episode / 10-min interictal block",
            "bootstrap_p_value": "two-sided empirical",
        },
        "cohort_summary": _serialise(cohort_summary_models),
        "cohort_bootstrap_paired_comparison": _serialise(cohort_boot),
        "per_patient": all_patients_out,
    }
    out_path = TABLES_DIR / "multi_patient_checkpoint2_summary.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    logger.info(f"\nSaved Checkpoint 2 summary -> {out_path}")
    return summary


if __name__ == "__main__":
    pats = sys.argv[1:] if len(sys.argv) > 1 else default_config.target_patients
    run_checkpoint2(pats)
