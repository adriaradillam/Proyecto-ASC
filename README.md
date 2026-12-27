# Leak-Free Patient-Specific Scalp EEG Seizure Prediction (CHB-MIT)

**Course:** Applications of Soft Computing (ASC) — Machine Learning Block  
**Track:** Track A — EEG Seizure Prediction (Read, Reproduce, Extend)  
**Lecturer:** Prof. James Brian Romaine  
**Dataset:** [CHB-MIT Scalp EEG Database v1.0.0](https://physionet.org/content/chbmit/1.0.0/) (DOI: `10.13026/C2K01R`, License: **ODC-By v1.0**)

> *"An honest negative result with solid analysis beats a leaky success."*

---

## 1. Cohort & Leak-Free Protocol

Three diverse paediatric CHB-MIT patients were evaluated across **18 valid seizures** and **18.01 hours** of strictly separated interictal EEG (≥ 4.0 h before and after every seizure):

| Patient | Sex | Age (y) | Channels | Valid / Total Seizures | Preictal Windows | Interictal Windows | Interictal Hours | Min. Dist. to Seizure (h) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `chb01` | F | 11.0 | 18 | 6 / 7\* | 1,810 | 2,160 | 6.00 | 4.29 |
| `chb05` | F | 7.0 | 18 | 5 / 5 | 1,795 | 2,161 | 6.00 | 4.14 |
| `chb10` | M | 3.0 | 18 | 7 / 7 | 2,369 | 2,162 | 6.01 | 5.92 |

\*`chb01_21_s0` (onset at 327 s, no contiguous predecessor file) yielded only 4 preictal windows before the 5-min SPH and was excluded (`min_preictal_windows = 12`).

**Zero-leakage guarantees:**
- Exact 18 bipolar channel alignment (`T8-P8-0 -> T8-P8`, dropping duplicate `T8-P8-1`).
- Zero-phase IIR notch (60 Hz, Q = 30) + 4th-order Butterworth bandpass (0.5–45 Hz, SOS) + 1:2 polyphase resampling to **128 Hz**; **10 s windows** (1,280 samples; 5 s step preictal, 10 s step interictal).
- **No per-file z-score** (prevents future ictal variance leakage); scaling/normalisation is fitted **exclusively on training data inside every LOSO fold**.
- **3-way disjoint LOSO** per patient (`test = seizure k`, `val = seizure (k+1) mod K`, `train = remaining K-2`), verified with explicit assertions.
- **3 independent seeds:** `[42, 123, 999]` (`torch`, `numpy`, `random`, `cudnn.deterministic=True`, seeded `DataLoader` generators).
- **Horizons:** `SPH = 5 min`, `SOP = 30 min`.
- **Symmetric decision layer:** `k = 3` consecutive positive windows required for both preictal HITs and interictal false alarms, 30-min refractory period (`= SOP`), threshold tuned **exclusively on the validation fold**.

---

## 2. Summary of Results (Cohort Pooled, 3 Seeds)

| Model | Representation | Params | Pooled ROC-AUC | Pooled PR-AUC | Seizure Sens. (%) | FPR/h | Poisson Chance (p) | Block-Bootstrap ΔAUC [95% CI] (two-sided p) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline (BandPower LogReg)** | Band power (90d) | 91 | 0.7357 | 0.6580 | **100.0 ± 0.0** | 1.111 ± 0.207 | 42.6% (<0.0001) | Reference |
| **LogReg (Complexity Biomarkers)** | Entropy+Hjorth+ratio (90d) | 91 | 0.7168 | 0.6539 | 95.2 ± 6.7 | 1.110 ± 0.314 | 42.6% (<0.0001) | -0.0190 [-0.0720, +0.0367] (0.514) |
| **LogReg (Full Biomarkers)** | Full biomarkers (180d) | 181 | 0.7211 | 0.6499 | 95.2 ± 6.7 | 1.055 ± 0.283 | 41.0% (<0.0001) | -0.0147 [-0.0544, +0.0248] (0.496) |
| **Random Forest** | Full biomarkers (180d) | 300 trees | 0.7560 | **0.6781** | 87.0 ± 9.2 | 1.111 ± 0.078 | 42.6% (0.0001) | +0.0202 [-0.0241, +0.0641] (0.350) |
| **SVM (RBF)** | Full biomarkers (180d) | SVs | **0.7596** | 0.6752 | 93.3 ± 9.4 | 1.055 ± 0.342 | 41.0% (<0.0001) | +0.0239 [-0.0201, +0.0707] (0.268) |
| **PyTorch MLP (ANN)** | Full biomarkers (180d) | 31,873 | 0.7504 | 0.6770 | 86.7 ± 5.9 | 1.018 ± 0.183 | 39.9% (<0.0001) | +0.0147 [-0.0250, +0.0570] (0.456) |
| **EEGNet (Raw EEG)** | Raw EEG (1×18×1280) | 2,033 | 0.7018 | 0.6578 | 84.6 ± 9.5 | **0.814 ± 0.172** | 33.4% (<0.0001) | -0.0340 [-0.1147, +0.0431] (0.406) |

### Checkpoint 3 Error Analysis (`SVM (RBF)`)
- **Seizure outcomes:** 17/18 HIT (94.4%), 1 MISS (`chb05`).
- **Lead time:** Mean **27.8 ± 8.4 min** (median 33.4 min, range 11.1–34.7 min; 100% ≥ 5-min SPH).
- **False-alarm clustering:** `chb01` n=4 (`<5`, insufficient); `chb05` n=6 (`CV=1.60`, `Fano=1.51`, **clustered**); `chb10` n=9 (`CV=1.65`, `Fano=1.40`, **clustered**).
- **Biomarker ablation (RF):** Largest drops when removing `gamma` (`-0.0153`) and `theta` (`-0.0110`); `band_power_only` (`+0.0115`) slightly outperformed full 180d.
- **Top single channels (18 exact):** `FZ-CZ` (`0.7885`), `P7-O1` (`0.7293`), `F4-C4` (`0.7181`), `C3-P3` (`0.7099`), `F3-C3` (`0.7080`).

---

## 3. Repository Structure

```
Proyecto-ASC/
├── README.md
├── requirements.txt
├── checkpoint1_data_and_baseline.py      # Download/verify CHB-MIT, real trajectories, BP-LogReg baseline
├── checkpoint2_models_and_eegnet.py      # 7 models × 3 patients × 3 seeds + block bootstrap
├── checkpoint3_error_analysis.py         # Per-seizure audit, lead time, FA clustering, ablation, 18ch
├── src/
│   ├── config.py                         # Centralised hyperparameters & paths
│   ├── data/
│   │   ├── download_chbmit.py            # SUBJECT-INFO + timeline >=4h selector
│   │   └── dataset.py                    # 18-ch alignment, zero-phase IIR filtering, no per-file z-score
│   ├── features/biomarkers.py            # Relative band powers (90d) + complexity (90d) = 180d
│   ├── models/
│   │   ├── baseline.py                   # L2 LogReg + Poisson random predictor (Schelter 2006)
│   │   ├── classical.py                  # RF, RBF SVM, and PyTorch MLP (BN+ReLU+Dropout, BCEWithLogits)
│   │   └── eegnet.py                     # PyTorch EEGNet (eval dummy trace, train-only norm, val_loss ES)
│   ├── evaluation/
│   │   ├── metrics.py                    # Symmetric k=3 / 30m refractory, val tuning, block bootstrap
│   │   ├── loso.py                       # 3-way disjoint LOSO & multi-seed runner
│   │   └── error_analysis.py             # Real time-to-onset audit, n>=5 FA gate, column-drop ablation
│   └── visualization/                    # Matplotlib visualisations (plots.py, plots_cp2.py, plots_cp3.py)
├── notebooks/
│   ├── 01_checkpoint1_data_and_baseline.ipynb   # Executed checkpoint notebook
│   ├── 02_checkpoint2_models_and_eegnet.ipynb   # Executed checkpoint notebook
│   └── 03_checkpoint3_error_analysis.ipynb      # Executed checkpoint notebook
├── results/
│   ├── tables/                           # Per-patient & cohort JSON summaries
│   └── figures/                          # 300-dpi PNG figures
├── report/
│   ├── main.tex                          # Official ASC report (English, 12pt, A4, compact 12-20p)
│   ├── main_es.tex                       # Official ASC report (Spanish, 12pt, A4, compact 12-20p)
│   ├── refs.bib                          # 14 verified peer-reviewed references with DOIs
│   └── figures/                          # 17 report/slide figure assets
└── presentation/
    ├── presentation.tex                  # Concise 5-slide Beamer deck
    └── video_script.md                   # <= 1-minute script + oral defence Q&A appendix
```

---

## 4. Reproduction

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe checkpoint1_data_and_baseline.py
.venv\Scripts\python.exe checkpoint2_models_and_eegnet.py
.venv\Scripts\python.exe checkpoint3_error_analysis.py
```

Compile either report with: `cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main` (or replace `main` with `main_es` for the Spanish version).

---

## 5. Verified References

1. Kuhlmann, L., et al. (2018). *Seizure prediction — ready for a new era.* Nature Reviews Neurology, 14(10), 618–630. DOI: `10.1038/s41582-018-0055-2`
2. Mormann, F., et al. (2007). *Seizure prediction: the long and winding road.* Brain, 130(2), 314–333. DOI: `10.1093/brain/awl241`
3. Schelter, B., et al. (2006). *Testing statistical significance of multivariate time series analysis techniques for epileptic seizure prediction.* Chaos, 16(1), 013108. DOI: `10.1063/1.2137623`
4. Ren, Z., Han, X., & Wang, B. (2022). *The performance evaluation of the state-of-the-art EEG-based seizure prediction models.* Frontiers in Neurology, 13, 1016224. DOI: `10.3389/fneur.2022.1016224`
5. Segal, G., et al. (2025). *Personalized preictal EEG pattern characterization: do timing and localization matter?* Frontiers in Neuroscience, 19, 1526963. DOI: `10.3389/fnins.2025.1526963`
6. Truong, N. D., et al. (2018). *Convolutional neural networks for seizure prediction using intracranial and scalp electroencephalogram.* Neural Networks, 105, 104–111. DOI: `10.1016/j.neunet.2018.04.018`
7. Lawhern, V. J., et al. (2018). *EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces.* Journal of Neural Engineering, 15(5), 056013. DOI: `10.1088/1741-2552/aace8c`
8. Ibrahim, A. K., et al. (2023). *Epileptic seizure prediction based on multiresolution convolutional neural networks.* Frontiers in Signal Processing, 3, 1175305. DOI: `10.3389/frsip.2023.1175305`
9. Hjorth, B. (1970). *EEG analysis based on time domain properties.* Electroencephalography and Clinical Neurophysiology, 29(3), 306–310. DOI: `10.1016/0013-4694(70)90143-4`
10. Inouye, T., et al. (1991). *Quantification of EEG irregularity by use of the entropy of the power spectrum.* Electroencephalography and Clinical Neurophysiology, 79(3), 204–210. DOI: `10.1016/0013-4694(91)90138-T`
11. Shoeb, A., & Guttag, J. (2010). *Application of machine learning to epileptic seizure detection.* ICML 2010, pp. 975–982.
12. Goldberger, A. L., et al. (2000). *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation, 101(23), e215–e220. DOI: `10.1161/01.CIR.101.23.e215`
13. Breiman, L. (2001). *Random Forests.* Machine Learning, 45(1), 5–32. DOI: `10.1023/A:1010933404324`
14. Chang, C.-C., & Lin, C.-J. (2011). *LIBSVM: A library for support vector machines.* ACM TIST, 2(3), 27. DOI: `10.1145/1961189.1961199`
