"""
Configuration parameters for Track A: EEG Seizure Prediction.
Applications of Soft Computing (ASC).

References (verified peer-reviewed sources):
- Kuhlmann et al. (2018), Nat Rev Neurol (DOI: 10.1038/s41582-018-0055-2)
- Ren et al. (2022), Front Neurol (DOI: 10.3389/fneur.2022.1016224)
- Segal et al. (2025), Front Neurosci (DOI: 10.3389/fnins.2025.1526963)
- Truong et al. (2018), Neural Networks (DOI: 10.1016/j.neunet.2018.04.018)
- Lawhern et al. (2018), J Neural Eng (DOI: 10.1088/1741-2552/aace8c)
- Schelter et al. (2006), Chaos (DOI: 10.1063/1.2137623)
- Hjorth (1970), Electroencephalogr Clin Neurophysiol (DOI: 10.1016/0013-4694(70)90143-4)
- Inouye et al. (1991), Electroencephalogr Clin Neurophysiol (DOI: 10.1016/0013-4694(91)90138-T)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# Base Directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
MODELS_DIR = RESULTS_DIR / "models"


@dataclass
class EEGConfig:
    # Sampling & Preprocessing (zero-phase IIR filters, no per-file z-score)
    original_sfreq: float = 256.0       # CHB-MIT standard sampling rate (Hz)
    target_sfreq: float = 128.0         # Downsampled rate for efficiency (Hz)
    l_freq: float = 0.5                 # High-pass cutoff (Hz)
    h_freq: float = 45.0                # Low-pass cutoff (Hz)
    butter_order: int = 4               # 4th-order Butterworth bandpass (SOS filtfilt)
    notch_freq: float = 60.0            # US mains powerline interference (Hz)
    notch_q: float = 30.0               # Quality factor for IIR notch filter

    # Standard 18-channel bipolar montage common to CHB-MIT recordings
    # Note: CHB-MIT duplicates T8-P8 as T8-P8-0 / T8-P8-1; dataset.py maps T8-P8-0 -> T8-P8.
    channels: List[str] = field(default_factory=lambda: [
        'FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1',
        'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1',
        'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2',
        'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
        'FZ-CZ', 'CZ-PZ'
    ])

    # Windowing for both representations
    window_length_sec: float = 10.0     # 10 s window (1280 samples @ 128 Hz)
    window_overlap: float = 0.5         # 50% overlap (5 s step) for preictal windows
    interictal_overlap: float = 0.0     # 0% overlap (10 s step) for interictal windows
    min_preictal_windows: int = 12      # Require >= 1 min valid preictal to include a seizure

    # Clinical Horizon Definitions (Kuhlmann et al. 2018; Ren et al. 2022)
    # Preictal window = [t_onset - (SOP + SPH), t_onset - SPH]
    sph_min: float = 5.0                # Seizure Prediction Horizon (intervention buffer, min)
    sop_min: float = 30.0               # Seizure Occurrence Period (valid alarm window, min)
    preictal_duration_min: float = 35.0 # SOP + SPH (min)

    # Strict Interictal Separation (minimum distance from any seizure)
    interictal_lead_hours: float = 4.0  # >= 4 h before next seizure
    interictal_lag_hours: float = 4.0   # >= 4 h after preceding seizure
    interictal_hours_target: float = 6.0  # Target interictal hours per patient

    # Symmetric Decision-Layer Alarm Rule
    alarm_k_consecutive: int = 3        # Require k consecutive positive windows (both TP & FP)
    refractory_min: float = 30.0        # Refractory period after an alarm (= SOP)

    # Selected diverse pediatric cohort (verified >= 4 h interictal separation & >= 5 seizures)
    target_patients: List[str] = field(default_factory=lambda: [
        'chb01', 'chb05', 'chb10'
    ])

    # Spectral Biomarker Bands (Hz)
    frequency_bands: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        'delta': (0.5, 4.0),
        'theta': (4.0, 8.0),
        'alpha': (8.0, 13.0),
        'beta': (13.0, 30.0),
        'gamma': (30.0, 45.0)
    })

    # Reproducibility (3 independent seeds)
    random_seeds: List[int] = field(default_factory=lambda: [42, 123, 999])
    default_seed: int = 42

    def ensure_directories(self) -> None:
        """Create required project output directories if missing."""
        for d in [
            DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
            RESULTS_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR
        ]:
            d.mkdir(parents=True, exist_ok=True)


default_config = EEGConfig()
