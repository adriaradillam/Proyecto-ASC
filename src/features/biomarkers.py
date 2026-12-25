"""
EEG Biomarker Extraction Pipeline (Representation 1).
Applications of Soft Computing (ASC).

Extracts 10 established neurophysiological features per channel (180 total for 18 channels):
  0-4: Relative band powers via Welch PSD (delta, theta, alpha, beta, gamma).
  5:   Slow-to-fast power ratio: (delta + theta) / (alpha + beta).
  6:   Normalized spectral entropy (Shannon entropy of normalized PSD; Inouye et al., 1991).
  7-9: Hjorth parameters (log-Activity, Mobility, Complexity; Hjorth, 1970).

Also provides helper slices to cleanly separate:
  - Simple Baseline representation (5 relative band powers/ch = 90 features).
  - Complexity representation (slow/fast + entropy + Hjorth = 90 features; Segal et al., 2025).

References:
- Segal et al. (2025), Front Neurosci (DOI: 10.3389/fnins.2025.1526963)
- Hjorth (1970), Electroencephalogr Clin Neurophysiol (DOI: 10.1016/0013-4694(70)90143-4)
- Inouye et al. (1991), Electroencephalogr Clin Neurophysiol (DOI: 10.1016/0013-4694(91)90138-T)
- Kuhlmann et al. (2018), Nat Rev Neurol (DOI: 10.1038/s41582-018-0055-2)
"""

from typing import List, Optional, Tuple

import numpy as np
from scipy import signal

from src.config import EEGConfig, default_config


class BiomarkerExtractor:
    """Extracts frequency, entropy, and time-domain biomarker features from EEG windows."""

    FEATURES_PER_CHANNEL = 10
    BAND_POWER_INDICES = [0, 1, 2, 3, 4]        # delta, theta, alpha, beta, gamma
    COMPLEXITY_INDICES = [5, 6, 7, 8, 9]        # slow_fast, spec_entropy, hjorth (3)

    def __init__(self, config: Optional[EEGConfig] = None):
        self.config = config or default_config
        self.bands = self.config.frequency_bands
        self.sfreq = float(self.config.target_sfreq)

    def compute_band_powers(
        self, window_data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes absolute band power, relative band power, and slow-to-fast ratio.

        Args:
            window_data: shape (n_channels, n_samples) in microvolts (uV).
        """
        n_channels, n_samples = window_data.shape
        n_bands = len(self.bands)

        nperseg = min(int(self.sfreq * 2), n_samples)
        freqs, psd = signal.welch(window_data, fs=self.sfreq, nperseg=nperseg, axis=-1)
        df = freqs[1] - freqs[0]

        total_mask = (freqs >= self.config.l_freq) & (freqs <= self.config.h_freq)
        total_power = np.sum(psd[:, total_mask] * df, axis=-1, keepdims=True) + 1e-12

        abs_powers = np.zeros((n_channels, n_bands), dtype=np.float64)
        for i, (_, (fmin, fmax)) in enumerate(self.bands.items()):
            mask = (freqs >= fmin) & (freqs <= fmax)
            abs_powers[:, i] = np.sum(psd[:, mask] * df, axis=-1)

        rel_powers = abs_powers / total_power

        # Slow-to-fast ratio: (delta + theta) / (alpha + beta)
        slow_power = abs_powers[:, 0] + abs_powers[:, 1]
        fast_power = abs_powers[:, 2] + abs_powers[:, 3] + 1e-12
        slow_fast_ratio = (slow_power / fast_power)[:, np.newaxis]

        return abs_powers, rel_powers, slow_fast_ratio

    def compute_spectral_entropy(self, window_data: np.ndarray) -> np.ndarray:
        """
        Normalized Spectral Entropy (Inouye et al., 1991) over [l_freq, h_freq].
        Returns shape (n_channels, 1) in [0, 1].
        """
        _, n_samples = window_data.shape
        nperseg = min(int(self.sfreq * 2), n_samples)
        freqs, psd = signal.welch(window_data, fs=self.sfreq, nperseg=nperseg, axis=-1)

        mask = (freqs >= self.config.l_freq) & (freqs <= self.config.h_freq)
        psd_band = psd[:, mask]

        psd_norm = psd_band / (np.sum(psd_band, axis=-1, keepdims=True) + 1e-12)
        psd_norm = np.clip(psd_norm, 1e-12, 1.0)
        ent = -np.sum(psd_norm * np.log2(psd_norm), axis=-1)

        max_ent = np.log2(psd_band.shape[-1])
        return (ent / max_ent)[:, np.newaxis]

    def compute_hjorth_parameters(self, window_data: np.ndarray) -> np.ndarray:
        """
        Hjorth parameters (Hjorth, 1970):
          - log-Activity: ln(Var(x) + eps) for numerical stability across uV^2 scales.
          - Mobility:     sqrt(Var(x') / Var(x))
          - Complexity:   Mobility(x') / Mobility(x)

        Returns shape (n_channels, 3).
        """
        var_x = np.var(window_data, axis=-1)
        log_activity = np.log(var_x + 1e-12)

        d1 = np.diff(window_data, axis=-1)
        var_d1 = np.var(d1, axis=-1)

        d2 = np.diff(d1, axis=-1)
        var_d2 = np.var(d2, axis=-1)

        mobility = np.sqrt(var_d1 / (var_x + 1e-12))
        mobility_d1 = np.sqrt(var_d2 / (var_d1 + 1e-12))
        complexity = mobility_d1 / (mobility + 1e-12)

        return np.stack([log_activity, mobility, complexity], axis=-1)

    def extract_window_features(self, window_data: np.ndarray) -> np.ndarray:
        """Extract all 10 features per channel flattened across channels."""
        _, rel_pow, slow_fast = self.compute_band_powers(window_data)
        spec_ent = self.compute_spectral_entropy(window_data)
        hjorth = self.compute_hjorth_parameters(window_data)

        channel_feats = np.concatenate([rel_pow, slow_fast, spec_ent, hjorth], axis=-1)
        return channel_feats.flatten()

    def extract_dataset_features(self, X: np.ndarray) -> np.ndarray:
        """Batch-extract features for X of shape (N, n_channels, n_samples)."""
        feats = [self.extract_window_features(X[i]) for i in range(X.shape[0])]
        return np.asarray(feats, dtype=np.float32)

    @classmethod
    def select_feature_subset(
        cls, X_full: np.ndarray, local_indices: List[int], n_channels: Optional[int] = None
    ) -> np.ndarray:
        """Select the same per-channel feature indices across all channels."""
        if n_channels is None:
            n_channels = X_full.shape[1] // cls.FEATURES_PER_CHANNEL
        cols = []
        for ch_idx in range(n_channels):
            base = ch_idx * cls.FEATURES_PER_CHANNEL
            cols.extend(base + i for i in local_indices)
        return X_full[:, cols]

    @classmethod
    def select_band_power_features(
        cls, X_full: np.ndarray, n_channels: Optional[int] = None
    ) -> np.ndarray:
        """Return only relative band power features (5 per channel = 90 for 18 ch)."""
        return cls.select_feature_subset(X_full, cls.BAND_POWER_INDICES, n_channels)

    @classmethod
    def select_complexity_features(
        cls, X_full: np.ndarray, n_channels: Optional[int] = None
    ) -> np.ndarray:
        """Return slow/fast ratio + spectral entropy + Hjorth (5 per channel = 90 for 18 ch)."""
        return cls.select_feature_subset(X_full, cls.COMPLEXITY_INDICES, n_channels)

    def get_feature_names(self, channel_names: List[str]) -> List[str]:
        """Build ordered human-readable feature names matching actual retained channels."""
        band_names = list(self.bands.keys())
        names: List[str] = []
        for ch in channel_names:
            for b in band_names:
                names.append(f"{ch}_rel_{b}")
            names.append(f"{ch}_slow_fast_ratio")
            names.append(f"{ch}_spec_entropy")
            names.append(f"{ch}_hjorth_log_activity")
            names.append(f"{ch}_hjorth_mobility")
            names.append(f"{ch}_hjorth_complexity")
        return names
