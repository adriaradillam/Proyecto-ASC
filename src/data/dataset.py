"""
EEG Seizure Prediction Dataset & Leak-Free Windowing Pipeline.
Applications of Soft Computing (ASC).

Strictly enforces:
1. No per-file z-score leakage: signals remain in microvolts (uV) after filtering;
   normalization is fitted EXCLUSIVELY on training data inside each LOSO fold.
2. Exact 18-channel bipolar alignment: handles CHB-MIT duplicate T8-P8-0 / T8-P8-1.
3. Exact filtering matching documentation: zero-phase IIR notch (60 Hz, Q=30),
   zero-phase 4th-order Butterworth bandpass (0.5-45 Hz, SOS), polyphase resample to 128 Hz.
4. Horizon separation: Preictal = [t_onset - (SOP + SPH), t_onset - SPH].
5. Strict interictal separation: only recordings flagged `is_valid_interictal` (>= 4 h from
   every seizure) are included in the negative pool.

References:
- Kuhlmann et al. (2018), Nat Rev Neurol (DOI: 10.1038/s41582-018-0055-2)
- Ren et al. (2022), Front Neurol (DOI: 10.3389/fneur.2022.1016224)
- Segal et al. (2025), Front Neurosci (DOI: 10.3389/fnins.2025.1526963)
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mne
import numpy as np
from scipy import signal

from src.config import EEGConfig, default_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

mne.set_log_level("WARNING")


class EEGPreprocessor:
    """
    Preprocesses raw scalp EEG EDF recordings with zero-phase IIR filtering
    and polyphase resampling. Intentionally does NOT apply per-file z-score
    normalization (which would leak future ictal variance into preictal windows).
    """

    def __init__(self, config: Optional[EEGConfig] = None):
        self.config = config or default_config

    def _standardize_and_pick_channels(self, raw: mne.io.BaseRaw) -> List[str]:
        """Align raw EDF channels to the exact 18-channel bipolar montage."""
        # Step 1: strip whitespace and dots
        raw.rename_channels(lambda s: s.strip().replace(" ", "").replace(".", ""))

        # Step 2: CHB-MIT records often contain duplicate T8-P8-0 and T8-P8-1;
        # map T8-P8-0 -> T8-P8 when T8-P8 is absent.
        if "T8-P8" not in raw.ch_names and "T8-P8-0" in raw.ch_names:
            raw.rename_channels({"T8-P8-0": "T8-P8"})

        # Step 3: pick target channels in canonical order
        available = set(raw.ch_names)
        target_chans = [ch for ch in self.config.channels if ch in available]

        if len(target_chans) < len(self.config.channels):
            missing = [ch for ch in self.config.channels if ch not in available]
            raise ValueError(
                f"EDF missing {len(missing)} required channels ({missing}); "
                f"available={sorted(available)}"
            )

        raw.pick(target_chans)
        raw.reorder_channels(target_chans)
        return target_chans

    def load_and_preprocess_edf(self, edf_path: Path) -> Tuple[np.ndarray, float, List[str]]:
        """
        Loads an EDF file, aligns the 18 bipolar channels, applies zero-phase
        IIR notch (60 Hz, Q=30) + 4th-order Butterworth bandpass (0.5-45 Hz),
        and resamples to target_sfreq (128 Hz). Returns data in microvolts (uV).
        """
        raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
        channel_names = self._standardize_and_pick_channels(raw)

        orig_sfreq = float(raw.info['sfreq'])
        # MNE reads EDF voltages in Volts -> convert to microvolts (uV)
        data = raw.get_data().astype(np.float64) * 1e6

        # 1. Zero-phase IIR notch filter at 60 Hz (Q = 30)
        if orig_sfreq > self.config.notch_freq * 2.0:
            b_notch, a_notch = signal.iirnotch(
                w0=self.config.notch_freq,
                Q=self.config.notch_q,
                fs=orig_sfreq
            )
            data = signal.filtfilt(b_notch, a_notch, data, axis=-1)

        # 2. Zero-phase 4th-order Butterworth bandpass [0.5, 45.0] Hz (SOS for stability)
        sos = signal.butter(
            N=self.config.butter_order,
            Wn=[self.config.l_freq, self.config.h_freq],
            btype='bandpass',
            fs=orig_sfreq,
            output='sos'
        )
        data = signal.sosfiltfilt(sos, data, axis=-1)

        # 3. Polyphase resampling to target_sfreq (256 Hz -> 128 Hz exact 1:2)
        target_sfreq = float(self.config.target_sfreq)
        if orig_sfreq != target_sfreq:
            ratio = orig_sfreq / target_sfreq
            if abs(ratio - round(ratio)) < 1e-6:
                data = signal.resample_poly(data, up=1, down=int(round(ratio)), axis=-1)
            else:
                from math import gcd
                up = int(round(target_sfreq))
                down = int(round(orig_sfreq))
                g = gcd(up, down)
                data = signal.resample_poly(data, up=up // g, down=down // g, axis=-1)

        return data.astype(np.float32), target_sfreq, channel_names


class SeizurePredictionDataset:
    """
    Extracts preictal and strictly separated (>= 4 h) interictal windows
    from CHB-MIT recordings for patient-specific seizure prediction.
    """

    def __init__(self, patient_id: str, raw_dir: Path, config: Optional[EEGConfig] = None):
        self.patient_id = patient_id
        self.raw_dir = raw_dir / patient_id
        self.config = config or default_config
        self.preprocessor = EEGPreprocessor(self.config)
        self.metadata = self._load_metadata()
        self._cache: Dict[str, Tuple[np.ndarray, float, List[str]]] = {}

    def _load_metadata(self) -> Dict[str, Any]:
        meta_path = self.raw_dir / f"{self.patient_id}_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata file missing for {self.patient_id} at {meta_path}")
        with open(meta_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _get_preprocessed(self, edf_filename: str) -> Optional[Tuple[np.ndarray, float, List[str]]]:
        if edf_filename in self._cache:
            return self._cache[edf_filename]
        edf_path = self.raw_dir / edf_filename
        if not edf_path.exists():
            return None
        try:
            res = self.preprocessor.load_and_preprocess_edf(edf_path)
            self._cache[edf_filename] = res
            return res
        except ValueError as e:
            logger.warning(f"Skipping {edf_filename}: {e}")
            return None

    def extract_windows_for_file(self, edf_filename: str) -> List[Dict[str, Any]]:
        """
        Extract labeled windows for a single recording.
        Labels:
            1: Preictal (strictly inside [t_onset - (SOP + SPH), t_onset - SPH])
            0: Interictal (only from files flagged `is_valid_interictal`, i.e., >= 4 h from any seizure)
        """
        rec_info = self.metadata["records"].get(edf_filename, {})
        seizures = rec_info.get("seizures", [])
        is_valid_interictal = bool(rec_info.get("is_valid_interictal", False))

        # Skip non-seizure context files that are within 4 h of a seizure
        if len(seizures) == 0 and not is_valid_interictal:
            return []

        loaded = self._get_preprocessed(edf_filename)
        if loaded is None:
            return []
        data, sfreq, channels = loaded
        n_samples = data.shape[1]
        file_timeline_start = float(rec_info.get("timeline_start_sec", 0.0))

        window_size_samples = int(round(self.config.window_length_sec * sfreq))
        sph_sec = self.config.sph_min * 60.0
        sop_sec = self.config.sop_min * 60.0
        preictal_span_sec = sop_sec + sph_sec

        windows: List[Dict[str, Any]] = []

        if len(seizures) > 0:
            step_samples = int(round(window_size_samples * (1.0 - self.config.window_overlap)))
            for s_idx, s in enumerate(seizures):
                onset_sec = float(s["start_sec"])
                seiz_timeline_onset = float(s.get("timeline_start_sec", file_timeline_start + onset_sec))
                seiz_key = f"{Path(edf_filename).stem}_s{s_idx}"

                preictal_start_sec = onset_sec - preictal_span_sec
                preictal_end_sec = onset_sec - sph_sec

                if preictal_end_sec <= 0.0:
                    logger.warning(f"  Skipping {seiz_key}: onset ({onset_sec:.0f}s) <= SPH ({sph_sec:.0f}s).")
                    continue

                # Concatenate contiguous predecessor file if preictal window crosses start of file
                if preictal_start_sec < 0.0:
                    prev_fn = rec_info.get("prev_file")
                    gap = rec_info.get("gap_from_prev_sec")
                    prev_rec = self.metadata["records"].get(prev_fn, {}) if prev_fn else {}
                    prev_has_seiz = prev_rec.get("num_seizures", 0) > 0
                    if (
                        prev_fn
                        and gap is not None
                        and 0 <= gap <= 60
                        and not prev_has_seiz
                        and (self.raw_dir / prev_fn).exists()
                    ):
                        prev_loaded = self._get_preprocessed(prev_fn)
                        if prev_loaded is not None:
                            prev_data, _, _ = prev_loaded
                            needed_sec = -preictal_start_sec
                            needed_samples = int(round(needed_sec * sfreq))
                            take_samples = min(needed_samples, prev_data.shape[1])
                            combined = np.concatenate([prev_data[:, -take_samples:], data], axis=1)
                            shift_sec = take_samples / sfreq
                            sig_start_sec = max(0.0, preictal_start_sec + shift_sec)
                            sig_end_sec = preictal_end_sec + shift_sec
                            src_data = combined
                            base_offset_sec = -shift_sec
                        else:
                            src_data = data
                            sig_start_sec = 0.0
                            sig_end_sec = preictal_end_sec
                            base_offset_sec = 0.0
                    else:
                        src_data = data
                        sig_start_sec = 0.0
                        sig_end_sec = preictal_end_sec
                        base_offset_sec = 0.0
                else:
                    src_data = data
                    sig_start_sec = preictal_start_sec
                    sig_end_sec = preictal_end_sec
                    base_offset_sec = 0.0

                start_sample = int(round(sig_start_sec * sfreq))
                end_sample = min(int(round(sig_end_sec * sfreq)), src_data.shape[1])

                seiz_wins = []
                for w_start in range(start_sample, end_sample - window_size_samples + 1, step_samples):
                    w_end = w_start + window_size_samples
                    rel_start_sec = base_offset_sec + (w_start / sfreq)
                    # Negative time from window END to seizure onset (worst-case remaining lead time)
                    time_to_onset_sec = (rel_start_sec + self.config.window_length_sec) - onset_sec
                    seiz_wins.append({
                        "data": src_data[:, w_start:w_end],
                        "label": 1,
                        "seizure_id": seiz_key,
                        "file_name": edf_filename,
                        "window_start_sec": rel_start_sec,
                        "time_to_onset_sec": time_to_onset_sec,
                        "timeline_sec": seiz_timeline_onset + (rel_start_sec - onset_sec),
                        "channels": channels,
                    })

                if len(seiz_wins) < self.config.min_preictal_windows:
                    logger.warning(
                        f"  Excluding {seiz_key}: only {len(seiz_wins)} preictal windows "
                        f"(< min_preictal_windows={self.config.min_preictal_windows})."
                    )
                else:
                    windows.extend(seiz_wins)
        else:
            # Strictly separated pure interictal recording (>= 4 h from any seizure)
            step_samples = int(round(window_size_samples * (1.0 - self.config.interictal_overlap)))
            for w_start in range(0, n_samples - window_size_samples + 1, step_samples):
                w_end = w_start + window_size_samples
                rel_start_sec = w_start / sfreq
                windows.append({
                    "data": data[:, w_start:w_end],
                    "label": 0,
                    "seizure_id": "interictal",
                    "file_name": edf_filename,
                    "window_start_sec": rel_start_sec,
                    "time_to_onset_sec": float("nan"),
                    "timeline_sec": file_timeline_start + rel_start_sec,
                    "channels": channels,
                })

        return windows

    def build_patient_dataset(self) -> Dict[str, Any]:
        """
        Build the complete patient dataset (raw filtered uV windows, no per-file z-score).
        """
        all_windows: List[Dict[str, Any]] = []
        for filename in self.metadata["records"].keys():
            local_path = self.raw_dir / filename
            if local_path.exists():
                rec = self.metadata["records"][filename]
                if rec["num_seizures"] == 0 and not rec.get("is_valid_interictal", False):
                    continue
                logger.info(f"Processing {filename} for {self.patient_id}...")
                wins = self.extract_windows_for_file(filename)
                all_windows.extend(wins)

        if not all_windows:
            raise ValueError(f"No valid windows extracted for patient {self.patient_id}")

        X = np.stack([w["data"] for w in all_windows], axis=0).astype(np.float32)
        y = np.array([w["label"] for w in all_windows], dtype=np.int64)
        seizure_ids = [w["seizure_id"] for w in all_windows]
        file_names = [w["file_name"] for w in all_windows]
        window_start_sec = np.array([w["window_start_sec"] for w in all_windows], dtype=np.float64)
        time_to_onset_sec = np.array([w["time_to_onset_sec"] for w in all_windows], dtype=np.float64)
        timeline_sec = np.array([w["timeline_sec"] for w in all_windows], dtype=np.float64)
        channel_names = all_windows[0]["channels"]

        preictal_count = int(np.sum(y == 1))
        interictal_count = int(np.sum(y == 0))
        unique_seizures = sorted(set(s for s in seizure_ids if s != "interictal"))
        interictal_hours = (interictal_count * self.config.window_length_sec) / 3600.0

        logger.info(f"Dataset built for {self.patient_id} ({len(channel_names)} channels):")
        logger.info(
            f"  Windows: {len(y)} | Preictal: {preictal_count} | "
            f"Interictal: {interictal_count} ({interictal_hours:.2f} h)"
        )
        logger.info(f"  Seizures ({len(unique_seizures)}): {unique_seizures}")

        # Release raw recording cache to keep memory bounded
        self._cache.clear()

        return {
            "X": X,
            "y": y,
            "seizure_ids": seizure_ids,
            "file_names": file_names,
            "window_start_sec": window_start_sec,
            "time_to_onset_sec": time_to_onset_sec,
            "timeline_sec": timeline_sec,
            "channel_names": channel_names,
            "patient_id": self.patient_id,
            "sfreq": float(self.config.target_sfreq),
            "interictal_hours": float(interictal_hours),
            "metadata": self.metadata,
        }
