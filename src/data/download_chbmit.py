"""
CHB-MIT Scalp EEG Dataset Downloader and Timeline-Aware Metadata Parser.
PhysioNet: https://physionet.org/content/chbmit/1.0.0/
DOI: 10.13026/C2K01R  |  License: Open Data Commons Attribution License v1.0 (ODC-By v1.0)

Features:
- Downloads and parses PhysioNet SUBJECT-INFO (real patient gender and age).
- Builds a continuous patient timeline (supporting >=24:00:00 timestamps and day rollovers).
- Computes exact distance to preceding and subsequent seizures for every EDF file.
- Strictly flags `is_valid_interictal` only when >= 4 h from every seizure.
- Downloads ALL seizure files, contiguous predecessor files when onset < (SOP+SPH),
  and interictal recordings distributed across the full timeline.
"""

import json
import logging
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from src.config import RAW_DATA_DIR, default_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Fast AWS S3 open-data mirror with PhysioNet fallback
PHYSIONET_BASE_URL = "https://physionet-open.s3.amazonaws.com/chbmit/1.0.0/"
PHYSIONET_FALLBACK_URL = "https://physionet.org/files/chbmit/1.0.0/"


class DownloadProgressBar(tqdm):
    """Custom progress bar hook for urllib download."""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def download_file(url: str, output_path: Path, force: bool = False) -> bool:
    """Download a file from PhysioNet with progress bar and atomic rename."""
    if output_path.exists() and output_path.stat().st_size > 0 and not force:
        logger.info(f"File already exists: {output_path.name}")
        return True

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    for candidate_url in [url, url.replace(PHYSIONET_BASE_URL, PHYSIONET_FALLBACK_URL)]:
        try:
            logger.info(f"Downloading {candidate_url} -> {output_path.name}")
            with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path.name) as t:
                urllib.request.urlretrieve(candidate_url, filename=temp_path, reporthook=t.update_to)
            temp_path.replace(output_path)
            return True
        except Exception as e:
            if temp_path.exists():
                temp_path.unlink()
            logger.warning(f"Attempt failed for {candidate_url}: {e}")

    logger.error(f"Could not download {output_path.name} from any mirror.")
    return False


def _parse_hhmmss_to_sec(time_str: Optional[str]) -> Optional[int]:
    """Parse HH:MM:SS (supporting hours >= 24, as used in CHB-MIT summaries)."""
    if not time_str:
        return None
    m = re.match(r"\s*(\d+):(\d+):(\d+)\s*", time_str)
    if not m:
        return None
    h, mm, s = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return h * 3600 + mm * 60 + s


def parse_subject_info(subject_info_path: Path) -> Dict[str, Dict[str, Any]]:
    """Parse CHB-MIT SUBJECT-INFO table into {patient_id: {'gender': str, 'age_years': float}}."""
    info: Dict[str, Dict[str, Any]] = {}
    if not subject_info_path.exists():
        return info

    with open(subject_info_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3 and parts[0].startswith("chb"):
                pid = parts[0].strip()
                gender = parts[1].strip()
                try:
                    age = float(parts[2].strip())
                except ValueError:
                    age = None
                info[pid] = {"gender": gender, "age_years": age}
    return info


def parse_summary_file(
    summary_path: Path,
    lead_hours: float = 4.0,
    lag_hours: float = 4.0,
    subject_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Parse a CHB-MIT summary text file and compute continuous timeline timestamps
    plus exact distances from every recording to the nearest seizure.
    """
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    with open(summary_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    freq_match = re.search(r"Data Sampling Rate:\s*(\d+)\s*Hz", content)
    sampling_rate = int(freq_match.group(1)) if freq_match else 256

    file_blocks = re.split(r"File Name:\s*", content)
    ordered_records: List[Dict[str, Any]] = []

    day_offset = 0
    prev_end_abs: Optional[int] = None

    for block in file_blocks[1:]:
        lines = block.strip().split("\n")
        filename = lines[0].strip()

        start_match = re.search(r"File Start Time:\s*([^\n]+)", block)
        end_match = re.search(r"File End Time:\s*([^\n]+)", block)
        seizure_num_match = re.search(r"Number of Seizures in File:\s*(\d+)", block)

        start_str = start_match.group(1).strip() if start_match else None
        end_str = end_match.group(1).strip() if end_match else None
        num_seizures = int(seizure_num_match.group(1)) if seizure_num_match else 0

        start_tod = _parse_hhmmss_to_sec(start_str)
        end_tod = _parse_hhmmss_to_sec(end_str)

        if start_tod is not None and end_tod is not None:
            start_abs = start_tod + day_offset
            # Handle midnight rollover across consecutive files
            if prev_end_abs is not None and start_abs < prev_end_abs - 3600:
                day_offset += 86400
                start_abs = start_tod + day_offset
            end_abs = end_tod + day_offset
            if end_abs < start_abs:
                end_abs += 86400
            duration_sec = end_abs - start_abs
            prev_end_abs = end_abs
        else:
            start_abs = prev_end_abs if prev_end_abs is not None else 0
            duration_sec = 3600
            end_abs = start_abs + duration_sec
            prev_end_abs = end_abs

        seizures = []
        if num_seizures > 0:
            start_times = re.findall(r"Seizure\s*(?:\d+)?\s*Start Time:\s*(\d+)\s*seconds", block)
            end_times = re.findall(r"Seizure\s*(?:\d+)?\s*End Time:\s*(\d+)\s*seconds", block)
            for s_start, s_end in zip(start_times, end_times):
                s_s, s_e = int(s_start), int(s_end)
                seizures.append({
                    "start_sec": s_s,
                    "end_sec": s_e,
                    "duration_sec": s_e - s_s,
                    "timeline_start_sec": start_abs + s_s,
                    "timeline_end_sec": start_abs + s_e,
                })

        ordered_records.append({
            "file_name": filename,
            "start_time": start_str,
            "end_time": end_str,
            "timeline_start_sec": int(start_abs),
            "timeline_end_sec": int(end_abs),
            "duration_sec": int(duration_sec),
            "num_seizures": num_seizures,
            "seizures": seizures,
            "prev_file": ordered_records[-1]["file_name"] if ordered_records else None,
            "gap_from_prev_sec": (
                int(start_abs - ordered_records[-1]["timeline_end_sec"])
                if ordered_records else None
            ),
        })

    # Gather all seizure timeline intervals across the patient
    all_seizures = []
    for rec in ordered_records:
        for sz in rec["seizures"]:
            all_seizures.append((sz["timeline_start_sec"], sz["timeline_end_sec"]))

    # Compute exact distance to preceding and following seizures
    records: Dict[str, Any] = {}
    for rec in ordered_records:
        f_start = rec["timeline_start_sec"]
        f_end = rec["timeline_end_sec"]

        if rec["num_seizures"] > 0:
            dist_prev_h = 0.0
            dist_next_h = 0.0
            min_dist_h = 0.0
            is_valid_interictal = False
        elif not all_seizures:
            dist_prev_h = float("inf")
            dist_next_h = float("inf")
            min_dist_h = float("inf")
            is_valid_interictal = True
        else:
            prev_dists = [f_start - sz_e for (_, sz_e) in all_seizures if sz_e <= f_start]
            next_dists = [sz_s - f_end for (sz_s, _) in all_seizures if sz_s >= f_end]
            overlapping = any(not (sz_e <= f_start or sz_s >= f_end) for (sz_s, sz_e) in all_seizures)

            if overlapping:
                dist_prev_h = 0.0
                dist_next_h = 0.0
            else:
                dist_prev_h = (min(prev_dists) / 3600.0) if prev_dists else float("inf")
                dist_next_h = (min(next_dists) / 3600.0) if next_dists else float("inf")

            min_dist_h = min(dist_prev_h, dist_next_h)
            is_valid_interictal = (dist_prev_h >= lag_hours) and (dist_next_h >= lead_hours)

        rec["dist_from_prev_seizure_hours"] = None if np.isinf(dist_prev_h) else round(dist_prev_h, 3)
        rec["dist_to_next_seizure_hours"] = None if np.isinf(dist_next_h) else round(dist_next_h, 3)
        rec["min_dist_to_seizure_hours"] = None if np.isinf(min_dist_h) else round(min_dist_h, 3)
        rec["is_valid_interictal"] = bool(is_valid_interictal)
        records[rec["file_name"]] = rec

    meta: Dict[str, Any] = {
        "sampling_rate": sampling_rate,
        "dataset_doi": "10.13026/C2K01R",
        "license": "ODC-By v1.0",
        "interictal_lead_hours": lead_hours,
        "interictal_lag_hours": lag_hours,
        "subject_info": subject_info or {},
        "total_records": len(records),
        "total_seizures": len(all_seizures),
        "valid_interictal_records": sum(1 for r in records.values() if r["is_valid_interictal"]),
        "valid_interictal_hours": round(
            sum(r["duration_sec"] for r in records.values() if r["is_valid_interictal"]) / 3600.0, 2
        ),
        "records": records,
    }
    return meta


def download_patient_data(
    patient_id: str,
    output_dir: Optional[Path] = None,
    seizure_files_only: bool = True,
    interictal_hours_needed: float = 6.0,
    config=None,
) -> Dict[str, Any]:
    """
    Download patient metadata, SUBJECT-INFO, ALL seizure EDF files,
    contiguous predecessor files when a seizure occurs early in a recording,
    and strictly separated (>= 4 h) interictal files evenly spread over time.
    """
    cfg = config or default_config
    if output_dir is None:
        output_dir = RAW_DATA_DIR / patient_id
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch shared SUBJECT-INFO once
    subj_info_path = RAW_DATA_DIR / "SUBJECT-INFO"
    download_file(f"{PHYSIONET_BASE_URL}SUBJECT-INFO", subj_info_path)
    all_subj_info = parse_subject_info(subj_info_path)
    patient_info = all_subj_info.get(patient_id, {})

    # 2. Download & parse patient summary
    summary_filename = f"{patient_id}-summary.txt"
    summary_url = f"{PHYSIONET_BASE_URL}{patient_id}/{summary_filename}"
    summary_path = output_dir / summary_filename
    if not download_file(summary_url, summary_path):
        raise RuntimeError(f"Could not retrieve summary for {patient_id}")

    metadata = parse_summary_file(
        summary_path,
        lead_hours=cfg.interictal_lead_hours,
        lag_hours=cfg.interictal_lag_hours,
        subject_info=patient_info,
    )
    records = metadata["records"]

    # 3. Determine required files
    preictal_needed_sec = (cfg.sop_min + cfg.sph_min) * 60.0
    seizure_files = [fn for fn, r in records.items() if r["num_seizures"] > 0]
    context_files: List[str] = []

    for fn in seizure_files:
        rec = records[fn]
        earliest_onset = min(s["start_sec"] for s in rec["seizures"])
        prev_fn = rec.get("prev_file")
        gap = rec.get("gap_from_prev_sec")
        if (
            earliest_onset < preictal_needed_sec
            and prev_fn is not None
            and gap is not None
            and 0 <= gap <= 60
            and prev_fn not in seizure_files
            and prev_fn not in context_files
        ):
            context_files.append(prev_fn)

    valid_interictal_files = [fn for fn, r in records.items() if r["is_valid_interictal"]]

    if seizure_files_only:
        # Spread selection evenly across all valid interictal recordings
        selected_interictal: List[str] = []
        if valid_interictal_files:
            avg_dur_h = float(np.mean([records[fn]["duration_sec"] for fn in valid_interictal_files])) / 3600.0
            n_needed = max(3, int(np.ceil(interictal_hours_needed / max(avg_dur_h, 0.25))))
            n_needed = min(n_needed, len(valid_interictal_files))
            idxs = np.linspace(0, len(valid_interictal_files) - 1, num=n_needed, dtype=int)
            seen = set()
            for idx in idxs:
                cand = valid_interictal_files[int(idx)]
                if cand not in seen:
                    selected_interictal.append(cand)
                    seen.add(cand)
        files_to_download = list(dict.fromkeys(seizure_files + context_files + selected_interictal))
    else:
        selected_interictal = valid_interictal_files
        files_to_download = list(records.keys())

    metadata["selected_seizure_files"] = seizure_files
    metadata["selected_context_files"] = context_files
    metadata["selected_interictal_files"] = selected_interictal

    json_path = output_dir / f"{patient_id}_metadata.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        f"Patient {patient_id} ({patient_info.get('gender', '?')}, {patient_info.get('age_years', '?')} y): "
        f"{metadata['total_seizures']} seizures in {len(seizure_files)} files | "
        f"{len(context_files)} context files | "
        f"{len(selected_interictal)}/{len(valid_interictal_files)} valid >=4h interictal files "
        f"(available: {metadata['valid_interictal_hours']:.1f} h)."
    )

    # 4. Download EDF files
    for filename in files_to_download:
        edf_url = f"{PHYSIONET_BASE_URL}{patient_id}/{filename}"
        edf_path = output_dir / filename
        download_file(edf_url, edf_path)

    return metadata


if __name__ == "__main__":
    default_config.ensure_directories()
    for pid in default_config.target_patients:
        download_patient_data(pid, seizure_files_only=True, interictal_hours_needed=default_config.interictal_hours_target)
