"""Raw-EEG input shared by all baselines: filtered 256 Hz CSV -> 5 s segments (19, 1280) in EEGPT channel order.

The artifact mask (any |x| > 100 uV in a 5 s segment) is recomputed from the CSV and checked against the scalogram
metadata, so the baselines use exactly the segments of the scalogram models.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get('DATA_DIR', REPO / 'data'))
THIRD_PARTY = Path(__file__).resolve().parent / 'third_party'
sys.path.insert(0, str(REPO / 'preprocess'))
from scalogram_pipeline import load_eeg_csv, parse_filename  # noqa: E402

N_CH, N_T = 19, 1280          # 5 s @ 256 Hz
SEG_SAMPLES = 1280
ARTIFACT_THRESHOLD = 100.0     # uV
EEGPT_CHANNEL_NAMES = [
    "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8",
    "T7", "C3", "CZ", "C4", "T8",
    "P7", "P3", "PZ", "P4", "P8", "O1", "O2",
]
CSV_TO_EEGPT = {
    "Fp1": "FP1", "Fp2": "FP2", "F7": "F7", "F3": "F3", "Fz": "FZ",
    "F4": "F4", "F8": "F8", "T3": "T7", "C3": "C3", "Cz": "CZ",
    "C4": "C4", "T4": "T8", "T5": "P7", "P3": "P3", "Pz": "PZ",
    "P4": "P4", "T6": "P8", "O1": "O1", "O2": "O2",
}


@dataclass
class RawSubjectRecord:
    csv_path: Path
    label: int
    subject_id: int
    group_key: str
    artifact_mask: np.ndarray
    n_seg: int


def dataframe_to_eegpt_order(df: pd.DataFrame) -> np.ndarray:
    """(n_samples, 19) float32 in EEGPT channel order."""
    out = np.zeros((len(df), len(EEGPT_CHANNEL_NAMES)), dtype=np.float32)
    for col in df.columns:
        if col not in CSV_TO_EEGPT:
            continue
        out[:, EEGPT_CHANNEL_NAMES.index(CSV_TO_EEGPT[col])] = df[col].to_numpy(dtype=np.float32)
    return out


def segment_waveform(data: np.ndarray) -> Tuple[List[np.ndarray], List[bool]]:
    """data: (n_samples, 19) -> segments (19, 1280) and artifact flags."""
    segments, masks = [], []
    for i in range(data.shape[0] // SEG_SAMPLES):
        seg = data[i * SEG_SAMPLES:(i + 1) * SEG_SAMPLES].T
        masks.append(bool((np.abs(seg) > ARTIFACT_THRESHOLD).any()))
        segments.append(seg[:, :N_T].astype(np.float32))
    return segments, masks


def load_raw_records(csv_dir, meta_dir, condition: str = "EC") -> List[RawSubjectRecord]:
    """Mumtaz CSVs with their scalogram metadata, sorted like the scalogram dataset: (label, subject_id)."""
    records = []
    for csv_path in sorted(Path(csv_dir).glob("*.csv")):
        info = parse_filename(csv_path)
        if info.get("condition", "EC") != condition:
            continue
        meta_path = Path(meta_dir) / f"{info['label']}_S{info['subject_id']}_{info.get('condition', 'EC')}_meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        label = 1 if meta["label"] == "MDD" else 0
        sid = int(meta["subject_id"])
        mask = np.array(meta["artifact_mask"], dtype=bool)
        records.append(RawSubjectRecord(csv_path=csv_path, label=label, subject_id=sid,
                                        group_key=f"{'MDD' if label else 'H'}_{sid}", artifact_mask=mask,
                                        n_seg=int(meta.get("n_seg", len(mask)))))
    records.sort(key=lambda r: (r.label, r.subject_id))
    return records


def compute_channel_stats(dataset, max_samples: int = 5000) -> Tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over the segments of `dataset` (training subjects only).
    Above max_samples segments a random subset is used (the harness asserts this never happens)."""
    n_ch = len(EEGPT_CHANNEL_NAMES)
    s = np.zeros(n_ch, dtype=np.float64)
    s2 = np.zeros(n_ch, dtype=np.float64)
    count = 0
    n = min(len(dataset), max_samples)
    indices = np.random.permutation(len(dataset))[:n] if len(dataset) > n else np.arange(len(dataset))
    for i in indices:
        arr = dataset[i][0].numpy()
        s += arr.mean(axis=1)
        s2 += (arr ** 2).mean(axis=1)
        count += 1
    mean = (s / max(count, 1)).astype(np.float32)
    var = s2 / max(count, 1) - mean.astype(np.float64) ** 2
    std = np.sqrt(np.maximum(var, 1e-12)).astype(np.float32)
    return mean, std
