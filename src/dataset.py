"""Scalogram dataset, augmentation and subject-level cross-validation splits."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Literal, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class EEGAugConfig:
    """Scalogram augmentation settings. Input (19 channels, 1, 128 scales, T time steps).

    Each augmentation is applied independently with probability p_* (0 disables it).
      time mask     : time_mask_num spans of up to time_mask_max_ratio * T steps set to 0
      frequency mask: freq_mask_num bands of up to freq_mask_max_ratio * 128 scales set to 0
      channel drop  : channel_drop_num whole channels set to 0
      Gaussian noise: N(0, gaussian_std^2) added (applied after z-scoring)
    The values below are the ones used in the augmentation sweep (p = 0.5 when enabled).
    """
    # Time Masking
    p_time_mask         : float = 0.5
    time_mask_max_ratio : float = 0.15
    time_mask_num       : int   = 1

    # Frequency Masking
    p_freq_mask         : float = 0.5
    freq_mask_max_ratio : float = 0.15
    freq_mask_num       : int   = 1

    # Channel Dropout
    p_channel_drop      : float = 0.5
    channel_drop_num    : int   = 2

    # Gaussian Noise
    p_gaussian          : float = 0.5
    gaussian_std        : float = 0.05

    def summary(self) -> str:
        lines = ["EEGAugConfig:"]
        lines.append(f"  TimeMask    p={self.p_time_mask:.2f}  "
                     f"max_ratio={self.time_mask_max_ratio:.2f}  n={self.time_mask_num}")
        lines.append(f"  FreqMask    p={self.p_freq_mask:.2f}  "
                     f"max_ratio={self.freq_mask_max_ratio:.2f}  n={self.freq_mask_num}")
        lines.append(f"  ChanDrop    p={self.p_channel_drop:.2f}  "
                     f"n_drop={self.channel_drop_num}")
        lines.append(f"  GaussNoise  p={self.p_gaussian:.2f}  "
                     f"std={self.gaussian_std:.4f}")
        return "\n".join(lines)


class EEGAugment:
    """Callable applying an EEGAugConfig to one (19, 1, 128, T) float32 tensor (training loader only)."""

    def __init__(self, cfg: EEGAugConfig):
        self.cfg = cfg

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # work on a copy (never modify the cached array)
        x = x.clone()

        C, _, F, T = x.shape  # 19, 1, 128, T

        # ── 1. Time Masking ──────────────────────────────────────────────
        if self.cfg.p_time_mask > 0 and random.random() < self.cfg.p_time_mask:
            max_t = max(1, int(T * self.cfg.time_mask_max_ratio))
            for _ in range(self.cfg.time_mask_num):
                t = random.randint(1, max_t)
                t0 = random.randint(0, T - t)
                x[:, :, :, t0:t0 + t] = 0.0

        # ── 2. Frequency Masking ─────────────────────────────────────────
        if self.cfg.p_freq_mask > 0 and random.random() < self.cfg.p_freq_mask:
            max_f = max(1, int(F * self.cfg.freq_mask_max_ratio))
            for _ in range(self.cfg.freq_mask_num):
                f = random.randint(1, max_f)
                f0 = random.randint(0, F - f)
                x[:, :, f0:f0 + f, :] = 0.0

        # ── 3. Channel Dropout ───────────────────────────────────────────
        if self.cfg.p_channel_drop > 0 and random.random() < self.cfg.p_channel_drop:
            n_drop = min(self.cfg.channel_drop_num, C - 1)  # keep at least one channel
            drop_chs = random.sample(range(C), n_drop)
            for ch in drop_chs:
                x[ch] = 0.0

        # ── 4. Gaussian Noise ────────────────────────────────────────────
        if self.cfg.p_gaussian > 0 and random.random() < self.cfg.p_gaussian:
            x = x + torch.randn_like(x) * self.cfg.gaussian_std

        return x

    def __repr__(self) -> str:
        return self.cfg.summary()


@dataclass
class SubjectRecord:
    """One participant: .npy of shape (N_seg, 19, 1, 128, T), label (0 HC, 1 MDD), subject id,
    group key ('H_12', 'MDD_3'), number of segments and artifact mask (True = segment flagged as artifact)."""
    npy_path      : Path
    label         : int           # 0: HC, 1: MDD
    subject_id    : int
    group_key     : str
    n_seg         : int
    artifact_mask : np.ndarray    # (N_seg,) bool


def load_subject_records(
    output_dir: str | Path,
    verbose: bool = True,
) -> List[SubjectRecord]:
    """Scan output_dir for {name}.npy + {name}_meta.json (written by preprocess/run_scalogram.py).
    Returns records sorted by (label, subject_id): HC first, then MDD."""
    output_dir = Path(output_dir)
    npy_files  = sorted(output_dir.glob("*.npy"))

    if not npy_files:
        raise FileNotFoundError(f"No .npy files found in {output_dir}")

    records: List[SubjectRecord] = []

    for npy_path in npy_files:
        meta_path = npy_path.with_name(npy_path.stem + "_meta.json")
        if not meta_path.exists():
            if verbose:
                print(f"  [Skip] meta not found: {meta_path.name}")
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        label      = 1 if meta["label"] == "MDD" else 0
        label_str  = "MDD" if label == 1 else "H"
        subject_id = int(meta["subject_id"])
        n_seg      = int(meta["n_seg"])
        artifact_mask = np.array(meta["artifact_mask"], dtype=bool)  # (N_seg,)

        records.append(SubjectRecord(
            npy_path      = npy_path,
            label         = label,
            subject_id    = subject_id,
            group_key     = f"{label_str}_{subject_id}",
            n_seg         = n_seg,
            artifact_mask = artifact_mask,
        ))

    records.sort(key=lambda r: (r.label, r.subject_id))

    if verbose:
        n_mdd = sum(r.label == 1 for r in records)
        n_hc  = sum(r.label == 0 for r in records)
        total_seg = sum(r.n_seg for r in records)
        total_art = sum(r.artifact_mask.sum() for r in records)
        print(f"Loaded {len(records)} subjects "
              f"(MDD={n_mdd}, HC={n_hc}) | "
              f"total segments={total_seg} | "
              f"artifact={total_art} ({total_art/max(total_seg,1):.1%})")

    return records


class ScalogramDataset(Dataset):
    """Segment-level dataset over memory-mapped scalograms.

    artifact='remove' drops segments flagged in the artifact mask (used throughout the paper).
    Items: (x (19, 1, 128, T) float32, label 0/1, group_key). `_index` lists (path, seg_idx, label, group_key)
    in item order. Arrays preloaded with preload() are served from RAM (same values as the mmap).
    """

    def __init__(
        self,
        records  : List[SubjectRecord],
        artifact : Literal["remove", "keep"] = "remove",
        transform: Optional[Callable] = None,
    ):
        self.transform  = transform
        self._mmap_cache: dict[str, np.ndarray] = {}

        # flat index of (npy_path, seg_idx, label, group_key)
        self._index: List[Tuple[Path, int, int, str]] = []

        for rec in records:
            for seg_idx in range(rec.n_seg):
                if artifact == "remove" and rec.artifact_mask[seg_idx]:
                    continue
                self._index.append((rec.npy_path, seg_idx, rec.label, rec.group_key))

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int, str]:
        path, seg_idx, label, group_key = self._index[i]
        key = str(path)

        if key in _RAM:                       # --in_memory
            self._mmap_cache[key] = _RAM[key]
        elif key not in self._mmap_cache:
            self._mmap_cache[key] = np.load(path, mmap_mode="r")

        x = torch.from_numpy(
            self._mmap_cache[key][seg_idx].copy()  # (19, 1, 128, T)
        )

        if self.transform is not None:
            x = self.transform(x)

        return x, label, group_key

    @property
    def subject_ids(self) -> np.ndarray:
        """group_key of every item."""
        return np.array([group_key for _, _, _, group_key in self._index])

    @property
    def labels(self) -> np.ndarray:
        """label of every item."""
        return np.array([label for _, _, label, _ in self._index])

    def __repr__(self) -> str:
        n_mdd = int((self.labels == 1).sum())
        n_hc  = int((self.labels == 0).sum())
        aug   = "aug=ON" if self.transform is not None else "aug=OFF"
        return (f"ScalogramDataset(n={len(self)}, "
                f"MDD={n_mdd}, HC={n_hc}, {aug})")


# path -> whole array. Filled by preload() in the main process; DataLoader workers forked afterwards
# share it copy-on-write.
_RAM: dict = {}


def preload(records: List[SubjectRecord]) -> float:
    """Load every record into RAM. Returns the cache size in GB."""
    for r in records:
        if str(r.npy_path) not in _RAM:
            _RAM[str(r.npy_path)] = np.load(r.npy_path)
    return sum(a.nbytes for a in _RAM.values()) / 1e9


def subject_moments(records: List[SubjectRecord], cache_file: str | Path,
                    artifact: str = "remove") -> dict:
    """Per-subject (sum, sum of squares, count, min, max) in float64, cached in a json file (--fast_norm).

    Keyed by group_key; only segments kept by the artifact rule are included.
    Fold statistics = sum over the training subjects (training_utils.stats_from_moments).
    """
    cache_file = Path(cache_file)
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    changed = False
    for r in records:
        k = f"{r.group_key}|{r.npy_path}|{artifact}"
        if k in cache:
            continue
        a = np.load(r.npy_path, mmap_mode="r")
        s = sq = 0.0; n = 0; mn = float("inf"); mx = float("-inf")
        for i in range(r.n_seg):
            if artifact == "remove" and r.artifact_mask[i]:
                continue
            x = np.asarray(a[i], dtype=np.float64)
            s += float(x.sum()); sq += float((x * x).sum()); n += x.size
            mn = min(mn, float(x.min())); mx = max(mx, float(x.max()))
        cache[k] = dict(sum=s, sumsq=sq, n=n, min=mn, max=mx)
        changed = True
    if changed:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=1))
    return {r.group_key: cache[f"{r.group_key}|{r.npy_path}|{artifact}"] for r in records}


def build_losocv_splits(
    records  : List[SubjectRecord],
    artifact : Literal["remove", "keep"] = "remove",
    transform: Optional[Callable] = None,
) -> List[Tuple[ScalogramDataset, ScalogramDataset]]:
    """Leave-one-subject-out splits: [(train_ds, test_ds)], one per record, in record order.
    (Augmentation is applied in train.py after z-scoring, so transform is left None there.)"""
    splits = []
    for i, test_rec in enumerate(records):
        train_records = [r for j, r in enumerate(records) if j != i]
        test_records  = [test_rec]

        train_ds = ScalogramDataset(train_records, artifact=artifact, transform=transform)
        test_ds  = ScalogramDataset(test_records,  artifact=artifact, transform=transform)
        splits.append((train_ds, test_ds))

    return splits
