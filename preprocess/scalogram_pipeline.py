"""CWT scalogram generation (Mumtaz and PRED+CT).

Input: filtered 256 Hz CSV files with the 19 scalp electrodes as named columns (extra columns such as A2 are ignored).
Per recording: non-overlapping 5 s segments, +/-100 uV artifact flag per segment, complex Morlet CWT
(cmor1.5-1.0, 128 log-spaced scales over 1-40 Hz), log(1 + |W|^2).
Output per recording: '<tag>.npy' (N_seg, 19, 1, 128, T) float32 and '<tag>_meta.json' (label, subject_id, artifact_mask, ...).
time_pool=1 keeps T = 1280; time_pool=4 averages every 4 time samples (T = 320), the same operation the model
applies to 1280 inputs (src/make_t320.py). PRED+CT scalograms were stored with time_pool=4.
"""

import json
import warnings
from dataclasses import dataclass, asdict
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import pywt
import torch
from tqdm import tqdm
warnings.filterwarnings('ignore')

@dataclass
class PreprocessConfig:
    sfreq: int = 256
    seg_sec: float = 5.0
    artifact_threshold: float = 100.0
    cwt_wavelet: str = 'cmor1.5-1.0'
    cwt_freq_min: float = 1.0
    cwt_freq_max: float = 40.0
    cwt_n_scales: int = 128
    time_pool: int = 1

    @property
    def seg_samples(self) -> int:
        return int(self.seg_sec * self.sfreq)
CHANNELS_19 = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T3', 'C3', 'Cz', 'C4', 'T4', 'T5', 'P3', 'Pz', 'P4', 'T6', 'O1', 'O2']

def get_cwt_scales(wavelet: str, fs: int, freq_min: float, freq_max: float, n_scales: int) -> Tuple[np.ndarray, np.ndarray]:
    center_freq = pywt.central_frequency(wavelet)
    dt = 1.0 / fs
    freqs = np.geomspace(freq_min, freq_max, num=n_scales)
    scales = center_freq / (freqs * dt)
    scales = scales[::-1].copy()
    freqs = freqs[::-1].copy()
    assert freqs[0] >= freq_max * 0.99, f'Upper frequency mismatch: {freqs[0]:.2f} vs {freq_max}'
    assert freqs[-1] <= freq_min * 1.01, f'Lower frequency mismatch: {freqs[-1]:.2f} vs {freq_min}'
    return (scales, freqs)

def load_eeg_csv(filepath: Union[str, Path], verbose: bool=False) -> pd.DataFrame:
    df = pd.read_csv(filepath, index_col=0)
    if 'time' in df.columns:
        df = df.drop(columns=['time'])
    valid_cols = [c for c in CHANNELS_19 if c in df.columns]
    missing = [c for c in CHANNELS_19 if c not in df.columns]
    if missing and verbose:
        print(f'  [Warning] Missing channels: {missing}')
    return df[valid_cols].reset_index(drop=True)

def parse_filename(filepath: Union[str, Path]) -> Dict:
    """Mumtaz 'MDD S1 EC' / 'H S1 EC';  PRED+CT 'PREDCT_D_S559_EC' / 'PREDCT_H_S507_EC'."""
    stem = Path(filepath).stem
    if stem.startswith('PREDCT_'):
        _, g, sid, cond = stem.split('_')
        return {'label': 'MDD' if g == 'D' else 'H', 'subject_id': int(sid[1:]), 'condition': cond}
    parts = stem.split()
    label = parts[0]
    subject_id = int(parts[1].replace('S', ''))
    condition = parts[2] if len(parts) > 2 else 'UNK'
    return {'label': label, 'subject_id': subject_id, 'condition': condition}

def segment_eeg(data: np.ndarray, config: PreprocessConfig) -> Tuple[List[np.ndarray], List[bool]]:
    seg_len = config.seg_samples
    n_samples = data.shape[0]
    n_segs = n_samples // seg_len
    segments: List[np.ndarray] = []
    artifact_mask: List[bool] = []
    for i in range(n_segs):
        seg = data[i * seg_len:(i + 1) * seg_len]
        is_artifact = bool((np.abs(seg) > config.artifact_threshold).any())
        segments.append(seg)
        artifact_mask.append(is_artifact)
    return (segments, artifact_mask)

def compute_cwt_scalogram(segment_1ch: np.ndarray, scales: np.ndarray, wavelet: str, fs: int) -> np.ndarray:
    coefs, _ = pywt.cwt(segment_1ch, scales, wavelet, sampling_period=1.0 / fs)
    power = np.abs(coefs) ** 2
    log_power = np.log1p(power).astype(np.float32)
    return log_power[np.newaxis, :, :]

def process_subject(filepath: Union[str, Path], config: PreprocessConfig, scales: np.ndarray, verbose: bool=True) -> Tuple[np.ndarray, Dict]:
    filepath = Path(filepath)
    meta_base = parse_filename(filepath)
    df = load_eeg_csv(filepath, verbose=verbose)
    channel_names = list(df.columns)
    n_channels = len(channel_names)
    duration_sec = len(df) / config.sfreq
    if verbose:
        print(f'  {filepath.name} | {duration_sec:.1f}s | {n_channels}ch')
    data = df.values.astype(np.float32)
    segments, artifact_mask = segment_eeg(data, config)
    n_seg = len(segments)
    n_artifact = sum(artifact_mask)
    if verbose:
        print(f'  Segments: {n_seg} | Artifact: {n_artifact} ({n_artifact / max(n_seg, 1):.1%})')
    scalograms = np.zeros((n_seg, n_channels, 1, config.cwt_n_scales, config.seg_samples), dtype=np.float32)
    for seg_idx, seg in enumerate(segments):
        for ch_idx in range(n_channels):
            scalograms[seg_idx, ch_idx] = compute_cwt_scalogram(seg[:, ch_idx], scales, config.cwt_wavelet, config.sfreq)
        if verbose:
            print(f'  CWT [{seg_idx + 1:3d}/{n_seg}]', end='\r')
    if verbose:
        print(f'  CWT complete: shape={scalograms.shape}                    ')
    metadata = {**meta_base, 'n_seg': n_seg, 'n_artifact': n_artifact, 'artifact_mask': artifact_mask, 'duration_sec': duration_sec, 'n_channels': n_channels, 'channel_names': channel_names}
    if config.time_pool > 1:
        n, c, _, f, t = scalograms.shape
        scalograms = np.concatenate([
            torch.nn.functional.avg_pool2d(torch.from_numpy(scalograms[i:i + 8]).view(-1, 1, f, t), (1, config.time_pool))
            .view(-1, c, 1, f, t // config.time_pool).numpy() for i in range(0, n, 8)])
        metadata['time_pooled'] = config.time_pool
    return (scalograms, metadata)

def _process_subject_worker(args: Tuple) -> Dict:
    fp, config, scales, output_dir = args
    fp = Path(fp)
    output_dir = Path(output_dir)
    meta_base = parse_filename(fp)
    tag = fp.stem if fp.stem.startswith('PREDCT_') else f"{meta_base['label']}_S{meta_base['subject_id']}_{meta_base['condition']}"
    try:
        scalograms, metadata = process_subject(fp, config, scales, verbose=False)
        npy_path = output_dir / f'{tag}.npy'
        meta_path = output_dir / f'{tag}_meta.json'
        np.save(npy_path, scalograms)
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        return {'filename': fp.name, 'tag': tag, **meta_base, 'n_seg': metadata['n_seg'], 'n_artifact': metadata['n_artifact'], 'artifact_ratio': metadata['n_artifact'] / max(metadata['n_seg'], 1), 'duration_sec': metadata['duration_sec'], 'npy_path': str(npy_path), 'status': 'ok'}
    except Exception as e:
        return {'filename': fp.name, 'tag': tag, **meta_base, 'status': f'error: {e}'}

def batch_process(data_dir: Union[str, Path], output_dir: Union[str, Path], config: Optional[PreprocessConfig]=None, file_pattern: str='*EC.csv', n_workers: Optional[int]=None, verbose: bool=True) -> pd.DataFrame:
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if config is None:
        config = PreprocessConfig()
    if n_workers is None:
        n_workers = cpu_count()
    scales, freqs = get_cwt_scales(config.cwt_wavelet, config.sfreq, config.cwt_freq_min, config.cwt_freq_max, config.cwt_n_scales)
    if verbose:
        print(f'CWT scales : {len(scales)} | freqs [{freqs[-1]:.1f} ~ {freqs[0]:.1f}] Hz')
        print(f'Workers    : {n_workers}')
        print(f"Config file: {output_dir / 'config.json'}")
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(asdict(config), f, indent=2)
    files = sorted(data_dir.glob(file_pattern))
    if not files:
        print(f'[Warning] No files found: {data_dir}/{file_pattern}')
        return pd.DataFrame()
    worker_args = [(str(fp), config, scales, str(output_dir)) for fp in files]
    if n_workers == 1:
        records = [_process_subject_worker(args) for args in tqdm(worker_args, desc='Processing', disable=not verbose)]
    else:
        with Pool(processes=n_workers) as pool:
            records = list(tqdm(pool.imap(_process_subject_worker, worker_args), total=len(files), desc=f'Processing (workers={n_workers})', disable=not verbose))
    summary_df = pd.DataFrame(records)
    summary_df.to_csv(output_dir / 'batch_summary.csv', index=False)
    if verbose:
        ok = summary_df[summary_df['status'] == 'ok']
        print(f"\n{'=' * 50}")
        print(f'Batch complete: {len(ok)}/{len(records)} succeeded')
        if len(ok) > 0:
            print(f"Mean number of segments  : {ok['n_seg'].mean():.1f}")
            print(f"Mean artifact ratio : {ok['artifact_ratio'].mean():.1%}")
        print(f'Output directory: {output_dir}')
    return summary_df

def verify_output(output_dir: Union[str, Path], n_samples: int=3) -> None:
    output_dir = Path(output_dir)
    npy_files = sorted(output_dir.glob('*.npy'))[:n_samples]
    if not npy_files:
        print('[verify] .npy No .npy files found')
        return
    print(f'[verify] {len(npy_files)} files checked')
    for fp in npy_files:
        arr = np.load(fp, mmap_mode='r')
        print(f'  {fp.name:<35} shape={arr.shape}  dtype={arr.dtype}  min={arr.min():.4f}  max={arr.max():.4f}')
        assert arr.ndim == 5, f'Unexpected ndim: {arr.ndim}'
        assert arr.shape[1] == 19, f'Unexpected channel count: {arr.shape[1]}'
        assert arr.shape[2] == 1, f'Unexpected singleton channel dim: {arr.shape[2]}'
        assert arr.dtype == np.float32, f'Unexpected dtype: {arr.dtype}'
    print('[verify] All shape/dtype checks passed')
if __name__ == '__main__':
    import sys
    config = PreprocessConfig()
    scales, freqs = get_cwt_scales(config.cwt_wavelet, config.sfreq, config.cwt_freq_min, config.cwt_freq_max, config.cwt_n_scales)
    print('=== PreprocessConfig ===')
    print(f'  segment    : {config.seg_sec}s x {config.sfreq}Hz = {config.seg_samples} samples')
    print(f'  CWT wavelet: {config.cwt_wavelet}')
    print(f'  CWT scales : {len(scales)} | freqs [{freqs[-1]:.2f} ~ {freqs[0]:.2f}] Hz')
    print(f'  output shape per subject: (N_seg, 19, 1, {config.cwt_n_scales}, {config.seg_samples})')
    print(f'  Single segment size: 19 x 1 x {config.cwt_n_scales} x {config.seg_samples} x 4B = {19 * config.cwt_n_scales * config.seg_samples * 4 / 1000000.0:.1f} MB')
