"""Build (and verify) the T=320 copy of the Mumtaz scalograms: F.avg_pool2d(x, (1, 4)) over time.

Storing the pooled tensors is equivalent to an AvgPool(1x4) as the model's first operation.

  python src/make_t320.py build  [--src DIR] [--dst DIR] [--procs 8]
  python src/make_t320.py verify [--src DIR] [--dst DIR] [--n 30] [--device cuda]
The T=1280 source is opened read-only (mmap).
"""
import argparse, json, os, random, shutil, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DATA_DIR = Path(os.environ.get('DATA_DIR', Path(__file__).resolve().parents[1] / 'data'))
SRC = DATA_DIR / 'mumtaz' / 'scalograms'
DST = DATA_DIR / 'mumtaz' / 'scalograms_t320'


def pool(a: np.ndarray, device='cpu') -> np.ndarray:
    """(N,19,1,128,1280) -> (N,19,1,128,320)."""
    N, C, _, Fr, T = a.shape
    x = torch.from_numpy(np.ascontiguousarray(a)).to(device).view(N * C, 1, Fr, T)
    return F.avg_pool2d(x, (1, 4)).view(N, C, 1, Fr, T // 4).cpu().numpy()


def _one(args):
    npy, dst = args
    out = dst / npy.name
    if out.exists():
        return npy.name, 'skip'
    a = np.load(npy, mmap_mode='r')
    assert a.shape[1:] == (19, 1, 128, 1280) and a.dtype == np.float32, a.shape
    torch.set_num_threads(4)
    p = np.concatenate([pool(a[i:i + 8]) for i in range(0, len(a), 8)])
    tmp = out.with_suffix('.tmp.npy')
    np.save(tmp, p)
    tmp.rename(out)
    meta = json.loads((npy.with_name(npy.stem + '_meta.json')).read_text())
    meta['time_pooled'] = 4
    (dst / (npy.stem + '_meta.json')).write_text(json.dumps(meta))
    return npy.name, str(p.shape)


def build(src: Path, dst: Path, procs: int):
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / 'config.json').read_text())
    cfg['time_pooled'] = 4
    cfg['source_dir'] = str(src)
    (dst / 'config.json').write_text(json.dumps(cfg, indent=2))
    shutil.copy2(src / 'batch_summary.csv', dst / 'batch_summary_t1280.csv')
    files = sorted(src.glob('*.npy'))
    with Pool(procs) as pl:
        for name, s in pl.imap_unordered(_one, [(f, dst) for f in files]):
            print(name, s, flush=True)
    print('n_npy', len(list(dst.glob('*.npy'))), 'n_meta', len(list(dst.glob('*_meta.json'))))


def verify(src: Path, dst: Path, n: int, device: str, seed=42):
    rng = random.Random(seed)
    files = sorted(src.glob('*.npy'))
    assert len(files) == len(list(dst.glob('*.npy'))), 'file count mismatch'
    worst_cpu = worst_dev = 0.0
    for f in files:   # shape and metadata of every file
        a, b = np.load(f, mmap_mode='r'), np.load(dst / f.name, mmap_mode='r')
        assert b.shape == a.shape[:4] + (320,) and b.dtype == np.float32, (f.name, b.shape)
        m0 = json.loads(f.with_name(f.stem + '_meta.json').read_text())
        m1 = json.loads((dst / (f.stem + '_meta.json')).read_text())
        assert m1.pop('time_pooled') == 4 and m1 == m0, f.name
    rows = []
    for _ in range(n):   # values of random subjects/segments
        f = rng.choice(files)
        a, b = np.load(f, mmap_mode='r'), np.load(dst / f.name, mmap_mode='r')
        i = rng.randrange(len(a))
        ref_cpu = pool(a[i:i + 1])
        ref_dev = pool(a[i:i + 1], device)
        e_cpu = float(np.abs(b[i:i + 1] - ref_cpu).max())
        e_dev = float(np.abs(b[i:i + 1] - ref_dev).max())
        worst_cpu, worst_dev = max(worst_cpu, e_cpu), max(worst_dev, e_dev)
        rows.append((f.stem, i, e_cpu, e_dev))
        print(f'{f.stem:12s} seg {i:3d}  max|err| cpu={e_cpu:.3e} {device}={e_dev:.3e}')
    print(f'WORST cpu={worst_cpu:.3e} {device}={worst_dev:.3e}  (n={n})')
    return worst_cpu, worst_dev


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['build', 'verify'])
    p.add_argument('--src', default=str(SRC)); p.add_argument('--dst', default=str(DST))
    p.add_argument('--procs', type=int, default=8); p.add_argument('--n', type=int, default=30)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if a.mode == 'build':
        build(Path(a.src), Path(a.dst), a.procs)
    else:
        verify(Path(a.src), Path(a.dst), a.n, a.device)
