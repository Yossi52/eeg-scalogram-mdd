"""ESNN (Yang et al., IRBM 2026, https://doi.org/10.1016/j.irbm.2026.100941), re-implemented from the paper and
https://github.com/zf703/ESNN (commit 355cb52; no explicit license in upstream repo; no training script or saliency module).
Harness input: esnn_prep maps normalised 5 s segments (N,19,1280) @256 Hz -> resample_poly(125,128) (N,19,1250) @250 Hz
-> (x_raw (N,1,23750) = esnn_flatten, x_sal (N,3,23750) = esnn_saliency), once per fold on the CPU.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# ESNN: saliency spectrogram (3 scales) + two-stream 1D U-Net + cross-module attention + SE tail
#    Input: x_raw (B,1,L), x_sal (B,3,L). L = c*t in esnn_flatten order.
#    Paper Table 2 and official code: 2 s x 250 Hz -> L=9500. Here: 5 s resampled to 250 Hz -> L=23750 (=125x190).
#    Training (paper): lr 1e-3, dropout 0.3, weight decay 1e-4 (if overfitting), batch 20; epochs/optimizer not given.
# ---------------------------------------------------------------------------
def esnn_flatten(x):
    """x: (c, t) -> (c*t,): channels concatenated, the row-major order of the official (19, N) array.
    Both x_raw and the saliency input use this order."""
    return np.ascontiguousarray(x).reshape(-1)


def esnn_saliency(x, scales=(3, 5, 7), sigma=1.0):
    """x: (c, t), one segment -> (3, c*t). Spectral residual, Eqs. (1)-(3).
    Confirmed from the official repository: 250 Hz, scales 3/5/7, FFT -> magnitude -> log, flattening in (c, t) order.
    ASSUMED (the saliency module preprocess.lib_extension is missing from the repository): 2D FFT, Gaussian sigma=1.0,
    natural log."""
    from scipy.ndimage import gaussian_filter, uniform_filter

    Fx = np.fft.fft2(x)
    A, P = np.log(np.abs(Fx) + 1e-8), np.angle(Fx)
    out = []
    for n in scales:
        Bres = A - uniform_filter(A, n)
        out.append(gaussian_filter(np.abs(np.fft.ifft2(np.exp(Bres + 1j * P))) ** 2, sigma))
    return np.stack([esnn_flatten(m) for m in out]).astype(np.float32)


def _cbr(i, o):
    return [nn.Conv1d(i, o, 3, padding=1), nn.BatchNorm1d(o), nn.ReLU()]


class _CrossModuleAttn(nn.Module):
    """Eq. (6): Q from encoder j, K and V from encoder j+1; tokens = feature channels.
    'feature dim' (380, 76) in Table 2 is read as the K/V length = d_k. Output restored to the Q length for the skip."""

    def __init__(self, Lq, Lkv):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(Lq, Lkv), nn.Linear(Lkv, Lkv), nn.Linear(Lkv, Lq)
        self.scale = math.sqrt(Lkv)

    def forward(self, xq, xkv):  # (B,Cq,Lq), (B,Ckv,Lkv) → (B,Cq,Lq)
        a = torch.softmax(self.q(xq) @ self.k(xkv).transpose(1, 2) / self.scale, -1)
        return a @ self.v(xkv)


class _TSUnetBranch(nn.Module):
    def __init__(self, ch, L):
        super().__init__()
        P = lambda: nn.MaxPool1d(5)
        self.e1 = nn.Sequential(*_cbr(ch, 8), *_cbr(8, 8))
        self.e2 = nn.Sequential(P(), *_cbr(8, 16), *_cbr(16, 16))
        self.e3 = nn.Sequential(P(), *_cbr(16, 32), *_cbr(32, 32))
        self.mid = nn.Sequential(P(), *_cbr(32, 64), *_cbr(64, 64))
        self.a1 = _CrossModuleAttn(L // 5, L // 25)    # E2 ↔ E3
        self.a2 = _CrossModuleAttn(L // 25, L // 125)  # E3 ↔ connected block
        # ASSUMED: upsample mode = nearest (not given)
        self.d3 = nn.Sequential(nn.Upsample(size=L // 25), *_cbr(64, 32))
        self.d2 = nn.Sequential(*_cbr(64, 16), *_cbr(16, 16), nn.Upsample(size=L // 5))
        self.d1 = nn.Sequential(*_cbr(32, 8), *_cbr(8, 8), nn.Upsample(size=L))

    def forward(self, x):
        e2 = self.e2(self.e1(x))
        e3 = self.e3(e2)
        m = self.mid(e3)
        d = self.d3(m)
        d = self.d2(torch.cat([d, self.a2(e3, m)], 1))
        return self.d1(torch.cat([d, self.a1(e2, e3)], 1))  # (B,8,L)


class ESNN(nn.Module):
    def __init__(self, L=23750, n_cls=2, dropout=0.3):
        super().__init__()
        assert L % 125 == 0, "three pool-5 stages: L must be a multiple of 125 (paper: 9500)"
        self.t, self.s = _TSUnetBranch(1, L), _TSUnetBranch(3, L)
        self.se = nn.Sequential(nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 16), nn.Sigmoid())  # Eqs. (7)-(8)
        # ASSUMED: intermediate channels 16->8->4->2 (paper gives only '16 -> 2')
        self.tail = nn.Sequential(*_cbr(16, 8), *_cbr(8, 4), *_cbr(4, 2), nn.AvgPool1d(5), nn.Flatten())
        self.drop = nn.Dropout(dropout)  # ASSUMED: dropout before the FC layer (paper gives only the rate)
        self.fc = nn.Linear(2 * L // 5, n_cls)  # L=9500 → 3800

    def forward(self, x_raw, x_sal):
        i = torch.cat([self.t(x_raw), self.s(x_sal)], 1)  # (B,16,L)
        i = i * self.se(i.mean(-1)).unsqueeze(-1)
        return self.fc(self.drop(self.tail(i)))


def esnn_prep(X):
    """X: (N,19,1280) float32 after the per-channel z-score. Resampled per segment, so segments match the other models."""
    from scipy.signal import resample_poly
    R = resample_poly(X, 125, 128, axis=-1).astype(np.float32)          # (N,19,1250)
    raw = np.stack([esnn_flatten(r) for r in R])[:, None]                # (N,1,23750)
    sal = np.stack([esnn_saliency(r) for r in R])                        # (N,3,23750)
    return raw, sal
