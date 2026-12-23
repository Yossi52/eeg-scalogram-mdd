"""Channel-as-token scalogram Transformer.

Each of the 19 electrode scalograms is encoded by a weight-shared Phase 1
convolution encoder, projected to one 64-dim token, combined with a positional
encoding (PE), and classified by a single-layer spatial Transformer.

Input : (B, 19, 1, 128, T)  batch x electrodes x 1 x frequency x time, T = 1280 or 320
        T = 1280: AvgPool(1x4) is applied inside the model (time 1280 -> 320).
        T = 320 : the pooling was applied when the data were stored (see src/make_t320.py).
Output: (B, 2) logits for [HC, MDD]

The 4 x 5 architectural grid of the paper:

conv_mode (Phase 1 encoder, all produce (B*19, 64, 5, 18))
  'spectral_first' : SpectralConvBlock -> TemporalDWSepBlock    Spectral-first     (26,192 params)
  'temporal_first' : TemporalConvBlock -> SpectralDWSepBlock    Temporal-first     (26,192 params)
  'rect_matched'   : RectConvBlock, channels 1-4-8-16-64        Joint 2D (26k)     (26,932 params)
  'rectangular'    : RectConvBlock, channels 1-16-32-32-64      Joint 2D (100k)    (99,984 params)

pe_mode (Phase 2 positional encoding)
  '3d'          : 3D 10-20 electrode coordinates -> MLP(3 -> 64 -> 64)
  '2d'          : scalp-projected (x, y) coordinates -> MLP(2 -> 64 -> 64)
  '3d_shuffled' : same coordinates and MLP, electrodes reassigned by a seed-specific derangement
  'learnable'   : per-electrode nn.Embedding(19, 64), no coordinate input
  'none'        : no PE
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Electrode coordinates (19-channel 10-20 montage; T3/T4/T5/T6 = T7/T8/P7/P8)
# ---------------------------------------------------------------------------
CHANNEL_NAMES = [
    'Fp1', 'Fp2',
    'F7',  'F3',  'Fz',  'F4',  'F8',
    'T3',  'C3',  'Cz',  'C4',  'T4',
    'T5',  'P3',  'Pz',  'P4',  'T6',
    'O1',  'O2',
]

# Scalp-projected 2D coordinates (top-down view, [0, 1]; x: left -> right, y: posterior -> anterior)
_ELECTRODE_COORDS_2D = {
    "Fp1": (0.30, 0.90), "Fp2": (0.70, 0.90),
    "F7":  (0.10, 0.70), "F3":  (0.35, 0.70),
    "Fz":  (0.50, 0.70), "F4":  (0.65, 0.70),
    "F8":  (0.90, 0.70),
    "T3":  (0.05, 0.50), "C3":  (0.30, 0.50),
    "Cz":  (0.50, 0.50), "C4":  (0.70, 0.50),
    "T4":  (0.95, 0.50),
    "T5":  (0.10, 0.30), "P3":  (0.35, 0.30),
    "Pz":  (0.50, 0.30), "P4":  (0.65, 0.30),
    "T6":  (0.90, 0.30),
    "O1":  (0.35, 0.10), "O2":  (0.65, 0.10),
}


def _build_normalized_coords_2d() -> torch.Tensor:
    """(19, 2) scalp coordinates in CHANNEL_NAMES order, min-max scaled to [-1, 1] per axis."""
    raw = np.array([_ELECTRODE_COORDS_2D[ch] for ch in CHANNEL_NAMES], dtype=np.float32)
    c_min, c_max = raw.min(axis=0), raw.max(axis=0)
    return torch.from_numpy(2.0 * (raw - c_min) / (c_max - c_min) - 1.0)


# 3D coordinates in cm (MNE standard_1020 montage)
_ELECTRODE_COORDS_CM = {
    'Fp1': (-2.94, +8.39, -0.70),
    'Fp2': (+2.99, +8.49, -0.71),
    'F3':  (-5.02, +5.31, +4.22),
    'F4':  (+5.18, +5.43, +4.08),
    'F7':  (-7.03, +4.25, -1.14),
    'F8':  (+7.30, +4.44, -1.20),
    'Fz':  (+0.03, +5.85, +6.65),
    'C3':  (-6.54, -1.16, +6.44),
    'C4':  (+6.71, -1.09, +6.36),
    'Cz':  (+0.04, -0.92, +10.02),
    'T3':  (-8.42, -1.60, -0.93),   # T7
    'T4':  (+8.51, -1.50, -0.95),   # T8
    'T5':  (-7.24, -7.35, -0.25),   # P7
    'T6':  (+7.31, -7.31, -0.25),   # P8
    'P3':  (-5.30, -7.88, +5.59),
    'P4':  (+5.57, -7.86, +5.66),
    'Pz':  (+0.03, -8.11, +8.26),
    'O1':  (-2.94, -11.24, +0.88),
    'O2':  (+2.98, -11.22, +0.88),
}


def _build_normalized_coords() -> torch.Tensor:
    """(19, 3) coordinates in CHANNEL_NAMES order, min-max scaled to [-1, 1] per axis."""
    raw = np.array([_ELECTRODE_COORDS_CM[ch] for ch in CHANNEL_NAMES], dtype=np.float32)
    c_min, c_max = raw.min(axis=0), raw.max(axis=0)
    return torch.from_numpy(2.0 * (raw - c_min) / (c_max - c_min) - 1.0)


# ---------------------------------------------------------------------------
# Phase 1 blocks
# ---------------------------------------------------------------------------
class SpectralConvBlock(nn.Module):
    """Frequency-only convolutions (k x 1 kernels), 1-16-32-32-64 channels, 12,176 params.

    (B*19, 1, 128, 320) -> (B*19, 64, 5, 320)
    frequency: 128 -conv7-> 122 -pool-> 61 -conv5-> 57 -> 28 -conv3-> 26 -> 13 -conv3-> 11 -> 5
    Each layer: Conv -> GroupNorm -> GELU -> MaxPool(2x1).
    """

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1,  16, (7, 1), bias=False), nn.GroupNorm(4, 16), nn.GELU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(16, 32, (5, 1), bias=False), nn.GroupNorm(8, 32), nn.GELU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(32, 32, (3, 1), bias=False), nn.GroupNorm(8, 32), nn.GELU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(32, 64, (3, 1), bias=False), nn.GroupNorm(8, 64), nn.GELU(), nn.MaxPool2d((2, 1)),
            nn.AdaptiveMaxPool2d((5, None)),   # safeguard, 5 -> 5
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TemporalConvBlock(nn.Module):
    """Time-only convolutions (1 x k kernels): the axis-swapped SpectralConvBlock, 12,176 params.

    (B*19, 1, 128, 320) -> (B*19, 64, 128, 18)
    time (same padding, MaxPool(1x2) only): 320 -> 160 -> 80 -> 40 -> 20 -> AdaptiveMaxPool -> 18
    """

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1,  16, (1, 7), padding=(0, 3), bias=False), nn.GroupNorm(4, 16), nn.GELU(), nn.MaxPool2d((1, 2)),
            nn.Conv2d(16, 32, (1, 5), padding=(0, 2), bias=False), nn.GroupNorm(8, 32), nn.GELU(), nn.MaxPool2d((1, 2)),
            nn.Conv2d(32, 32, (1, 3), padding=(0, 1), bias=False), nn.GroupNorm(8, 32), nn.GELU(), nn.MaxPool2d((1, 2)),
            nn.Conv2d(32, 64, (1, 3), padding=(0, 1), bias=False), nn.GroupNorm(8, 64), nn.GELU(), nn.MaxPool2d((1, 2)),
            nn.AdaptiveMaxPool2d((None, 18)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def _dwsep(kernel, stride) -> nn.Sequential:
    """Depthwise (per-channel) conv -> GN -> GELU -> pointwise 1x1 conv -> GN -> GELU, 64 -> 64 channels."""
    return nn.Sequential(
        nn.Conv2d(64, 64, kernel, stride=stride, groups=64, bias=False),
        nn.GroupNorm(8, 64),
        nn.GELU(),
        nn.Conv2d(64, 64, (1, 1), bias=False),
        nn.GroupNorm(8, 64),
        nn.GELU(),
    )


class TemporalDWSepBlock(nn.Module):
    """Time-only depthwise-separable convolutions, 14,016 params.

    (B*19, 64, 5, 320) -> (B*19, 64, 5, 18); kernels 1x7/1x5/1x3, strides 4/2/2: 320 -> 79 -> 38 -> 18
    """

    def __init__(self):
        super().__init__()
        self.stage1 = _dwsep((1, 7), (1, 4))
        self.stage2 = _dwsep((1, 5), (1, 2))
        self.stage3 = _dwsep((1, 3), (1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage3(self.stage2(self.stage1(x)))


class SpectralDWSepBlock(nn.Module):
    """Frequency-only depthwise-separable convolutions: the axis-swapped TemporalDWSepBlock, 14,016 params.

    (B*19, 64, 128, 18) -> (B*19, 64, 5, 18); kernels 7x1/5x1/3x1, strides 4/2/2: 128 -> 31 -> 14 -> 6 -> AdaptiveMaxPool -> 5
    """

    def __init__(self):
        super().__init__()
        self.stage1 = _dwsep((7, 1), (4, 1))
        self.stage2 = _dwsep((5, 1), (2, 1))
        self.stage3 = _dwsep((3, 1), (2, 1))
        self.ada_pool = nn.AdaptiveMaxPool2d((5, None))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ada_pool(self.stage3(self.stage2(self.stage1(x))))


class RectConvBlock(nn.Module):
    """Joint 2D convolutions over frequency and time.

    Kernels (7,17) -> (5,13) -> (3,7) -> (3,7) keep the input's 1 : 2.5 frequency-to-time aspect ratio.
    (B*19, 1, 128, 320) -> (128,320) -> (61,152) -> (28,70) -> (13,32) -> (5,26) -> AdaptiveMaxPool -> (B*19, 64, 5, 18)
    The last layer pools frequency only (MaxPool(2x1)) so that time stays above 18.

    chans=(16, 32, 32, 64), groups=(4, 8, 8, 8): Joint 2D (100k), 99,984 params ('rectangular')
    chans=(4, 8, 16, 64),   groups=(1, 2, 4, 8): Joint 2D (26k),  26,932 params ('rect_matched')
    """

    _KERNELS = ((7, 17), (5, 13), (3, 7), (3, 7))

    def __init__(self, chans=(16, 32, 32, 64), groups=(4, 8, 8, 8)):
        super().__init__()
        c1, c2, c3, c4 = chans
        g1, g2, g3, g4 = groups
        k1, k2, k3, k4 = self._KERNELS
        self.layers = nn.Sequential(
            nn.Conv2d(1,  c1, k1, bias=False), nn.GroupNorm(g1, c1), nn.GELU(), nn.MaxPool2d((2, 2)),
            nn.Conv2d(c1, c2, k2, bias=False), nn.GroupNorm(g2, c2), nn.GELU(), nn.MaxPool2d((2, 2)),
            nn.Conv2d(c2, c3, k3, bias=False), nn.GroupNorm(g3, c3), nn.GELU(), nn.MaxPool2d((2, 2)),
            nn.Conv2d(c3, c4, k4, bias=False), nn.GroupNorm(g4, c4), nn.GELU(), nn.MaxPool2d((2, 1)),
            nn.AdaptiveMaxPool2d((5, 18)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TokenProjection(nn.Module):
    """(B*19, 64, 5, 18) -> AdaptiveAvgPool(5, 1) -> flatten(320) -> Linear(320, d_model)."""

    def __init__(self, d_model: int = 64):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((5, 1))
        self.proj = nn.Linear(64 * 5, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.pool(x).flatten(start_dim=1))


# ---------------------------------------------------------------------------
# Phase 2
# ---------------------------------------------------------------------------
class AnatomicalPE(nn.Module):
    """Positional encoding for the 19 electrode tokens; forward() returns (19, d_model)."""

    _VALID_MODES = ('3d', '2d', 'learnable', 'none', '3d_shuffled')

    def __init__(self, d_model: int = 64, pe_mode: str = '3d', perm=None):
        super().__init__()
        assert pe_mode in self._VALID_MODES, f"pe_mode must be one of {self._VALID_MODES}, got '{pe_mode}'"
        self.pe_mode = pe_mode
        self.d_model = d_model

        if pe_mode in ('3d', '3d_shuffled'):
            self.mlp = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            coords = _build_normalized_coords()
            if pe_mode == '3d_shuffled':
                # same MLP and coordinate set; electrode i receives coordinate perm[i] (a derangement)
                assert perm is not None and sorted(perm) == list(range(19)) \
                    and all(p != i for i, p in enumerate(perm)), f"perm must be a derangement of 0..18: {perm}"
                coords = coords[torch.as_tensor(perm)]
            self.register_buffer('coords', coords)
        elif pe_mode == '2d':
            self.mlp = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.register_buffer('coords', _build_normalized_coords_2d())
        elif pe_mode == 'learnable':
            self.embedding = nn.Embedding(19, d_model)
        else:  # 'none'
            self.register_buffer('zero_pe', torch.zeros(19, d_model))

    def forward(self) -> torch.Tensor:
        if self.pe_mode in ('3d', '2d', '3d_shuffled'):
            return self.mlp(self.coords)
        if self.pe_mode == 'learnable':
            return self.embedding(torch.arange(19, device=self.embedding.weight.device))
        return self.zero_pe


class SpatialTransformer(nn.Module):
    """tokens + PE -> 1-layer post-LN TransformerEncoder (2 heads, FF 256, GELU, dropout 0.3)
    -> mean over the 19 tokens -> Dropout(0.3) -> Linear(d_model, 2)."""

    def __init__(self, d_model: int = 64, nhead: int = 2, num_layers: int = 1, dropout: float = 0.3):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, 2)

    def forward(self, tokens: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
        x = self.encoder(tokens + pe.unsqueeze(0))
        return self.fc(self.dropout(x.mean(dim=1)))


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------
class ScalogramTransformer(nn.Module):
    """Channel-as-token scalogram Transformer (Phase 1 encoder selected by conv_mode, PE by pe_mode)."""

    _VALID_CONV_MODES = ('spectral_first', 'temporal_first', 'rectangular', 'rect_matched')

    def __init__(self, d_model: int = 64, nhead: int = 2, num_layers: int = 1, dropout: float = 0.3,
                 pe_mode: str = '3d', conv_mode: str = 'spectral_first', pe_perm=None):
        super().__init__()
        assert conv_mode in self._VALID_CONV_MODES, \
            f"conv_mode must be one of {self._VALID_CONV_MODES}, got '{conv_mode}'"
        self.d_model = d_model
        self.n_channels = 19
        self.conv_mode = conv_mode

        # Module attribute names are kept identical to the training-time code so saved state_dicts load.
        if conv_mode == 'spectral_first':
            self.spectral_conv = SpectralConvBlock()
            self.temporal_dwsep = TemporalDWSepBlock()
        elif conv_mode == 'temporal_first':
            self.temporal_conv = TemporalConvBlock()
            self.spectral_dwsep = SpectralDWSepBlock()
        elif conv_mode == 'rectangular':
            self.rect_conv = RectConvBlock()
        elif conv_mode == 'rect_matched':
            self.rect_conv = RectConvBlock(chans=(4, 8, 16, 64), groups=(1, 2, 4, 8))

        self.token_proj = TokenProjection(d_model=d_model)
        self.pe = AnatomicalPE(d_model=d_model, pe_mode=pe_mode, perm=pe_perm)
        self.spatial_tf = SpatialTransformer(d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, _, Fr, T = x.shape
        assert T in (1280, 320), f"time axis must be 1280 or 320, got {T}"
        x = x.view(B * C, 1, Fr, T)
        if T == 1280:
            x = F.avg_pool2d(x, (1, 4))                       # 1280 -> 320

        if self.conv_mode == 'spectral_first':
            x = self.temporal_dwsep(self.spectral_conv(x))    # (B*19, 64, 5, 18)
        elif self.conv_mode == 'temporal_first':
            x = self.spectral_dwsep(self.temporal_conv(x))    # (B*19, 64, 5, 18)
        else:
            x = self.rect_conv(x)                             # (B*19, 64, 5, 18)

        tokens = self.token_proj(x).view(B, C, self.d_model)  # (B, 19, d_model)
        return self.spatial_tf(tokens, self.pe())             # (B, 2)

    def count_parameters(self) -> dict:
        """Parameter count per component."""
        def n(module):
            return sum(p.numel() for p in module.parameters())

        breakdown = {}
        if self.conv_mode == 'spectral_first':
            breakdown['SpectralConvBlock'] = n(self.spectral_conv)
            breakdown['TemporalDWSepBlock'] = n(self.temporal_dwsep)
        elif self.conv_mode == 'temporal_first':
            breakdown['TemporalConvBlock'] = n(self.temporal_conv)
            breakdown['SpectralDWSepBlock'] = n(self.spectral_dwsep)
        else:
            breakdown['RectConvBlock'] = n(self.rect_conv)
        breakdown['TokenProjection'] = n(self.token_proj)
        breakdown['AnatomicalPE'] = n(self.pe)
        breakdown['SpatialTransformer'] = n(self.spatial_tf)
        breakdown['TOTAL'] = n(self)
        return breakdown


def build_model(config: str = 'baseline', conv_mode=None, pe_mode=None, pe_perm=None) -> ScalogramTransformer:
    """d_model 64, 2 heads, 1 layer; 'baseline' = spectral_first + 3D PE, overridden by conv_mode / pe_mode."""
    if config != 'baseline':
        raise ValueError(f"Unknown config '{config}' (only 'baseline')")
    return ScalogramTransformer(d_model=64, nhead=2, conv_mode=conv_mode or 'spectral_first',
                                pe_mode=pe_mode or '3d', pe_perm=pe_perm)


if __name__ == '__main__':   # shape and parameter-count check for the 20 grid cells
    x = torch.randn(2, 19, 1, 128, 320)
    for conv in ScalogramTransformer._VALID_CONV_MODES:
        for pe in ('3d', '2d', '3d_shuffled', 'learnable', 'none'):
            perm = list(range(1, 19)) + [0] if pe == '3d_shuffled' else None
            m = build_model(conv_mode=conv, pe_mode=pe, pe_perm=perm)
            c = m.count_parameters()
            phase1 = sum(v for k, v in c.items() if k.endswith('Block'))
            print(f"{conv:15s} {pe:12s} out={tuple(m(x).shape)} phase1={phase1:7,d} total={c['TOTAL']:8,d}")
