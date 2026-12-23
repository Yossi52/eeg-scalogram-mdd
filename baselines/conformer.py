"""
EEG-Conformer for MDD/HC — architecture from Song et al. (IEEE TNSRE 2023).

Upstream source and license:
  Derivative PyTorch port of `conformer.py` from
  https://github.com/eeyhsong/EEG-Conformer (GNU General Public License v3.0).

Modifications from upstream:
  - Configured for 19-channel, 5 s resting-state EEG segments (1280 samples @ 256 Hz).
  - Replaced the fixed flatten size with a dynamic flatten dimension computed from
    the input shape.
  - Replaced the multi-class head with a 2-class MDD/HC logit head (no softmax).
  - Decoupled the training loop, augmentation, and cross-validation harness into
    `train_baselines.py` and `configs.py`.

License notice:
  Because this file is derived from GPL-3.0 code, this file and the repository as
  a whole are distributed under the GNU General Public License v3.0 (see `LICENSE`).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import Tensor


class PatchEmbedding(nn.Module):
    def __init__(self, n_channels: int = 19, emb_size: int = 40):
        super().__init__()
        self.shallownet = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),
            nn.Conv2d(40, 40, (n_channels, 1), (1, 1)),
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.AvgPool2d((1, 75), (1, 15)),
            nn.Dropout(0.5),
        )
        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)),
            Rearrange("b e (h) (w) -> b (h w) e"),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.shallownet(x)
        return self.projection(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)
        energy = torch.einsum("bhqd, bhkd -> bhqk", queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy = energy.masked_fill(~mask, fill_value)
        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum("bhal, bhlv -> bhav", att, values)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.projection(out)


class ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return x + self.fn(x, **kwargs)


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size: int, expansion: int, drop_p: float):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class TransformerEncoderBlock(nn.Sequential):
    def __init__(
        self,
        emb_size: int,
        num_heads: int = 10,
        drop_p: float = 0.5,
        forward_expansion: int = 4,
        forward_drop_p: float = 0.5,
    ):
        super().__init__(
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    MultiHeadAttention(emb_size, num_heads, drop_p),
                    nn.Dropout(drop_p),
                )
            ),
            ResidualAdd(
                nn.Sequential(
                    nn.LayerNorm(emb_size),
                    FeedForwardBlock(emb_size, forward_expansion, forward_drop_p),
                    nn.Dropout(drop_p),
                )
            ),
        )


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth: int, emb_size: int):
        super().__init__(
            *[TransformerEncoderBlock(emb_size) for _ in range(depth)]
        )


def _build_classification_head(flat_dim: int, n_classes: int) -> nn.Sequential:
    """Same structure as upstream ClassificationHead.fc (dynamic flat_dim)."""
    return nn.Sequential(
        nn.Linear(flat_dim, 256),
        nn.ELU(),
        nn.Dropout(0.5),
        nn.Linear(256, 32),
        nn.ELU(),
        nn.Dropout(0.3),
        nn.Linear(32, n_classes),
    )


def _infer_flat_dim(
    n_channels: int,
    n_times: int,
    emb_size: int = 40,
    depth: int = 6,
) -> int:
    pe = PatchEmbedding(n_channels=n_channels, emb_size=emb_size)
    te = TransformerEncoder(depth, emb_size)
    with torch.no_grad():
        x = torch.zeros(1, 1, n_channels, n_times)
        h = te(pe(x))
        return h.contiguous().view(1, -1).shape[1]


class EEGConformerMDD(nn.Module):
    """Forward: logits (B, num_classes). Input: (B, n_channels, n_times)."""

    def __init__(
        self,
        n_channels: int = 19,
        n_times: int = 1280,
        n_classes: int = 2,
        emb_size: int = 40,
        depth: int = 6,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times
        self.patch_embed = PatchEmbedding(n_channels=n_channels, emb_size=emb_size)
        self.transformer = TransformerEncoder(depth, emb_size)
        flat_dim = _infer_flat_dim(n_channels, n_times, emb_size, depth)
        self.classifier = _build_classification_head(flat_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.transformer(self.patch_embed(x))
        return self.classifier(h.contiguous().view(h.size(0), -1))
