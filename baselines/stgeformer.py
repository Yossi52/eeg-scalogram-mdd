"""STGE-Former (https://github.com/RockyChen0205/STGE-Former, commit 612e0d4; no explicit license in upstream repo)
for MDD/HC on 19 channels x 1280 samples.

Uses the official model code fetched by fetch_third_party.sh (not redistributed here) and patched with
patches/stgeformer_19ch.patch:
  - value_embedding Linear(seq_len, embed_target): 1280 -> 512 (upstream hard-codes 501 -> 512)
  - classifier input size computed from the configuration (upstream hard-codes 180224)
  - cls_token sized by d_model; spatial attention heads = spatial_n_heads (1 for 19 channels)
  - degree clamp in the graph normalisation (avoids 0/0 = NaN for isolated nodes)
"""
from __future__ import annotations

import sys
from argparse import Namespace

import torch
import torch.nn as nn

from data import N_CH as N_CHANNELS, N_T as N_TIMES, THIRD_PARTY

_VENDOR_ROOT = THIRD_PARTY / "STGE-Former"
if str(_VENDOR_ROOT) not in sys.path:
    sys.path.insert(0, str(_VENDOR_ROOT))

from model.STGEFormer import Model  # noqa: E402

# Model hyper-parameters: official argparse defaults (MODMA_10fold.py L131-163); only seq_len and enc_in are changed.
DEFAULT_MODEL_ARGS = dict(
    seq_len=N_TIMES,                # upstream 501
    enc_in=N_CHANNELS,              # upstream 128
    # The upstream default d_model=512 cannot run with the public code: patch tokens have dimension patch_len (128)
    # while the positional embedding has dimension d_model (embedding.py L242, L262), so d_model == patch_len == 128.
    d_model=128,
    n_heads=8,
    e_layers=2,
    d_ff=2048,
    factor=1,
    dropout=0.1,
    activation="gelu",
    output_attention=False,
    cls_len=3,
    graph_depth=3,
    knn=16,
    embed_dim=16,
    # arguments added by the patch (not in the upstream argparse)
    patch_len=128,
    stride=64,
    embed_target=512,
    spatial_n_heads=1,              # 19 channels (the upstream value assumes 128 channels)
    num_classes=2,
)


def build_model_configs(n_channels=N_CHANNELS, n_times=N_TIMES, n_classes=2, model_kwargs=None) -> Namespace:
    args = dict(DEFAULT_MODEL_ARGS)
    args["seq_len"] = n_times
    args["enc_in"] = n_channels
    args["num_classes"] = n_classes
    if model_kwargs:
        args.update(model_kwargs)
    return Namespace(**args)


class STGEFormerMDD(nn.Module):
    """Forward: logits (B, num_classes). Input: (B, n_channels, n_times)."""

    def __init__(self, n_channels=N_CHANNELS, n_times=N_TIMES, n_classes=2, model_kwargs=None):
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times
        kwargs = dict(DEFAULT_MODEL_ARGS)
        if model_kwargs:
            kwargs.update(model_kwargs)
        configs = build_model_configs(n_channels, n_times, n_classes, kwargs)
        patch_len = kwargs.get("patch_len", 128)
        stride = kwargs.get("stride", 64)
        self.core = Model(configs, patch_len=patch_len, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.core(x)
