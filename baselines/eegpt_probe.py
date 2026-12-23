"""EEGPT (Wang et al., NeurIPS 2024) frozen encoder + linear probe, adapted from
downstream/linear_probe_EEGPT_BCIC2A.py in https://github.com/BINE022/EEGPT (Apache-2.0 License),
for 19 channels x 1280 samples. The upstream repo is fetched by baselines/fetch_third_party.sh."""
from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn

from data import EEGPT_CHANNEL_NAMES, N_T as TARGET_SAMPLES, THIRD_PARTY

EEGPT_PATCH_SIZE = 64
VENDOR_DOWNSTREAM = THIRD_PARTY / "EEGPT" / "downstream"
CHECKPOINT_PATH = THIRD_PARTY / "eegpt_mcae_58chs_4s_large4E.ckpt"


def load_torch_checkpoint(path, map_location="cpu"):
    """weights_only=False is needed for the Lightning checkpoint (PyTorch >= 2.6 default is True)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def verify_checkpoint(path=None) -> Path:
    p = Path(path or CHECKPOINT_PATH)
    if not p.exists() or p.stat().st_size < 1_000_000:
        raise FileNotFoundError(f"Invalid checkpoint: {p}. Download it as described in baselines/fetch_third_party.sh")
    return p

if str(VENDOR_DOWNSTREAM) not in sys.path:
    sys.path.insert(0, str(VENDOR_DOWNSTREAM))

from Modules.models.EEGPT_mcae import EEGTransformer  # noqa: E402
from Modules.Network.utils import LinearWithConstraint  # noqa: E402


class EEGPTLinearProbe(nn.Module):
    """Forward: logits (B, 2). Encoder frozen; probe trainable."""

    def __init__(self, checkpoint: str | Path, dropout: float = 0.5, num_classes: int = 2):
        super().__init__()
        ckpt = verify_checkpoint(checkpoint)
        self.chans_num = len(EEGPT_CHANNEL_NAMES)
        self.num_classes = num_classes

        n_time_patches = TARGET_SAMPLES // EEGPT_PATCH_SIZE
        probe_hidden = 16

        target_encoder = EEGTransformer(
            img_size=[self.chans_num, TARGET_SAMPLES],
            patch_size=EEGPT_PATCH_SIZE,
            embed_num=4,
            embed_dim=512,
            depth=8,
            num_heads=8,
            mlp_ratio=4.0,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            init_std=0.02,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        self.target_encoder = target_encoder
        self.chans_id = target_encoder.prepare_chan_ids(EEGPT_CHANNEL_NAMES)

        pretrain_ckpt = load_torch_checkpoint(ckpt, map_location="cpu")
        state = {k[15:]: v for k, v in pretrain_ckpt["state_dict"].items() if k.startswith("target_encoder.")}
        self.target_encoder.load_state_dict(state)

        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        # 2048 = embed_num(4) * embed_dim(512) per time patch
        self.linear_probe1 = LinearWithConstraint(2048, probe_hidden, max_norm=1)
        self.linear_probe2 = LinearWithConstraint(
            n_time_patches * probe_hidden, num_classes, max_norm=0.25,
        )
        self.drop = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 19, TARGET_SAMPLES) — 5 s @ 256 Hz"""
        self.target_encoder.eval()
        z = self.target_encoder(x, self.chans_id.to(x.device))
        h = z.flatten(2)
        h = self.linear_probe1(self.drop(h))
        h = h.flatten(1)
        return self.linear_probe2(h)
