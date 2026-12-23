"""
EEGNeX_8_32 for MDD/HC — architecture from Chen et al. (EEGNeX benchmark).
PyTorch port of EEGNeX_8_32 in https://github.com/chenxiachan/EEGNeX BenchmarkModels.py (MIT License).

Adapted: 19 channels, 5 s (1280 @ 256 Hz), binary logits (no softmax).
Matches the official Keras code: conv padding='same' (asymmetric), AvgPool without padding, BatchNorm momentum 0.01 / eps 1e-3,
BatchNorm over the last axis (time), as Keras BatchNormalization(axis=-1) on channels_first tensors.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


def _apply_max_norm_(weight: Tensor, max_norm: float) -> None:
    """Keras max_norm along axis 0: scale each filter/neuron vector to L2 <= max_norm."""
    if weight.dim() < 2:
        return
    with torch.no_grad():
        flat = weight.view(weight.size(0), -1)
        norms = flat.norm(2, dim=1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(norms / max_norm, min=1.0)
        weight.div_(scale.view(-1, *([1] * (weight.dim() - 1))))


class MaxNormConv2d(nn.Conv2d):
    def __init__(self, *args, max_norm: float = 1.0, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        _apply_max_norm_(self.weight, self.max_norm)
        return super().forward(x)


class MaxNormLinear(nn.Linear):
    def __init__(self, *args, max_norm: float = 0.25, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x: Tensor) -> Tensor:
        _apply_max_norm_(self.weight, self.max_norm)
        return super().forward(x)


class KerasLastAxisBN(nn.Module):
    """Keras BatchNormalization(axis=-1) on a channels_first tensor (B, C, H, W): one affine (gamma, beta) and running
    mean/var per time sample (W), statistics over (B, C, H). momentum 0.01 (Keras 0.99), eps 1e-3 (Keras default)."""

    def __init__(self, n_last: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(n_last, momentum=0.01, eps=1e-3)

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(x.transpose(1, 3)).transpose(1, 3)   # move W to the channel axis, normalise, move back


def _bn(n_last: int) -> KerasLastAxisBN:
    return KerasLastAxisBN(n_last)


class EEGNeXMDD(nn.Module):
    """
    Forward: logits (B, num_classes). Input: (B, n_channels, n_times).
    Internal layout: (B, 1, n_channels, n_times) channels_first.
    """

    def __init__(
        self,
        n_channels: int = 19,
        n_times: int = 1280,
        n_classes: int = 2,
    ):
        super().__init__()
        assert n_times % 16 == 0, 'Keras same pooling is reproduced only for lengths divisible by 4 (1280 OK)'
        self.n_channels = n_channels
        self.n_times = n_times

        self.block1 = nn.Sequential(
            nn.ZeroPad2d((31, 32, 0, 0)),   # Keras padding='same' (even kernel: k/2-1 before, k/2 after) keeps length 1280
            nn.Conv2d(1, 8, kernel_size=(1, 64), bias=False),
            _bn(n_times),
            nn.ELU(),
            nn.ZeroPad2d((31, 32, 0, 0)),
            nn.Conv2d(8, 32, kernel_size=(1, 64), bias=False),
            _bn(n_times),
        )

        self.depthwise = MaxNormConv2d(
            32, 64, kernel_size=(n_channels, 1), groups=32, bias=False, max_norm=1.0,
        )
        self.block2 = nn.Sequential(
            _bn(n_times),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),  # Keras 'same': no padding, length divisible by 4
            nn.Dropout(0.5),
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(
                64, 32, kernel_size=(1, 16), padding=(0, 15),
                dilation=(1, 2), bias=False,
            ),
            _bn(n_times // 4),
            nn.Conv2d(
                32, 8, kernel_size=(1, 16), padding=(0, 30),
                dilation=(1, 4), bias=False,
            ),
            _bn(n_times // 4),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),  # Keras 'same': no padding, length divisible by 4
            nn.Dropout(0.5),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            flat_dim = self._forward_features(dummy).shape[1]
        self.classifier = MaxNormLinear(flat_dim, n_classes, bias=True, max_norm=0.25)

    def _forward_features(self, x: Tensor) -> Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.depthwise(x)
        x = self.block2(x)
        x = self.block3(x)
        return x.flatten(1)

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self._forward_features(x))
