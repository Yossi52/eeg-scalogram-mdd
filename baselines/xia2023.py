"""Xia et al. 2023 (IEEE Access, https://doi.org/10.1109/ACCESS.2023.3270426): MHSA connectivity + two-branch CNN,
re-implemented from the paper (no public code repository). XiaMDD only adds an axis: harness input (B,19,1280) -> model input (B,1,19,1280).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Xia 2023 — conv → per-feature-map multi-head "connectivity" → two-branch depthwise CNN
#    Input: (B, 1, 19, fs*5), 5 s, average reference + per-segment z-score (paper)
#    Training (paper): Keras, Adam lr 1e-4, batch 32, 30 epochs, CE; LOSO averaged over 5 repetitions.
# ---------------------------------------------------------------------------
def _bn2(c):  # Keras BatchNorm defaults (momentum 0.99, eps 1e-3)
    return nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)


class XiaMHSA(nn.Module):
    def __init__(self, n_ch=19, n_time=1280, fs=256, heads=4, n_cls=2):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(1, 32, (1, fs // 2), padding="same"), _bn2(32), nn.ReLU(),
            nn.Conv2d(32, 16, 1), _bn2(16), nn.ReLU(),
            nn.MaxPool2d((1, 4)),
        )
        S = n_time // 4
        assert S % heads == 0
        self.heads, self.D = heads, S // heads
        # separate W_Q, W_K (S x S, no bias) per feature map (16); matches 3,276,800 = 16*2*320^2 in Table 1.
        self.wq = nn.Parameter(torch.empty(16, S, S))
        self.wk = nn.Parameter(torch.empty(16, S, S))
        nn.init.xavier_uniform_(self.wq)
        nn.init.xavier_uniform_(self.wk)
        m = 16 * heads  # 64 connectivity matrices

        def branch(k1, k2):  # depthwise, depth_multiplier=2
            return nn.Sequential(
                nn.Conv2d(m, 2 * m, k1, padding="same", groups=m), _bn2(2 * m), nn.ReLU(),
                nn.Conv2d(2 * m, 4 * m, k2, groups=2 * m), _bn2(4 * m), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            )

        self.b2 = branch((1, 3), (1, n_ch))
        self.b3 = branch((3, 1), (n_ch, 1))
        self.fc = nn.Linear(8 * m, n_cls)

    def forward(self, x):  # x: (B,1,C,T)
        f = self.b1(x)  # (B,16,C,S)
        B, M, C, _ = f.shape
        q = (f @ self.wq).view(B, M, C, self.heads, self.D).transpose(2, 3)
        k = (f @ self.wk).view(B, M, C, self.heads, self.D).transpose(2, 3)
        w = q @ k.transpose(-1, -2) / math.sqrt(self.D)  # Eq. (3): no softmax
        w = w.reshape(B, M * self.heads, C, C)
        return self.fc(torch.cat([self.b2(w), self.b3(w)], 1))


class XiaMDD(XiaMHSA):
    """Harness input (B,19,1280) -> model input (B,1,19,1280)."""
    def forward(self, x):
        return super().forward(x.unsqueeze(1))
