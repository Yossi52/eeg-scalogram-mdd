"""HybGNN (Wang et al., IJCNN 2025, https://doi.org/10.1109/IJCNN64981.2025.11227546) using the official, unmodified
HybGNN.py from https://github.com/wyyadams/HybGNN_DeprDetection (commit 8d89f1a; no explicit license in upstream repo;
not redistributed here, fetched by baselines/fetch_third_party.sh onto PYTHONPATH).
Harness input: hybgnn_prep maps normalised (N,19,1280) @256 Hz -> resample_poly(125,128) (N,19,1250) @250 Hz.
Auxiliary loss: train_baselines.py adds HybGNNWrap.aux_loss to the cross-entropy.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# HybGNN: official code github.com/wyyadams/HybGNN_DeprDetection, commit 8d89f1a, HybGNN.py.
#    Imported unmodified from PYTHONPATH. It hard-codes .cuda() in generate_adj, so it runs on GPU only.
#    Input: (B, 19, 1250), 5 s @250 Hz. Paper: 4 s @250 Hz (1000), subject-wise 10-fold.
#    Values from the paper (Table I, HUSM column): L1=L2=2, N_R=4, r=16, L_R=1, lambda=1e-5, lr 1e-3, batch 128, 100 epochs.
#    out_dim=128, gc_dim_node=128 are not in the paper: taken from the official __main__ example.
#    The official __main__ example uses reg_num=5, RGCN_K=2, SE_R=4, unlike Table I; Table I values are used
#    (the __main__ block is a usage example, not a configuration).
#    Loss: forward returns (logits, aux); training loss = CE + aux.
#      aux is the official implementation, which has more terms than Eq. (13) of the paper (CE + lambda*L_em):
#      L1(Common_A, region graph)*hyper_l1 + ||A_I - PP^T||_F*lambda_g + entropy*miu_g^2 (miu applied twice).
#      All three coefficients 1e-5 (paper lambda, same as the code example).
#    Optimizer: given neither in the paper nor in the code -> harness default.
# ---------------------------------------------------------------------------
class HybGNNWrap(nn.Module):
    """Returns logits only; the auxiliary loss is kept in self.aux_loss and added to CE by the training loop."""

    def __init__(self, L=1250, C=19, device="cuda"):
        super().__init__()
        from HybGNN import FeatureEncoder, HybGNN  # official file

        with torch.no_grad():
            d = FeatureEncoder()(torch.zeros(1, C, L)).shape[-1]  # L=1000 → 512, L=1250 → 672
        self.node_in_dim = d
        self.net = HybGNN(device, d, 128, 4, 128, C, 2, 2, 1, 1e-5, 1e-5, 1e-5, 16)
        self.aux_loss = None

    def forward(self, x):
        logits, self.aux_loss = self.net(x)
        return logits


def hybgnn_prep(X):
    from scipy.signal import resample_poly
    return (resample_poly(X, 125, 128, axis=-1).astype(np.float32),)
