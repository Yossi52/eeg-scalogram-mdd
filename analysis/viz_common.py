"""
Shared styling, portable data loaders, pure-NumPy TPS topomap interpolation, and
pure-NumPy exact t-SNE utilities for Figures 4, 5, and 6.

Data loading supports either:
  1. Extracted directories produced by `extract_embeddings_attention.py` and
     `extract_attribution.py` (default: outputs/analysis/embeddings and
     outputs/analysis/attribution), OR
  2. Zip archives via environment variables `VIZ_ARTIFACTS_ZIP` and `VIZ_ATTR_ZIP`
     (or `VIZ_ARTIFACTS_DIR` and `VIZ_ATTR_DIR` for custom directory paths).
"""
import io
import json
import os
import zipfile
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO / "results"
OUT_DIR = Path(os.environ.get("FIG_OUT_DIR", str(REPO / "outputs" / "figures")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_EMB_DIR = Path(
    os.environ.get("VIZ_ARTIFACTS_DIR", str(REPO / "outputs" / "analysis" / "embeddings"))
)
DEFAULT_ATTR_DIR = Path(
    os.environ.get("VIZ_ATTR_DIR", str(REPO / "outputs" / "analysis" / "attribution"))
)

# ── House Palette ──────────────────────────────────────────────────────
COLOR_CONV = "#00A087"   # Persian Green (Mumtaz / Conv)
COLOR_PE   = "#3C5488"   # Chambray      (PRED+CT / 3D PE)
COLOR_HC   = "#7EC88A"   # sage green    (HC)
COLOR_MDD  = "#F2A35C"   # warm orange   (MDD / BDI > 13)
COLOR_ACC  = "#C0392B"   # brick red     (No PE contrast)
COLOR_ZERO = "#9E9E9E"   # neutral dotted/dashed reference

SEEDS = [42, 43, 44]


def apply_house_style():
    font = "Times New Roman"
    try:
        mpl.font_manager.findfont(font, fallback_to_default=False)
    except Exception:
        font = "DejaVu Serif"
    mpl.rcParams["font.family"] = font
    mpl.rcParams["mathtext.fontset"] = "stix"
    mpl.rcParams["axes.unicode_minus"] = True
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42


def spearmanr(a, b):
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def pairwise_sq_dists(X):
    sum_sq = np.sum(X * X, axis=1)
    D2 = sum_sq[:, None] + sum_sq[None, :] - 2.0 * (X @ X.T)
    return np.maximum(D2, 0.0)


def loo_1nn_accuracy(X, y):
    D2 = pairwise_sq_dists(X)
    np.fill_diagonal(D2, np.inf)
    nn = np.argmin(D2, axis=1)
    return float(np.mean(y[nn] == y))


def project_3d_to_2d(coords_3d, scale=0.78):
    """Azimuthal equidistant projection of 10-20 3D coordinates inside unit head circle."""
    u = coords_3d / np.linalg.norm(coords_3d, axis=1, keepdims=True)
    theta = np.arccos(np.clip(u[:, 2], -1.0, 1.0))
    xy_norm = np.hypot(u[:, 0], u[:, 1])
    r = (theta / (np.pi / 2.0)) * scale
    px = np.where(xy_norm > 1e-8, r * u[:, 0] / xy_norm, 0.0)
    py = np.where(xy_norm > 1e-8, r * u[:, 1] / xy_norm, 0.0)
    return np.column_stack([px, py])


def load_viz_archives(emb_zip=None, attr_zip=None, emb_dir=None, attr_dir=None):
    emb_zip = emb_zip or os.environ.get("VIZ_ARTIFACTS_ZIP")
    attr_zip = attr_zip or os.environ.get("VIZ_ATTR_ZIP")
    emb_dir = Path(emb_dir) if emb_dir else DEFAULT_EMB_DIR
    attr_dir = Path(attr_dir) if attr_dir else DEFAULT_ATTR_DIR

    if emb_zip:
        z1 = zipfile.ZipFile(emb_zip, "r")
        meta_matches = [n for n in z1.namelist() if n.endswith("meta.json") and "attr" not in n]
        if not meta_matches:
            raise FileNotFoundError(f"meta.json not found in {emb_zip}")
        meta = json.loads(z1.read(meta_matches[0]).decode("utf-8"))
        prefix1 = meta_matches[0].rsplit("meta.json", 1)[0]

        def get_z1(cfg, seed):
            return np.load(io.BytesIO(z1.read(f"{prefix1}{cfg}_seed{seed}.npz")), allow_pickle=True)
    else:
        meta_path = emb_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Embedding artifacts not found at {meta_path}. Run "
                "`python analysis/extract_embeddings_attention.py` first, or set "
                "VIZ_ARTIFACTS_DIR / VIZ_ARTIFACTS_ZIP."
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        def get_z1(cfg, seed):
            return np.load(emb_dir / f"{cfg}_seed{seed}.npz", allow_pickle=True)

    if attr_zip:
        z2 = zipfile.ZipFile(attr_zip, "r")
        attr_names = {Path(n).name: n for n in z2.namelist() if n.endswith("_attr.npz")}

        def get_z2(cfg, seed):
            key = f"{cfg}_seed{seed}_attr.npz"
            return np.load(io.BytesIO(z2.read(attr_names[key])), allow_pickle=True)
    else:
        if not attr_dir.is_dir():
            raise FileNotFoundError(
                f"Attribution artifacts not found at {attr_dir}. Run "
                "`python analysis/extract_attribution.py run` first, or set "
                "VIZ_ATTR_DIR / VIZ_ATTR_ZIP."
            )

        def get_z2(cfg, seed):
            return np.load(attr_dir / f"{cfg}_seed{seed}_attr.npz", allow_pickle=True)

    chs = meta["CHANNEL_NAMES"]
    bands = list(meta["bands"].keys())
    band_counts = np.array([len(meta["band_bin_index"][b]) for b in bands], dtype=float)
    coords_3d = np.array([meta["coords_3d_cm_raw"][c] for c in chs], dtype=float)
    pts_2d = project_3d_to_2d(coords_3d, scale=0.78)
    return meta, chs, bands, band_counts, pts_2d, get_z1, get_z2


def tps_interpolate(pts_xy, values, grid_res=200, ridge=1e-2):
    """Pure-NumPy Thin-Plate Spline (TPS) surface interpolation masked to unit disk."""
    n = pts_xy.shape[0]
    diff = pts_xy[:, None, :] - pts_xy[None, :, :]
    r = np.hypot(diff[:, :, 0], diff[:, :, 1])
    K = (r ** 2) * np.log(r + 1e-8)
    K[np.diag_indices(n)] += ridge

    P = np.hstack([np.ones((n, 1)), pts_xy])
    A = np.zeros((n + 3, n + 3), dtype=float)
    A[:n, :n] = K
    A[:n, n:] = P
    A[n:, :n] = P.T
    b = np.zeros(n + 3, dtype=float)
    b[:n] = values

    coef = np.linalg.solve(A, b)
    w, a_lin = coef[:n], coef[n:]

    lin = np.linspace(-1.02, 1.02, grid_res)
    gx, gy = np.meshgrid(lin, lin)
    gpts = np.column_stack([gx.ravel(), gy.ravel()])

    gd = gpts[:, None, :] - pts_xy[None, :, :]
    gr = np.hypot(gd[:, :, 0], gd[:, :, 1])
    Phi = (gr ** 2) * np.log(gr + 1e-8)

    z = (Phi @ w + a_lin[0] + a_lin[1] * gpts[:, 0] + a_lin[2] * gpts[:, 1]).reshape(grid_res, grid_res)
    mask = (gx ** 2 + gy ** 2) > 1.0
    return gx, gy, np.ma.array(z, mask=mask)


def draw_topomap(ax, pts_xy, vals_pct, chs, cmap, norm, title, top_k=5):
    gx, gy, z = tps_interpolate(pts_xy, vals_pct, grid_res=200, ridge=1e-2)
    im = ax.imshow(
        z, extent=(-1.02, 1.02, -1.02, 1.02), origin="lower",
        cmap=cmap, norm=norm, interpolation="bilinear", zorder=1,
    )
    ax.contour(gx, gy, z, levels=5, colors="#333333", linewidths=0.38, alpha=0.45, zorder=2)

    head = patches.Circle((0, 0), 1.0, facecolor="none", edgecolor="#222222", linewidth=1.15, zorder=4)
    ax.add_patch(head)
    ax.plot([-0.11, 0.0, 0.11], [0.994, 1.11, 0.994], color="#222222", linewidth=1.15, zorder=4, clip_on=False)
    for sign in (-1.0, 1.0):
        ear = patches.Arc(
            (sign * 1.0, 0.0), width=0.14, height=0.36, angle=0,
            theta1=(-90 if sign > 0 else 90), theta2=(90 if sign > 0 else 270),
            color="#222222", linewidth=1.0, zorder=4, clip_on=False,
        )
        ax.add_patch(ear)

    top_idx = set(np.argsort(vals_pct)[::-1][:top_k].tolist())
    for i, ch in enumerate(chs):
        x, y = pts_xy[i]
        is_top = i in top_idx
        ax.plot(
            x, y, "o",
            ms=(3.2 if is_top else 2.1),
            mfc=("#111111" if is_top else "#444444"),
            mec="white", mew=0.45, zorder=5,
        )
        ax.text(
            x, y + (0.048 if y <= 0.72 else -0.058), ch,
            ha="center", va=("bottom" if y <= 0.72 else "top"),
            fontsize=(6.8 if is_top else 5.6),
            fontweight=("bold" if is_top else "normal"),
            color=("#111111" if is_top else "#333333"),
            zorder=6,
        )

    ax.set_xlim(-1.14, 1.14)
    ax.set_ylim(-1.12, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8.4, fontweight="bold", pad=3)
    return im


def exact_tsne(X, perplexity=20.0, n_iter=1000, lr=100.0):
    """Pure-NumPy exact t-SNE (Van der Maaten & Hinton, 2008) with PCA init."""
    X = X.astype(np.float64)
    X_scaled = X / (X.std() + 1e-8)
    n = X_scaled.shape[0]
    D2 = pairwise_sq_dists(X_scaled)

    target_H = np.log(perplexity)
    P_cond = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        betamin, betamax = -np.inf, np.inf
        beta = 1.0
        Di = np.delete(D2[i], i)
        for _ in range(60):
            Pi = np.exp(-Di * beta)
            sumPi = np.sum(Pi)
            if sumPi < 1e-16:
                Pi = np.full_like(Di, 1.0 / len(Di))
                sumPi = 1.0
            H = np.log(sumPi) + beta * np.sum(Di * Pi) / sumPi
            Pi /= sumPi
            Hdiff = H - target_H
            if abs(Hdiff) < 1e-5:
                break
            if Hdiff > 0:
                betamin = beta
                beta = beta * 2.0 if np.isinf(betamax) else 0.5 * (beta + betamax)
            else:
                betamax = beta
                beta = beta * 0.5 if np.isinf(betamin) else 0.5 * (beta + betamin)
        P_cond[i] = np.insert(Pi, i, 0.0)

    P = (P_cond + P_cond.T) / (2.0 * n)
    P = np.maximum(P, 1e-12)
    np.fill_diagonal(P, 0.0)

    Xc = X_scaled - X_scaled.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Y = (Xc @ Vt[:2].T).copy()
    Y = Y / (Y.std(axis=0, keepdims=True) + 1e-8) * 1e-4

    iY = np.zeros_like(Y)
    gains = np.ones_like(Y)
    P_exag = P * 4.0

    for it in range(n_iter):
        P_cur = P_exag if it < 100 else P
        DY2 = pairwise_sq_dists(Y)
        inv = 1.0 / (1.0 + DY2)
        np.fill_diagonal(inv, 0.0)
        Q = np.maximum(inv / np.sum(inv), 1e-12)
        np.fill_diagonal(Q, 0.0)

        PQ_inv = (P_cur - Q) * inv
        dY = 4.0 * (np.sum(PQ_inv, axis=1)[:, None] * Y - PQ_inv @ Y)

        momentum = 0.5 if it < 250 else 0.8
        gains = np.where((dY > 0) != (iY > 0), gains + 0.2, gains * 0.8)
        gains = np.maximum(gains, 0.01)
        iY = momentum * iY - lr * (gains * dY)
        Y = Y + iY
        Y = Y - Y.mean(axis=0, keepdims=True)

    DY2 = pairwise_sq_dists(Y)
    inv = 1.0 / (1.0 + DY2)
    np.fill_diagonal(inv, 0.0)
    Q = np.maximum(inv / np.sum(inv), 1e-12)
    mask = np.eye(n, dtype=bool)
    kl = float(np.sum(P[~mask] * np.log(P[~mask] / Q[~mask])))
    assert np.all(np.isfinite(Y)), "t-SNE produced non-finite coordinates"
    return Y, kl
