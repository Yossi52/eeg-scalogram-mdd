"""
Figure 3 — Two-Cohort 4x5 Architectural Grid Subject AUC Matrix & Marginal Profiles.

Reads directly from `results/runs_index.csv` (no checkpoints required).

Usage:
  python analysis/plot_fig3_grid.py
Outputs:
  outputs/figures/figure_3.pdf
  outputs/figures/figure_3.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import seaborn as sns

# ── Paths ──────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parents[1]
RUNS_CSV = REPO / "results" / "runs_index.csv"
OUT_DIR = REPO / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Style Constants ────────────────────────────────────────────────────
FONT = "Times New Roman"
try:
    mpl.font_manager.findfont(FONT, fallback_to_default=False)
except Exception:
    FONT = "DejaVu Serif"

mpl.rcParams["font.family"] = FONT
mpl.rcParams["mathtext.fontset"] = "stix"
mpl.rcParams["axes.unicode_minus"] = True
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42

COLOR_CONV        = "#00A087"  # Persian Green
COLOR_PE          = "#3C5488"  # Chambray
COLOR_ZERO        = "#9E9E9E"
COLOR_GROUP_LABEL = "#111111"
SHOW_GEE_BOX      = False
HEATMAP_STYLE     = "summer_r" # "YlGn", "Greens", "summer_r", "olive", or "crest"
CMAP_RANGE        = (0.05, 0.95)

CONV_MAP = {
    "specfirst":    "spectral_first",
    "tempfirst":    "temporal_first",
    "rectmatch26k": "rect_matched",
    "rect100k":     "rectangular",
}
PE_MAP = {
    "pe3d":     "3d",
    "pe2d":     "2d",
    "pe3dshuf": "3d_shuffled",
    "pelearn":  "learnable",
    "penone":   "none",
}

CONV_ORDER  = ["spectral_first", "temporal_first", "rect_matched", "rectangular"]
CONV_LABELS = ["Spectral-first", "Temporal-first", "Joint 2D (26k)", "Joint 2D (100k)"]
PE_ORDER    = ["3d", "2d", "3d_shuffled", "learnable", "none"]
PE_LABELS   = ["3D", "2D", "Shuffled", "Learnable", "None"]

COHORTS = [
    dict(
        key="mumtaz",
        title_top="(a) Mumtaz (Clinical MDD, 58-fold LOSOCV)",
        title_bot="(c) Marginal AUC by factor — Mumtaz",
        vlim=(0.905, 0.960),
        ylim_bot=(0.880, 0.978),
        baseline_run="bl_eegnex",
        baseline_label="Best baseline: EEGNeX (0.954)",
        gee_note="4×5 GEE: Conv p = 0.60, PE p = 0.44",
    ),
    dict(
        key="predct",
        title_top="(b) PRED+CT (BDI > 13, 10-fold CV)",
        title_bot="(d) Marginal AUC by factor — PRED+CT",
        vlim=(0.635, 0.710),
        ylim_bot=(0.614, 0.742),
        baseline_run="pc_bl_eegpt_linprobe",
        baseline_label="Best baseline: EEGPT (0.659)",
        gee_note="4×5 GEE: Conv p = 0.65, PE p = 0.37",
    ),
]


def get_heatmap_cmap(style: str):
    if style in {"YlGn", "Greens", "summer_r"}:
        base = mpl.colormaps[style]
        lo, hi = CMAP_RANGE
        cmap = mcolors.LinearSegmentedColormap.from_list(
            f"{style}_sliced", base(np.linspace(lo, hi, 256))
        )
    elif style == "olive":
        cmap = sns.light_palette(COLOR_CONV, as_cmap=True)
    elif style == "crest":
        cmap = sns.color_palette("crest", as_cmap=True)
    else:
        raise ValueError(f"Unknown HEATMAP_STYLE: {style}")
    cmap.set_bad(color="white")
    return cmap


def load_grid_data():
    df = pd.read_csv(RUNS_CSV)
    grid = df[(df["kind"] == "grid") & df["seed"].isin([42, 43, 44])].copy()
    parts = grid["run"].str.split("_", expand=True)
    grid["conv_mode"] = parts[1].map(CONV_MAP)
    grid["pe_mode"] = parts[2].map(PE_MAP)

    counts = grid.groupby(["dataset", "conv_mode", "pe_mode"])["seed"].nunique()
    assert len(counts) == 40 and (counts == 3).all(), f"Unexpected cell counts:\n{counts}"

    baselines = (
        df[df["kind"] == "baseline"]
        .groupby(["dataset", "run"])["subject_auc"]
        .agg(["count", "mean", "std"])
    )
    return grid, baselines


def draw_heatmap(ax, cax, sub_df, cfg, show_row_labels=True):
    n_r, n_c = len(CONV_ORDER), len(PE_ORDER)
    mean_mat = np.full((n_r, n_c), np.nan)
    sd_mat   = np.full((n_r, n_c), np.nan)

    for r_i, c_mode in enumerate(CONV_ORDER):
        for c_j, p_mode in enumerate(PE_ORDER):
            vals = sub_df.loc[
                (sub_df["conv_mode"] == c_mode) & (sub_df["pe_mode"] == p_mode),
                "subject_auc",
            ].to_numpy()
            mean_mat[r_i, c_j] = vals.mean()
            sd_mat[r_i, c_j]   = vals.std(ddof=1)

    row_means = np.array([sub_df.loc[sub_df["conv_mode"] == cm, "subject_auc"].mean() for cm in CONV_ORDER])
    row_sds   = np.array([sub_df.loc[sub_df["conv_mode"] == cm, "subject_auc"].std(ddof=1) for cm in CONV_ORDER])
    col_means = np.array([sub_df.loc[sub_df["pe_mode"] == pm, "subject_auc"].mean() for pm in PE_ORDER])
    col_sds   = np.array([sub_df.loc[sub_df["pe_mode"] == pm, "subject_auc"].std(ddof=1) for pm in PE_ORDER])

    disp_mean = np.full((n_r + 1, n_c + 1), np.nan)
    disp_sd   = np.full((n_r + 1, n_c + 1), np.nan)
    disp_mean[:n_r, :n_c] = mean_mat
    disp_sd[:n_r, :n_c]   = sd_mat
    disp_mean[:n_r, n_c]  = row_means
    disp_sd[:n_r, n_c]    = row_sds
    disp_mean[n_r, :n_c]  = col_means
    disp_sd[n_r, :n_c]    = col_sds

    annot_mat = np.full((n_r + 1, n_c + 1), "", dtype=object)
    for i in range(n_r + 1):
        for j in range(n_c + 1):
            val, sd = disp_mean[i, j], disp_sd[i, j]
            if not np.isnan(val):
                annot_mat[i, j] = f"{val:.3f}\n±{sd:.3f}"

    cmap = get_heatmap_cmap(HEATMAP_STYLE)
    vmin, vmax = cfg["vlim"]
    sns.heatmap(
        disp_mean,
        ax=ax,
        cbar_ax=cax,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        mask=np.isnan(disp_mean),
        annot=annot_mat,
        fmt="",
        linewidths=1.2,
        linecolor="white",
        annot_kws={"fontsize": 6.5, "linespacing": 1.02},
        cbar_kws={"label": "Subject AUC"},
    )

    ax.axvline(n_c, color="white", linewidth=3.8, zorder=4)
    ax.axhline(n_r, color="white", linewidth=3.8, zorder=4)

    for txt in ax.texts:
        tx, ty = txt.get_position()
        txt.set_fontweight("bold" if (tx > n_c or ty > n_r) else "semibold")

    grand_mean = sub_df["subject_auc"].mean()
    ax.text(n_c + 0.5, n_r + 0.38, "Grand", ha="center", va="center",
            fontsize=6.2, fontweight="bold", color="#555555")
    ax.text(n_c + 0.5, n_r + 0.68, f"{grand_mean:.3f}", ha="center", va="center",
            fontsize=6.6, fontweight="bold", color="#333333")

    ax.set_xticklabels(PE_LABELS + ["Mean"], fontsize=7.2, rotation=18, ha="right")
    if show_row_labels:
        ax.set_yticklabels(CONV_LABELS + ["Mean"], fontsize=7.5, rotation=0)
        ax.tick_params(axis="both", length=2.5, width=0.7)
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="x", length=2.5, width=0.7)
        ax.tick_params(axis="y", length=0)

    ax.get_xticklabels()[-1].set_fontweight("bold")
    if show_row_labels:
        ax.get_yticklabels()[-1].set_fontweight("bold")

    ax.set_title(cfg["title_top"], loc="left", fontsize=9.0, fontweight="bold", pad=6)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=7.0, width=0.7, length=2.5)
    cbar.outline.set_linewidth(0.6)
    cbar.set_label("Subject AUC", fontsize=7.5, labelpad=3)


def draw_marginal_profile(ax, sub_df, baselines, cfg, show_ylabel=True):
    rng = np.random.default_rng(20261211)
    x_conv = np.arange(len(CONV_ORDER), dtype=float)
    x_pe   = np.arange(len(PE_ORDER), dtype=float) + len(CONV_ORDER) + 1.0

    bl_mean = float(baselines.loc[(cfg["key"], cfg["baseline_run"]), "mean"])
    ax.axhline(bl_mean, color=COLOR_ZERO, linestyle="--", linewidth=1.0, zorder=1, label=cfg["baseline_label"])
    ax.axvline(float(len(CONV_ORDER)), color="#D5D5D5", linestyle=":", linewidth=0.9, zorder=1)

    for idx, cm in enumerate(CONV_ORDER):
        vals = sub_df.loc[sub_df["conv_mode"] == cm, "subject_auc"].to_numpy()
        ax.scatter(x_conv[idx] + rng.uniform(-0.16, 0.16, size=vals.size), vals,
                   s=14, color=COLOR_CONV, alpha=0.28, edgecolors="none", zorder=2)
        ax.errorbar(x_conv[idx], vals.mean(), yerr=vals.std(ddof=1), fmt="o",
                    color=COLOR_CONV, mfc=COLOR_CONV, mec="white", mew=0.8, ms=5.2,
                    ecolor=COLOR_CONV, elinewidth=1.4, capsize=3.0, capthick=1.1, zorder=4)

    for idx, pm in enumerate(PE_ORDER):
        vals = sub_df.loc[sub_df["pe_mode"] == pm, "subject_auc"].to_numpy()
        ax.scatter(x_pe[idx] + rng.uniform(-0.16, 0.16, size=vals.size), vals,
                   s=14, color=COLOR_PE, alpha=0.28, edgecolors="none", zorder=2)
        ax.errorbar(x_pe[idx], vals.mean(), yerr=vals.std(ddof=1), fmt="s",
                    color=COLOR_PE, mfc=COLOR_PE, mec="white", mew=0.8, ms=4.8,
                    ecolor=COLOR_PE, elinewidth=1.4, capsize=3.0, capthick=1.1, zorder=4)

    ax.set_xlim(-0.6, x_pe[-1] + 0.6)
    ax.set_ylim(*cfg["ylim_bot"])
    ax.set_xticks(np.concatenate([x_conv, x_pe]))
    ax.set_xticklabels(CONV_LABELS + PE_LABELS, fontsize=7.0, rotation=25, ha="right")

    if show_ylabel:
        ax.set_ylabel("Subject AUC (3 seeds × grid)", fontsize=8.0)
    ax.tick_params(axis="y", labelsize=7.5, width=0.7, length=3.0)
    ax.tick_params(axis="x", width=0.7, length=2.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ylo, yhi = cfg["ylim_bot"]
    yrng = yhi - ylo
    ax.text(x_conv.mean(), yhi - 0.025 * yrng, "Conv. structure",
            ha="center", va="top", fontsize=7.5, fontweight="bold", color=COLOR_GROUP_LABEL)
    ax.text(x_pe.mean(), yhi - 0.025 * yrng, "Positional encoding",
            ha="center", va="top", fontsize=7.5, fontweight="bold", color=COLOR_GROUP_LABEL)

    leg = ax.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white",
                    framealpha=0.92, edgecolor="none", handlelength=1.8, handletextpad=0.5, borderpad=0.25)
    for txt in leg.get_texts():
        txt.set_color("#444444")

    if SHOW_GEE_BOX:
        ax.text(0.02, 0.05, cfg["gee_note"], transform=ax.transAxes, ha="left", va="bottom",
                fontsize=6.9, color="#333333",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="#DDDDDD", linewidth=0.5, pad=1.8), zorder=5)

    ax.set_title(cfg["title_bot"], loc="left", fontsize=9.0, fontweight="bold", pad=6)


def main():
    grid, baselines = load_grid_data()
    fig = plt.figure(figsize=(7.6, 3.9), dpi=300)
    outer = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1, 0.85], hspace=0.4, wspace=0.22)

    for col_i, cfg in enumerate(COHORTS):
        sub = grid[grid["dataset"] == cfg["key"]]
        top_sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, col_i], width_ratios=[1.0, 0.048], wspace=0.06)
        ax_hm = fig.add_subplot(top_sub[0, 0])
        ax_cb = fig.add_subplot(top_sub[0, 1])
        draw_heatmap(ax_hm, ax_cb, sub, cfg, show_row_labels=(col_i == 0))

        bot_sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, col_i], width_ratios=[1.0, 0.048], wspace=0.06)
        ax_bot = fig.add_subplot(bot_sub[0, 0])
        draw_marginal_profile(ax_bot, sub, baselines, cfg, show_ylabel=(col_i == 0))

    pdf_path = OUT_DIR / "figure_3.pdf"
    png_path = OUT_DIR / "figure_3.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {pdf_path}\nSaved: {png_path}")


if __name__ == "__main__":
    main()
