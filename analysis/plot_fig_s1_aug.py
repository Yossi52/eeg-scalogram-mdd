"""
Supplementary Figure S1 — Mumtaz Single-Seed (seed 42) Augmentation Sweep Heatmap.

Reads directly from `results/aug_sweep_seed42_summary.csv` (no checkpoints required).

Usage:
  python analysis/plot_fig_s1_aug.py
Outputs:
  outputs/figures/figure_s1.pdf
  outputs/figures/figure_s1.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns

# ── Paths ──────────────────────────────────────────────────────────────
REPO = Path(__file__).resolve().parents[1]
SUMMARY_CSV = REPO / "results" / "aug_sweep_seed42_summary.csv"
OUT_DIR = REPO / "outputs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Configurable Options ───────────────────────────────────────────────
HEATMAP_STYLE = "summer_r"   # "YlGn", "Greens", "summer_r", or "crest"
CMAP_RANGE    = (0.05, 0.95)
INCLUDE_AUC   = True         # True: 10 cols (incl. AUC), False: 8 cols
AUC_AS_PCT    = False        # False: "0.924", True: "92.38" (always colored 0-100)
VLIM          = (80.0, 96.0)

# ── Typography (tuned for single-column legibility) ────────────────────
ANNO_FONT       = 17.0
TICK_FONT       = 16.5
LABEL_FONT      = 19.0
HEADER_FONT     = 18.5
CBAR_TICK_FONT  = 15.0
CBAR_LABEL_FONT = 17.0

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

ROW_ORDER = [
    "TM+FM+CD+GN",
    "FM+CD+GN",
    "TM+CD+GN",
    "TM+FM+CD",
    "TM+FM+GN",
    "CD+GN",
    "FM+CD",
    "FM+GN",
    "TM+CD",
    "TM+FM",
    "TM+GN",
    "CD",
    "FM",
    "GN",
    "TM",
    "No Aug",
]


def get_heatmap_cmap(style: str):
    if style in {"YlGn", "Greens", "summer_r"}:
        base = mpl.colormaps[style]
        lo, hi = CMAP_RANGE
        cmap = mcolors.LinearSegmentedColormap.from_list(
            f"{style}_sliced", base(np.linspace(lo, hi, 256))
        )
    elif style == "crest":
        cmap = sns.color_palette("crest", as_cmap=True)
    else:
        raise ValueError(f"Unknown HEATMAP_STYLE: {style}")
    cmap.set_bad(color="white")
    return cmap


def load_summary() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY_CSV)
    actual_rows = set(df["aug"].astype(str).tolist())
    expected_rows = set(ROW_ORDER)
    assert len(df) == 16 and actual_rows == expected_rows, (
        f"Row mismatch: expected {sorted(expected_rows)}, got {sorted(actual_rows)}"
    )
    return df.set_index("aug").loc[ROW_ORDER]


def build_matrices(df: pd.DataFrame):
    seg_cols = [
        ("segment_acc",  "Seg. Acc.",  False),
        ("segment_sens", "Seg. Sens.", False),
        ("segment_spec", "Seg. Spec.", False),
        ("segment_f1",   "Seg. F1",    False),
    ]
    subj_cols = [
        ("subject_acc",  "Subj. Acc.",  False),
        ("subject_sens", "Subj. Sens.", False),
        ("subject_spec", "Subj. Spec.", False),
        ("subject_f1",   "Subj. F1",    False),
    ]
    if INCLUDE_AUC:
        seg_cols.append(("segment_auc", "Seg. AUC", True))
        subj_cols.append(("subject_auc", "Subj. AUC", True))

    all_cols = seg_cols + subj_cols
    val_data, annot_data = {}, {}
    for src_col, label, is_auc in all_cols:
        series = df[src_col].astype(float)
        val_data[label] = series * 100.0
        if is_auc and not AUC_AS_PCT:
            annot_data[label] = series.map(lambda v: f"{v:.3f}")
        else:
            annot_data[label] = (series * 100.0).map(lambda v: f"{v:.2f}")

    return pd.DataFrame(val_data, index=df.index), pd.DataFrame(annot_data, index=df.index), len(seg_cols)


def main():
    df = load_summary()
    val_df, annot_df, n_seg_cols = build_matrices(df)
    n_rows, n_cols = val_df.shape
    cmap = get_heatmap_cmap(HEATMAP_STYLE)

    figsize = (11.6, 7.6) if INCLUDE_AUC else (10.4, 7.6)
    fig, ax = plt.subplots(figsize=figsize)
    cbar_label = "Score (% / AUC × 100)" if (INCLUDE_AUC and not AUC_AS_PCT) else "Score (%)"

    hm = sns.heatmap(
        val_df,
        ax=ax,
        annot=annot_df,
        fmt="",
        cmap=cmap,
        vmin=VLIM[0],
        vmax=VLIM[1],
        linewidths=0.8,
        linecolor="white",
        annot_kws={"size": ANNO_FONT},
        cbar=True,
        cbar_kws={"pad": 0.015, "aspect": 26},
    )

    cbar = hm.collections[0].colorbar
    cbar.set_label(cbar_label, fontsize=CBAR_LABEL_FONT, labelpad=10)
    cbar.ax.tick_params(labelsize=CBAR_TICK_FONT, length=4)
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_edgecolor("#CCCCCC")

    ax.axvline(n_seg_cols, color="white", linewidth=5.0, zorder=4)
    ax.axhline(n_rows - 1, color="white", linewidth=3.0, zorder=4)

    header_y = -0.30
    ax.text(n_seg_cols / 2.0, header_y, "Segment-level", ha="center", va="bottom",
            fontsize=HEADER_FONT, fontweight="bold", color="#222222", clip_on=False)
    ax.text(n_seg_cols + (n_cols - n_seg_cols) / 2.0, header_y, "Subject-level", ha="center", va="bottom",
            fontsize=HEADER_FONT, fontweight="bold", color="#222222", clip_on=False)

    ax.set_xlabel("")
    ax.set_ylabel("Augmentation combination", fontsize=LABEL_FONT, labelpad=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor", fontsize=TICK_FONT)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=TICK_FONT)
    ax.tick_params(axis="both", which="major", length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.subplots_adjust(top=0.92)
    pdf_path = OUT_DIR / "figure_s1.pdf"
    png_path = OUT_DIR / "figure_s1.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved: {pdf_path}\nSaved: {png_path}")


if __name__ == "__main__":
    main()
