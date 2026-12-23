"""
Figure 4 — Positional Encoding Mechanism Across Both Cohorts (3D PE vs. No PE).

Requires extracted embedding/attention and attribution `.npz` files from
`extract_embeddings_attention.py` and `extract_attribution.py` (or zip paths via
`VIZ_ARTIFACTS_ZIP` and `VIZ_ATTR_ZIP`).
"""
import numpy as np
import matplotlib.pyplot as plt

from viz_common import (
    OUT_DIR, SEEDS, COLOR_ZERO,
    apply_house_style, load_viz_archives, spearmanr,
)

COLOR_3D_PE = "#3C5488"
COLOR_NO_PE = "#E64B35"


def main():
    apply_house_style()
    _, chs, _, _, _, get_z1, get_z2 = load_viz_archives()

    data = {}
    for cohort in ["mz", "pc"]:
        for pe in ["pe3d", "penone"]:
            att_s, occ_s = [], []
            for s in SEEDS:
                d1 = get_z1(f"{cohort}_specfirst_{pe}", s)
                d2 = get_z2(f"{cohort}_specfirst_{pe}", s)
                av = d1["received_attention_excl_diag"].mean(axis=0)
                ov = d2["occ_absdelta_subj"].mean(axis=0)
                att_s.append(av / av.sum() * 100.0)
                occ_s.append(ov / ov.sum() * 100.0)
            data[(cohort, pe)] = (np.mean(att_s, axis=0), np.mean(occ_s, axis=0))

    fig, axes = plt.subplots(
        2, 2, figsize=(7.6, 3.15), dpi=300,
        sharex="col", sharey="row",
        gridspec_kw=dict(hspace=0.12, wspace=0.10),
    )

    x_ch = np.arange(len(chs))
    uniform_pct = 100.0 / len(chs)
    cohorts = [("mz", "(a) Mumtaz"), ("pc", "(b) PRED+CT")]

    for col_i, (cohort, col_title) in enumerate(cohorts):
        att_3d, occ_3d = data[(cohort, "pe3d")]
        att_no, occ_no = data[(cohort, "penone")]
        r_occ = spearmanr(occ_3d, occ_no)
        print(f"[Fig 4 {cohort}] Att SD: 3D={att_3d.std():.2f}%p, None={att_no.std():.2f}%p | Occ r={r_occ:.3f}")

        ax_top = axes[0, col_i]
        ax_top.axhline(uniform_pct, color=COLOR_ZERO, linestyle=":", linewidth=1.0, label="Uniform (5.26%)", zorder=1)
        ax_top.plot(x_ch, att_3d, color=COLOR_3D_PE, marker="o", ms=3.4, lw=1.35, label="3D PE", zorder=3)
        ax_top.plot(x_ch, att_no, color=COLOR_NO_PE, marker="o", ms=3.4, mfc="white", mew=0.95,
                    linestyle="--", lw=1.25, label="No PE", zorder=3)
        ax_top.set_ylim(4.75, 6.28)
        if col_i == 0:
            ax_top.set_ylabel("Received attention (%)", fontsize=8.2)
            ax_top.legend(loc="upper left", ncol=1, frameon=True, framealpha=0.9,
                          edgecolor="#DDDDDD", fontsize=6.7, handlelength=1.8, borderpad=0.35)
        ax_top.tick_params(axis="x", length=0)
        ax_top.tick_params(axis="y", labelsize=7.4, width=0.7, length=3.0)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        ax_top.spines["left"].set_linewidth(0.8)
        ax_top.spines["bottom"].set_linewidth(0.8)
        ax_top.set_title(col_title, loc="left", fontsize=9.0, fontweight="bold", pad=6)

        ax_bot = axes[1, col_i]
        ax_bot.axhline(uniform_pct, color=COLOR_ZERO, linestyle=":", linewidth=1.0, zorder=1)
        ax_bot.plot(x_ch, occ_3d, color=COLOR_3D_PE, marker="o", ms=3.4, lw=1.35, zorder=3)
        ax_bot.plot(x_ch, occ_no, color=COLOR_NO_PE, marker="o", ms=3.4, mfc="white", mew=0.95,
                    linestyle="--", lw=1.25, zorder=3)
        ax_bot.set_ylim(2.5, 9.9)
        ax_bot.text(0.98, 0.93, f"Correlation: r = {r_occ:.2f}",
                    transform=ax_bot.transAxes, ha="right", va="top",
                    fontsize=7.0, fontweight="bold", color="#222222",
                    bbox=dict(facecolor="white", alpha=0.88, edgecolor="#DDDDDD", linewidth=0.5, pad=1.4))
        if col_i == 0:
            ax_bot.set_ylabel("Channel occlusion |Δlogit| (%)", fontsize=8.2)
        ax_bot.set_xticks(x_ch)
        ax_bot.set_xticklabels(chs, fontsize=7.2, rotation=45, ha="right")
        ax_bot.tick_params(axis="y", labelsize=7.4, width=0.7, length=3.0)
        ax_bot.tick_params(axis="x", width=0.7, length=3.0)
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)
        ax_bot.spines["left"].set_linewidth(0.8)
        ax_bot.spines["bottom"].set_linewidth(0.8)

    pdf_path = OUT_DIR / "figure_4.pdf"
    png_path = OUT_DIR / "figure_4.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {pdf_path}\nSaved: {png_path}")


if __name__ == "__main__":
    main()
