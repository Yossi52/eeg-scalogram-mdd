"""
Figure 6 — Attribution-Space t-SNE Across Cohorts (95-D Signed Channel x Band IG-mean).

Requires extracted embedding/attention and attribution `.npz` files from
`extract_embeddings_attention.py` and `extract_attribution.py` (or zip paths via
`VIZ_ARTIFACTS_ZIP` and `VIZ_ATTR_ZIP`).
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

from viz_common import (
    OUT_DIR, SEEDS, COLOR_HC, COLOR_MDD,
    apply_house_style, load_viz_archives, loo_1nn_accuracy, exact_tsne,
)


def main():
    apply_house_style()
    _, _, _, _, _, _, get_z2 = load_viz_archives()

    fig = plt.figure(figsize=(3.5, 2.2), dpi=300)
    outer = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 0.17], hspace=0.28, wspace=0.12)
    ax_leg = fig.add_subplot(outer[1, :])
    ax_leg.axis("off")

    specs = [(0, "mz", 15.0, "(a) Mumtaz"), (1, "pc", 25.0, "(b) PRED+CT")]
    for col_i, cohort, perp, title_t in specs:
        ax = fig.add_subplot(outer[0, col_i])
        ref_d = get_z2(f"{cohort}_specfirst_pe3d", SEEDS[0])
        subj_order = sorted(ref_d["subjects"].tolist())
        lbl_map = dict(zip(ref_d["subjects"].tolist(), ref_d["subj_label"].tolist()))
        y = np.array([lbl_map[sid] for sid in subj_order], dtype=int)

        X_seeds, nn_seeds = [], []
        for s in SEEDS:
            ds = get_z2(f"{cohort}_specfirst_pe3d", s)
            idx_map = {sid: k for k, sid in enumerate(ds["subjects"].tolist())}
            order_idx = [idx_map[sid] for sid in subj_order]
            Xs = ds["igmean_chband_signed"][order_idx].reshape(len(subj_order), -1)
            assert np.array_equal(ds["subj_label"][order_idx], y)
            X_seeds.append(Xs)
            nn_seeds.append(loo_1nn_accuracy(Xs, y))

        X_avg = np.mean(X_seeds, axis=0)
        nn_avg = loo_1nn_accuracy(X_avg, y)
        Y, kl = exact_tsne(X_avg, perplexity=perp, n_iter=1000, lr=100.0)
        print(f"[Fig 6 {cohort}] KL={kl:.4f}, 1-NN(seed_mean)={np.mean(nn_seeds)*100:.1f}%, 1-NN(3seed_avg)={nn_avg*100:.1f}%")

        Y_norm = Y / (np.max(np.abs(Y)) + 1e-8)
        for cls_val, col, zord in [(0, COLOR_HC, 2), (1, COLOR_MDD, 3)]:
            m = y == cls_val
            ax.scatter(Y_norm[m, 0], Y_norm[m, 1], s=(20 if cohort == "mz" else 14),
                       color=col, edgecolor="white", linewidth=0.45, alpha=0.92, zorder=zord)

        ax.set_xlim(-1.16, 1.16)
        ax.set_ylim(-1.16, 1.32)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("t-SNE 1", fontsize=7.5, labelpad=2.5)
        if col_i == 0:
            ax.set_ylabel("t-SNE 2", fontsize=7.5, labelpad=2.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.set_title(title_t, loc="left", fontsize=8.2, fontweight="bold", pad=4)
        ax.text(0.04, 0.96, f"1-NN: {nn_avg*100:.1f}%",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=7.0, fontweight="bold", color="#222222",
                bbox=dict(facecolor="white", alpha=0.90, edgecolor="#DDDDDD", linewidth=0.55, pad=1.3))

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", mfc=COLOR_HC, mec="white", ms=5.2, label="HC"),
        Line2D([0], [0], marker="o", color="none", mfc=COLOR_MDD, mec="white", ms=5.2, label="MDD / BDI > 13"),
    ]
    ax_leg.legend(handles=leg_handles, loc="center", ncol=2, frameon=True, framealpha=0.92,
                  edgecolor="#DDDDDD", fontsize=7.3, columnspacing=1.2, handletextpad=0.35, borderpad=0.3)

    pdf_path = OUT_DIR / "figure_6.pdf"
    png_path = OUT_DIR / "figure_6.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {pdf_path}\nSaved: {png_path}")


if __name__ == "__main__":
    main()
