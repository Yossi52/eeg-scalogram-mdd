"""
Figure 5 — Spatial-Spectral Attribution Across Cohorts (Topomaps + Band Profile).

Requires extracted embedding/attention and attribution `.npz` files from
`extract_embeddings_attention.py` and `extract_attribution.py` (or zip paths via
`VIZ_ARTIFACTS_ZIP` and `VIZ_ATTR_ZIP`).
"""
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

from viz_common import (
    OUT_DIR, SEEDS, COLOR_CONV, COLOR_PE,
    apply_house_style, load_viz_archives, spearmanr, draw_topomap,
)

ARCH_LIST = [
    ("specfirst_pe3d",    "Spectral-first (3D)",   "o"),
    ("tempfirst_pe3d",    "Temporal-first (3D)",   "s"),
    ("rectmatch26k_pe3d", "Joint 2D (26k, 3D)",    "^"),
    ("specfirst_penone",  "Spectral-first (None)", "D"),
]
BAND_DISPLAY = [
    "Delta\n(1–4 Hz)", "Theta\n(4–8 Hz)", "Alpha\n(8–13 Hz)",
    "Beta\n(13–30 Hz)", "Gamma\n(30–40 Hz)",
]


def main():
    apply_house_style()
    _, chs, bands, band_counts, pts_2d, _, get_z2 = load_viz_archives()

    occ_profiles, net_ig_profiles = {}, {}
    for cohort in ["mz", "pc"]:
        occ_s, ig_s = [], []
        for s in SEEDS:
            d2 = get_z2(f"{cohort}_specfirst_pe3d", s)
            ov = d2["occ_absdelta_subj"].mean(axis=0)
            iv = np.abs(d2["igmean_ch_signed"]).mean(axis=0)
            occ_s.append(ov / ov.sum() * 100.0)
            ig_s.append(iv / iv.sum() * 100.0)
        occ_profiles[cohort] = np.mean(occ_s, axis=0)
        net_ig_profiles[cohort] = np.mean(ig_s, axis=0)

    r_mz = spearmanr(net_ig_profiles["mz"], occ_profiles["mz"])
    r_pc = spearmanr(net_ig_profiles["pc"], occ_profiles["pc"])
    print(f"[Fig 5a] |IG_signed| vs Occ r: MZ={r_mz:.3f}, PC={r_pc:.3f}")

    band_profiles = {"mz": [], "pc": []}
    for cohort in ["mz", "pc"]:
        for arch_stem, _, _ in ARCH_LIST:
            seed_vecs = []
            for s in SEEDS:
                d2 = get_z2(f"{cohort}_{arch_stem}", s)
                raw_band = d2["igmean_chband_abs"].sum(axis=1).mean(axis=0)
                per_bin = raw_band / band_counts
                seed_vecs.append(per_bin / per_bin.sum() * 100.0)
            band_profiles[cohort].append(np.mean(seed_vecs, axis=0))
        band_profiles[cohort] = np.array(band_profiles[cohort])

    mz_mean = band_profiles["mz"].mean(axis=0)
    pc_mean = band_profiles["pc"].mean(axis=0)

    fig = plt.figure(figsize=(8.0, 2.5), dpi=300)
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.28)

    sub_a = gridspec.GridSpecFromSubplotSpec(
        3, 3, subplot_spec=outer[0, 0],
        height_ratios=[0.10, 1.0, 0.14], width_ratios=[1.0, 1.0, 0.055],
        hspace=0.04, wspace=0.06,
    )
    ax_a_title = fig.add_subplot(sub_a[0, :])
    ax_a_title.axis("off")
    ax_a_title.text(0.0, 1.08, "(a) Scalp channel occlusion", ha="left", va="bottom",
                    fontsize=9.0, fontweight="bold", clip_on=False)

    ax_topo_mz = fig.add_subplot(sub_a[1, 0])
    ax_topo_pc = fig.add_subplot(sub_a[1, 1])
    ax_topo_cb = fig.add_subplot(sub_a[1, 2])
    ax_a_foot  = fig.add_subplot(sub_a[2, :])
    ax_a_foot.axis("off")

    vmin_t = min(occ_profiles["mz"].min(), occ_profiles["pc"].min()) - 0.15
    vmax_t = max(occ_profiles["mz"].max(), occ_profiles["pc"].max()) + 0.15
    norm_t = mpl.colors.Normalize(vmin=vmin_t, vmax=vmax_t)
    cmap_t = mpl.colormaps["YlOrRd"]

    im_t = draw_topomap(ax_topo_mz, pts_2d, occ_profiles["mz"], chs, cmap_t, norm_t, "Mumtaz")
    draw_topomap(ax_topo_pc, pts_2d, occ_profiles["pc"], chs, cmap_t, norm_t, "PRED+CT")

    cb_t = plt.colorbar(im_t, cax=ax_topo_cb)
    cb_t.ax.tick_params(labelsize=6.8, width=0.6, length=2.2)
    cb_t.outline.set_linewidth(0.6)
    cb_t.set_label("Share (%)", fontsize=7.2, labelpad=2)

    ax_a_foot.text(0.48, 0.45,
                   f"|Net IG| vs. Occlusion: r = {r_mz:.2f} (Mumtaz), {r_pc:.2f} (PRED+CT)",
                   ha="center", va="center", fontsize=6.7, color="#000000",
                   bbox=dict(facecolor="#F8F8F8", edgecolor="#DDDDDD", linewidth=0.5, pad=2.0))

    sub_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[0.10, 1.0], hspace=0.04)
    ax_b_title = fig.add_subplot(sub_b[0, 0])
    ax_b_title.axis("off")
    ax_b_title.text(0.0, 1.08, "(b) Spectral attribution profile", ha="left", va="bottom",
                    fontsize=9.0, fontweight="bold", clip_on=False)
    ax_b = fig.add_subplot(sub_b[1, 0])

    xb = np.arange(len(bands), dtype=float)
    w = 0.36
    ax_b.bar(xb - w / 2, mz_mean, width=w, color=COLOR_CONV, alpha=0.72, edgecolor=COLOR_CONV, linewidth=0.8, label="Mumtaz", zorder=2)
    ax_b.bar(xb + w / 2, pc_mean, width=w, color=COLOR_PE, alpha=0.72, edgecolor=COLOR_PE, linewidth=0.8, label="PRED+CT", zorder=2)

    offsets = np.linspace(-0.08, 0.08, len(ARCH_LIST))
    arch_handles = []
    for a_i, (_, a_lbl, mk) in enumerate(ARCH_LIST):
        ax_b.scatter(xb - w / 2 + offsets[a_i], band_profiles["mz"][a_i],
                     marker=mk, s=18, color="#005F50", edgecolor="white", linewidth=0.45, zorder=4)
        ax_b.scatter(xb + w / 2 + offsets[a_i], band_profiles["pc"][a_i],
                     marker=mk, s=18, color="#1E2F4A", edgecolor="white", linewidth=0.45, zorder=4)
        arch_handles.append(Line2D([0], [0], marker=mk, color="none", mfc="#444444", mec="white", ms=4.3, label=a_lbl))

    al_idx = bands.index("alpha")
    ax_b.text(al_idx - w / 2 - 0.04, band_profiles["mz"][:, al_idx].max() + 1.8, f"{mz_mean[al_idx]:.1f}%",
              ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#000000")
    ax_b.text(al_idx + w / 2 + 0.04, band_profiles["pc"][:, al_idx].max() + 1.8, f"{pc_mean[al_idx]:.1f}%",
              ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#000000")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(BAND_DISPLAY, fontsize=7.2)
    ax_b.set_ylabel("Per-bin IG-mean share (%)", fontsize=8.0)
    ax_b.set_ylim(0, 60.0)
    ax_b.tick_params(axis="y", labelsize=7.2, width=0.7, length=2.8)
    ax_b.tick_params(axis="x", width=0.7, length=2.8)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_linewidth(0.8)
    ax_b.spines["bottom"].set_linewidth(0.8)

    bar_handles, _ = ax_b.get_legend_handles_labels()
    leg1 = ax_b.legend(handles=bar_handles, loc="upper left", frameon=True, framealpha=0.90,
                       edgecolor="#DDDDDD", fontsize=6.3, handlelength=1.4, borderpad=0.35)
    ax_b.add_artist(leg1)
    ax_b.legend(handles=arch_handles, loc="upper right", frameon=True, framealpha=0.90,
                edgecolor="#DDDDDD", fontsize=6.0, ncol=1, title="Architectures",
                title_fontsize=6.2, handletextpad=0.3, borderpad=0.35)

    pdf_path = OUT_DIR / "figure_5.pdf"
    png_path = OUT_DIR / "figure_5.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {pdf_path}\nSaved: {png_path}")


if __name__ == "__main__":
    main()
