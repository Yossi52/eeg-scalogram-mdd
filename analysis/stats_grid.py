"""
Statistical tests for the 4x5 architectural grid and Mumtaz augmentation sweep.

Reads directly from the released CSVs in `results/` (no checkpoints required):
  - results/subject_predictions_long.csv

Computes:
  1. Subject-clustered binomial GEE (exchangeable working correlation, Sum coding):
       correct ~ C(conv, Sum) * C(PE, Sum) + C(seed, Treatment("42"))
     on both the parameter-matched 3x5 grid (`main_3x5`: specfirst, tempfirst, rectmatch26k)
     and the full 4x5 grid (`full_4x5`: including rect100k), with both `robust` sandwich
     and small-sample `bias_reduced` (Mancl-DeRouen) covariance estimators.
     (Skip with `--skip-gee` if `statsmodels` is not installed.)
  2. Grid cell interaction residuals in subject-level accuracy (percentage points)
     and cross-cohort Pearson r for both 3x5 and 4x5 grids.
  3. Paired DeLong tests (midrank implementation, 95% CI, Holm-Bonferroni corrected):
       - Within each conv, 3D PE vs. the other four PE variants (seed-averaged probs, k=4).
       - Within each conv, four active PEs vs. None (seed-averaged probs, k=4).
       - Under 3D PE, pairwise conv comparisons (seed-averaged probs, k=6).
       - Four representative grid models vs. seven baselines (seed-averaged probs, k=7).
       - Mumtaz seed-42 augmentation sweep (15 combinations vs. mz_specfirst_pe3d).

Usage:
  python analysis/stats_grid.py
  python analysis/stats_grid.py --results-dir results --out-dir outputs/analysis/stats
  python analysis/stats_grid.py --skip-gee
"""
import argparse
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
CONV_MAIN = ("specfirst", "tempfirst", "rectmatch26k")
CONV_FULL = ("specfirst", "tempfirst", "rectmatch26k", "rect100k")
PE_LEVELS = ("pe3d", "pe2d", "pe3dshuf", "pelearn", "penone")
ACTIVE_PES = ("pe3d", "pe2d", "pe3dshuf", "pelearn")
REP_GRID = ("specfirst_pe3d", "specfirst_penone", "tempfirst_pe3d", "rectmatch26k_pe3d")
SEEDS = (42, 43, 44)


def p_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and xs[j] == xs[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def delong_paired(y: np.ndarray, a: np.ndarray, b: np.ndarray):
    pos = y == 1
    neg = y == 0
    m, n = int(pos.sum()), int(neg.sum())
    placements = []
    for s in (a, b):
        tx, ty, tz = midrank(s[pos]), midrank(s[neg]), midrank(s)
        v10 = (tz[pos] - tx) / n
        v01 = 1.0 - (tz[neg] - ty) / m
        placements.append((float(v10.mean()), v10, v01))
    auc_a, auc_b = placements[0][0], placements[1][0]
    s10 = np.cov(np.vstack([placements[0][1], placements[1][1]])) / m
    s01 = np.cov(np.vstack([placements[0][2], placements[1][2]])) / n
    cov = s10 + s01
    diff = auc_a - auc_b
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 0.0:
        return (auc_a, auc_b), diff, 0.0, 1.0
    se = math.sqrt(var)
    return (auc_a, auc_b), diff, se, p_two_sided(diff / se)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    k = len(p)
    adj = np.empty(k, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (k - rank) * p[idx]))
        adj[idx] = running
    return adj


def parse_grid_df(sp: pd.DataFrame) -> pd.DataFrame:
    grid = sp[(sp["kind"] == "grid") & (sp["seed"].isin(SEEDS))].copy()
    parts = grid["run"].str.split("_", expand=True)
    # run pattern: {mz|pc}_{conv}_{pe}
    grid["conv"] = parts[1]
    grid["PE"] = parts[2]
    assert set(grid["conv"].unique()) == set(CONV_FULL)
    assert set(grid["PE"].unique()) == set(PE_LEVELS)
    return grid


def seed_mean_wide(grid_ds: pd.DataFrame, runs):
    sub = grid_ds[grid_ds["run"].isin(runs)].copy()
    subj_lbl = sub.groupby("subject")["label"].agg(lambda s: int(s.iloc[0]))
    piv = sub.pivot_table(index="subject", columns="run", values="prob_mdd", aggfunc="mean")
    piv["label"] = subj_lbl.reindex(piv.index)
    return piv.sort_index()


def run_gee(grid: pd.DataFrame) -> pd.DataFrame:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    rows = []
    for ds in ("mumtaz", "predct"):
        for analysis, convs in (("main_3x5", CONV_MAIN), ("full_4x5", CONV_FULL)):
            g = grid[(grid["dataset"] == ds) & (grid["conv"].isin(convs))].copy()
            g["seed"] = g["seed"].astype(str)
            mod = smf.gee(
                'correct ~ C(conv, Sum) * C(PE, Sum) + C(seed, Treatment("42"))',
                groups="subject",
                data=g,
                family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable(),
            )
            for cov_type in ("robust", "bias_reduced"):
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    res = mod.fit(cov_type=cov_type)
                tab = res.wald_test_terms(scalar=True).summary_frame()
                warn_str = ";".join(sorted({x.category.__name__ for x in w}))
                for term in tab.index:
                    if "seed" in term or term == "Intercept":
                        continue
                    rows.append(
                        dict(
                            dataset=ds,
                            analysis=analysis,
                            cov_type=cov_type,
                            term=term,
                            chi2=float(tab.loc[term, "chi2"]),
                            df=int(tab.loc[term, "df constraint"]),
                            p=float(tab.loc[term, "P>chi2"]),
                            n_obs=len(g),
                            n_subj=int(g["subject"].nunique()),
                            converged=bool(res.converged),
                            warnings=warn_str,
                        )
                    )
    return pd.DataFrame(rows)


def run_delong_pe(grid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds, pre in (("mumtaz", "mz"), ("predct", "pc")):
        gds = grid[grid["dataset"] == ds]
        for c in CONV_FULL:
            runs = [f"{pre}_{c}_{p}" for p in PE_LEVELS]
            wide = seed_mean_wide(gds, runs)
            y = wide["label"].to_numpy()
            block = []
            for p in PE_LEVELS[1:]:
                a = wide[f"{pre}_{c}_pe3d"].to_numpy()
                b = wide[f"{pre}_{c}_{p}"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                (auc_3d, auc_other), d, se, pv = delong_paired(y[ok], a[ok], b[ok])
                block.append(
                    dict(
                        dataset=ds,
                        conv=c,
                        contrast=f"pe3d vs {p}",
                        n=int(ok.sum()),
                        auc_3d=auc_3d,
                        auc_other=auc_other,
                        dAUC=d,
                        ci_lo=d - 1.96 * se,
                        ci_hi=d + 1.96 * se,
                        p=pv,
                    )
                )
            for r, h in zip(block, holm([r["p"] for r in block])):
                r["p_holm"] = float(h)
            rows.extend(block)
    return pd.DataFrame(rows)


def run_delong_conv(grid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds, pre in (("mumtaz", "mz"), ("predct", "pc")):
        gds = grid[grid["dataset"] == ds]
        runs = [f"{pre}_{c}_pe3d" for c in CONV_FULL]
        wide = seed_mean_wide(gds, runs)
        y = wide["label"].to_numpy()
        block = []
        for i in range(len(CONV_FULL)):
            for j in range(i + 1, len(CONV_FULL)):
                c1, c2 = CONV_FULL[i], CONV_FULL[j]
                a = wide[f"{pre}_{c1}_pe3d"].to_numpy()
                b = wide[f"{pre}_{c2}_pe3d"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                (auc1, auc2), d, se, pv = delong_paired(y[ok], a[ok], b[ok])
                block.append(
                    dict(
                        dataset=ds,
                        pe="pe3d",
                        contrast=f"{c1} vs {c2}",
                        n=int(ok.sum()),
                        auc_1=auc1,
                        auc_2=auc2,
                        dAUC=d,
                        ci_lo=d - 1.96 * se,
                        ci_hi=d + 1.96 * se,
                        p=pv,
                    )
                )
        for r, h in zip(block, holm([r["p"] for r in block])):
            r["p_holm"] = float(h)
        rows.extend(block)
    return pd.DataFrame(rows)


def run_delong_aug(sp: pd.DataFrame) -> pd.DataFrame:
    base = (
        sp[(sp["run"] == "mz_specfirst_pe3d") & (sp["seed"] == 42)]
        .sort_values("subject")
        .reset_index(drop=True)
    )
    augs = sp[(sp["kind"] == "augmentation") & (sp["seed"] == 42)].copy()
    y = base["label"].to_numpy()
    p0 = base["prob_mdd"].to_numpy()
    rows = []
    for run in sorted(augs["run"].unique()):
        sub = augs[augs["run"] == run].sort_values("subject").reset_index(drop=True)
        assert np.array_equal(sub["subject"].to_numpy(), base["subject"].to_numpy())
        (auc_aug, auc_base), d, se, pv = delong_paired(y, sub["prob_mdd"].to_numpy(), p0)
        rows.append(
            dict(
                aug=str(sub["model"].iloc[0]),
                run=run,
                n=len(base),
                auc_aug=auc_aug,
                auc_no_aug=auc_base,
                dAUC=d,
                ci_lo=d - 1.96 * se,
                ci_hi=d + 1.96 * se,
                p=pv,
            )
        )
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df["p"].to_numpy())
    return df.sort_values("auc_aug", ascending=False).reset_index(drop=True)


def run_delong_pe_vs_none(grid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds, pre in (("mumtaz", "mz"), ("predct", "pc")):
        gds = grid[grid["dataset"] == ds]
        for c in CONV_FULL:
            runs = [f"{pre}_{c}_{p}" for p in PE_LEVELS]
            wide = seed_mean_wide(gds, runs)
            y = wide["label"].to_numpy()
            block = []
            for p in ACTIVE_PES:
                a = wide[f"{pre}_{c}_{p}"].to_numpy()
                b = wide[f"{pre}_{c}_penone"].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                (auc_pe, auc_none), d, se, pv = delong_paired(y[ok], a[ok], b[ok])
                block.append(
                    dict(
                        dataset=ds,
                        conv=c,
                        contrast=f"{p} vs penone",
                        n=int(ok.sum()),
                        auc_pe=auc_pe,
                        auc_none=auc_none,
                        dAUC=d,
                        ci_lo=d - 1.96 * se,
                        ci_hi=d + 1.96 * se,
                        p=pv,
                    )
                )
            for r, h in zip(block, holm([r["p"] for r in block])):
                r["p_holm"] = float(h)
            rows.extend(block)
    return pd.DataFrame(rows)


def run_delong_baselines(sp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ds, pre in (("mumtaz", "mz"), ("predct", "pc")):
        sub = sp[(sp["dataset"] == ds) & (sp["seed"].isin(SEEDS))]
        bl_runs = sorted(sub[sub["kind"] == "baseline"]["run"].unique())
        rep_runs = [f"{pre}_{r}" for r in REP_GRID]
        wide = seed_mean_wide(sub, bl_runs + rep_runs)
        y = wide["label"].to_numpy()
        for gr in rep_runs:
            block = []
            for br in bl_runs:
                a = wide[gr].to_numpy()
                b = wide[br].to_numpy()
                ok = np.isfinite(a) & np.isfinite(b)
                (auc_grid, auc_bl), d, se, pv = delong_paired(y[ok], a[ok], b[ok])
                block.append(
                    dict(
                        dataset=ds,
                        grid_run=gr,
                        baseline_run=br,
                        n=int(ok.sum()),
                        auc_grid=auc_grid,
                        auc_baseline=auc_bl,
                        dAUC=d,
                        ci_lo=d - 1.96 * se,
                        ci_hi=d + 1.96 * se,
                        p=pv,
                    )
                )
            for r, h in zip(block, holm([r["p"] for r in block])):
                r["p_holm"] = float(h)
            rows.extend(block)
    return pd.DataFrame(rows)


def compute_interaction_residuals(grid: pd.DataFrame):
    cell_rows = []
    summary_rows = []
    for analysis, convs in (("main_3x5", CONV_MAIN), ("full_4x5", CONV_FULL)):
        res_by_ds = {}
        for ds in ("mumtaz", "predct"):
            sub = grid[(grid["dataset"] == ds) & (grid["conv"].isin(convs))]
            acc = sub.pivot_table(index="conv", columns="PE", values="correct", aggfunc="mean")
            acc = acc.reindex(index=list(convs), columns=list(PE_LEVELS))
            resid = acc - acc.mean(axis=1).to_numpy()[:, None] - acc.mean(axis=0).to_numpy()[None, :] + float(acc.to_numpy().mean())
            res_by_ds[ds] = resid
            for c in convs:
                for p in PE_LEVELS:
                    cell_rows.append(
                        dict(
                            dataset=ds,
                            analysis=analysis,
                            conv=c,
                            PE=p,
                            acc=float(acc.loc[c, p]),
                            residual_pp=float(resid.loc[c, p]) * 100.0,
                        )
                    )
        mz_vals = res_by_ds["mumtaz"].to_numpy().ravel()
        pc_vals = res_by_ds["predct"].to_numpy().ravel()
        summary_rows.append(
            dict(
                analysis=analysis,
                mumtaz_max_abs_pp=float(np.abs(mz_vals).max()) * 100.0,
                predct_max_abs_pp=float(np.abs(pc_vals).max()) * 100.0,
                pearson_r=float(np.corrcoef(mz_vals, pc_vals)[0, 1]),
            )
        )
    return pd.DataFrame(cell_rows), pd.DataFrame(summary_rows)


def _format_delong_summary(name: str, df: pd.DataFrame) -> str:
    return (
        f"{name:38s} | k={len(df):2d} | "
        f"dAUC: {df['dAUC'].min():+.3f}, {df['dAUC'].max():+.3f} | "
        f"95% CI: {df['ci_lo'].min():+.3f}, {df['ci_hi'].max():+.3f} | "
        f"min p={df['p'].min():.3f} | min Holm={df['p_holm'].min():.3f}"
    )


def main():
    parser = argparse.ArgumentParser(description="GEE, interaction residuals, and paired DeLong tests on released CSVs.")
    parser.add_argument("--results-dir", type=Path, default=REPO / "results")
    parser.add_argument("--out-dir", type=Path, default=REPO / "outputs" / "analysis" / "stats")
    parser.add_argument("--skip-gee", action="store_true", help="Skip GEE Wald tests (useful when statsmodels is unavailable).")
    args = parser.parse_args()

    sp_path = args.results_dir / "subject_predictions_long.csv"
    sp = pd.read_csv(sp_path)
    grid = parse_grid_df(sp)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_gee:
        gee_df = run_gee(grid)
        gee_df.to_csv(args.out_dir / "grid_gee_wald.csv", index=False)
        print("=== Subject-Clustered GEE Wald Tests (p-values) ===")
        piv = gee_df.pivot_table(index=["dataset", "analysis", "term"], columns="cov_type", values="p")
        print(piv.round(4).to_string())
        print()
    else:
        print("=== Subject-Clustered GEE Wald Tests (skipped via --skip-gee) ===\n")

    resid_cells_df, resid_sum_df = compute_interaction_residuals(grid)
    dl_pe_df = run_delong_pe(grid)
    dl_pe_none_df = run_delong_pe_vs_none(grid)
    dl_conv_df = run_delong_conv(grid)
    dl_bl_df = run_delong_baselines(sp)
    dl_aug_df = run_delong_aug(sp)

    resid_cells_df.to_csv(args.out_dir / "grid_interaction_residuals.csv", index=False)
    dl_pe_df.to_csv(args.out_dir / "grid_delong_pe.csv", index=False)
    dl_pe_none_df.to_csv(args.out_dir / "grid_delong_pe_vs_none.csv", index=False)
    dl_conv_df.to_csv(args.out_dir / "grid_delong_conv.csv", index=False)
    dl_bl_df.to_csv(args.out_dir / "baseline_delong.csv", index=False)
    dl_aug_df.to_csv(args.out_dir / "aug_delong.csv", index=False)

    print("=== Grid Interaction Residuals (subject-level accuracy, pp) ===")
    print(resid_sum_df.round(4).to_string(index=False))

    print("\n=== Table S6 Paired DeLong Summary (seed-averaged probabilities) ===")
    for ds in ("mumtaz", "predct"):
        print(f"\n[{ds.upper()}]")
        print(_format_delong_summary("3D PE vs. other 4 PEs", dl_pe_df[dl_pe_df["dataset"] == ds]))
        print(_format_delong_summary("Active PEs vs. None (4x4)", dl_pe_none_df[dl_pe_none_df["dataset"] == ds]))
        print(_format_delong_summary("Pairwise conv. (under 3D PE)", dl_conv_df[dl_conv_df["dataset"] == ds]))
        print(_format_delong_summary("4 rep. grid models vs. 7 baselines", dl_bl_df[dl_bl_df["dataset"] == ds]))

    print("\n=== Paired DeLong: Augmentation Sweep vs No Aug (Mumtaz, seed 42) ===")
    print(_format_delong_summary("15 augs vs. No Aug", dl_aug_df))
    cols = ["aug", "auc_aug", "dAUC", "ci_lo", "ci_hi", "p", "p_holm"]
    print(dl_aug_df[cols].round(4).to_string(index=False))
    print(f"\nSaved CSVs to: {args.out_dir}")


if __name__ == "__main__":
    main()
