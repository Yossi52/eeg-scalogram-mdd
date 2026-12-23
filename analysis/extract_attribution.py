"""Channel occlusion and IG-mean attribution from trained checkpoints (Section 4.5; no training).

Target t = logit[:,1] - logit[:,0]; inputs z-scored with the fold norm_mean/norm_std; model.eval().
  igmean: Integrated Gradients with the mean training scalogram of the fold as baseline (all training segments of
          the fold, validation subjects excluded = the normalisation set; label-agnostic), m=16,
          alpha_k=(k+0.5)/16 (k=0..15). Completeness reference d = t(x) - t(xbar).
          (A zero baseline is uninformative here: the GroupNorm after the first convolution makes f(alpha x) ~ f(x).)
  occ   : channel occlusion. Channel c replaced by channel c of the mean training scalogram,
          delta_c = t(x) - t(x_occ,c) (positive = towards MDD).
Completeness relative error = |sum(attr) - d| / |d| per segment. Subject value = mean over its test segments.
Runs extract_embeddings_attention.py first (its npz files are used to cross-check segment order and probabilities).
Outputs: $OUT_DIR/analysis/attribution/{run}_seed{S}_attr.npz, completeness_summary.csv, meta.json
Usage: python analysis/extract_attribution.py smoke   -> mz_specfirst_pe3d seed 42 fold 1
       python analysis/extract_attribution.py run     -> all 24 runs (existing npz files are skipped)
"""
import json, sys, time
from collections import defaultdict
import numpy as np, pandas as pd, torch

import extract_embeddings_attention as V
from extract_embeddings_attention import REPO, SPECS, RUNS, SEEDS, BATCH, target, summarize, build_model, \
    load_subject_records, build_losocv_splits, train, CKPT, RES

OUT = train.OUT_DIR / 'analysis' / 'attribution'
OLD = V.OUT
IG_STEPS = 16
_SUMS = {}                                              # path -> (float64 sum, count, segment indices)


def splits_for(run, seed):
    """[(fold, train_ds, test_ds)]: the splits of extract_embeddings_attention.splits_for plus train_ds."""
    if run.startswith('mz_'):
        recs = load_subject_records(train.DATA_ROOTS[320], verbose=False)
        return [(f + 1, tr, te) for f, (tr, te) in enumerate(build_losocv_splits(recs, artifact='remove'))]
    split_file = REPO / 'results' / f'predct_splits_seed{seed}.csv'
    recs = load_subject_records(train.PREDCT_ROOT, verbose=False)
    keep = set(pd.read_csv(split_file).subject)
    recs = [r for r in recs if r.group_key in keep]
    return [(f + 1, tr, te) for f, (tr, te, _) in enumerate(train.predct_splits(recs, split_file, 'remove'))]


def subject_sum(path, seg_idxs):
    key = str(path)
    if key not in _SUMS:
        arr = np.load(path, mmap_mode='r')
        s = np.zeros(arr.shape[1:], np.float64)
        for i in seg_idxs:
            s += arr[i]
        _SUMS[key] = (s, len(seg_idxs), tuple(seg_idxs))
    assert _SUMS[key][2] == tuple(seg_idxs)
    return _SUMS[key][:2]


def train_entries(train_ds, val_keys):
    return [e for e in train_ds._index if e[3] not in val_keys]


def train_mean(entries):
    by_path = defaultdict(list)
    for p, i, _, _ in entries:
        by_path[p].append(i)
    tot, n = 0., 0
    for p, idx in by_path.items():
        s, c = subject_sum(p, idx)
        tot = tot + s; n += c
    return tot / n, n


def run_one(run, seed, device, method='igmean', only_fold=None):
    spec = SPECS['mz_' + run[3:]]
    folds = pd.read_csv(RES / f'{run}_seed{seed}' / 'folds.csv').set_index('fold')
    old = np.load(OLD / f'{run}_seed{seed}.npz')
    rows, A, occ, rel, dd, t_x, gks, segi = [], defaultdict(list), [], [], [], [], [], []
    t0 = time.time()
    for fold, train_ds, test_ds in splits_for(run, seed):
        if only_fold and fold != only_fold:
            continue
        fr = folds.loc[fold]
        val_keys = set(fr.val_subjects.split(';'))
        tr = train_entries(train_ds, val_keys)
        mean, std = float(fr.norm_mean), float(fr.norm_std)
        z = lambda X: (X.to(device).float() - mean) / std
        xbar_raw, n_tr = train_mean(tr)
        assert n_tr == fr.n_train_seg, (run, seed, fold, n_tr, fr.n_train_seg)
        xbar = z(torch.from_numpy(xbar_raw)[None])                         # (1,19,1,128,T)
        m = build_model('baseline', conv_mode=spec['conv_mode'], pe_mode=spec['pe_mode']).to(device)
        m.load_state_dict(torch.load(CKPT / f'{run}_seed{seed}_fold{fold:02d}.pt', map_location=device))
        m.eval()
        with torch.no_grad():
            t_bar = target(m(xbar))
        loader = torch.utils.data.DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=2)
        for X, Y, G in loader:
            x = z(X); B = x.size(0)
            with torch.no_grad():
                tx = target(m(x))
                o = []
                for c in range(19):
                    xo = x.clone(); xo[:, c] = xbar[0, c]
                    o.append(tx - target(m(xo)))
                occ.append(torch.stack(o, 1).cpu())
            gsum = torch.zeros_like(x)
            diff = x - xbar
            for k in range(IG_STEPS):
                xa = (xbar + ((k + 0.5) / IG_STEPS) * diff).requires_grad_(True)
                g, = torch.autograd.grad(target(m(xa)).sum(), xa)
                gsum += g
            attr = diff * gsum / IG_STEPS; d = tx - t_bar
            with torch.no_grad():
                rel.append(((attr.sum((1, 2, 3, 4)) - d).abs() / d.abs().clamp_min(1e-6)).cpu())
                dd.append(d.cpu()); t_x.append(tx.cpu())
                for k, v in summarize(attr).items():
                    A[k].append(v.cpu())
            gks += list(G)
        segi += [e[1] for e in test_ds._index]
        print(f'  {run} s{seed} fold {fold}: {time.time() - t0:.0f}s', flush=True) if fold % 10 == 0 else None
    rel = torch.cat(rel).numpy(); dd = torch.cat(dd).numpy(); t_x = torch.cat(t_x)
    occ = torch.cat(occ).numpy(); A = {k: torch.cat(v).numpy() for k, v in A.items()}
    gks = np.array(gks); segi = np.array(segi)
    # cross-check: same segments and model outputs as extract_embeddings_attention
    if only_fold is None:
        assert (gks == old['seg_subject']).all() and (segi == old['seg_index']).all()
    sel_old = np.isin(old['seg_subject'], gks)
    p_new = torch.softmax(torch.stack([torch.zeros_like(t_x), t_x], 1), 1)[:, 1].numpy()   # softmax[:,1] = σ(t)
    pdiff = float(np.abs(p_new - old['seg_prob_mdd'][sel_old]).max())
    assert pdiff < V.TOL, pdiff
    subs = np.array(list(dict.fromkeys(gks)))
    agg = lambda a: np.stack([a[gks == s].mean(0) for s in subs]).astype(np.float32)
    si = {s: i for i, s in enumerate(old['subjects'])}
    out = dict(subjects=subs, subj_label=old['subj_label'][[si[s] for s in subs]],
               subj_fold=old['subj_fold'][[si[s] for s in subs]], freqs_hz=old['freqs_hz'],
               seg_subject=gks, seg_index=segi, seg_target_logit_diff=t_x.numpy(), seg_delta=dd,
               seg_completeness_rel_err=rel.astype(np.float32),
               subj_completeness_rel_err_median=np.array([np.median(rel[gks == s]) for s in subs], np.float32),
               occ_delta_seg=occ.astype(np.float32), occ_delta_subj=agg(occ), occ_absdelta_subj=agg(np.abs(occ)),
               **{f'{method}_{k}': agg(v) for k, v in A.items()})
    r = dict(run=run, seed=seed, method=method, n_subj=len(subs), n_seg=len(gks), prob_max_abs_diff_vs_old=pdiff,
             rel_err_median=float(np.median(rel)), rel_err_p90=float(np.quantile(rel, .9)),
             rel_err_p95=float(np.quantile(rel, .95)), seconds=round(time.time() - t0, 1))
    return r, out


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    dev = torch.device('cuda')
    mode = sys.argv[1]
    if mode == 'smoke':
        print(run_one('mz_specfirst_pe3d', 42, dev, only_fold=1)[0], flush=True)
        return
    method = 'igmean'
    OUT.mkdir(parents=True, exist_ok=True)
    summ = OUT / 'completeness_summary.csv'
    done = pd.read_csv(summ).to_dict('records') if summ.exists() else []
    for run in RUNS:
        for seed in SEEDS:
            f = OUT / f'{run}_seed{seed}_attr.npz'
            if f.exists():
                continue
            r, out = run_one(run, seed, dev, method)
            np.savez_compressed(f, **out)
            done.append(r); pd.DataFrame(done).to_csv(summ, index=False)
            print(f"{run} seed {seed}: rel.err median {r['rel_err_median']:.4f} p90 {r['rel_err_p90']:.4f} "
                  f"prob diff {r['prob_max_abs_diff_vs_old']:.2e} ({r['seconds']}s)", flush=True)
        _SUMS.clear() if run == RUNS[3] else None            # clear the cache between Mumtaz and PRED+CT
    json.dump(dict(
        created=time.strftime('%Y-%m-%d %H:%M:%S'), method=method, target='logit[:,1]-logit[:,0]',
        description=__doc__, ig_steps=IG_STEPS,
        train_set='fold training segments = test and validation subjects excluded (folds.csv val_subjects; count asserted against n_train_seg)',
        occlusion='occ_delta = t(x) - t(x with channel c := channel c of the mean training scalogram); positive = towards MDD',
        summaries='per-segment summarize(attr) (_abs = mean |a|, _signed = mean a) -> subject mean',
        channel_names=list(V.CHANNEL_NAMES), bands=V.BANDS, band_bin_index=[b.tolist() for b in V.BAND_IDX],
        crosscheck='segment order and subjects equal to the embeddings npz (asserted); softmax probability difference < 1e-4 (asserted)',
        summary=pd.DataFrame(done).to_dict('records')), open(OUT / 'meta.json', 'w'), ensure_ascii=False, indent=1)
    assert len(done) == 24


if __name__ == '__main__':
    main()
