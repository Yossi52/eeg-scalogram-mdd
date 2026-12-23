"""Embeddings, attention and prediction check from trained checkpoints (Section 4.5; no training).

For {mz,pc}_{specfirst_pe3d, tempfirst_pe3d, rectmatch26k_pe3d, specfirst_penone} x seeds 42/43/44 (24 runs), every
fold checkpoint is loaded and the test segments are z-scored with norm_mean/norm_std of folds.csv (model.eval()).
Outputs per run (test segments; subject value = mean over that subject's test segments), in $OUT_DIR/analysis/embeddings:
  1. check: recomputed subject mean softmax[:,1] vs subjects.csv prob_mdd_mean, max|diff| < 1e-4 (asserted)
  2. embeddings: channel mean of the spatial_tf.encoder output (the 64-d vector before dropout/fc), per segment and
     subject (input of t-SNE and 1-NN); token_proj output tokens (19 x 64) per subject
  3. attention: encoder.layers[0].self_attn(need_weights=True, average_attn_weights=False) on the encoder input
     (tokens + PE). With norm_first=False this is the attention of the forward pass. A[b,h,i,j] = query i -> key j.
Requires: $OUT_DIR/checkpoints and $OUT_DIR/results from src/train.py (or --results pointing to the run folders).
Usage: python analysis/extract_embeddings_attention.py
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'preprocess')]
from models import build_model, CHANNEL_NAMES, _ELECTRODE_COORDS_2D, _ELECTRODE_COORDS_CM, \
    _build_normalized_coords, _build_normalized_coords_2d                          # noqa: E402
from specs import SPECS                                                              # noqa: E402
from dataset import load_subject_records, build_losocv_splits                        # noqa: E402
import train                                                                         # noqa: E402  (paths and split function)
import scalogram_pipeline as SP                                                      # noqa: E402

OUT = train.OUT_DIR / 'analysis' / 'embeddings'
CKPT = train.OUT_DIR / 'checkpoints'
RES = Path(sys.argv[sys.argv.index('--results') + 1]) if '--results' in sys.argv else train.OUT_DIR / 'results'
CONFIGS = ['specfirst_pe3d', 'tempfirst_pe3d', 'rectmatch26k_pe3d', 'specfirst_penone']
RUNS = [f'{d}_{c}' for d in ('mz', 'pc') for c in CONFIGS]
SEEDS = [42, 43, 44]
BATCH, TOL = 8, 1e-4
BANDS = [('delta', 1, 4), ('theta', 4, 8), ('alpha', 8, 13), ('beta', 13, 30), ('gamma', 30, 40)]
_, FREQS = SP.get_cwt_scales('cmor1.5-1.0', 256, 1.0, 40.0, 128)   # scalogram settings; index 0 = 40 Hz -> 127 = 1 Hz
BAND_IDX = [np.where((FREQS >= lo) & ((FREQS < hi) if hi < 40 else (FREQS <= hi)))[0] for _, lo, hi in BANDS]
assert sum(len(b) for b in BAND_IDX) == 128


def splits_for(run, seed):
    if run.startswith('mz_'):
        recs = load_subject_records(train.DATA_ROOTS[320], verbose=False)
        return [(f + 1, te) for f, (_, te) in enumerate(build_losocv_splits(recs, artifact='remove'))]
    split_file = REPO / 'results' / f'predct_splits_seed{seed}.csv'
    recs = load_subject_records(train.PREDCT_ROOT, verbose=False)
    keep = set(pd.read_csv(split_file).subject)
    recs = [r for r in recs if r.group_key in keep]
    return [(f + 1, te) for f, (_, te, _) in enumerate(train.predct_splits(recs, split_file, 'remove'))]


def target(logits):
    return logits[:, 1] - logits[:, 0]


def summarize(a):
    """a: (B,19,1,128,320) attribution -> per-segment summaries (used by extract_attribution.py)."""
    a = a[:, :, 0]
    ab = a.abs()
    cf_abs, cf_sgn = ab.mean(-1), a.mean(-1)                                  # (B,19,128)
    band = lambda x: torch.stack([x[..., torch.as_tensor(i, device=x.device)].mean(-1) for i in BAND_IDX], -1)
    return dict(ch_abs=ab.mean((-1, -2)), ch_signed=a.mean((-1, -2)), chfreq_abs=cf_abs, chfreq_signed=cf_sgn,
                chband_abs=band(cf_abs), chband_signed=band(cf_sgn))


def run_one(run, seed, device):
    spec = SPECS['mz_' + run[3:]]
    rdir = RES / f'{run}_seed{seed}'
    folds = pd.read_csv(rdir / 'folds.csv').set_index('fold')
    saved = pd.read_csv(rdir / 'subjects.csv').set_index('subject')
    seg_rows, subj_rows, store = [], [], {k: [] for k in ('emb_seg', 'emb_subj', 'tok_subj', 'attn_subj', 'attn_mean_subj',
                                                           'recv_incl_subj', 'recv_excl_subj')}
    for fold, test_ds in splits_for(run, seed):
        fr = folds.loc[fold]
        gks = list(dict.fromkeys(e[3] for e in test_ds._index))
        assert ';'.join(gks) == fr.test_subject, (run, seed, fold, 'test subjects differ from folds.csv')
        mean, std = float(fr.norm_mean), float(fr.norm_std)
        m = build_model('baseline', conv_mode=spec['conv_mode'], pe_mode=spec['pe_mode']).to(device)
        m.load_state_dict(torch.load(CKPT / f'{run}_seed{seed}_fold{fold:02d}.pt', map_location=device))
        m.eval()
        cap = {}
        h1 = m.token_proj.register_forward_hook(lambda mod, i, o: cap.__setitem__('tok', o))
        h2 = m.spatial_tf.encoder.register_forward_pre_hook(lambda mod, args: cap.__setitem__('enc_in', args[0]))
        h3 = m.spatial_tf.encoder.register_forward_hook(lambda mod, i, o: cap.__setitem__('enc_out', o))
        loader = torch.utils.data.DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=2)
        F = {k: [] for k in ('prob', 'emb', 'tok', 'attn', 'gk', 'seg', 'lab')}
        pos = 0
        for X, Y, G in loader:
            B = X.size(0)
            x = ((X.to(device).float() - mean) / std)
            with torch.no_grad():
                logits = m(x)
                F['prob'].append(torch.softmax(logits.float(), 1)[:, 1].cpu())
                F['emb'].append(cap['enc_out'].mean(1).cpu())
                F['tok'].append(cap['tok'].view(B, 19, -1).cpu())
                attn = m.spatial_tf.encoder.layers[0].self_attn(cap['enc_in'], cap['enc_in'], cap['enc_in'],
                                                                need_weights=True, average_attn_weights=False)[1]
                F['attn'].append(attn.cpu())
            idx = test_ds._index[pos:pos + B]; pos += B
            assert [e[3] for e in idx] == list(G)
            F['gk'] += list(G); F['seg'] += [e[1] for e in idx]; F['lab'] += Y.tolist()
        for h in (h1, h2, h3):
            h.remove()
        prob = torch.cat(F['prob']).numpy(); emb = torch.cat(F['emb']).numpy()
        tok = torch.cat(F['tok']).numpy(); att = torch.cat(F['attn']).numpy()
        gk = np.array(F['gk'])
        for i in range(len(gk)):
            seg_rows.append(dict(subject=gk[i], fold=fold, seg_index=F['seg'][i], label=F['lab'][i],
                                 prob_mdd=prob[i], pred=int(prob[i] >= 0.5)))
        store['emb_seg'].append(emb)
        for s in gks:
            sel = gk == s
            p = float(prob[sel].mean()); ps = float(saved.loc[s, 'prob_mdd_mean'])
            subj_rows.append(dict(subject=s, label=int(np.array(F['lab'])[sel][0]), fold=fold, n_seg=int(sel.sum()),
                                  prob_mdd_recomputed=p, prob_mdd_saved=ps, max_diff=abs(p - ps), pred=int(p >= 0.5)))
            a = att[sel].mean(0)                                   # (2,19,19)
            am = a.mean(0)                                         # (19,19)
            off = ~np.eye(19, dtype=bool)
            store['emb_subj'].append(emb[sel].mean(0)); store['tok_subj'].append(tok[sel].mean(0))
            store['attn_subj'].append(a); store['attn_mean_subj'].append(am)
            store['recv_incl_subj'].append(am.mean(0))                                    # key j: mean over queries, incl. diagonal
            store['recv_excl_subj'].append(np.array([am[off[:, j], j].mean() for j in range(19)]))  # excl. diagonal
        del m
        torch.cuda.empty_cache()
    S = pd.DataFrame(subj_rows); Sg = pd.DataFrame(seg_rows)
    assert len(S) == len(saved) and set(S.subject) == set(saved.index)
    md = float(S.max_diff.max())
    assert md < TOL, f'{run} seed {seed}: max|diff| {md:.3g} >= {TOL}'
    f32 = lambda v: np.asarray(v, dtype=np.float32)
    arrays = dict(
        subjects=S.subject.values.astype(str), subj_label=S.label.values, subj_fold=S.fold.values,
        subj_prob_mdd=f32(S.prob_mdd_recomputed), subj_pred=S.pred.values,
        seg_subject=Sg.subject.values.astype(str), seg_fold=Sg.fold.values, seg_index=Sg.seg_index.values,
        seg_label=Sg.label.values, seg_prob_mdd=f32(Sg.prob_mdd), seg_pred=Sg.pred.values,
        emb_seg=f32(np.concatenate(store['emb_seg'])), emb_subj=f32(store['emb_subj']), tokens_subj=f32(store['tok_subj']),
        attn_heads_subj=f32(store['attn_subj']), attn_mean_subj=f32(store['attn_mean_subj']),
        received_attention_incl_diag=f32(store['recv_incl_subj']), received_attention_excl_diag=f32(store['recv_excl_subj']),
        freqs_hz=f32(FREQS))
    np.savez_compressed(OUT / f'{run}_seed{seed}.npz', **arrays)
    S[['subject', 'label', 'fold', 'n_seg', 'prob_mdd_recomputed', 'prob_mdd_saved', 'max_diff', 'pred']].to_csv(
        OUT / f'{run}_seed{seed}_subjects.csv', index=False)
    Sg.to_csv(OUT / f'{run}_seed{seed}_segments.csv', index=False)
    return dict(run=run, seed=seed, n_subj=len(S), n_seg=len(Sg), max_abs_diff=md, passed=md < TOL)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    device = torch.device('cuda')
    summ_f = OUT / 'verification_summary.csv'
    done = pd.read_csv(summ_f) if summ_f.exists() else pd.DataFrame()
    rows = done.to_dict('records')
    for run in RUNS:
        for seed in SEEDS:
            if (OUT / f'{run}_seed{seed}.npz').exists() and any(r['run'] == run and r['seed'] == seed for r in rows):
                print(f'skip {run} seed {seed} (exists)', flush=True); continue
            t = time.time()
            r = run_one(run, seed, device); r['seconds'] = round(time.time() - t, 1); rows.append(r)
            pd.DataFrame(rows).to_csv(summ_f, index=False)
            print(f"{run} seed {seed}: subj {r['n_subj']} seg {r['n_seg']} max|diff| {r['max_abs_diff']:.2e} "
                  f"({r['seconds']}s)", flush=True)
    D = pd.DataFrame(rows)
    meta = dict(
        created=time.strftime('%Y-%m-%d %H:%M:%S'), CHANNEL_NAMES=CHANNEL_NAMES,
        coords_2d_raw={c: list(_ELECTRODE_COORDS_2D[c]) for c in CHANNEL_NAMES},
        coords_3d_cm_raw={c: list(_ELECTRODE_COORDS_CM[c]) for c in CHANNEL_NAMES},
        coords_2d_normalized=_build_normalized_coords_2d().tolist(), coords_3d_normalized=_build_normalized_coords().tolist(),
        coords_note='src/models.py. raw 2D: x left (0) -> right (1), y occipital (0) -> frontal (1). normalized = PE input ([-1,1] min-max).',
        freqs_hz=[float(f) for f in FREQS], freqs_note='scalogram frequency axis: index 0 = 40 Hz -> index 127 = 1 Hz (log spacing, cmor1.5-1.0, fs 256)',
        bands={n: [lo, hi] for n, lo, hi in BANDS}, band_bin_index={n: b.tolist() for (n, _, _), b in zip(BANDS, BAND_IDX)},
        band_note='band = frequency bins in [lo, hi) ([30, 40] for gamma); channel x band = mean of the channel x frequency values over those bins',
        runs=RUNS, seeds=SEEDS, n_runs=len(D),
        verification=dict(tolerance=TOL, all_passed=bool(D.passed.all()), max_abs_diff_overall=float(D.max_abs_diff.max()),
                          per_run={f"{r.run}_seed{r.seed}": float(r.max_abs_diff) for r in D.itertuples()}),
        normalization='x_z = (x - norm_mean) / norm_std from results/{run}_seed{S}/folds.csv (training statistics per fold)',
        embedding='channel mean of the spatial_tf.encoder output (B,19,64) = 64-d vector before dropout/fc. tokens_subj = token_proj output (19,64), subject mean',
        attention=('encoder.layers[0].self_attn, need_weights=True, average_attn_weights=False, input = tokens + PE. '
                   'attn[h,i,j] = weight of query i on key j (rows sum to 1). received_attention_*[j] = column j of the '
                   'head-mean matrix averaged over queries (incl_diag: all 19 i, excl_diag: the 18 i != j)'),
        npz_keys_order='subjects/subj_* in subject order (by fold); seg_* in emb_seg row order',
    )
    (OUT / 'meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print('all passed:', meta['verification']['all_passed'], 'max|diff|', meta['verification']['max_abs_diff_overall'])
    assert meta['verification']['all_passed'] and len(D) == len(RUNS) * len(SEEDS)


if __name__ == '__main__':
    main()
