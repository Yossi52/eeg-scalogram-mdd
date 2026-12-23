"""Cross-validated training of the seven baselines on raw EEG, with the folds of the scalogram models.

Input: the filtered 256 Hz CSVs (data/mumtaz/csv, data/predct/csv), 19 channels in EEGPT order, 5 s segments of 1280
samples, the artifact mask of the scalogram metadata (segments with |x| > 100 uV removed), per-channel z-score with
training-subject statistics.

Shared harness rules (all models): the test and validation subjects of the scalogram models (Mumtaz: test = fold k
subject, validation = val_subjects of results/runs/mz_specfirst_pe3d_seed{S}/folds.csv, recomputed with the same rule
when absent; PRED+CT: role_f{k} of the split file), seeding fold_seed = seed * 1000 + fold, at most 100 epochs, early
stopping on validation loss (patience 10, min_delta 1e-5, NaN counts as no improvement), gradient clipping 1.0.
OneCycle steps per batch and ReduceLROnPlateau on validation loss. Best weights are kept in memory (no checkpoints).
Divergence (NaN) does not stop the run: it is recorded in folds.csv; if the best epoch never improves, the last weights
are tested and best_epoch = 0. Model-specific settings: configs.py.

Model-specific details:
  - EEG-Conformer: S&R augmentation of the official code (interaug) and non-finite gradient steps skipped.
  - ESNN, HybGNN: a per-fold input transform ('prep': resampling to 250 Hz etc.) applied once on the CPU.
  - HybGNN: the official auxiliary loss is added to the cross-entropy (validation loss = cross-entropy only).

Outputs: $OUT_DIR/results/{run}_seed{seed}/ config.json folds.csv epochs.csv segments.csv subjects.csv
         val_predictions.csv metrics.csv
Examples (after baselines/fetch_third_party.sh):
  python baselines/train_baselines.py --model bl_eegnex --seed 42
  python baselines/train_baselines.py --model bl_eegnex --seed 42 --dataset predct \
      --split_file results/predct_splits_seed42.csv --run_name pc_bl_eegnex
"""
from __future__ import annotations

import argparse, copy, hashlib, json, math, os, platform, resource, sys, time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

BL_DIR = Path(__file__).resolve().parent
REPO = BL_DIR.parent
sys.path[:0] = [str(BL_DIR), str(REPO / 'src'), str(BL_DIR / 'third_party' / 'HybGNN_DeprDetection')]
import seeding                                            # noqa: E402
from training_utils import full_metrics                    # noqa: E402
from data import (DATA_DIR, load_raw_records, dataframe_to_eegpt_order as _dataframe_to_eegpt_order,  # noqa: E402
                  segment_waveform as _segment_waveform, compute_channel_stats, load_eeg_csv, RawSubjectRecord,
                  CSV_TO_EEGPT, N_CH, N_T)
from configs import CONFIGS, NOTES                         # noqa: E402

OUT_DIR = Path(os.environ.get('OUT_DIR', REPO / 'outputs'))
REF_DIR = REPO / 'results' / 'runs'                        # released folds.csv of the scalogram models
CSV_DIR = DATA_DIR / 'mumtaz' / 'csv'
META_DIR = DATA_DIR / 'mumtaz' / 'scalograms_t320'         # artifact masks of the scalogram models
REF_FOLDS = 'mz_specfirst_pe3d'
PC_CSV_DIR = DATA_DIR / 'predct' / 'csv'
PC_META_DIR = DATA_DIR / 'predct' / 'scalograms_t320'
PC_REF_FOLDS = 'pc_specfirst_pe3d'

MODELS = {   # sources of the published settings: configs.py
    'bl_eegconformer': dict(model='EEG-Conformer', skip_nonfinite_grad=True, sr_aug=True,
                            source='eeyhsong/EEG-Conformer conformer.py L217-222, L334, L237, interaug L246-273, L358-359',
                            aligned=['S&R augmentation (interaug) of the official code: per batch and class batch_size/4 (=18) '
                                     'samples made of 8 pieces (160 samples each) drawn from random training segments of '
                                     'that class, appended to the real batch; source = normalised training-subject '
                                     'segments of the fold, RNG np.random.default_rng(fold seed)']),
    'bl_eegnex': dict(model='EEGNeX', skip_nonfinite_grad=False,
                      source='chenxiachan/EEGNeX Run_model.ipynb model_evaluation(), BenchmarkModels.py EEGNeX_8_32',
                      aligned=['ReduceLROnPlateau min_lr 0 (Keras default)',
                               'BatchNorm momentum 0.01, eps 1e-3 (Keras defaults 0.99, 1e-3)',
                               'BatchNorm over the last axis (time samples), as Keras BatchNormalization(axis=-1) on '
                               'channels_first input: affine and running stats per time point (65,218 trainable parameters)',
                               "conv padding='same' (kernel 64: 31 before, 32 after), AvgPool without padding "
                               '-> lengths 1280, 1280, 320, 320, 320, 80']),
    'bl_eegpt_linprobe': dict(model='EEGPT (linear probe)', skip_nonfinite_grad=False,
                              source='BINE022/EEGPT downstream/linear_probe_EEGPT_BCIC2A.py L155-179, L200-208',
                              aligned=['OneCycleLR div_factor 25, final_div_factor 1e4 (torch defaults, as in the '
                                       'official linear_probe script)']),
    'bl_stgeformer': dict(model='STGE-Former', skip_nonfinite_grad=False,
                          source='RockyChen0205/STGE-Former MODMA_10fold.py L131-163, L246-250'),
    'bl_xia2023': dict(model='Xia 2023 (MHSA connectivity + two-branch CNN)', skip_nonfinite_grad=False,
                       source='Xia et al. IEEE Access 2023 (re-implemented, baselines/xia2023.py)'),
    'bl_esnn': dict(model='ESNN', skip_nonfinite_grad=False, prep='esnn.esnn_prep',
                    source='Yang et al. IRBM 2026 + github.com/zf703/ESNN 355cb52 (baselines/esnn.py)'),
    'bl_hybgnn': dict(model='HybGNN', skip_nonfinite_grad=False, prep='hybgnn.hybgnn_prep',
                      source='Wang et al. IJCNN 2025 + github.com/wyyadams/HybGNN_DeprDetection 8d89f1a (HybGNN.py import)'),
}
# harness rules shared by all baselines (written to config.json)
CHANGES_COMMON = [
    'splits: test and validation subjects of the scalogram models',
    'seeding: set_seed(seed*1000+fold) per fold, fixed DataLoader generator',
    'artifact mask: scalogram metadata (recomputed from the CSV and asserted equal)',
    'no checkpoints on disk (best weights kept in memory)',
    'NaN divergence is recorded, not fatal',
    'data preloaded in RAM, DataLoader num_workers 0',
    'gradient clipping max norm 1.0 (all models, same as the scalogram models; not in the official implementations)',
]


def build(name, c):
    if name == 'bl_eegconformer':
        from conformer import EEGConformerMDD
        return EEGConformerMDD(n_channels=N_CH, n_times=N_T, n_classes=2, emb_size=c.emb_size, depth=c.depth)
    if name == 'bl_eegnex':
        from eegnex import EEGNeXMDD
        return EEGNeXMDD(n_channels=N_CH, n_times=N_T, n_classes=2)
    if name == 'bl_eegpt_linprobe':
        from eegpt_probe import EEGPTLinearProbe
        return EEGPTLinearProbe(c.checkpoint, dropout=c.dropout)
    if name == 'bl_stgeformer':
        from stgeformer import STGEFormerMDD
        return STGEFormerMDD(n_channels=N_CH, n_times=N_T, n_classes=2, model_kwargs=c.model_kwargs)
    if name == 'bl_xia2023':
        from xia2023 import XiaMDD
        return XiaMDD(n_ch=N_CH, n_time=N_T, fs=256)
    if name == 'bl_esnn':
        from esnn import ESNN
        return ESNN(L=N_CH * 1250, dropout=c.dropout)
    if name == 'bl_hybgnn':
        from hybgnn import HybGNNWrap
        return HybGNNWrap(L=1250, C=N_CH)
    raise KeyError(name)


def build_scheduler(c, optimizer, steps_per_epoch):
    """OneCycleLR (per batch), ReduceLROnPlateau (on validation loss) or none."""
    if c.scheduler == 'none':
        return None
    if c.scheduler == 'onecycle':
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=c.lr, steps_per_epoch=steps_per_epoch, epochs=c.epochs,
            pct_start=c.onecycle_pct_start, anneal_strategy='cos', cycle_momentum=True,
            base_momentum=0.85, max_momentum=0.95, div_factor=25.0, final_div_factor=1e4)
    if c.scheduler == 'reduceonplateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=c.rlrop_factor, patience=c.rlrop_patience,
            threshold=1e-4, min_lr=c.rlrop_min_lr)
    raise ValueError(c.scheduler)


class SegDS(Dataset):
    """(x z-scored, label, group_key). entries: (record_idx, seg_idx, label, group_key) (same layout as the scalogram dataset _index)."""
    def __init__(self, segs, entries, mean=None, std=None):
        self.segs, self.entries = segs, entries
        self.mean = None if mean is None else torch.from_numpy(mean.astype(np.float32)).view(-1, 1)
        self.std = None if std is None else torch.from_numpy(std.astype(np.float32)).clamp_min(1e-6).view(-1, 1)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        ri, si, y, gk = self.entries[i]
        x = torch.from_numpy(self.segs[ri][si])
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return x, y, gk


class PrepDS(Dataset):
    """prep output (several arrays, first axis = entries order) -> (inputs tuple, label, group_key)."""
    def __init__(self, arrays, entries):
        self.arrays, self.entries = [torch.from_numpy(x) for x in arrays], entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        return tuple(x[i] for x in self.arrays), self.entries[i][2], self.entries[i][3]


def make_ds(segs, entries, mean, std, prep):
    """SegDS, or (with prep) prep applied once to the normalised SegDS segments."""
    ds = SegDS(segs, entries, mean, std)
    if prep is None:
        return ds
    X = torch.stack([ds[i][0] for i in range(len(ds))]).numpy()
    return PrepDS(prep(X), entries)


def load_data():
    """records sorted like the scalogram dataset (label, subject_id); segs[ri]: (n_seg,19,1280) float32 in EEGPT order."""
    records = load_raw_records(CSV_DIR, META_DIR)
    segs = []
    for r in records:
        s, art = _segment_waveform(_dataframe_to_eegpt_order(load_eeg_csv(r.csv_path)))
        n = min(r.n_seg, len(r.artifact_mask))
        assert list(art[:n]) == list(r.artifact_mask[:n]), f"{r.group_key}: artifact mask from CSV != scalogram meta"
        segs.append(np.stack(s))
    return records, segs


def load_data_predct(split_file):
    """Split-file subjects only (113), loaded like load_data; group_key = split-file subject."""
    sp = pd.read_csv(split_file)
    records, segs = [], []
    for r in sp.itertuples():
        m = json.loads((PC_META_DIR / f'{r.tag}_meta.json').read_text())
        assert (m['label'] == 'MDD') == (r.label == 1) and m['dataset'] == 'predct', r.tag
        df = load_eeg_csv(PC_CSV_DIR / f'{r.tag}.csv')
        assert len(df.columns) == N_CH and set(df.columns) == set(CSV_TO_EEGPT), f"{r.tag}: channels {list(df.columns)}"
        s, art = _segment_waveform(_dataframe_to_eegpt_order(df))
        mask = np.array(m['artifact_mask'], dtype=bool)
        assert list(art) == list(mask), f"{r.tag}: artifact mask from CSV != scalogram meta"
        records.append(RawSubjectRecord(csv_path=PC_CSV_DIR / f'{r.tag}.csv', label=int(r.label), subject_id=int(r.id),
                                        group_key=r.subject, artifact_mask=mask, n_seg=int(m['n_seg'])))
        segs.append(np.stack(s))
    return records, segs, sp


def predct_split(records, sp, fold_no, ref_rows, ref_name):
    """role_f{k}: test / val / rest = train (same rule as src/train.py)."""
    role = sp.set_index('subject')[f'role_f{fold_no}']
    idx = {r.group_key: i for i, r in enumerate(records)}
    test_keys, val_keys = list(role.index[role == 'test']), set(role.index[role == 'val'])
    test_e = entries_of(records, [idx[g] for g in test_keys])
    rest = entries_of(records, [i for g, i in idx.items() if g not in test_keys])
    src = 'split_file role_f%d' % fold_no
    if ref_rows is not None and fold_no in ref_rows.index:
        r = ref_rows.loc[fold_no]
        assert set(r.test_subject.split(';')) == set(test_keys), f"fold {fold_no}: test != {ref_name}"
        assert set(r.val_subjects.split(';')) == val_keys, f"fold {fold_no}: val != {ref_name}"
        src += f' (= {ref_name})'
    tr = [e for e in rest if e[3] not in val_keys]
    va = [e for e in rest if e[3] in val_keys]
    return test_e, tr, va, val_keys, src


def entries_of(records, idx):
    out = []
    for ri in idx:
        r = records[ri]
        for si in range(min(r.n_seg, len(r.artifact_mask))):
            if not r.artifact_mask[si]:
                out.append((ri, si, r.label, r.group_key))
    return out


def select_val(train_entries, fseed, n_val=4):
    """Same validation selection as src/train.py (2 HC + 2 MDD, seeding.val_rng(fold_seed))."""
    rng = seeding.val_rng(fseed)
    gk_to_label = {e[3]: e[2] for e in train_entries}
    all_gk = list(dict.fromkeys(e[3] for e in train_entries))
    n_val = min(n_val, len(all_gk) - 1)
    mdd_gk = [g for g in all_gk if gk_to_label[g] == 1]
    hc_gk = [g for g in all_gk if gk_to_label[g] == 0]
    rng.shuffle(mdd_gk); rng.shuffle(hc_gk)
    n_mdd_val = n_val // 2
    return set(mdd_gk[:n_mdd_val] + hc_gk[:n_val - n_mdd_val])


def fold_split(records, fold_no, seed, ref_rows):
    """(test_entries, train_entries, val_entries, val_keys, val_source)"""
    ti = fold_no - 1
    test_e = entries_of(records, [ti])
    rest = entries_of(records, [i for i in range(len(records)) if i != ti])
    fseed = seeding.fold_seed(seed, fold_no)
    recomputed = select_val(rest, fseed)
    if ref_rows is not None and fold_no in ref_rows.index:
        r = ref_rows.loc[fold_no]
        assert r.test_subject == records[ti].group_key, f"fold {fold_no}: test {r.test_subject} != {records[ti].group_key}"
        val_keys, src = set(r.val_subjects.split(';')), f'{REF_FOLDS}_seed{seed}/folds.csv'
        assert val_keys == recomputed, f"fold {fold_no}: folds.csv val {sorted(val_keys)} != recomputed {sorted(recomputed)}"
    else:
        val_keys, src = recomputed, 'recomputed (seeding.val_rng, src/train.py rule)'
    tr = [e for e in rest if e[3] not in val_keys]
    va = [e for e in rest if e[3] in val_keys]
    return test_e, tr, va, val_keys, src


def sr_augment(Xtr, ytr, n_per_cls, rng, n_seg=8):
    """EEG-Conformer interaug (conformer.py L246-273): n_per_cls samples per class, each made of n_seg time pieces taken
    from independently drawn training segments of that class, then shuffled.
    Xtr: (N,19,1280) normalised training segments (on device), ytr: (N,) numpy. Uses only rng (np.random.Generator)."""
    w = Xtr.shape[-1] // n_seg
    assert w * n_seg == Xtr.shape[-1]
    xs, ys = [], []
    for c in (0, 1):
        idx = np.flatnonzero(ytr == c)
        pick = torch.as_tensor(idx[rng.integers(0, len(idx), size=(n_per_cls, n_seg))], device=Xtr.device)
        xs.append(torch.cat([Xtr[pick[:, j], :, j * w:(j + 1) * w] for j in range(n_seg)], dim=-1))
        ys += [c] * n_per_cls
    perm = torch.as_tensor(rng.permutation(len(ys)), device=Xtr.device)
    return torch.cat(xs)[perm], torch.tensor(ys, device=Xtr.device)[perm]


@torch.no_grad()
def predict(model, loader, device, criterion=None):
    model.eval()
    probs, loss_sum, n = [], 0.0, 0
    for X, Y, _ in loader:
        Yd = Y.to(device).long()
        out = (model(*[x.to(device).float() for x in X]) if isinstance(X, list) else model(X.to(device).float())).float()
        if criterion is not None:
            loss_sum += criterion(out, Yd).item() * Y.size(0)
        probs.append(torch.softmax(out, dim=1)[:, 1].cpu().numpy())
        n += Y.size(0)
    return np.concatenate(probs), (loss_sum / n if criterion is not None else float('nan'))


def seg_frame(entries, probs, fold):
    df = pd.DataFrame(dict(fold=fold, subject=[e[3] for e in entries], seg_index=[e[1] for e in entries],
                           label=[e[2] for e in entries], prob_mdd=probs))
    df['pred'] = (df.prob_mdd >= 0.5).astype(int)
    return df


def subj_frame(seg):
    g = seg.groupby(['fold', 'subject'], sort=False)
    df = g.agg(prob_mdd_mean=('prob_mdd', 'mean'), label=('label', 'first'), n_seg=('prob_mdd', 'size')).reset_index()
    df['pred'] = (df.prob_mdd_mean >= 0.5).astype(int)
    return df[['fold', 'subject', 'prob_mdd_mean', 'pred', 'label', 'n_seg']]


def append_csv(df, path):
    df.to_csv(path, mode='a', header=not path.exists(), index=False)


def n_params(m):
    return dict(total=sum(p.numel() for p in m.parameters()),
                trainable=sum(p.numel() for p in m.parameters() if p.requires_grad))


def run_fold(fold_no, records, segs, c, a, device, out, ref_rows):
    fseed = seeding.fold_seed(a.seed, fold_no)
    seeding.set_seed(fseed)
    t_fold = time.time()
    if a.dataset == 'predct':
        test_e, tr_e, va_e, val_keys, val_src = predct_split(records, a.sp, fold_no, ref_rows, a.ref_name)
    else:
        test_e, tr_e, va_e, val_keys, val_src = fold_split(records, fold_no, a.seed, ref_rows)
    test_subject = ';'.join(dict.fromkeys(e[3] for e in test_e))   # Mumtaz: one subject, PRED+CT: several

    # per-channel normalisation over all training-subject segments (validation and test excluded);
    # compute_channel_stats would subsample above 5000 segments, so make sure it does not
    assert len(tr_e) <= 5000, f"train segments {len(tr_e)} > 5000: compute_channel_stats would subsample"
    mean, std = compute_channel_stats(SegDS(segs, tr_e))
    print(f"[fold {fold_no:02d} {test_subject}] val={sorted(val_keys)} ({val_src}) train_seg={len(tr_e)}", flush=True)

    prep = MODELS[a.model].get('prep')
    if prep is not None:   # model input transform: once per fold on the CPU, after normalisation
        mod, fn = prep.rsplit('.', 1); prep = getattr(__import__(mod), fn)
    t_prep = time.time()
    ds_train, ds_val, ds_test = (make_ds(segs, e, mean, std, prep) for e in (tr_e, va_e, test_e))
    t_prep = time.time() - t_prep
    if prep is not None:
        print(f"  prep {MODELS[a.model]['prep']}: {t_prep:.1f}s (train {len(tr_e)} + val {len(va_e)} + test {len(test_e)} seg)", flush=True)
    g = seeding.make_generator(fseed)
    train_loader = DataLoader(ds_train, batch_size=c.batch_size, shuffle=True,
                              num_workers=0, pin_memory=device.type == 'cuda', generator=g)
    val_loader = DataLoader(ds_val, batch_size=c.batch_size, shuffle=False, num_workers=0)

    sr = MODELS[a.model].get('sr_aug', False)
    if sr:   # S&R source: normalised training-subject segments of this fold
        ds_tr = SegDS(segs, tr_e, mean, std)
        Xtr = torch.stack([ds_tr[i][0] for i in range(len(ds_tr))]).to(device)
        ytr = np.array([e[2] for e in tr_e])
        aug_rng = np.random.default_rng(fseed)
        n_aug = c.batch_size // 4
    model = build(a.model, c).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=c.label_smoothing)
    kw = dict(betas=tuple(c.betas)) if hasattr(c, 'betas') else {}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=c.lr, weight_decay=c.weight_decay, **kw)
    scheduler = build_scheduler(c, optimizer, len(train_loader))
    per_batch = isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)
    with_metric = isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)

    best_loss, best_epoch, counter, best_state = float('inf'), 0, 0, None
    stopped_early, n_ep, n_bad_loss, n_skip_total = False, 0, 0, 0
    for epoch in range(c.epochs):
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        lr_used = optimizer.param_groups[0]['lr']
        te = time.perf_counter()
        model.train()
        loss_sum, correct, total, n_b, n_skip = 0.0, 0, 0, 0, 0
        ce_l, aux_l, auxps_l, lmax = [], [], [], 0.0   # logging for aux-loss models only
        for X, Y, _ in train_loader:
            multi = isinstance(X, list)   # prep models: several inputs
            X = [x.to(device, non_blocking=True).float() for x in X] if multi else X.to(device, non_blocking=True).float()
            Y = Y.to(device, non_blocking=True).long()
            if sr:   # append the augmented batch to the real batch, as in the official code
                aX, aY = sr_augment(Xtr, ytr, n_aug, aug_rng)
                X, Y = torch.cat([X, aX]), torch.cat([Y, aY])
            optimizer.zero_grad(set_to_none=True)
            logits = model(*X) if multi else model(X)
            loss = criterion(logits, Y)
            aux = getattr(model, 'aux_loss', None)
            if aux is not None:   # official HybGNN auxiliary loss
                ce_l.append(loss.item()); aux_l.append(aux.item()); auxps_l.append(aux.item() / Y.size(0))
                if n_b < 10:
                    lmax = max(lmax, logits.detach().abs().max().item())
                loss = loss + aux
            loss.backward()
            gn = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if MODELS[a.model]['skip_nonfinite_grad'] and not torch.isfinite(gn):
                n_skip += 1; optimizer.zero_grad(set_to_none=True)
            else:
                optimizer.step()
            if per_batch:
                scheduler.step()
            loss_sum += loss.item() * Y.size(0)
            correct += (logits.argmax(1) == Y).sum().item(); total += Y.size(0); n_b += 1
        tr_loss = loss_sum / total
        n_skip_total += n_skip
        if not math.isfinite(tr_loss):
            n_bad_loss += 1
        vprob, vloss = predict(model, val_loader, device, criterion)
        vseg = seg_frame(va_e, vprob, fold_no); vsub = subj_frame(vseg)
        if with_metric:
            scheduler.step(vloss)
        row = dict(fold=fold_no, epoch=epoch + 1, lr=lr_used, lr_after=optimizer.param_groups[0]['lr'],
                   train_loss=tr_loss, train_acc_seg=correct / total, val_loss=vloss,
                   val_acc_seg=float((vseg.pred == vseg.label).mean()),
                   val_acc_subj=float((vsub.pred == vsub.label).mean()),
                   epoch_seconds=time.perf_counter() - te, n_train_batches=n_b, n_skipped_steps=n_skip,
                   gpu_mem_alloc_max_mb=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else 0,
                   rss_max_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        if aux_l:   # extra columns for aux-loss models only
            row.update(train_ce=float(np.mean(ce_l)), train_aux=float(np.mean(aux_l)),
                       train_aux_per_sample=float(np.mean(auxps_l)), logit_absmax_first10=lmax)
            print(f"  ep {epoch+1:3d} CE {row['train_ce']:.4f} aux {row['train_aux']:.4f} "
                  f"(per sample {row['train_aux_per_sample']:.5f}) |logit| max first 10 steps {lmax:.2f}", flush=True)
        append_csv(pd.DataFrame([row]), out / 'epochs.csv')
        print(f"  ep {epoch+1:3d} lr {lr_used:.1e} tr_loss {tr_loss:.4f} val_loss {vloss:.4f} "
              f"skip {n_skip} | {row['epoch_seconds']:.1f}s", flush=True)
        n_ep = epoch + 1
        # early stopping: min_delta 1e-5, NaN/inf = no improvement; best weights copied in memory
        if math.isfinite(vloss) and vloss < best_loss - 1e-5:
            best_loss, best_epoch, counter = vloss, epoch + 1, 0
            best_state = {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}
        else:
            counter += 1
        if counter >= c.es_patience:
            stopped_early = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    del best_state
    vprob, _ = predict(model, val_loader, device)
    vseg = seg_frame(va_e, vprob, fold_no); vsub = subj_frame(vseg)
    vp = pd.concat([
        vseg.assign(level='segment')[['fold', 'level', 'subject', 'seg_index', 'label', 'prob_mdd']],
        vsub.rename(columns={'prob_mdd_mean': 'prob_mdd'}).assign(level='subject', seg_index=-1)
        [['fold', 'level', 'subject', 'seg_index', 'label', 'prob_mdd']]])
    vp['best_epoch'] = best_epoch
    append_csv(vp, out / 'val_predictions.csv')

    test_loader = DataLoader(ds_test, batch_size=c.batch_size, shuffle=False, num_workers=0)
    tprob, _ = predict(model, test_loader, device)
    tseg = seg_frame(test_e, tprob, fold_no)
    append_csv(tseg, out / 'segments.csv')
    append_csv(subj_frame(tseg), out / 'subjects.csv')

    n_nf = int((~np.isfinite(tprob)).sum())
    fold_row = dict(
        fold=fold_no, fold_seed=fseed, test_subject=test_subject, val_subjects=';'.join(sorted(val_keys)),
        val_source=val_src, n_train_seg=len(tr_e), n_val_seg=len(va_e), n_test_seg=len(test_e),
        norm_method='per-channel z-score (compute_channel_stats, train subjects only)', norm_n_seg=len(tr_e),
        norm_ch_mean=';'.join(f'{v:.6g}' for v in mean), norm_ch_std=';'.join(f'{v:.6g}' for v in std),
        best_epoch=best_epoch, best_val_loss=best_loss, n_epochs_run=n_ep, stopped_early=stopped_early,
        n_nonfinite_train_loss_epochs=n_bad_loss, n_skipped_steps=n_skip_total, n_nonfinite_test_prob=n_nf,
        diverged=bool(n_bad_loss or n_nf or best_epoch == 0),
        fold_seconds=time.time() - t_fold, checkpoint='none (best weights kept in memory only)')
    if prep is not None:   # extra column for prep models only
        fold_row['prep_seconds'] = t_prep
    append_csv(pd.DataFrame([fold_row]), out / 'folds.csv')
    if fold_row['diverged']:
        print(f"  !! fold {fold_no} diverged: nonfinite train-loss epochs {n_bad_loss}, nonfinite test prob {n_nf}, "
              f"best_epoch {best_epoch}", flush=True)
    if sr:
        del Xtr
    del model, optimizer, train_loader, val_loader, test_loader, ds_train, ds_val, ds_test
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return fold_row


def write_metrics(out):
    """If any probability is non-finite, that level's metrics are NaN and the count is recorded."""
    seg = pd.read_csv(out / 'segments.csv'); sub = pd.read_csv(out / 'subjects.csv')
    rows = []
    for level, d, col in (('subject', sub, 'prob_mdd_mean'), ('segment', seg, 'prob_mdd')):
        nf = int((~np.isfinite(d[col])).sum())
        m = full_metrics(d.label, d[col]) if nf == 0 else {k: np.nan for k in full_metrics([0, 1], [0.2, 0.8])}
        rows.append(dict(level=level, n_folds=d.fold.nunique(), n_nonfinite_prob=nf, **m))
    pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)


def _stash_partial(out, pending):
    """Move CSV rows of unfinished folds to _partial/ (same rule as src/train.py)."""
    ts = time.strftime('%Y%m%d_%H%M%S'); pend = {str(f) for f in pending}
    for name in ('epochs.csv', 'val_predictions.csv', 'segments.csv', 'subjects.csv'):
        fp = out / name
        if not fp.exists():
            continue
        head, *lines = fp.read_text().splitlines(keepends=True)
        assert head.startswith('fold,')
        bad = [l for l in lines if l.split(',', 1)[0] in pend]
        if bad:
            (out / '_partial').mkdir(exist_ok=True)
            (out / '_partial' / f"{fp.stem}_{ts}.csv").write_text(head + ''.join(bad))
            fp.write_text(head + ''.join(l for l in lines if l.split(',', 1)[0] not in pend))
            print(f"resume: moved {len(bad)} partial rows of {name} -> _partial/", flush=True)


def main(a):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(a.threads)
    info = MODELS[a.model]
    c = CONFIGS[a.model]()
    defaults = dict(vars(c))
    if a.epochs is not None:   # smoke tests only
        assert a.out_subdir.startswith('_smoke'), '--epochs only with --out_subdir _smoke*'
        c.epochs = a.epochs
    run_name = a.run_name or a.model
    out = OUT_DIR / 'results' / a.out_subdir / f"{run_name}_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)

    if a.dataset == 'predct':
        assert a.split_file and run_name.startswith('pc_'), '--dataset predct needs --split_file and --run_name pc_*'
        records, segs, a.sp = load_data_predct(REPO / a.split_file)
        n_fold = int(a.sp.fold.max())
        ref = REF_DIR / f'{PC_REF_FOLDS}_seed{a.seed}' / 'folds.csv'
        a.ref_name = str(ref.relative_to(REPO))
    else:
        assert not a.split_file and run_name == a.model, 'Mumtaz: no --split_file, run_name = model'
        records, segs = load_data()
        n_fold = len(records)
        ref = REF_DIR / f'{REF_FOLDS}_seed{a.seed}' / 'folds.csv'
    folds = [int(f) for f in a.folds.split(',')] if a.folds else list(range(1, n_fold + 1))
    ref_rows = pd.read_csv(ref).set_index('fold') if ref.exists() else None

    done = set(pd.read_csv(out / 'folds.csv').fold) if (out / 'folds.csv').exists() else set()
    if a.resume:
        _stash_partial(out, [f for f in folds if f not in done])
        folds = [f for f in folds if f not in done]
        print(f"resume: {len(done)} finished folds skipped, {len(folds)} to run", flush=True)
        if not folds:
            print(f"done (nothing to run) -> {out}", flush=True); return
    elif done & set(folds):
        raise FileExistsError(f"folds {sorted(done & set(folds))} already in {out/'folds.csv'}; refusing to overwrite")

    seeding.set_seed(seeding.fold_seed(a.seed, 0))
    m = build(a.model, c)
    cfg_path = out / 'config.json'
    if cfg_path.exists():
        cfg_path = out / f"config_{time.strftime('%Y%m%d_%H%M%S')}.json"
    meta = dict(
        role='baseline', model=info['model'], run_name=run_name, seed=a.seed, folds=folds,
        public_source=info['source'], config_module=f"baselines/configs.py:{type(c).__name__}",
        train_config={k: v for k, v in vars(c).items() if not k.startswith('_')},
        config_defaults_overridden={k: [defaults[k], v] for k, v in vars(c).items() if defaults.get(k) != v},
        changed_by_us=CHANGES_COMMON + info.get('aligned', []), n_params=n_params(m)['total'],
        n_params_trainable=n_params(m)['trainable'], n_params_total=n_params(m)['total'],
        split_reference=str(ref.relative_to(REPO)) if ref_rows is not None else 'recomputed (no folds.csv)',
        data_csv_dir=str(CSV_DIR), artifact_meta_dir=str(META_DIR), input='raw 19ch EEGPT order, 5 s, 1280 samples @256 Hz',
        sr_augmentation=(dict(enabled=True, per_class_per_batch=c.batch_size // 4, n_pieces=8,
                              pool='this fold train subjects only (val/test excluded), normalized',
                              rng='np.random.default_rng(fold_seed)')
                         if info.get('sr_aug') else dict(enabled=False)),
        grad_clip_max_norm=1.0, grad_clip_note='harness rule (all models)', skip_nonfinite_grad=info['skip_nonfinite_grad'], checkpoint='none (memory only)',
        code_md5={p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(BL_DIR.glob('*.py'))},
        argv=sys.argv, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), torch=torch.__version__,
        num_threads=torch.get_num_threads(), python=platform.python_version(), host=platform.node(),
        started=time.strftime('%Y-%m-%d %H:%M:%S'), finished=None)
    meta.update(NOTES.get(a.model, {}))
    if info.get('prep'):
        meta['input'] = f"raw 19ch EEGPT order, 5 s 1280 @256 Hz, z-scored, then {info['prep']} (per fold, CPU, in RAM)"
    if a.dataset == 'predct':
        sf = REPO / a.split_file
        meta.update(dataset='predct', split_file=a.split_file, split_md5=hashlib.md5(sf.read_bytes()).hexdigest(),
                    n_subjects=len(records), data_csv_dir=str(PC_CSV_DIR), artifact_meta_dir=str(PC_META_DIR),
                    split_reference=a.ref_name if ref_rows is not None else f'none ({a.ref_name} missing)',
                    rereference='none (D0: CSV already 19-ch average-referenced)')
    if hasattr(m, 'node_in_dim'):
        meta['node_in_dim'] = m.node_in_dim
    cfg_path.write_text(json.dumps(meta, indent=2, default=str, ensure_ascii=False))
    del m
    print(f"model={a.model} seed={a.seed} folds={len(folds)} device={device} params={meta['n_params_trainable']}/"
          f"{meta['n_params_total']} bs={c.batch_size} lr={c.lr} sched={c.scheduler} epochs={c.epochs}", flush=True)
    for f in folds:
        run_fold(f, records, segs, c, a, device, out, ref_rows)
        write_metrics(out)
    meta['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    cfg_path.write_text(json.dumps(meta, indent=2, default=str, ensure_ascii=False))
    print(f"done -> {out}", flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=list(MODELS))
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--folds', default='')
    p.add_argument('--epochs', type=int, default=None, help='smoke tests only')
    p.add_argument('--out_subdir', default='')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dataset', default='mumtaz', choices=['mumtaz', 'predct'])
    p.add_argument('--split_file', default='', help='predct: results/predct_splits_seed{S}.csv')
    p.add_argument('--run_name', default='', help='result folder name (default = --model); pc_* for PRED+CT')
    p.add_argument('--threads', type=int, default=int(os.environ.get('OMP_NUM_THREADS', 2)))
    main(p.parse_args())
