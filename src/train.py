"""Cross-validated training of the channel-as-token scalogram Transformer.

Mumtaz (default, --dataset mumtaz): leave-one-subject-out CV, 58 folds (fold 1-28 HC, 29-58 MDD).
  Validation: 4 subjects (2 HC + 2 MDD) drawn from the training pool with a per-fold RNG.
PRED+CT (--dataset predct --split_file results/predct_splits_seed{S}.csv): subject-level stratified 10-fold CV.
  Fold k: test = role_fk == 'test', validation = role_fk == 'val', training = the rest.

Training: AdamW (lr 1e-4, weight decay 1e-2), cross-entropy with label smoothing 0.1, gradient clipping 1.0,
ReduceLROnPlateau on validation loss (factor 0.5, patience 5), early stopping on validation loss (patience 10),
batch size 8, z-score normalisation with training-subject statistics computed per fold.
Subject prediction = mean of segment MDD probabilities (soft voting), threshold 0.5.

Seeding: every fold re-seeds with fold_seed = seed * 1000 + fold (seeding.py), so any subset of folds
(--folds 1,10,20) reproduces the corresponding folds of a full run.

Outputs ($OUT_DIR, default ./outputs):
  checkpoints/{run}_seed{seed}_fold{NN}.pt            (never overwritten)
  results/{run}_seed{seed}/ config.json folds.csv epochs.csv segments.csv subjects.csv val_predictions.csv metrics.csv

Examples:
  # 4x5 grid cell (see specs.py), Mumtaz
  python src/train.py --spec mz_specfirst_pe3d --run_name mz_specfirst_pe3d --seed 42 --in_memory --resume
  # same cell, PRED+CT
  python src/train.py --dataset predct --split_file results/predct_splits_seed42.csv \
      --spec pc_specfirst_pe3d --run_name pc_specfirst_pe3d --seed 42 --in_memory --resume
  # augmentation sweep cell (spectral-first + 3D PE, Gaussian noise only)
  python src/train.py --conv_mode spectral_first --pe_mode 3d --run_name mz_aug_gn --seed 42 \
      --aug_p_gaussian 0.5 --in_memory --resume
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model, CHANNEL_NAMES                    # noqa: E402
from specs import SPECS, phase1_params                             # noqa: E402
from training_utils import (build_scheduler, compute_normalization_stats,  # noqa: E402
                       scheduler_step_per_batch, scheduler_step_with_metric,
                       stats_from_moments, full_metrics)
from dataset import (load_subject_records, build_losocv_splits, ScalogramDataset,  # noqa: E402
                         EEGAugConfig, EEGAugment, preload, subject_moments)
import seeding                                                       # noqa: E402

CODE_DIR = Path(__file__).resolve().parent
REPO_DIR = CODE_DIR.parent
DATA_DIR = Path(os.environ.get('DATA_DIR', REPO_DIR / 'data'))
OUT_DIR = Path(os.environ.get('OUT_DIR', REPO_DIR / 'outputs'))
DATA_ROOTS = {1280: DATA_DIR / 'mumtaz' / 'scalograms',
              320: DATA_DIR / 'mumtaz' / 'scalograms_t320'}
PREDCT_ROOT = DATA_DIR / 'predct' / 'scalograms_t320'
PC_SPECS = {'pc_' + k[3:]: v for k, v in SPECS.items()}   # pc_* = same configuration as mz_*


def predct_splits(records, split_file, artifact):
    """Split file -> [(train_ds, test_ds, val_keys)] for folds 1..K. `records` must hold only split-file subjects."""
    sp = pd.read_csv(split_file)
    by_key = {r.group_key: r for r in records}
    missing = set(sp.subject) - set(by_key)
    assert not missing, f"split subjects without data: {sorted(missing)[:5]}"
    for r in sp.itertuples():
        assert by_key[r.subject].label == r.label, r.subject
    K = sp.fold.max()
    out = []
    for k in range(1, K + 1):
        role = sp.set_index('subject')[f'role_f{k}']
        test = [by_key[g] for g in sp.subject if role[g] == 'test']
        rest = [by_key[g] for g in sp.subject if role[g] != 'test']
        out.append((ScalogramDataset(rest, artifact=artifact), ScalogramDataset(test, artifact=artifact),
                    set(role.index[role == 'val'])))
    return out


class _NormWrapper(torch.utils.data.Dataset):   # z-score, then augment
    def __init__(self, ds, stats, augment=None):
        self.ds, self.stats, self.augment = ds, stats, augment

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, label, gk = self.ds[i]
        x = self.stats.z_score(x)
        if self.augment is not None:
            x = self.augment(x)
        return x, label, gk


class EarlyStopping:                             # saves the best-validation-loss checkpoint
    def __init__(self, patience, save_path, min_delta=1e-5):
        self.patience, self.save_path, self.min_delta = patience, save_path, min_delta
        self.best_loss, self.counter, self.best_epoch = float('inf'), 0, 0

    def __call__(self, val_loss, model, epoch) -> bool:
        if np.isnan(val_loss) or np.isinf(val_loss):
            self.counter += 1
            return self.counter >= self.patience
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss, self.counter, self.best_epoch = val_loss, 0, epoch
            torch.save(model.state_dict(), self.save_path)
        else:
            self.counter += 1
        return self.counter >= self.patience


def _autocast(amp, device):
    if amp == 'none' or device.type != 'cuda':
        return torch.autocast('cuda', enabled=False)
    return torch.autocast('cuda', dtype=torch.bfloat16 if amp == 'bf16' else torch.float16)


def train_one_epoch(model, loader, optimizer, criterion, scheduler, device, amp, scaler):
    """One epoch of updates; also times data waiting vs. compute (loss.item() syncs the GPU every batch)."""
    model.train()
    loss_sum, correct, total, n_b = 0.0, 0, 0, 0
    t_wait = t_comp = 0.0
    t0 = time.perf_counter()
    for X, Y, _ in loader:
        t1 = time.perf_counter(); t_wait += t1 - t0
        X = X.to(device, non_blocking=True).float()
        Y = Y.to(device, non_blocking=True).long()
        optimizer.zero_grad(set_to_none=True)
        with _autocast(amp, device):
            logits = model(X)
            loss = criterion(logits.float(), Y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer); scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        if scheduler is not None and scheduler_step_per_batch(scheduler):
            scheduler.step()
        loss_sum += loss.item() * X.size(0)
        correct += (logits.argmax(1) == Y).sum().item()
        total += X.size(0); n_b += 1
        t0 = time.perf_counter(); t_comp += t0 - t1
    return dict(loss=loss_sum / total, acc=correct / total, t_wait=t_wait, t_comp=t_comp, n_batches=n_b)


@torch.no_grad()
def predict(model, loader, device, amp, criterion=None):
    """Per-segment MDD probabilities; loss is the sample-weighted mean."""
    model.eval()
    probs, loss_sum, n = [], 0.0, 0
    for X, Y, _ in loader:
        X = X.to(device).float(); Yd = Y.to(device).long()
        with _autocast(amp, device):
            out = model(X)
        out = out.float()
        if criterion is not None:
            loss_sum += criterion(out, Yd).item() * X.size(0)
        probs.append(torch.softmax(out, dim=1)[:, 1].cpu().numpy())
        n += X.size(0)
    return np.concatenate(probs), (loss_sum / n if criterion is not None else float('nan'))


def seg_frame(entries, probs, fold):
    """entries: dataset _index items (path, seg_idx, label, group_key), in loader order."""
    df = pd.DataFrame(dict(fold=fold, subject=[e[3] for e in entries],
                           seg_index=[e[1] for e in entries], label=[e[2] for e in entries],
                           prob_mdd=probs))
    df['pred'] = (df.prob_mdd >= 0.5).astype(int)
    return df


def subj_frame(seg):
    g = seg.groupby(['fold', 'subject'], sort=False)
    df = g.agg(prob_mdd_mean=('prob_mdd', 'mean'), label=('label', 'first'),
               n_seg=('prob_mdd', 'size')).reset_index()
    df['pred'] = (df.prob_mdd_mean >= 0.5).astype(int)
    return df[['fold', 'subject', 'prob_mdd_mean', 'pred', 'label', 'n_seg']]


def append_csv(df, path):
    df.to_csv(path, mode='a', header=not path.exists(), index=False)


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
def run_fold(fold_no, train_ds, test_ds, cfg, device, out, moments, given_val=None):
    fseed = seeding.fold_seed(cfg.seed, fold_no)
    seeding.set_seed(fseed)
    if cfg.cudnn_benchmark:   # timing only: non-deterministic, results are not bit-reproducible
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    ckpt = OUT_DIR / 'checkpoints' / cfg.out_subdir / f"{cfg.run_name}_seed{cfg.seed}_fold{fold_no:02d}.pt"
    if ckpt.exists():
        raise FileExistsError(f"checkpoint exists, refusing to overwrite: {ckpt}")
    test_subject = ';'.join(dict.fromkeys(e[3] for e in test_ds._index))   # Mumtaz: one subject, PRED+CT: several
    t_fold = time.time()

    # ── validation subjects: 2 HC + 2 MDD from a dedicated RNG ──────────────
    rng = seeding.val_rng(fseed)
    gk_to_label = {e[3]: e[2] for e in train_ds._index}
    all_gk = list(dict.fromkeys(e[3] for e in train_ds._index))
    n_val = min(cfg.n_val_subjects, len(all_gk) - 1)
    mdd_gk = [g for g in all_gk if gk_to_label[g] == 1]
    hc_gk = [g for g in all_gk if gk_to_label[g] == 0]
    rng.shuffle(mdd_gk); rng.shuffle(hc_gk)
    n_mdd_val = n_val // 2
    val_keys = set(mdd_gk[:n_mdd_val] + hc_gk[:n_val - n_mdd_val])
    if given_val is not None:   # PRED+CT: validation fold from the split file (the RNG above is local, no side effects)
        assert given_val <= set(gk_to_label), 'val subjects must be in the training pool'
        val_keys = set(given_val)
    train_idx = [i for i, e in enumerate(train_ds._index) if e[3] not in val_keys]
    val_idx = [i for i, e in enumerate(train_ds._index) if e[3] in val_keys]
    train_sub, val_sub = Subset(train_ds, train_idx), Subset(train_ds, val_idx)
    val_entries = [train_ds._index[i] for i in val_idx]

    # ── normalisation statistics (training subjects only) ──────────────────
    t_n = time.time()
    if cfg.fast_norm:
        train_keys = list(dict.fromkeys(train_ds._index[i][3] for i in train_idx))
        stats = stats_from_moments(moments, train_keys, f"fold{fold_no:02d}")
    else:
        stats = compute_normalization_stats(train_sub, num_workers=cfg.num_workers,
                                            fold_name=f"fold{fold_no:02d}")
    t_norm = time.time() - t_n
    print(f"[fold {fold_no:02d} {test_subject}] val={sorted(val_keys)} "
          f"mean={stats.global_mean:.6f} std={stats.global_std:.6f} ({t_norm:.1f}s)", flush=True)

    aug_cfg = EEGAugConfig(
        p_time_mask=cfg.aug_p_time_mask, time_mask_max_ratio=cfg.aug_time_mask_max_ratio,
        time_mask_num=cfg.aug_time_mask_num, p_freq_mask=cfg.aug_p_freq_mask,
        freq_mask_max_ratio=cfg.aug_freq_mask_max_ratio, freq_mask_num=cfg.aug_freq_mask_num,
        p_channel_drop=cfg.aug_p_channel_drop, channel_drop_num=cfg.aug_channel_drop_num,
        p_gaussian=cfg.aug_p_gaussian, gaussian_std=cfg.aug_gaussian_std)
    use_aug = any(p > 0 for p in (cfg.aug_p_time_mask, cfg.aug_p_freq_mask,
                                  cfg.aug_p_channel_drop, cfg.aug_p_gaussian))
    augment = EEGAugment(aug_cfg) if use_aug else None

    def make_loader(ds, shuffle, aug=None):
        nw = cfg.num_workers
        return DataLoader(_NormWrapper(ds, stats, aug), batch_size=cfg.batch_size,
                          shuffle=shuffle, num_workers=nw,
                          persistent_workers=nw > 0,
                          prefetch_factor=cfg.prefetch_factor if nw > 0 else None,
                          pin_memory=device.type == 'cuda', drop_last=shuffle,
                          generator=seeding.make_generator(fseed),
                          worker_init_fn=seeding.worker_init_fn)

    train_loader = make_loader(train_sub, True, augment)
    val_loader = make_loader(val_sub, False)

    model = build_model(cfg.model_config, conv_mode=cfg.conv_mode or None,
                        pe_mode=cfg.pe_mode or None, pe_perm=cfg.pe_perm).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = build_scheduler('reduceonplateau', optimizer, factor=cfg.rlrop_factor,
                                patience=cfg.rlrop_patience, min_lr=cfg.rlrop_min_lr) \
        if cfg.scheduler == 'reduceonplateau' else None
    scaler = torch.amp.GradScaler('cuda') if cfg.amp == 'fp16' else None
    es = EarlyStopping(patience=cfg.es_patience if not cfg.no_es else 10**9, save_path=str(ckpt))

    wb = None
    if cfg.project:
        import wandb
        wb = wandb.init(project=cfg.project, name=f"{cfg.run_name}_seed{cfg.seed}_fold{fold_no:02d}",
                        config=dict(vars(cfg), fold=fold_no, test_subject=test_subject,
                                    norm_mean=stats.global_mean, norm_std=stats.global_std),
                        reinit=True)

    stopped_early, n_ep = False, 0
    for epoch in range(cfg.epochs):
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        lr_used = optimizer.param_groups[0]['lr']
        te = time.perf_counter()
        tr = train_one_epoch(model, train_loader, optimizer, criterion, scheduler, device, cfg.amp, scaler)
        tv = time.perf_counter()
        vprob, vloss = predict(model, val_loader, device, cfg.amp, criterion)
        t_val = time.perf_counter() - tv
        vseg = seg_frame(val_entries, vprob, fold_no)
        vsub = subj_frame(vseg)
        if scheduler is not None:
            if scheduler_step_with_metric(scheduler):
                scheduler.step(vloss)
            elif not scheduler_step_per_batch(scheduler):
                scheduler.step()
        row = dict(fold=fold_no, epoch=epoch + 1, lr=lr_used,
                   lr_after=optimizer.param_groups[0]['lr'],
                   train_loss=tr['loss'], train_acc_seg=tr['acc'],
                   val_loss=vloss, val_acc_seg=float((vseg.pred == vseg.label).mean()),
                   val_acc_subj=float((vsub.pred == vsub.label).mean()),
                   epoch_seconds=time.perf_counter() - te,
                   t_train_data_wait=tr['t_wait'], t_train_compute=tr['t_comp'], t_val=t_val,
                   n_train_batches=tr['n_batches'],
                   gpu_mem_alloc_max_mb=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else 0,
                   gpu_mem_reserved_max_mb=torch.cuda.max_memory_reserved(device) / 2**20 if device.type == 'cuda' else 0,
                   rss_max_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        append_csv(pd.DataFrame([row]), out / 'epochs.csv')
        if wb is not None:
            wb.log({'train/loss': row['train_loss'], 'train/segment/accuracy': row['train_acc_seg'],
                    'validation/loss': vloss, 'validation/segment/accuracy': row['val_acc_seg'],
                    'validation/subject/accuracy': row['val_acc_subj'], 'learning_rate': row['lr_after']},
                   step=epoch)
        print(f"  ep {epoch+1:3d} lr {lr_used:.1e} tr_loss {tr['loss']:.4f} tr_acc {tr['acc']:.3f} "
              f"val_loss {vloss:.4f} val_seg {row['val_acc_seg']:.3f} val_subj {row['val_acc_subj']:.2f} "
              f"| {row['epoch_seconds']:.1f}s (wait {tr['t_wait']:.1f} comp {tr['t_comp']:.1f} val {t_val:.1f})",
              flush=True)
        n_ep = epoch + 1
        if es(vloss, model, epoch):
            stopped_early = True
            break

    # ── reload the best epoch, write validation and test predictions ─────────
    model.load_state_dict(torch.load(ckpt, map_location='cpu'))
    model.to(device)
    vprob, _ = predict(model, val_loader, device, cfg.amp)
    vseg = seg_frame(val_entries, vprob, fold_no)
    vsub = subj_frame(vseg)
    vp = pd.concat([
        vseg.assign(level='segment')[['fold', 'level', 'subject', 'seg_index', 'label', 'prob_mdd']],
        vsub.rename(columns={'prob_mdd_mean': 'prob_mdd'}).assign(level='subject', seg_index=-1)
        [['fold', 'level', 'subject', 'seg_index', 'label', 'prob_mdd']]])
    vp['best_epoch'] = es.best_epoch + 1
    append_csv(vp, out / 'val_predictions.csv')

    if not cfg.val_only:
        test_loader = make_loader(test_ds, False)
        tprob, _ = predict(model, test_loader, device, cfg.amp)
        tseg = seg_frame(test_ds._index, tprob, fold_no)
        append_csv(tseg, out / 'segments.csv')
        append_csv(subj_frame(tseg), out / 'subjects.csv')
        del test_loader

    fold_row = dict(
        fold=fold_no, fold_seed=fseed, test_subject=test_subject,
        val_subjects=';'.join(sorted(val_keys)),
        n_train_seg=len(train_idx), n_val_seg=len(val_idx), n_test_seg=len(test_ds),
        norm_method='fast' if cfg.fast_norm else 'loader',
        norm_mean=stats.global_mean, norm_std=stats.global_std,
        norm_min=stats.global_min, norm_max=stats.global_max, norm_seconds=t_norm,
        best_epoch=es.best_epoch + 1, best_val_loss=es.best_loss,
        n_epochs_run=n_ep, stopped_early=stopped_early,
        fold_seconds=time.time() - t_fold, checkpoint=str(ckpt))
    append_csv(pd.DataFrame([fold_row]), out / 'folds.csv')
    if wb is not None:
        wb.finish()
    del train_loader, val_loader
    return fold_row


def _stash_partial(out, cfg, pending):
    """Move checkpoints and CSV rows of unfinished folds (absent from folds.csv) to _partial/ (nothing is deleted)."""
    ts = time.strftime('%Y%m%d_%H%M%S')
    pdir = out / '_partial'
    for f in pending:
        ck = OUT_DIR / 'checkpoints' / cfg.out_subdir / f"{cfg.run_name}_seed{cfg.seed}_fold{f:02d}.pt"
        if ck.exists():
            (OUT_DIR / 'checkpoints' / cfg.out_subdir / '_partial').mkdir(exist_ok=True)
            ck.rename(ck.parent / '_partial' / f"{ck.stem}_{ts}.pt")
            print(f"resume: moved partial checkpoint {ck.name} -> _partial/", flush=True)
    # Filter as text lines (rewriting with pandas would change float formatting of finished folds). First column is fold.
    pend = {str(f) for f in pending}
    for name in ('epochs.csv', 'val_predictions.csv', 'segments.csv', 'subjects.csv'):
        fp = out / name
        if not fp.exists():
            continue
        head, *lines = fp.read_text().splitlines(keepends=True)
        assert head.startswith('fold,'), f"{fp}: first column must be fold"
        bad = [l for l in lines if l.split(',', 1)[0] in pend]
        if bad:
            pdir.mkdir(exist_ok=True)
            (pdir / f"{fp.stem}_{ts}.csv").write_text(head + ''.join(bad))
            fp.write_text(head + ''.join(l for l in lines if l.split(',', 1)[0] not in pend))
            print(f"resume: moved {len(bad)} partial rows of {name} -> _partial/", flush=True)


def write_metrics(out):
    seg = pd.read_csv(out / 'segments.csv')
    sub = pd.read_csv(out / 'subjects.csv')
    rows = [dict(level='subject', n_folds=sub.fold.nunique(), **full_metrics(sub.label, sub.prob_mdd_mean)),
            dict(level='segment', n_folds=seg.fold.nunique(), **full_metrics(seg.label, seg.prob_mdd))]
    pd.DataFrame(rows).to_csv(out / 'metrics.csv', index=False)


def main(cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(cfg.threads)   # match OMP/MKL_NUM_THREADS
    spec = None
    if cfg.spec:   # grid cell: run name = spec name, model settings from specs.SPECS
        spec = {**SPECS, **PC_SPECS}[cfg.spec]
        assert cfg.spec.startswith('pc_') == (cfg.dataset == 'predct'), 'pc_* spec <-> --dataset predct'
        assert cfg.run_name == cfg.spec, f"run_name must equal spec ({cfg.spec})"
        cfg.model_config, cfg.conv_mode, cfg.pe_mode = 'baseline', spec['conv_mode'], spec['pe_mode']
    cfg.pe_perm = seeding.derangement(cfg.seed) if cfg.pe_mode == '3d_shuffled' else None
    if cfg.dataset == 'predct':
        assert cfg.data_version == 320 and cfg.split_file, '--dataset predct needs 320 data and --split_file'
    data_root = Path(cfg.data_root) if cfg.data_root else (
        PREDCT_ROOT if cfg.dataset == 'predct' else DATA_ROOTS[cfg.data_version])
    out = OUT_DIR / 'results' / cfg.out_subdir / f"{cfg.run_name}_seed{cfg.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'checkpoints' / cfg.out_subdir).mkdir(parents=True, exist_ok=True)

    records = load_subject_records(data_root)
    T = np.load(records[0].npy_path, mmap_mode='r').shape[-1]
    assert T == cfg.data_version, f"data_version={cfg.data_version} but {data_root} has T={T}"
    if cfg.dataset == 'predct':
        keep = set(pd.read_csv(cfg.split_file).subject)
        records = [r for r in records if r.group_key in keep]
        splits = predct_splits(records, cfg.split_file, cfg.artifact)
    else:
        splits = [(tr, te, None) for tr, te in build_losocv_splits(records, artifact=cfg.artifact)]
    folds = [int(f) for f in cfg.folds.split(',')] if cfg.folds else list(range(1, len(splits) + 1))

    done = set(pd.read_csv(out / 'folds.csv').fold) if (out / 'folds.csv').exists() else set()
    if cfg.resume:   # skip finished folds (in folds.csv), set aside traces of interrupted folds
        _stash_partial(out, cfg, [f for f in folds if f not in done])
        skipped = [f for f in folds if f in done]
        folds = [f for f in folds if f not in done]
        print(f"resume: skip {len(skipped)} finished folds, {len(folds)} to run", flush=True)
        if not folds:
            print(f"done (nothing to run) -> {out}", flush=True)
            return
    elif done & set(folds):
        raise FileExistsError(f"folds {sorted(done & set(folds))} already in {out/'folds.csv'}; refusing to overwrite")

    m = build_model(cfg.model_config, conv_mode=cfg.conv_mode or None, pe_mode=cfg.pe_mode or None,
                    pe_perm=cfg.pe_perm)
    cfg_path = out / 'config.json'
    if cfg_path.exists():
        cfg_path = out / f"config_{time.strftime('%Y%m%d_%H%M%S')}.json"
    meta = dict(
        args=vars(cfg), data_version=cfg.data_version, data_root=str(data_root),
        folds=folds, label_smoothing=cfg.label_smoothing,
        dataset=cfg.dataset, split_file=cfg.split_file or None,
        split_md5=_md5(cfg.split_file) if cfg.split_file else None, n_subjects=len(records),
        git_commit='N/A (not a git repository)',
        code_md5={p.name: _md5(p) for p in sorted(CODE_DIR.glob('*.py'))},
        n_params=sum(p.numel() for p in m.parameters()),
        param_breakdown=m.count_parameters(),
        conv_mode=m.conv_mode, pe_mode=cfg.pe_mode or None,
        pe_perm=cfg.pe_perm,
        pe_perm_named=({CHANNEL_NAMES[i]: CHANNEL_NAMES[p] for i, p in enumerate(cfg.pe_perm)}
                       if cfg.pe_perm else None),
        num_threads=torch.get_num_threads(), omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        numpy=np.__version__, python=platform.python_version(), host=platform.node(),
        started=time.strftime('%Y-%m-%d %H:%M:%S'), finished=None)
    if spec is not None:
        p1 = phase1_params(m)
        assert p1 == spec['phase1_params'], f"phase1 params {p1} != {spec['phase1_params']}"
        meta = dict(role=spec['role'], conv=spec['conv'], phase1_params=p1, total_params=meta['n_params'],
                    pe=spec['pe'], **meta)
    cfg_path.write_text(json.dumps(meta, indent=2, default=str, ensure_ascii=False))
    del m

    if cfg.in_memory:
        t = time.time(); gb = preload(records)
        print(f"in_memory: {gb:.2f} GB loaded in {time.time()-t:.1f}s", flush=True)
    moments = None
    if cfg.fast_norm:
        moments = subject_moments(records, OUT_DIR / 'results' / '_norm_cache' /
                                  f"moments_t{cfg.data_version}_{cfg.artifact}.json", cfg.artifact)

    print(f"run={cfg.run_name} seed={cfg.seed} T={T} folds={folds} device={device} "
          f"ls={cfg.label_smoothing} lr={cfg.lr} val_only={cfg.val_only} no_es={cfg.no_es}", flush=True)
    for f in folds:
        train_ds, test_ds, given_val = splits[f - 1]
        run_fold(f, train_ds, test_ds, cfg, device, out, moments, given_val)
        if not cfg.val_only:
            write_metrics(out)

    meta['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    cfg_path.write_text(json.dumps(meta, indent=2, default=str, ensure_ascii=False))
    print(f"done -> {out}", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--config', dest='model_config', default='baseline', choices=['baseline'])
    p.add_argument('--conv_mode', default='', choices=['', 'spectral_first', 'temporal_first', 'rectangular',
                                                       'rect_matched'])
    p.add_argument('--pe_mode', default='', choices=['', '3d', '2d', 'learnable', 'none', '3d_shuffled'])
    p.add_argument('--spec', default='', choices=[''] + list(SPECS) + list(PC_SPECS),
                   help='grid cell from specs.py (must equal --run_name); pc_* = PRED+CT')
    p.add_argument('--dataset', default='mumtaz', choices=['mumtaz', 'predct'])
    p.add_argument('--split_file', default='', help='PRED+CT split file (results/predct_splits_seed{S}.csv)')
    p.add_argument('--resume', action='store_true', help='skip folds already in folds.csv')
    p.add_argument('--threads', type=int, default=int(os.environ.get('OMP_NUM_THREADS', 2)))
    p.add_argument('--out_subdir', default='', help="subfolder for results and checkpoints (e.g. '_smoke')")
    p.add_argument('--data_version', type=int, default=320, choices=[1280, 320])
    p.add_argument('--data_root', default='', help='default: data/mumtaz/scalograms_t320 (or the 1280 version) / data/predct/scalograms_t320')
    p.add_argument('--artifact', default='remove', choices=['remove', 'keep'])
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--prefetch_factor', type=int, default=2)
    p.add_argument('--n_val_subjects', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--folds', default='', help='e.g. 1,10,20 (1-based); empty = all folds')
    # training settings used in the paper
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-2)
    p.add_argument('--es_patience', type=int, default=10)
    p.add_argument('--label_smoothing', type=float, default=0.1)
    p.add_argument('--scheduler', default='reduceonplateau', choices=['reduceonplateau', 'none'])
    p.add_argument('--rlrop_factor', type=float, default=0.5)
    p.add_argument('--rlrop_patience', type=int, default=5)
    p.add_argument('--rlrop_min_lr', type=float, default=1e-6)
    # modes
    p.add_argument('--val_only', action='store_true')
    p.add_argument('--no_es', action='store_true')
    p.add_argument('--fast_norm', action='store_true')
    p.add_argument('--in_memory', action='store_true')
    p.add_argument('--amp', default='none', choices=['none', 'bf16', 'fp16'])
    p.add_argument('--cudnn_benchmark', action='store_true', help='timing only; non-deterministic')
    p.add_argument('--project', default='', help='wandb project (empty = disabled)')
    p.add_argument('--run_name', required=True)
    # augmentation (all probabilities 0 = off, the grid setting)
    p.add_argument('--aug_p_time_mask', type=float, default=0.0)
    p.add_argument('--aug_time_mask_max_ratio', type=float, default=0.15)
    p.add_argument('--aug_time_mask_num', type=int, default=1)
    p.add_argument('--aug_p_freq_mask', type=float, default=0.0)
    p.add_argument('--aug_freq_mask_max_ratio', type=float, default=0.15)
    p.add_argument('--aug_freq_mask_num', type=int, default=1)
    p.add_argument('--aug_p_channel_drop', type=float, default=0.0)
    p.add_argument('--aug_channel_drop_num', type=int, default=2)
    p.add_argument('--aug_p_gaussian', type=float, default=0.0)
    p.add_argument('--aug_gaussian_std', type=float, default=0.05)
    return p.parse_args(argv)


if __name__ == '__main__':
    main(parse_args())
