"""PRED+CT step 5: subject-level stratified 10-fold splits for seeds 42, 43, 44.

Participants: results/predct_subjects.csv without the minimum-segment exclusions (N = 113).
Fold k: test = fold k, validation = fold (k mod 10) + 1, training = the other 8 folds.
Output: outputs/predct/predct_splits_seed{seed}.csv (released copies: results/predct_splits_seed{seed}.csv)
        columns: subject (training-code group key), id, tag, label, fold, role_f1 .. role_f10
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REPO = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('OUT_DIR', REPO / 'outputs')) / 'predct'
K = 10
S = pd.read_csv(REPO / 'results/predct_subjects.csv')
S = S[~S.excluded_min_clean].sort_values('id').reset_index(drop=True)
S['label'] = (S.group == 'DEP').astype(int)
S['subject'] = np.where(S.label == 1, 'MDD_', 'H_') + S.id.astype(str)    # group_key used by src/dataset.py
OUT.mkdir(parents=True, exist_ok=True)
for seed in (42, 43, 44):
    d = S[['subject', 'id', 'tag', 'label']].copy()
    d['fold'] = 0
    for k, (_, te) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=seed)
                                .split(d, d.label, groups=d.subject), 1):
        d.loc[te, 'fold'] = k
    assert (d.fold > 0).all()
    for k in range(1, K + 1):
        v = k % K + 1
        d[f'role_f{k}'] = np.where(d.fold == k, 'test', np.where(d.fold == v, 'val', 'train'))
    tests = [set(d.subject[d[f'role_f{k}'] == 'test']) for k in range(1, K + 1)]
    assert sum(map(len, tests)) == len(d) and set().union(*tests) == set(d.subject), 'test folds must cover every subject once'
    for k in range(1, K + 1):
        assert not (set(d.subject[d[f'role_f{k}'] == 'test']) & set(d.subject[d[f'role_f{k}'] == 'val']))
    d.to_csv(OUT / f'predct_splits_seed{seed}.csv', index=False)
    print(f"seed {seed}: {len(d)} subjects (HC {int((d.label == 0).sum())}, elevated {int(d.label.sum())})")
