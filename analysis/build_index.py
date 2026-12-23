"""Collect per-run metrics and subject predictions into two tables.

Input : <results>/{run}_seed{S}/ metrics.csv, subjects.csv   (default results/runs)
Output: <results>/../runs_index.csv              one row per run and seed (subject- and segment-level metrics, threshold 0.5)
        <results>/../subject_predictions_long.csv one row per run, seed and test subject (input of the DeLong / GEE tests)
Usage : python analysis/build_index.py [results_dir]
"""
import re, sys
from pathlib import Path
import pandas as pd

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'results' / 'runs'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from specs import SPECS  # noqa: E402

AUG = {'tm': 'TM', 'fm': 'FM', 'cd': 'CD', 'gn': 'GN'}


def describe(run):
    dataset = 'predct' if run.startswith('pc_') else 'mumtaz'
    key = 'mz_' + run[3:]
    if key in SPECS:
        return dict(dataset=dataset, kind='grid', model=f"{SPECS[key]['conv']} + {SPECS[key]['pe']}")
    if run.startswith(('bl_', 'pc_bl_')):
        return dict(dataset=dataset, kind='baseline', model=run.split('bl_', 1)[1])
    if run.startswith('mz_aug_'):
        return dict(dataset=dataset, kind='augmentation', model='+'.join(AUG[t] for t in run[7:].split('_')))
    raise ValueError(run)


rows, subj = [], []
for d in sorted(RES.glob('*_seed*')):
    run, seed = re.match(r'(.+)_seed(\d+)$', d.name).groups()
    info = dict(run=run, seed=int(seed), **describe(run))
    m = pd.read_csv(d / 'metrics.csv').set_index('level')
    r = dict(info, n_folds=int(m.loc['subject', 'n_folds']), n_subjects=int(m.loc['subject', 'n']))
    for lvl in ('subject', 'segment'):
        for k in ('acc', 'auc', 'bal_acc', 'sens', 'spec', 'f1', 'brier'):
            r[f'{lvl}_{k}'] = m.loc[lvl, k]
    rows.append(r)
    s = pd.read_csv(d / 'subjects.csv')
    subj.append(s.assign(**info, correct=(s.pred == s.label).astype(int))
                 [['dataset', 'kind', 'run', 'seed', 'model', 'fold', 'subject', 'label', 'prob_mdd_mean', 'pred', 'correct', 'n_seg']]
                 .rename(columns={'prob_mdd_mean': 'prob_mdd'}))
I = pd.DataFrame(rows)
I.to_csv(RES.parent / 'runs_index.csv', index=False)
pd.concat(subj).to_csv(RES.parent / 'subject_predictions_long.csv', index=False)
print(I.groupby(['dataset', 'kind']).size().to_string())
