"""PRED+CT: subject predictions thresholded at the validation-fold Youden point (no retraining, CPU).

For every fold, the threshold maximising Youden's J (sensitivity + specificity - 1) on the validation subjects' mean
probabilities is applied to that fold's test subjects (ties: the threshold closest to 0.5).
Input : <results>/pc_*_seed{42,43,44}/ subjects.csv + val_subjects.csv (released) or val_predictions.csv (src/train.py)
Output: <results>/../predct_thr_val_youden.csv (per run and seed), predct_thr_val_youden_folds.csv (per fold)
Usage : python analysis/thr_val_youden.py [results_dir]    (default: results/runs)
"""
import glob, re
from pathlib import Path
import numpy as np, pandas as pd

import sys
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'results' / 'runs'
OUT = RES.parent


def youden_thr(p, y):
    u = np.unique(p)
    cand = np.concatenate([[0.0], (u[:-1] + u[1:]) / 2, [1.0]])
    j = np.array([((p >= t) & (y == 1)).sum() / (y == 1).sum() + ((p < t) & (y == 0)).sum() / (y == 0).sum() - 1 for t in cand])
    best = cand[np.isclose(j, j.max())]
    return float(best[np.argmin(np.abs(best - 0.5))])


def scores(pred, y):
    sens, spec = (pred[y == 1] == 1).mean(), (pred[y == 0] == 0).mean()
    return dict(acc=(pred == y).mean(), bal_acc=(sens + spec) / 2, sens=sens, spec=spec)


def main():
    rows, frows = [], []
    for d in sorted(glob.glob(str(RES / 'pc_*_seed4[234]'))):
        run, seed = re.match(r'.*/(pc_.+)_seed(\d+)$', d).groups()
        d = Path(d)
        if not (d / 'metrics.csv').exists():
            continue                                                  # unfinished run
        sub = pd.read_csv(d / 'subjects.csv')
        if sub.fold.nunique() < 10:
            continue
        if (d / 'val_predictions.csv').exists():
            v = pd.read_csv(d / 'val_predictions.csv')
            vs = v[v.level == 'subject']
            chk = v[v.level == 'segment'].groupby(['fold', 'subject']).prob_mdd.mean()
            assert np.allclose(vs.set_index(['fold', 'subject']).prob_mdd.reindex(chk.index), chk, atol=1e-5)
        else:
            vs = pd.read_csv(d / 'val_subjects.csv')
        assert np.isfinite(sub.prob_mdd_mean).all() and np.isfinite(vs.prob_mdd).all()
        pred = np.zeros(len(sub), int)
        for k, g in vs.groupby('fold'):
            assert g.label.nunique() == 2, f'{run} {seed} fold {k}: validation has one class only'
            t = youden_thr(g.prob_mdd.values, g.label.values)
            m = (sub.fold == k).values
            pred[m] = (sub.prob_mdd_mean.values[m] >= t).astype(int)
            frows.append(dict(run=run, seed=int(seed), fold=k, thr=t, n_val=len(g), n_val_pos=int(g.label.sum())))
        y = sub.label.values
        r = dict(run=run, seed=int(seed), n=len(sub))
        r.update({f'{k}_05': v for k, v in scores((sub.prob_mdd_mean.values >= 0.5).astype(int), y).items()})
        r.update({f'{k}_youden': v for k, v in scores(pred, y).items()})
        rows.append(r)
    D, F = pd.DataFrame(rows), pd.DataFrame(frows)
    D.to_csv(OUT / 'predct_thr_val_youden.csv', index=False); F.to_csv(OUT / 'predct_thr_val_youden_folds.csv', index=False)
    g = D.groupby('run').mean(numeric_only=True).drop(columns=['seed', 'n'])
    g['n_seeds'] = D.groupby('run').size(); g['thr_median'] = F.groupby('run').thr.median()
    pd.set_option('display.width', 250)
    print(g.round(3).sort_index().to_string())


if __name__ == '__main__':
    assert youden_thr(np.array([.1, .2, .6, .7]), np.array([0, 0, 1, 1])) == 0.4   # perfect separation -> midpoint
    main()
