"""PRED+CT step 1: group labels from BDI (rule fixed before any model was trained).

BDI < 7 -> HC (0), BDI > 13 -> elevated depressive symptoms (1); BDI 7-13, missing BDI, or no EEG file -> excluded.
Input : data/predct/raw/Depression Rest/Data_4_Import_REST.xlsx and 'Matlab Files/*_Depression_REST.mat'
Output: data/predct/participants_predct.csv
"""
import os
from pathlib import Path
import pandas as pd

ROOT = Path(os.environ.get('DATA_DIR', Path(__file__).resolve().parents[1] / 'data')) / 'predct'
d = pd.read_excel(ROOT / 'raw/Depression Rest/Data_4_Import_REST.xlsx')
mats = {int(f.name[:3]) for f in (ROOT / 'raw/Depression Rest/Matlab Files').glob('*_Depression_REST.mat')}
d['has_mat'] = d.id.isin(mats)
d['interview'] = d.MDD.isin([1, 2, 50]) & d.HamD.notna()   # clinical interview on record (not used for labels)


def rule(r):
    if not r.has_mat: return 'excl_no_eeg_file'
    if pd.isna(r.BDI): return 'excl_no_bdi'
    if r.BDI < 7: return 'HC'
    if r.BDI > 13: return 'DEP'
    return 'excl_bdi_7_13'


d['status'] = d.apply(rule, axis=1)
d['label'] = d.status.map({'HC': 0, 'DEP': 1})
d['tag'] = d.apply(lambda r: f"PREDCT_{'H' if r.status == 'HC' else 'D'}_S{r.id}_EC" if r.status in ('HC', 'DEP') else '', axis=1)
d.to_csv(ROOT / 'participants_predct.csv', index=False)

print('xlsx rows', len(d), '| mat files', len(mats))
print(d.status.value_counts().to_string())
print('\nexcluded:'); print(d[~d.status.isin(['HC', 'DEP'])][['id', 'MDD', 'MDD_note', 'BDI', 'has_mat', 'status']].to_string(index=False))
inc = d[d.status.isin(['HC', 'DEP'])]
print('\nincluded by group:'); print(inc.status.value_counts().to_string())
print(pd.crosstab(inc.status, inc.MDD.map({1: 'current MDD (1)', 2: 'past MDD (2)', 50: 'interviewed, no MDD (50)',
                                           99: 'no interview (99)'})).to_string())
g = inc.groupby('status')
print('\nage, sex, BDI:')
print(pd.DataFrame({'n': g.size(), 'age_mean': g.age.mean().round(2), 'age_sd': g.age.std().round(2),
                    'age_min': g.age.min(), 'age_max': g.age.max(), 'age_missing': g.age.apply(lambda s: s.isna().sum()),
                    'sex1': g.sex.apply(lambda s: (s == 1).sum()), 'sex2': g.sex.apply(lambda s: (s == 2).sum()),
                    'sex_missing': g.sex.apply(lambda s: s.isna().sum()),
                    'BDI_mean': g.BDI.mean().round(2), 'BDI_sd': g.BDI.std().round(2), 'BDI_min': g.BDI.min(), 'BDI_max': g.BDI.max()}).to_string())
