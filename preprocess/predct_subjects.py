"""PRED+CT step 4: per-participant segment counts and the minimum-segment rule.

Participants with fewer than 12 clean (artifact-free) eyes-closed segments (1 min) are excluded from training and
evaluation (4 participants). Reads the scalogram metadata written by run_scalogram.py.
Output: outputs/predct/predct_subjects.csv (the released copy is results/predct_subjects.csv)
"""
import json, os
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SCALO = Path(os.environ.get('DATA_DIR', REPO / 'data')) / 'predct' / 'scalograms_t320'
OUT = Path(os.environ.get('OUT_DIR', REPO / 'outputs')) / 'predct'
MIN_CLEAN = 12

rows = []
for f in sorted(SCALO.glob('PREDCT_*_meta.json')):
    m = json.loads(f.read_text())
    rows.append(dict(tag=f.name[:-len('_meta.json')], id=m['subject_id'], group='DEP' if m['label'] == 'MDD' else 'HC',
                     n_seg=m['n_seg'], n_artifact=m['n_artifact'], n_clean=m['n_seg'] - m['n_artifact']))
D = pd.DataFrame(rows)
D['excluded_min_clean'] = D.n_clean < MIN_CLEAN
OUT.mkdir(parents=True, exist_ok=True)
D.to_csv(OUT / 'predct_subjects.csv', index=False)
print(D[D.excluded_min_clean].sort_values(['group', 'n_clean'])[['tag', 'group', 'n_seg', 'n_artifact', 'n_clean']].to_string(index=False))
print('excluded', D[D.excluded_min_clean].group.value_counts().to_dict(), '-> included', D[~D.excluded_min_clean].group.value_counts().to_dict())
