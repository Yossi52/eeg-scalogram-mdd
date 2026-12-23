"""The 4 x 5 architectural grid: run name -> model settings.

Run names are '<dataset>_<conv>_<pe>' with dataset 'mz' (Mumtaz) or 'pc' (PRED+CT; train.py derives the
pc_* entries from the mz_* ones). These names are the directory names under results/runs/.

  conv         conv_mode        paper name        Phase 1 params
  specfirst    spectral_first   Spectral-first    26,192
  tempfirst    temporal_first   Temporal-first    26,192
  rectmatch26k rect_matched     Joint 2D (26k)    26,932
  rect100k     rectangular      Joint 2D (100k)   99,984

  pe           pe_mode          paper name
  pe3d         3d               3D
  pe2d         2d               2D
  pe3dshuf     3d_shuffled      Shuffled 3D
  pelearn      learnable        Learnable
  penone       none             None
"""
CONVS = {   # name: (conv_mode, description, Phase 1 parameters)
    'specfirst':    ('spectral_first', 'Spectral-first (factorized, frequency -> time)', 26192),
    'tempfirst':    ('temporal_first', 'Temporal-first (factorized, time -> frequency)', 26192),
    'rectmatch26k': ('rect_matched',   'Joint 2D (26k), channels 1-4-8-16-64', 26932),
    'rect100k':     ('rectangular',    'Joint 2D (100k), channels 1-16-32-32-64', 99984),
}
PES = {     # name: (pe_mode, description)
    'pe3d':     ('3d',          '3D anatomical'),
    'pe2d':     ('2d',          '2D scalp projection'),
    'pe3dshuf': ('3d_shuffled', '3D, seed-specific derangement'),
    'pelearn':  ('learnable',   'learnable embedding'),
    'penone':   ('none',        'none'),
}
SPECS = {f'mz_{c}_{p}': dict(role=f'grid: {c} x {p}', conv=cd, conv_mode=cm, pe_mode=pm, pe=pd, phase1_params=n)
         for c, (cm, cd, n) in CONVS.items() for p, (pm, pd) in PES.items()}
ORDER = list(SPECS)
SEEDS = [42, 43, 44]


def phase1_params(model) -> int:
    c = model.count_parameters()
    return sum(v for k, v in c.items() if k.endswith('Block'))
