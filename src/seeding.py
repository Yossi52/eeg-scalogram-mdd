"""Seeding shared by all training scripts.

Each run seed (42/43/44) gives a deterministic per-fold seed:
    fold_seed(seed, fold_no) = seed * 1000 + fold_no
set_seed(fold_seed) is called at the start of every fold, so running a subset of folds (e.g. 1,10,20)
uses the same random streams as those folds in a full run.

Seeded: Python random, NumPy, torch (CPU/CUDA), cuDNN determinism, DataLoader shuffling (generator),
DataLoader workers (random/numpy) and validation-subject selection (dedicated RNG).
"""
import os
import random

import numpy as np
import torch


def fold_seed(seed: int, fold_no: int) -> int:
    return seed * 1000 + fold_no


def set_seed(seed: int) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    # torch seeds each worker with base_seed + worker_id; seed random and numpy the same way.
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def make_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def val_rng(seed: int) -> random.Random:
    """RNG used only for validation-subject selection (independent of the global random state)."""
    return random.Random(seed)


def derangement(seed: int, n: int = 19) -> list:
    """Seed-determined derangement of n channels (perm[i] != i); uses no global RNG.
    Shuffled 3D PE: every fold of a run uses the same permutation."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return [int(v) for v in p]
