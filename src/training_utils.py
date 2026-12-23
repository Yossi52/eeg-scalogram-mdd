"""Training utilities: metrics, learning-rate scheduler, normalisation statistics."""
import numpy as np
import torch
import torch.optim as optim
from dataclasses import dataclass
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix


def safe_roc_auc(y_true, y_score):
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return roc_auc_score(y_true, y_score)
    except Exception:
        return np.nan


def build_scheduler(scheduler_type, optimizer, **kw):
    """Only ReduceLROnPlateau is used in the paper."""
    if scheduler_type in (None, 'none'):
        return None
    if scheduler_type == 'reduceonplateau':
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=kw.get('mode', 'min'), factor=kw.get('factor', 0.5),
            patience=kw.get('patience', 5), threshold=kw.get('threshold', 1e-4), min_lr=kw.get('min_lr', 1e-6))
    raise ValueError(f"Unknown scheduler_type: {scheduler_type}")


def scheduler_step_per_batch(scheduler):
    return isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)


def scheduler_step_with_metric(scheduler):
    return isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)


@dataclass
class NormalizationStats:
    global_mean : float
    global_std  : float
    global_min  : float
    global_max  : float
    n_samples   : int
    fold_name   : str = ''

    def z_score(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.global_mean) / self.global_std


def compute_normalization_stats(
    subset: torch.utils.data.Dataset,
    num_workers: int = 2,
    fold_name: str = '',
) -> NormalizationStats:
    loader = torch.utils.data.DataLoader(
        subset,
        batch_size=32,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    running_sum    = 0.0
    running_sq_sum = 0.0
    running_min    = float('inf')
    running_max    = float('-inf')
    n_elements     = 0

    for X, _, _ in loader:
        X = X.float()
        running_sum    += X.sum().item()
        running_sq_sum += (X ** 2).sum().item()
        running_min     = min(running_min, X.min().item())
        running_max     = max(running_max, X.max().item())
        n_elements     += X.numel()

    mean = running_sum / n_elements
    std  = max((running_sq_sum / n_elements - mean ** 2) ** 0.5, 1e-8)

    return NormalizationStats(
        global_mean = mean,
        global_std  = std,
        global_min  = running_min,
        global_max  = running_max,
        n_samples   = len(subset),
        fold_name   = fold_name,
    )


def stats_from_moments(moments: dict, keys, fold_name: str = '') -> NormalizationStats:
    """Sum per-subject moments (dataset.subject_moments) over `keys` (training subjects): same statistics as
    compute_normalization_stats, without a pass over the data."""
    s = sum(moments[k]['sum'] for k in keys)
    sq = sum(moments[k]['sumsq'] for k in keys)
    n = sum(moments[k]['n'] for k in keys)
    mean = s / n
    std = max((sq / n - mean ** 2) ** 0.5, 1e-8)
    return NormalizationStats(
        global_mean=mean, global_std=std,
        global_min=min(moments[k]['min'] for k in keys),
        global_max=max(moments[k]['max'] for k in keys),
        n_samples=-1, fold_name=fold_name)


def full_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Acc, sensitivity, specificity, F1, AUC, balanced accuracy and Brier score at `threshold`."""
    from sklearn.metrics import balanced_accuracy_score, brier_score_loss
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return dict(
        n=len(y_true), n_pos=int(y_true.sum()),
        acc=accuracy_score(y_true, y_pred),
        sens=tp / (tp + fn) if (tp + fn) else np.nan,
        spec=tn / (tn + fp) if (tn + fp) else np.nan,
        f1=f1_score(y_true, y_pred, zero_division=0),
        auc=safe_roc_auc(y_true, y_prob),
        bal_acc=balanced_accuracy_score(y_true, y_pred) if len(np.unique(y_true)) == 2 else np.nan,
        brier=brier_score_loss(y_true, y_prob, pos_label=1) if len(y_true) else np.nan,
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
    )
