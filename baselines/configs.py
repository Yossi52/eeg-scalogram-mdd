"""Training settings of the seven baselines (published values where available) and their provenance.

All baselines share the harness rules of train_baselines.py: the same folds as the scalogram models, at most 100 epochs,
early stopping on validation loss (patience 10), gradient clipping (max norm 1.0) and per-channel z-scoring with
training-subject statistics. Everything else below follows the original paper or code; the provenance notes are
copied into each run's config.json.
"""
from dataclasses import dataclass, field

from data import THIRD_PARTY


@dataclass
class EEGConformerConfig:
    # eeyhsong/EEG-Conformer conformer.py L217-222, L334, L237: Adam(lr 2e-4, betas (0.5, 0.999)), no weight decay,
    # no scheduler, batch 72, plain cross-entropy. Upstream trains 2000 epochs without a validation split.
    lr: float = 2e-4
    betas: tuple = (0.5, 0.999)
    weight_decay: float = 0.0            # AdamW(wd=0) == Adam
    batch_size: int = 72
    label_smoothing: float = 0.0
    scheduler: str = "none"
    rlrop_factor: float = 0.5
    rlrop_patience: int = 5
    rlrop_min_lr: float = 1e-6
    emb_size: int = 40
    depth: int = 6
    epochs: int = 100
    es_patience: int = 10


@dataclass
class EEGNeXConfig:
    # chenxiachan/EEGNeX Run_model.ipynb model_evaluation(): batch 128, ReduceLROnPlateau(val_loss, 0.5, 5);
    # BenchmarkModels.py: Keras Adam (lr 1e-3, no weight decay), categorical cross-entropy.
    # Upstream: 200 epochs, early stopping patience 20.
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 128
    label_smoothing: float = 0.0
    scheduler: str = "reduceonplateau"
    rlrop_factor: float = 0.5
    rlrop_patience: int = 5
    rlrop_min_lr: float = 0.0            # Keras default min_lr
    epochs: int = 100
    es_patience: int = 10


@dataclass
class EEGPTConfig:
    # BINE022/EEGPT downstream/linear_probe_EEGPT_BCIC2A.py L155-179, L200-208: AdamW(wd 0.01),
    # OneCycleLR(max_lr 4e-4, pct_start 0.2, div 25, final_div 1e4), batch 64, dropout 0.5, plain cross-entropy.
    # Upstream: 100 epochs, last-epoch model.
    checkpoint: str = str(THIRD_PARTY / "eegpt_mcae_58chs_4s_large4E.ckpt")
    lr: float = 4e-4
    weight_decay: float = 1e-2
    batch_size: int = 64
    label_smoothing: float = 0.0
    scheduler: str = "onecycle"
    onecycle_pct_start: float = 0.2
    dropout: float = 0.5
    rlrop_factor: float = 0.5
    rlrop_patience: int = 5
    rlrop_min_lr: float = 1e-6
    epochs: int = 100
    es_patience: int = 10


def _stge_args():
    from stgeformer import DEFAULT_MODEL_ARGS
    return dict(DEFAULT_MODEL_ARGS)


@dataclass
class STGEFormerConfig:
    # RockyChen0205/STGE-Former MODMA_10fold.py L144-147, L249-250: Adam(lr 1e-4), no weight decay, no scheduler,
    # batch 32, plain cross-entropy. Upstream: 10 epochs, no early stopping.
    lr: float = 1e-4
    weight_decay: float = 0.0
    batch_size: int = 32
    label_smoothing: float = 0.0
    scheduler: str = "none"
    rlrop_factor: float = 0.5
    rlrop_patience: int = 5
    rlrop_min_lr: float = 1e-6
    epochs: int = 100
    es_patience: int = 10
    model_kwargs: dict = field(default_factory=_stge_args)


@dataclass
class Xia2023Config:
    lr: float = 1e-4                     # paper: Adam lr 1e-4
    weight_decay: float = 0.0            # paper: Keras Adam -> AdamW(wd=0) == Adam
    batch_size: int = 32                 # paper
    label_smoothing: float = 0.0         # paper: cross-entropy
    scheduler: str = 'none'              # not mentioned in the paper
    epochs: int = 100                    # paper: fixed 30 epochs
    es_patience: int = 10


@dataclass
class ESNNConfig:
    lr: float = 1e-3                     # paper
    weight_decay: float = 1e-4           # paper: 1e-4 "when overfitting"; applied always (no criterion given), AdamW
    batch_size: int = 20                 # paper
    dropout: float = 0.3                 # paper (position assumed, see esnn.py)
    label_smoothing: float = 0.0
    scheduler: str = 'none'              # not given
    epochs: int = 100                    # not given
    es_patience: int = 10


@dataclass
class HybGNNConfig:
    lr: float = 1e-3                     # paper Table I
    weight_decay: float = 0.01           # not given; torch AdamW default (same as the scalogram models)
    batch_size: int = 128                # paper Table I
    label_smoothing: float = 0.0         # official code: CE + aux
    scheduler: str = 'none'              # not given
    epochs: int = 100                    # paper Table I
    es_patience: int = 10                # not given


NOTES = {
    'bl_xia2023': dict(
        paper='Xia, Zhang, Wu, Wang. An End-to-End Deep Learning Model for EEG-Based MDD Classification. '
              'IEEE Access 2023, 10.1109/ACCESS.2023.3270426',
        code='none (re-implemented from the paper: baselines/xia2023.py)',
        unspecified_in_source=['scheduler (not mentioned -> none)', 'early stopping (paper: fixed 30 epochs -> harness)'],
        diff_from_source=[
            'normalisation: paper per-segment z-score -> harness per-channel z-score (training-subject statistics)',
            'epochs: paper fixed 30 -> harness cap 100 + early stopping on validation loss (patience 10)',
            'repetitions: paper 5 runs per LOSO fold -> harness seeds 42/43/44',
            'Adam eps: Keras 1e-7 -> torch 1e-8']),
    'bl_esnn': dict(
        paper='Yang et al. ESNN: End-to-End Shuttle Neural Network for MDD Recognition via EEG signals. '
              'IRBM 2026, 10.1016/j.irbm.2026.100941',
        code='github.com/zf703/ESNN commit 355cb52a1d5e3d3ca511823c6605c607faff9b64 (model code only; no training '
             'script or saliency module). Input 250 Hz, 2 s, no overlap: data_preparation/generate_spectrum_features.py',
        unspecified_in_source=['saliency Gaussian sigma (1.0)', 'saliency 2D FFT (yes)', 'tail conv channels (16->8->4->2)',
                               'dropout position (before FC)', 'upsample mode (nearest)', 'optimizer (AdamW)',
                               'epochs (cap 100 + early stopping 10)', 'scheduler (none)'],
        diff_from_source=['segments: 2 s (L=9500) -> 5 s (L=23750 = 19 x 1250)',
                          'sampling: 256 Hz segments resampled per segment with resample_poly(125, 128) to 250 Hz',
                          'normalisation: harness per-channel z-score before resampling and saliency',
                          'weight decay 1e-4 always applied (paper: when overfitting; AdamW decoupled)',
                          'channel order: EEGPT order']),
    'bl_hybgnn': dict(
        paper='Wang et al. A Hybrid Graph Neural Network for Enhanced EEG-Based Depression Detection. '
              'IJCNN 2025, 10.1109/IJCNN64981.2025.11227546',
        code='github.com/wyyadams/HybGNN_DeprDetection commit 8d89f1ac87e138266a16c828511b38c229ed15b2 '
             '(HybGNN.py imported unmodified)',
        structure={'FGCN_K (L1) = 2': 'paper Table I (HUSM)', 'IGCN_K (L2) = 2': 'paper Table I (HUSM)',
                   'reg_num (N_R) = 4': 'paper Table I (HUSM)', 'SE_R (r) = 16': 'paper Table I (HUSM)',
                   'RGCN_K (L_R) = 1': 'paper Table I (HUSM)',
                   'lambda_g = miu_g = hyper_l1 = 1e-5': 'paper Table I (HUSM); same as HybGNN.py:337 example',
                   'out_dim = 128, gc_dim_node = 128': 'HybGNN.py:337 example (not in the paper)',
                   'node_in_dim = 672': 'FeatureEncoder output length for L=1250 (paper L=1000 -> 512)'},
        source_conflicts=['the __main__ example (HybGNN.py:337) uses reg_num=5, RGCN_K=2, SE_R=4; Table I gives 4, 1, 16 '
                          '-> Table I used (the example is a usage demo, not a configuration)',
                          'loss: paper CE + lambda*L_em; the official aux (HybGNN.py:279-289, :324, :327-331) has L1 '
                          '(Common_A, region graph)*hyper_l1 + Frobenius reconstruction*lambda_g + entropy*miu_g^2 '
                          '-> official code followed (loss = CE + aux)'],
        unspecified_in_source=['optimizer (AdamW)', 'weight decay (0.01, torch AdamW default)',
                               'early stopping (validation CE, patience 10)', 'scheduler (none)'],
        diff_from_source=['segments: paper 4 s @250 Hz (1000) -> 5 s resampled to 250 Hz (1250)',
                          'splits: paper subject-wise 10-fold -> harness splits',
                          'validation loss for early stopping is CE only; training loss is CE + aux',
                          'the official code hard-codes .cuda() in generate_adj -> GPU only']),
}

CONFIGS = {'bl_eegconformer': EEGConformerConfig, 'bl_eegnex': EEGNeXConfig, 'bl_eegpt_linprobe': EEGPTConfig,
           'bl_stgeformer': STGEFormerConfig, 'bl_xia2023': Xia2023Config, 'bl_esnn': ESNNConfig,
           'bl_hybgnn': HybGNNConfig}
