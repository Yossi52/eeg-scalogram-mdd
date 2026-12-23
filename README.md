# Evaluating Axis-Wise Convolution and Electrode Positional Encoding for Subject-Independent Depression Classification from EEG Scalograms

Code and results for *Evaluating Axis-Wise Convolution and Electrode Positional Encoding for Subject-Independent Depression Classification from EEG Scalograms* (Kang & Kim, manuscript under review at *Biomedical Signal Processing and Control*).

The model treats each EEG channel's CWT scalogram as one token:

1. **Phase 1, per-channel convolution.** Each 128 × 320 scalogram is reduced to a 64-d token.
2. **Positional encoding.** Each channel gets an electrode-position encoding.
3. **Spatial Transformer.** One layer with 2 heads mixes the 19 channel tokens.
4. **Classifier.** It averages the tokens and gives an MDD probability per 5 s segment. A subject's prediction is the
   mean over their segments.

The paper compares four Phase-1 convolutions crossed with five positional encodings (a 4 × 5 grid, 3 seeds, two
cohorts) against seven published baselines. It also includes an augmentation sweep and attribution analyses.

The repository contains:
- The preprocessing for both cohorts.
- CWT scalogram generation.
- The 4 × 5 grid.
- The reproduced baselines.
- Cross-validated training.
- The attribution and embedding extraction.
- Every result reported in the paper, at subject level.

## Layout

```text
preprocess/   EDF/.mat -> filtered CSV -> CWT scalograms; PRED+CT labels, subject rule, splits
src/          model (models.py), grid definition (specs.py), dataset, training (train.py)
baselines/    seven baselines on raw EEG with the same folds (train_baselines.py), third-party fetch script
analysis/     statistical tests (stats_grid.py), figure scripts (plot_fig*.py), embedding/attention/attribution extraction, Youden thresholds, result index
results/      released results (see "Results")
```

## Grid names

| paper (Phase 1)            | run name       | `--conv_mode`    | Phase-1 parameters |
|----------------------------|----------------|------------------|-------------------:|
| Spectral-first (factorized)| `specfirst`    | `spectral_first` | 26,192 |
| Temporal-first (factorized)| `tempfirst`    | `temporal_first` | 26,192 |
| Joint 2D (26k)             | `rectmatch26k` | `rect_matched`   | 26,932 |
| Joint 2D (100k)            | `rect100k`     | `rectangular`    | 99,984 |

| paper (PE)                 | run name   | `--pe_mode`   |
|----------------------------|------------|---------------|
| 3D anatomical              | `pe3d`     | `3d`          |
| 2D scalp projection        | `pe2d`     | `2d`          |
| Shuffled 3D (derangement)  | `pe3dshuf` | `3d_shuffled` |
| Learnable                  | `pelearn`  | `learnable`   |
| None                       | `penone`   | `none`        |

A run is named `{mz|pc}_{conv}_{pe}`, where `mz` is Mumtaz and `pc` is PRED+CT; for example `mz_specfirst_pe3d`.
`src/specs.py` lists all 20 cells.

## Installation

Tested with Python 3.9, PyTorch 2.6.0 (CUDA 11.8 for the scalogram models, 12.4 for the baselines), and an NVIDIA RTX A6000.

```bash
pip install -r requirements.txt
```

**PyWavelets version.** The stored Mumtaz scalograms were computed with PyWavelets 1.5.0, and the PRED+CT scalograms
with 1.6.0. The two versions give CWT values that differ by up to about 1e-4. Use 1.5.0 for Mumtaz if you need
bit-identical inputs.

## Data

Neither dataset is redistributed here. Put the files under `data/`, or set `DATA_DIR`. Outputs go to `outputs/`,
or to `OUT_DIR` if set.

```text
data/
├── mumtaz/
│   ├── edf/               raw EDF files ("H S1 EC.edf", "MDD S1 EC.edf", ...)
│   ├── csv/               preprocess/mumtaz_edf_to_csv.py
│   ├── scalograms/        preprocess/run_scalogram.py   (T = 1280)
│   └── scalograms_t320/   src/make_t320.py              (T = 320, used for training)
└── predct/
    ├── raw/Depression Rest/   Data_4_Import_REST.xlsx, Matlab Files/*_Depression_REST.mat
    ├── participants_predct.csv, preproc_summary.csv
    ├── csv/
    └── scalograms_t320/
```

- **Mumtaz** (MDD vs. HC; Mumtaz et al., 2017). Download "MDD Patients and Healthy Controls EEG Data" from figshare (2016 deposit).
  Eyes-closed recordings: 58 subjects (28 HC, 30 MDD).
- **PRED+CT** "Depression Rest" (Cavanagh et al.). Download it from the PRED+CT repository. Labels come from the BDI
  score:
  - BDI < 7 → HC.
  - BDI > 13 → elevated depressive symptoms.
  - BDI 7–13 → excluded.

  Participants with fewer than 12 clean 5 s segments are also excluded. That leaves 113 participants (73 HC, 40
  elevated).

### Preprocessing

**Mumtaz.** `mumtaz_edf_to_csv.py` applies these steps:
1. Keep all 20 EEG channels, including A2-A1.
2. 50 Hz notch filter.
3. 0.5–70 Hz FIR band-pass filter.
4. Common average reference over the 20 channels.
5. Export to CSV at 256 Hz. The later steps use only the 19 10–20 channels.

**PRED+CT.** `predct_mat_to_csv.py` applies these steps:
1. Select the 19 10–20 electrodes.
2. Split the recording at EEGLAB boundary events.
3. 60 Hz notch filter.
4. 0.5–70 Hz band-pass filter.
5. Resample from 500 to 256 Hz.
6. 19-channel average reference, removing the shared online reference potential (located between Cz and CPz) and restoring Cz.
7. Keep the eyes-closed blocks, trimmed to whole 5 s segments.

**Scalograms** (both cohorts):
- 5 s segments at 256 Hz.
- Segments with any |x| > 100 µV are flagged as artifacts and excluded.
- `cmor1.5-1.0` CWT, 128 log-spaced scales from 1 to 40 Hz, log power.
- Average pooling over time by 4, so T = 320.

```bash
# Mumtaz
python preprocess/mumtaz_edf_to_csv.py
python preprocess/run_scalogram.py --data-dir data/mumtaz/csv --output-dir data/mumtaz/scalograms
python src/make_t320.py build && python src/make_t320.py verify

# PRED+CT
python preprocess/predct_labels.py
python preprocess/predct_mat_to_csv.py
python preprocess/run_scalogram.py --data-dir data/predct/csv --output-dir data/predct/scalograms_t320 \
    --file-pattern 'PREDCT_*_EC.csv' --time-pool 4
python preprocess/predct_subjects.py   # minimum-segment rule (released copy: results/predct_subjects.csv)
python preprocess/predct_splits.py     # 10-fold splits (released copies: results/predct_splits_seed{42,43,44}.csv)
```

## Training

**Cross-validation.**
- **Mumtaz:** leave-one-subject-out, 58 folds.
  - Test: 1 subject.
  - Validation: 4 subjects (2 HC, 2 MDD).
  - Training: the other 53.
- **PRED+CT:** subject-level stratified 10-fold.
  - Test: 1 fold.
  - Validation: 1 fold.
  - Training: 8 folds.

**Optimisation.**
- AdamW, learning rate 1e-4, weight decay 1e-2.
- Label smoothing 0.1.
- Batch size 8.
- ReduceLROnPlateau.
- Early stopping on validation loss, patience 10.

**Seeds.** Every fold is seeded with `seed * 1000 + fold`.

```bash
# one grid cell, one seed, both cohorts
python src/train.py --spec mz_specfirst_pe3d --run_name mz_specfirst_pe3d --seed 42 --in_memory --resume
python src/train.py --dataset predct --split_file results/predct_splits_seed42.csv \
    --spec pc_specfirst_pe3d --run_name pc_specfirst_pe3d --seed 42 --in_memory --resume

# the whole grid
for seed in 42 43 44; do for cell in $(python -c "import sys; sys.path.insert(0, 'src'); from specs import ORDER; print(' '.join(c[3:] for c in ORDER))"); do
  python src/train.py --spec mz_$cell --run_name mz_$cell --seed $seed --in_memory --resume
  python src/train.py --dataset predct --split_file results/predct_splits_seed$seed.csv \
      --spec pc_$cell --run_name pc_$cell --seed $seed --in_memory --resume
done; done
```

**Augmentation sweep** (Mumtaz, spectral-first + 3D PE, seed 42). The sweep covers all 15 combinations of:

| token | augmentation    | flags |
|-------|-----------------|-------|
| `tm`  | time mask       | `--aug_p_time_mask 0.5` (max 15 %) |
| `fm`  | frequency mask  | `--aug_p_freq_mask 0.5` (max 15 %) |
| `cd`  | channel drop    | `--aug_p_channel_drop 0.5` (2 channels) |
| `gn`  | Gaussian noise  | `--aug_p_gaussian 0.5` (σ = 0.05) |

```bash
python src/train.py --conv_mode spectral_first --pe_mode 3d --run_name mz_aug_tm_gn --seed 42 --in_memory --resume \
    --aug_p_time_mask 0.5 --aug_p_gaussian 0.5
```

Each run writes these files to `outputs/results/{run}_seed{seed}/`:
- `config.json`
- `folds.csv`
- `epochs.csv`
- `segments.csv`
- `subjects.csv`
- `val_predictions.csv`
- `metrics.csv`

Checkpoints go to `outputs/checkpoints/`. Training is deterministic. On the same GPU and software, fold 1 of
`mz_specfirst_pe3d` and `pc_specfirst_pe3d` (seed 42) reproduces the released results bit for bit.

## Baselines

The seven baselines use the same folds, seeds, and segment selection as the scalogram models. Their input is the
filtered 5 s raw EEG (19 × 1280), z-scored per channel with training-subject statistics.

| run name            | model | source |
|---------------------|-------|--------|
| `bl_xia2023`        | Xia et al. 2023, MHSA connectivity + CNN | re-implemented from the paper |
| `bl_esnn`           | ESNN (Yang et al. 2026) | re-implemented from the paper and zf703/ESNN |
| `bl_hybgnn`         | HybGNN (Wang et al. 2025) | official `HybGNN.py`, unmodified |
| `bl_stgeformer`     | STGE-Former | official code + `patches/stgeformer_19ch.patch` |
| `bl_eegconformer`   | EEG-Conformer | PyTorch port of the official code |
| `bl_eegnex`         | EEGNeX | PyTorch port of the official Keras model |
| `bl_eegpt_linprobe` | EEGPT, frozen encoder + linear probe | official code and checkpoint |

**What each baseline keeps from its source:** its optimiser, learning rate, batch size, and other published settings
(see `baselines/configs.py`).

**What the harness standardises:**
- At most 100 epochs.
- Early stopping on validation loss, patience 10.
- Gradient clipping at 1.0.

Each run's `config.json` lists every deviation from the original code.

```bash
bash baselines/fetch_third_party.sh   # EEGPT, STGE-Former, HybGNN at the pinned commits (+ EEGPT checkpoint, manual)
python baselines/train_baselines.py --model bl_eegnex --seed 42
python baselines/train_baselines.py --model bl_eegnex --seed 42 --dataset predct \
    --split_file results/predct_splits_seed42.csv --run_name pc_bl_eegnex
```

## Analysis

Statistical tests and Figures 3 and S1 run directly from the released CSVs in `results/` (no checkpoints needed):

```bash
# Supplementary Tables S5-S6: GEE tests, 4x5 interaction residuals, paired DeLong tests (95% CIs)
# for PE, convolution, and baseline comparisons, and the seed-42 augmentation sweep
python analysis/stats_grid.py
# Figure 3 (4x5 Subject AUC matrix & marginals) and Supplementary Fig. S1 (augmentation sweep)
python analysis/plot_fig3_grid.py
python analysis/plot_fig_s1_aug.py
# PRED+CT validation-fold Youden thresholds, from the released or new results
python analysis/thr_val_youden.py [results_dir]
# Result tables
python analysis/build_index.py [results_dir]
```

Figures 4–6 require fold checkpoints from `src/train.py` (to extract test-set embeddings, attention, channel occlusion,
and IG-mean attributions; `.npz` files and checkpoints are not redistributed in this repository):

```bash
# Extract embeddings/attention and IG-mean/occlusion into outputs/analysis/
python analysis/extract_embeddings_attention.py
python analysis/extract_attribution.py run
# Generate Figures 4, 5, and 6 (outputs/figures/)
python analysis/plot_fig4_pe_mechanism.py
python analysis/plot_fig5_spatial_spectral.py
python analysis/plot_fig6_tsne.py
```

`plot_fig4/5/6` also accept extracted archives via `VIZ_ARTIFACTS_ZIP` / `VIZ_ATTR_ZIP` (or custom directory paths via
`VIZ_ARTIFACTS_DIR` / `VIZ_ATTR_DIR`).

## Results

`results/` holds every run reported in the paper:
- The 4 × 5 grid: 20 cells × 2 cohorts × 3 seeds.
- The seven baselines: 7 × 2 cohorts × 3 seeds.
- The augmentation sweep: 15 runs on Mumtaz, seed 42. Its no-augmentation reference is `mz_specfirst_pe3d`, seed 42.

| file | content |
|------|---------|
| `runs_index.csv` | one row per run and seed: subject- and segment-level accuracy, AUC, balanced accuracy, sensitivity, specificity, F1, Brier |
| `subject_predictions_long.csv` | one row per run, seed and test subject: mean MDD probability, prediction, label (input of the paired DeLong and GEE tests) |
| `aug_sweep_seed42_summary.csv` | augmentation sweep |
| `predct_thr_val_youden*.csv` | PRED+CT with validation-fold Youden thresholds (per run and per fold) |
| `predct_subjects.csv`, `predct_splits_seed*.csv` | PRED+CT minimum-segment rule and splits |
| `runs/{run}_seed{S}/` | `config.json`, `folds.csv` (validation subjects, normalisation statistics, best epoch), `subjects.csv`, `val_subjects.csv`, `metrics.csv` |
| `stats/` | individual paired DeLong contrast tables (PE, convolution, baselines, augmentation) and grid interaction residuals generated by `analysis/stats_grid.py` |

Checkpoints and segment-level predictions are not included.

## Citation

Full bibliographic details will be updated upon publication.

```bibtex
@article{kang_scalogram_mdd,
  title   = {Evaluating Axis-Wise Convolution and Electrode Positional Encoding for Subject-Independent Depression Classification from EEG Scalograms},
  author  = {Kang, Yongsik and Kim, Jeeyoung},
  journal = {Biomedical Signal Processing and Control},
  year    = {TBA},
  volume  = {TBA},
  pages   = {TBA},
  doi     = {TBA}
}
```

## License and Third-Party Attribution

This repository is distributed under the **GNU General Public License v3.0 (GPL-3.0)** (see `LICENSE`). We adopt GPL-3.0
for the entire repository because `baselines/conformer.py` is a derivative PyTorch port of `EEG-Conformer`, which is
released under GPL-3.0.

All seven reproduced baselines retain clear attribution to their original papers and upstream repositories. Repositories
without an explicit license (`STGE-Former`, `HybGNN`) are **not redistributed** here and are instead fetched directly
from their pinned upstream commits via `baselines/fetch_third_party.sh`:

| Baseline | Upstream repository / reference | Commit | Upstream license | How used in this repo |
|----------|----------------------------------|--------|------------------|-----------------------|
| **EEG-Conformer** (`baselines/conformer.py`) | [eeyhsong/EEG-Conformer](https://github.com/eeyhsong/EEG-Conformer) (Song et al., *IEEE TNSRE* 2023) | — | **GPL-3.0** | Derivative PyTorch port adapted for 19 ch × 5 s input and binary head; training loop decoupled into `train_baselines.py` |
| **EEGNeX** (`baselines/eegnex.py`) | [chenxiachan/EEGNeX](https://github.com/chenxiachan/EEGNeX) (Chen et al., 2024) | — | **MIT** | Derivative PyTorch port of `EEGNeX_8_32` matching upstream Keras padding and BatchNorm axis |
| **EEGPT** (`baselines/eegpt_probe.py`) | [BINE022/EEGPT](https://github.com/BINE022/EEGPT) (Wang et al., *NeurIPS* 2024) | `a0e0a8f` | **Apache-2.0** | Fetched by `fetch_third_party.sh`; frozen encoder + linear probe adapted from `linear_probe_EEGPT_BCIC2A.py` (checkpoint downloaded manually) |
| **STGE-Former** (`baselines/stgeformer.py`) | [RockyChen0205/STGE-Former](https://github.com/RockyChen0205/STGE-Former) (Chen et al., 2025) | `612e0d4` | None listed | Not redistributed; fetched by `fetch_third_party.sh` and patched via `baselines/patches/stgeformer_19ch.patch` |
| **HybGNN** (`baselines/hybgnn.py`) | [wyyadams/HybGNN_DeprDetection](https://github.com/wyyadams/HybGNN_DeprDetection) (Wang et al., *IJCNN* 2025) | `8d89f1a` | None listed | Not redistributed; fetched by `fetch_third_party.sh`, `HybGNN.py` used unmodified |
| **ESNN** (`baselines/esnn.py`) | [zf703/ESNN](https://github.com/zf703/ESNN) (Yang et al., *IRBM* 2026) | `355cb52` | None listed | Re-implemented from the paper and reference repo (no training script or saliency module in upstream) |
| **Xia et al. 2023** (`baselines/xia2023.py`) | Xia et al., *IEEE Access* 2023 (`10.1109/ACCESS.2023.3270426`) | — | N/A | Re-implemented from the paper (no public code repository) |
