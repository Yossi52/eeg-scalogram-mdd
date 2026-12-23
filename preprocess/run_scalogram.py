"""Generate CWT scalograms from filtered EEG CSV files.

Mumtaz : python preprocess/run_scalogram.py --data-dir data/mumtaz/csv --output-dir data/mumtaz/scalograms
         python src/make_t320.py build          # -> data/mumtaz/scalograms_t320 (used for training)
PRED+CT: python preprocess/run_scalogram.py --data-dir data/predct/csv --output-dir data/predct/scalograms_t320 \
             --file-pattern 'PREDCT_*_EC.csv' --time-pool 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scalogram_pipeline import PreprocessConfig, batch_process, get_cwt_scales, verify_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate CWT scalograms.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/mumtaz/csv"), help="Directory containing processed EEG CSV files.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/mumtaz/scalograms"), help="Directory where .npy and metadata files will be written.")
    parser.add_argument("--file-pattern", default="*EC.csv", help="Glob pattern for input CSV files.")
    parser.add_argument("--n-workers", type=int, default=1, help="Number of worker processes. Use 1 for debugging.")
    parser.add_argument("--sfreq", type=int, default=256, help="Sampling frequency in Hz.")
    parser.add_argument("--seg-sec", type=float, default=5.0, help="Segment length in seconds.")
    parser.add_argument("--artifact-threshold", type=float, default=100.0, help="Absolute amplitude threshold in microvolts.")
    parser.add_argument("--cwt-wavelet", default="cmor1.5-1.0", help="PyWavelets CWT wavelet name.")
    parser.add_argument("--cwt-freq-min", type=float, default=1.0, help="Minimum CWT frequency in Hz.")
    parser.add_argument("--cwt-freq-max", type=float, default=40.0, help="Maximum CWT frequency in Hz.")
    parser.add_argument("--cwt-n-scales", type=int, default=128, help="Number of CWT scales.")
    parser.add_argument("--time-pool", type=int, default=1, help="Average every k time samples after the CWT (4 for PRED+CT -> T=320).")
    parser.add_argument("--verify", action="store_true", help="Verify a few generated .npy files after processing.")
    parser.add_argument("--verify-samples", type=int, default=3, help="Number of generated files to verify.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PreprocessConfig(
        sfreq=args.sfreq,
        seg_sec=args.seg_sec,
        artifact_threshold=args.artifact_threshold,
        cwt_wavelet=args.cwt_wavelet,
        cwt_freq_min=args.cwt_freq_min,
        cwt_freq_max=args.cwt_freq_max,
        cwt_n_scales=args.cwt_n_scales,
        time_pool=args.time_pool,
    )
    scales, freqs = get_cwt_scales(config.cwt_wavelet, config.sfreq, config.cwt_freq_min, config.cwt_freq_max, config.cwt_n_scales)
    print(f"Data directory : {args.data_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Segment        : {config.seg_sec}s x {config.sfreq}Hz = {config.seg_samples} samples")
    print(f"CWT wavelet    : {config.cwt_wavelet}")
    print(f"CWT frequencies: {freqs[-1]:.1f}-{freqs[0]:.1f} Hz ({len(scales)} scales)")
    print(f"Output shape   : (N, 19, 1, {config.cwt_n_scales}, {config.seg_samples // config.time_pool})")

    summary = batch_process(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        config=config,
        file_pattern=args.file_pattern,
        n_workers=args.n_workers,
        verbose=True,
    )
    if not summary.empty:
        print(summary[["filename", "n_seg", "n_artifact", "artifact_ratio", "status"]].to_string(index=False))
    if args.verify:
        verify_output(args.output_dir, n_samples=args.verify_samples)


if __name__ == "__main__":
    main()
