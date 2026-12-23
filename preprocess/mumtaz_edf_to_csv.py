"""Mumtaz EDF -> filtered CSV (one file per recording).

Eyes-closed recordings only. Steps (as used for the paper):
  1. read the EDF without the two auxiliary channels 'EEG 23A-23R' and 'EEG 24A-24R'
  2. rename to 10-20 names (19 scalp electrodes + A2, the A2-A1 channel), set the standard_1020 montage
  3. 50 Hz notch filter (MNE default FIR)
  4. 0.5-70 Hz FIR band-pass (firwin, zero-phase)
  5. common average reference over all 20 recorded channels (19 scalp + A2-A1)
  6. export to CSV in microvolts; the scalogram step keeps the 19 scalp electrodes by name
"""

from __future__ import annotations

import argparse
from pathlib import Path

CHANNELS_19 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2",
]
EXCLUDE_CHANNELS = ["EEG 23A-23R", "EEG 24A-24R"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mumtaz EDF -> filtered, average-referenced 256 Hz CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", type=Path, default=Path("data/mumtaz/edf"), help="Directory containing EDF files.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/mumtaz/csv"), help="Directory for filtered CSV files.")
    parser.add_argument("--condition", default="EC", help="Filename token to include, e.g. EC for eyes-closed recordings.")
    parser.add_argument("--exclude-token", default="TASK", help="Filename token to exclude.")
    parser.add_argument("--notch-freq", type=float, default=50.0, help="Notch filter frequency in Hz.")
    parser.add_argument("--l-freq", type=float, default=0.5, help="Band-pass low cutoff in Hz.")
    parser.add_argument("--h-freq", type=float, default=70.0, help="Band-pass high cutoff in Hz.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing CSV files.")
    return parser.parse_args()


def standardize_channel_names(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """'EEG Fp1-LE' -> 'Fp1', 'EEG A2-A1' -> 'A2'. All 20 channels are kept (A2 enters the average reference)."""
    rename_map = {ch: ch.replace("EEG ", "").replace("-LE", "").replace("A2-A1", "A2").strip() for ch in raw.ch_names}
    raw.rename_channels(rename_map)
    missing = sorted(set(CHANNELS_19) - set(raw.ch_names))
    if missing:
        raise ValueError(f"Missing required EEG channels: {missing}")
    raw.set_montage("standard_1020", match_case=False, verbose=False)
    return raw


def preprocess_file(path: Path, output_dir: Path, args: argparse.Namespace) -> Path:
    import mne

    output_path = output_dir / f"{path.stem.replace('  ', ' ')}.csv"   # some EDF names contain a double space
    if output_path.exists() and not args.overwrite:
        print(f"[skip] {output_path.name} already exists")
        return output_path
    raw = mne.io.read_raw_edf(path, exclude=EXCLUDE_CHANNELS, preload=True, verbose=False)
    raw = standardize_channel_names(raw)
    raw.notch_filter(freqs=args.notch_freq, verbose=False)
    raw.filter(args.l_freq, args.h_freq, fir_design="firwin", verbose=False)
    raw.set_eeg_reference("average", verbose=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw.to_data_frame().to_csv(output_path)
    print(f"[ok] {path.name} -> {output_path}")
    return output_path


def main() -> None:
    args = parse_args()
    files = sorted(
        path for path in args.input_dir.glob("*.edf")
        if args.condition in path.name and args.exclude_token not in path.name
    )
    if not files:
        raise FileNotFoundError(f"No EDF files matched in {args.input_dir}")
    for path in files:
        preprocess_file(path, args.output_dir, args)


if __name__ == "__main__":
    main()
