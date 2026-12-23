#!/usr/bin/env bash
# Fetch the third-party code used by three baselines, at the commits used in the paper, into baselines/third_party/.
#   EEGPT        (Apache-2.0)  encoder for the linear-probe baseline
#   STGE-Former  (no license)  official model code, patched for 19 channels x 1280 samples (patches/stgeformer_19ch.patch)
#   HybGNN       (no license)  official HybGNN.py, used unmodified
# The EEGPT checkpoint eegpt_mcae_58chs_4s_large4E.ckpt (~1 GB) must be downloaded by hand from the link in the EEGPT
# README (https://github.com/BINE022/EEGPT) into baselines/third_party/eegpt_mcae_58chs_4s_large4E.ckpt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p third_party
get() {  # url dir commit
  [ -d "third_party/$2" ] || git clone -q "$1" "third_party/$2"
  git -C "third_party/$2" checkout -q "$3"
  echo "$2 @ $(git -C "third_party/$2" rev-parse --short HEAD)"
}
get https://github.com/BINE022/EEGPT.git EEGPT a0e0a8fad729e2ecf4eedb3a81548a6e6d48a705
get https://github.com/RockyChen0205/STGE-Former.git STGE-Former 612e0d4b5758d28569b4d4c92841c1041a0c3401
git -C third_party/STGE-Former apply --check ../../patches/stgeformer_19ch.patch 2>/dev/null \
  && git -C third_party/STGE-Former apply ../../patches/stgeformer_19ch.patch && echo "STGE-Former patched" \
  || echo "STGE-Former patch already applied (or local changes present)"
get https://github.com/wyyadams/HybGNN_DeprDetection.git HybGNN_DeprDetection 8d89f1ac87e138266a16c828511b38c229ed15b2
[ -f third_party/eegpt_mcae_58chs_4s_large4E.ckpt ] || echo "NOTE: EEGPT checkpoint missing (see header of this script)"
