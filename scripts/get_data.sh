#!/bin/sh
# Download the four source datasets into data/raw/ (about 1 GB) and verify
# them against the checksums of the copies used in the paper. The files are
# not redistributed here (DIV2K and LC25000 are for research use only).
# Revisions are pinned; file lists and checksums must match exactly, because
# source crops are drawn from the files present (an extra file changes them).
set -eu
cd "$(dirname "$0")/.."
HF=https://huggingface.co/datasets
mkdir -p data/raw/div2k data/raw/bbbc039

fetch() {  # url  output  sha256
  [ -f "$2" ] || curl -L --fail -o "$2" "$1"
  echo "$3  $2" | shasum -a 256 -c -
}

fetch "$HF/deepinv/DIV2K/resolve/7c7ec3ce2d21e61e9791b4756920d08f8fd8ea46/DIV2K_valid_HR.zip" \
  data/raw/div2k_valid.zip 20dd31fd84d777bc1cf5d6b7654a3f569c0aec74458ae094122ad1d0489900fc
[ -d data/raw/div2k/DIV2K_valid_HR ] || unzip -q data/raw/div2k_valid.zip -d data/raw/div2k

fetch "$HF/1aurent/LC25000/resolve/2387ffed63932faa8fd05c679ffec85fc3153f61/data/train-00000-of-00004-40f80292828d4b6c.parquet" \
  data/raw/lc25000_0.parquet c8469ac1740bd335485c78429b16423a26832ef7ba1fe75bc55daaa646cb7972

fetch "$HF/zacharielegault/Kermany2017-OCT/resolve/a3e2648ca05c3351b300f2afb82166aa9b6399f3/data/test-00000-of-00001.parquet" \
  data/raw/oct_test.parquet f77fb7460c315a2b704848fc4f7a21664a929553357df5b5b02ecb47f261b454

# BBBC039: exactly the 199 files listed in data/raw/bbbc039/sha256.txt
cd data/raw/bbbc039
awk '{print $2}' sha256.txt | while read -r f; do
  mkdir -p "$(dirname "$f")"
  [ -f "$f" ] || curl -sL --fail -o "$f" "$HF/niccogreek/bbbc039-cellpose/resolve/de439cd01d616ad2b43c6171aefb6245df4e28fc/$f"
done
shasum -a 256 -c --quiet sha256.txt && echo "BBBC039: 199 files OK"
