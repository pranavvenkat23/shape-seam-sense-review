#!/bin/sh
# Exploratory precision check (prereg/EXPLORATORY_PRECISION.md): Qwen3-VL-4B
# at bf16 on the fixed 2,028-item subset, protocol P0 exactly as the 4-bit
# run. Resumable (run_mlx skips ids already in the output file). Needs
# outputs/precision/subset_ids.txt from `precision_opcheck.py inputs`.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1
PY=.venv/bin/python
M=Qwen/Qwen3-VL-4B-Instruct
IDS=outputs/precision/subset_ids.txt
OUT=outputs/precision/Qwen3-VL-4B-Instruct-bf16.jsonl
FULL=interlock-intact-upright
BLANK=blank-interlock
run() { $PY -m puzzlebench.run_mlx --model $M --protocol P0 --ids $IDS "$@"; }
# full-cue check first
run --items data/items/main/items.jsonl --out $OUT --conditions $FULL --tasks missing,side
run --items data/items/main/items.jsonl --out $OUT --conditions $FULL --tasks missing_rand,missing_v
run --items data/items/main/items.jsonl --out $OUT --conditions $BLANK --tasks missing,probe,probe_opt,probe_hole
run --items data/items/audit_probe_nbr/items.jsonl --out outputs/precision/probe_nbr_Qwen3-VL-4B-Instruct-bf16.jsonl \
    --conditions $BLANK --tasks probe_nbr
echo "ALL DONE"
