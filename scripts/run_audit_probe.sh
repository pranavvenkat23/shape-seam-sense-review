#!/bin/zsh
# Audit control (2026-11-01, exploratory): neighbour-side probe with tab/blank
# wording on the same images and edges as probe_hole (blank + full cue).
# Probes use P0 for every model under P2, so P0 here. One model at a time.
cd "$(dirname "$0")/.."
mkdir -p outputs/audit/probe_nbr
for m in Qwen3-VL-4B-Instruct-4bit Qwen3-VL-8B-Instruct-4bit Qwen3.5-9B-4bit gemma-4-12B-it-4bit; do
  PYTHONPATH=src .venv/bin/python -m puzzlebench.run_mlx --model mlx-community/$m \
    --items data/items/audit_probe_nbr/items.jsonl --out outputs/audit/probe_nbr/$m.jsonl \
    --protocol P0 >> outputs/audit/probe_nbr/$m.log 2>&1
done
echo done
