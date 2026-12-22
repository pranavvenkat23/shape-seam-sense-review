#!/bin/sh
# Recompute every analysis output that depends only on the saved model
# records and item specifications, regenerate the paper's tables and
# Figures 2, 3, and 5, and compare the results with
# reference/. Needs no datasets, no GPU and no API key (about a minute).
set -eu
cd "$(dirname "$0")"
PY=${PY:-python}
export PYTHONPATH=src
ITEMS=data/items/main/items.jsonl

echo "== elicitation protocol assignment (format validation only)"
$PY scripts/p2_assign.py > /dev/null

echo "== local models (pre-registered analysis; calibrated accuracy)"
for pair in Qwen3-VL-4B-Instruct-4bit:qwen3vl_4b Qwen3-VL-8B-Instruct-4bit:qwen3vl_8b \
            Qwen3.5-9B-4bit:qwen35_9b gemma-4-12B-it-4bit:gemma; do
  m=${pair%%:*}; d=${pair##*:}
  $PY scripts/main_analysis.py --items $ITEMS --runs outputs/main/P2/$m.jsonl \
      --out outputs/main/analysis/$d > /dev/null
done
$PY scripts/main_analysis.py --items $ITEMS --runs outputs/main/P2/*.jsonl \
    --out outputs/main/analysis/all > /dev/null
echo "== local models (exploratory analyses)"
for pair in Qwen3-VL-4B-Instruct-4bit:qwen3vl_4b Qwen3-VL-8B-Instruct-4bit:qwen3vl_8b \
            Qwen3.5-9B-4bit:qwen35_9b_expl_v2 gemma-4-12B-it-4bit:gemma; do
  m=${pair%%:*}; d=${pair##*:}
  $PY scripts/exploratory.py --items $ITEMS --runs outputs/main/P2/$m.jsonl \
      --out outputs/main/analysis/$d > /dev/null
done

echo "== neighbour-side probe control"
$PY scripts/main_analysis.py --items data/items/audit_probe_nbr/items.jsonl \
    --runs outputs/audit/probe_nbr/*.jsonl --out outputs/audit/probe_nbr_analysis > /dev/null

echo "== probes with and without the Answer: prefill (saved validation replies)"
$PY scripts/pf_probe_check.py > /dev/null

echo "== Gemini reference (text accuracy): all 80 crops, and the original 40"
$PY scripts/main_analysis.py --items $ITEMS --runs outputs/gemini/*_3.8flash_low.jsonl \
    --metric acc_text --out outputs/gemini/analysis_full80 > /dev/null
$PY scripts/exploratory.py --items $ITEMS --runs outputs/gemini/*_3.8flash_low.jsonl \
    --metric acc_text --out outputs/gemini/analysis_full80 > /dev/null
$PY scripts/main_analysis.py --items $ITEMS --metric acc_text --out outputs/gemini/analysis_orig40 \
    --runs outputs/gemini/main_3.8flash_low.jsonl outputs/gemini/extra_grid_3.8flash_low.jsonl \
           outputs/gemini/extra_missing_v_3.8flash_low.jsonl outputs/gemini/extra_orient_3.8flash_low.jsonl \
           outputs/gemini/extra_probes_3.8flash_low.jsonl > /dev/null

echo "== GPT-5.5 (exploratory) and Gemini, frozen four-condition analysis"
$PY scripts/analyze_gpt55.py --runs outputs/openai/main_gpt55.jsonl --label gpt-5.5 \
    --out outputs/openai/analysis > /dev/null
# file order fixes the order of the seeded bootstrap resamples (as run for the paper)
$PY scripts/analyze_gpt55.py --runs outputs/gemini/main_3.8flash_low.jsonl outputs/gemini/extra_*_3.8flash_low.jsonl \
    --label gemini-3.8-flash --out outputs/openai/analysis > /dev/null

echo "== precision check (exploratory): Qwen3-VL-4B bf16 vs 4-bit, frozen analysis"
$PY scripts/analyze_precision.py > /dev/null

echo "== independent recomputation (does not use the analysis code)"
$PY scripts/independent_audit.py > /dev/null

echo "== pre-registered test for P1/P4 and side-item uniqueness sensitivity"
$PY scripts/audit_prereg_tests.py > /dev/null

echo "== tables and figures -> paper/"
mkdir -p paper/tables paper/figures
$PY scripts/make_tables.py > /dev/null
$PY scripts/make_precision_table.py > /dev/null
$PY scripts/make_figures.py fig2 fig3 fig4   # the paper's Figures 2, 5, and 3

echo "== compare with reference/"
$PY scripts/compare_reference.py
