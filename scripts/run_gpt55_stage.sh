#!/bin/zsh
# Exploratory GPT-5.5 evaluation (prereg/EXPLORATORY_GPT55.md): submit one
# stage's items to the Batch API in chunks of 40 (each booked at worst case
# until collected), then collect finished batches and submit more until every
# item of the stage has a record. Usage: run_gpt55_stage.sh <items.jsonl> <n_items>
cd "$(dirname "$0")/.."
ITEMS=$1; N=$2; OUT=outputs/openai/main_gpt55.jsonl
R="env PYTHONPATH=src .venv/bin/python -u -m puzzlebench.run_openai"
start=$(date +%s)
while true; do
  eval $R collect --out $OUT
  eval $R submit --items $ITEMS --out $OUT --budget_usd 25 --global_budget_usd 25 --chunk 40
  have=$(.venv/bin/python -c "
import json,sys
ids={json.loads(l)['id'] for l in open('$ITEMS')}
try: done={json.loads(l)['id'] for l in open('$OUT')}
except FileNotFoundError: done=set()
print(len(ids & done))")
  echo "$(date '+%H:%M') stage records: $have / $N"
  [ "$have" -ge "$N" ] && break
  [ $(( $(date +%s) - start )) -gt 108000 ] && { echo "30 h elapsed; stopping"; break; }
  sleep 180
done
echo done
