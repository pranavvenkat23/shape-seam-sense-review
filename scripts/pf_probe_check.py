"""Exploratory check: probe answers with and without the "Answer:" prefill.

Compares the two elicitation protocols (NP = P0, PF = P1) on the shape-probe
items of the format-validation sets, which every local model answered under
both. Re-scores saved replies only; no model is run. The raw-text counts are
the ones in the paper.

    python scripts/pf_probe_check.py   # -> outputs/audit/pf_probe_check.csv
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SETS = [("pilot3", "outputs/screen", "outputs/protocol_val/P1"),
        ("pilot4", "outputs/protocol_val/v2_P0", "outputs/protocol_val/v2_P1")]
MODELS = ["Qwen3-VL-4B-Instruct-4bit", "Qwen3-VL-8B-Instruct-4bit",
          "Qwen3.5-9B-4bit", "gemma-4-12B-it-4bit"]


def replies(path, keep):
    rows = map(json.loads, open(path))
    return {r["id"]: r for r in rows if r["id"] in keep}


rows = []
for name, np_dir, pf_dir in SETS:
    d = ROOT / "data" / "items" / name
    val = set((d / "val_ids.txt").read_text().split())
    items = {r["id"]: r for r in map(json.loads, open(d / "items.jsonl"))
             if r["id"] in val and r["task"].startswith("probe")}
    for m in MODELS:
        a = replies(ROOT / np_dir / f"{m}.jsonl", items)
        b = replies(ROOT / pf_dir / f"{m}.jsonl", items)
        for i in sorted(set(a) & set(b)):
            key = items[i]["answer"]
            rows.append(dict(model=m, items=name, task=items[i]["task"], n=1,
                             text_np=a[i]["parsed"] == key, text_pf=b[i]["parsed"] == key,
                             text_same=a[i]["parsed"] == b[i]["parsed"],
                             lik_np=a[i]["lik_answer"] == key, lik_pf=b[i]["lik_answer"] == key,
                             lik_same=a[i]["lik_answer"] == b[i]["lik_answer"]))
d = pd.DataFrame(rows)
counts = d.columns[3:]
d[counts] = d[counts].astype(int)
by_task = d.groupby(["model", "items", "task"], as_index=False)[list(counts)].sum()
total = d.groupby("model", as_index=False)[list(counts)].sum().assign(items="all", task="all")
out = pd.concat([by_task, total])[list(d.columns)]
out.to_csv(ROOT / "outputs" / "audit" / "pf_probe_check.csv", index=False)
print(out.to_string(index=False))
