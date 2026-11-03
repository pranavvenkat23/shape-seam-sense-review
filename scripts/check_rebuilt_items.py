"""Check that items rebuilt from the source datasets match the ones used.

Compares data/items/main_rebuilt/items.jsonl with data/items/main/items.jsonl
(every field except the image path), and the SHA-256 of each rebuilt image
sent to GPT-5.5 with outputs/openai/requests_manifest.csv.

    python scripts/check_rebuilt_items.py
"""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}


old = load(ROOT / "data/items/main/items.jsonl")
new = load(ROOT / "data/items/main_rebuilt/items.jsonl")
same = sum(i in new and {k: v for k, v in old[i].items() if k != "image"}
           == {k: v for k, v in new[i].items() if k != "image"} for i in old)
print(f"item specifications identical: {same}/{len(old)} (rebuilt set has {len(new)})")

rows = list(csv.DictReader(open(ROOT / "outputs/openai/requests_manifest.csv")))
match = sum(hashlib.sha256((ROOT / new[r["id"]]["image"]).read_bytes()).hexdigest() == r["image_sha256"]
            for r in rows)
print(f"rebuilt images identical to those sent to GPT-5.5: {match}/{len(rows)}")
