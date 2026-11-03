"""Generate puzzle items for every domain and condition.

Usage: python scripts/build_items.py --n 6 --out data/items/pilot
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from puzzlebench.sources import DOMAINS
from puzzlebench.tasks import build_items, GRID, CELL

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=6, help="source crops per domain")
ap.add_argument("--out", default="data/items/pilot")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--domains", default=",".join(DOMAINS))
ap.add_argument("--version", type=int, default=1, help="item-set version (see tasks.build_items)")
ap.add_argument("--exclude", default="", help="items.jsonl whose source images must not be reused")
args = ap.parse_args()

out = Path(args.out)
(out / "img").mkdir(parents=True, exist_ok=True)
excluded = {json.loads(l)["source"] for l in open(args.exclude)} if args.exclude else set()
all_items, t0 = [], time.time()


def sources(dom):
    """First n crops of the domain whose source image is not excluded."""
    kept = 0
    for sid, img in DOMAINS[dom](10**6, GRID * CELL, seed=args.seed):
        if sid in excluded:
            continue
        yield sid, img
        kept += 1
        if kept == args.n:
            return


for d_i, dom in enumerate(args.domains.split(",")):
    for s_i, (sid, img) in enumerate(sources(dom)):
        geo_seed = args.seed * 1_000_003 + d_i * 10_007 + s_i
        items, geo = build_items(sid, img, geo_seed, out / "img", dom,
                                 version=args.version)
        all_items += items
    print(f"{dom}: done ({time.time() - t0:.0f}s, {len(all_items)} items so far)", flush=True)
with open(out / "items.jsonl", "w") as f:
    for it in all_items:
        f.write(json.dumps(it) + "\n")
print("wrote", len(all_items), "items to", out / "items.jsonl")
