"""Derive the P2 protocol assignment from format validation only.

Rule (PREREG 2026-10-31, refined the same day before any main-set output):
tasks are grouped into families whose members are contrasted directly
(missing/missing_rand/missing_v, side/side_v, the three probes, grid). A model
uses P0 for a family if P0 strict-parse, pooled over that family's validation
items, is >= 0.95. Otherwise it uses P1, if P1 passes V1 (>= 0.95) and V2
(median option mass >= 0.90; grid: starts with a digit >= 0.95). Otherwise
the family is excluded for that model. Accuracy is never consulted.

Writes outputs/main/P2_assignment.json and prints the evidence table.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_protocol import strict

FAMILIES = {"missing": ["missing", "missing_rand", "missing_v"], "side": ["side", "side_v"],
            "probe": ["probe", "probe_opt", "probe_hole"], "grid": ["grid"]}
VAL = [("data/items/pilot4/items.jsonl", "data/items/pilot4/val_ids.txt",
        {"P0": "outputs/protocol_val/v2_P0/*.jsonl", "P1": "outputs/protocol_val/v2_P1/*.jsonl"}),
       ("data/items/pilot3/items.jsonl", "data/items/pilot3/val_ids.txt",
        {"P0": "outputs/screen/*.jsonl", "P1": "outputs/protocol_val/P1/*.jsonl"})]


def rows():
    out = []
    for items_path, ids_path, runs in VAL:
        items = {json.loads(l)["id"]: json.loads(l) for l in open(items_path)}
        ids = set(open(ids_path).read().split())
        for proto, g in runs.items():
            for p in glob.glob(g):
                for l in open(p):
                    r = json.loads(l)
                    if r["id"] not in ids:
                        continue
                    it = items[r["id"]]
                    s = strict(r["text"], it["task"], it["choices"] or [])
                    mass = (np.exp(np.logaddexp.reduce(list(r["scores"].values())))
                            if r.get("scores") else np.nan)
                    out.append(dict(model=r["model"].split("/")[-1], proto=proto, task=it["task"],
                                    v1=s is not None, mass=mass,
                                    digit=r["text"].lstrip(" *:")[:1] in "1234" and r["text"].strip() != ""))
    return pd.DataFrame(out)


def main():
    df = rows()
    fam_of = {t: f for f, ts in FAMILIES.items() for t in ts}
    df["family"] = df.task.map(fam_of)
    assign, table = {}, []
    for m, g in df.groupby("model"):
        assign[m] = {}
        for fam, ts in FAMILIES.items():
            p0 = g[(g.proto == "P0") & (g.family == fam)]
            p1 = g[(g.proto == "P1") & (g.family == fam)]
            v1_p0 = p0.v1.mean() if len(p0) else np.nan
            v1_p1 = p1.v1.mean() if len(p1) else np.nan
            v2_p1 = (p1.digit.mean() if fam == "grid" else p1.mass.median()) if len(p1) else np.nan
            if v1_p0 >= 0.95:
                choice = "P0"
            elif v1_p1 >= 0.95 and v2_p1 >= (0.95 if fam == "grid" else 0.90):
                choice = "P1"
            else:
                choice = "exclude"
            for t in ts:
                assign[m][t] = choice
            table.append(dict(model=m, family=fam, n_P0=len(p0), V1_P0=v1_p0, n_P1=len(p1),
                              V1_P1=v1_p1, V2_P1=v2_p1, choice=choice))
    out = Path("outputs/main")
    out.mkdir(parents=True, exist_ok=True)
    json.dump(assign, open(out / "P2_assignment.json", "w"), indent=1)
    t = pd.DataFrame(table)
    t.to_csv(out / "P2_assignment_evidence.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
