"""Frozen analysis for the exploratory GPT-5.5 evaluation
(prereg/EXPLORATORY_GPT55.md; written 2026-11-01 before any GPT-5.5 output).

Text accuracy with parse_final (unparsable / incomplete = wrong), the gate
(one-sided binomial vs 0.25 on full-cue missing, p < 0.01), per-condition
accuracy with crop-cluster bootstrap CIs, and four item-paired contrasts
(two-sided crop-cluster bootstrap CI, exact two-sided McNemar, Holm across
the four). Run on the GPT-5.5 records, and on the Gemini records for the
side-by-side comparison:

    PYTHONPATH=src python scripts/analyze_gpt55.py --runs outputs/openai/main_gpt55.jsonl \
        --label gpt-5.5 --out outputs/openai/analysis
    PYTHONPATH=src python scripts/analyze_gpt55.py --runs outputs/gemini/*_3.8flash_low.jsonl \
        --label gemini-3.8-flash --out outputs/openai/analysis
"""
import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from puzzlebench.parsing import parse_final

ROOT = Path(__file__).resolve().parents[1]
FULL, BLANK, SQI, SQE = ("interlock-intact-upright", "blank-interlock",
                         "square-intact-upright", "square-eroded-upright")
CONTRASTS = [("shape removed: full - square-intact", FULL, SQI),
             ("content removed: full - blank", FULL, BLANK),
             ("seams degraded without shape: square-intact - square-eroded", SQI, SQE),
             ("shape alone vs content alone: blank - square-intact", BLANK, SQI)]


def mcnemar_two_sided(n10, n01):
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps):
    order = np.argsort(ps)
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(2026)
    items = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/items/main/items.jsonl")}
    acc, meta = {}, defaultdict(int)
    for f in a.runs:
        for l in open(f):
            r = json.loads(l)
            it = items.get(r["id"])
            if it is None or it["task"] != "missing" or it["condition"] not in (FULL, BLANK, SQI, SQE):
                continue
            if r["id"] in acc:
                raise SystemExit(f"duplicate record {r['id']}")
            p = parse_final(r.get("text") or "", "missing", it["choices"])
            acc[r["id"]] = float(p == it["answer"])
            meta["n"] += 1
            meta["unparsed"] += p is None
            meta["incomplete"] += r.get("status") == "incomplete"
            meta["reasoning_tokens"] += (r.get("usage") or {}).get("reasoning", 0) or 0
    res = {"label": a.label, "n_records": meta["n"], "unparsed": meta["unparsed"],
           "incomplete": meta["incomplete"],
           "mean_reasoning_tokens": meta["reasoning_tokens"] / max(meta["n"], 1), "cells": {},
           "contrasts": [], "by_domain": {}}

    def crop(i):
        return "|".join(i.split("|")[:2])

    def boot(vals_by_crop):
        v = np.array(list(vals_by_crop.values()))
        bs = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
        return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    for c in (FULL, BLANK, SQI, SQE):
        ids = [i for i in acc if items[i]["condition"] == c]
        if not ids:
            continue
        by = defaultdict(list)
        for i in ids:
            by[crop(i)].append(acc[i])
        m, lo, hi = boot({k: np.mean(v) for k, v in by.items()})
        cell = dict(n=len(ids), acc=m, lo=lo, hi=hi)
        if c == FULL:
            k = int(sum(acc[i] for i in ids))
            cell["gate_p"] = binomtest(k, len(ids), 0.25, alternative="greater").pvalue
            cell["gate_passed"] = bool(cell["gate_p"] < 0.01)
        res["cells"][c] = cell
        for d in ("natural", "histology", "oct", "fluorescence"):
            v = [acc[i] for i in ids if items[i]["domain"] == d]
            res["by_domain"].setdefault(c, {})[d] = (float(np.mean(v)), len(v)) if v else None
    ps = []
    for name, hi_c, lo_c in CONTRASTS:
        by, n10, n01, n = defaultdict(list), 0, 0, 0
        for i in acc:
            if items[i]["condition"] != hi_c:
                continue
            j = i.replace(hi_c, lo_c)
            if j not in acc:
                continue
            n += 1
            n10 += acc[i] > acc[j]
            n01 += acc[i] < acc[j]
            by[crop(i)].append(acc[i] - acc[j])
        if not n:
            continue
        m, lo, hi = boot({k: np.mean(v) for k, v in by.items()})
        p = mcnemar_two_sided(n10, n01)
        ps.append(p)
        res["contrasts"].append(dict(contrast=name, n=n, est=m, lo=lo, hi=hi, n10=n10, n01=n01, p=p))
    for c, ph in zip(res["contrasts"], holm(ps) if ps else []):
        c["p_holm"] = ph
        c["verdict"] = ("effect" if (c["lo"] > 0 or c["hi"] < 0) and ph < 0.05
                        else "no cost (upper CI < 0.10)" if c["hi"] < 0.10 and c["lo"] > -0.10
                        else "inconclusive")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.label}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("label", "n_records", "unparsed", "incomplete")}))
    for c, v in res["cells"].items():
        print(f"  {c}: {v['acc']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] n={v['n']}"
              + (f"  gate p={v['gate_p']:.2g} passed={v['gate_passed']}" if "gate_p" in v else ""))
    for c in res["contrasts"]:
        print(f"  {c['contrast']}: {c['est']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] "
              f"{c['n10']} vs {c['n01']}, p_holm={c['p_holm']:.3g} -> {c['verdict']}")


if __name__ == "__main__":
    main()
