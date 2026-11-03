"""Exploratory (NOT pre-registered) contrasts, written 2026-10-31 after the
Qwen3.5-9B main results. Reported in the paper only as exploratory.

1. missing_v vs missing, item-paired (exact McNemar), in every condition where
   both exist (P8 proper is full cue only; see main_analysis.py).
2. Shape-perception gradient: isolated probe vs in-context probe_opt vs
   in-context probe_hole, crop-paired bootstrap differences.
3. Two-sided binomial test vs chance for every cell (detects below-chance
   cells, e.g. systematic avoidance of the correct option).
4. (added 10-31 ~14:40, after Gemini main results) Content interference:
   blank (shape only) vs full cue on side and missing, item-paired McNemar
   (both directions reported) plus crop-paired bootstrap CI.
5. Per-domain accuracy for every task x condition (domains.csv; secondary,
   about 20 items per cell for Gemini, 40 for local models).

Usage: python scripts/exploratory.py --items data/items/main/items.jsonl \
          --runs outputs/main/P2/<model>.jsonl --out outputs/main/analysis/<tag>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from main_analysis import CHANCE, boot_diff, mcnemar
from puzzlebench.analyze import load, score_runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metric", default="acc_cal", choices=["acc_cal", "acc_text"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    items, runs = load(args.items, args.runs)
    mc, gr = score_runs(items, runs)
    gr = gr.assign(acc_cal=gr.acc_text)
    df = pd.concat([mc, gr], ignore_index=True)
    df["acc"] = df[args.metric]

    rows = []
    for m, d in df.groupby("model"):
        m = m.split("/")[-1]
        sel = lambda t, c: d[(d.task == t) & (d.condition == c)]
        for c in sorted(d[d.task == "missing_v"].condition.unique()):
            a, b = sel("missing_v", c), sel("missing", c)
            n10, n01, p = mcnemar(a, b)
            rows.append(dict(model=m, contrast=f"missing_v - missing [{c}] [{n10} vs {n01}]",
                             est=a.acc.mean() - b.acc.mean(), lo=np.nan, hi=np.nan, p=p))
        for c in sorted(d[d.task == "probe_hole"].condition.unique()):
            for hi_t, lo_t in [("probe", "probe_opt"), ("probe_opt", "probe_hole"),
                               ("probe", "probe_hole")]:
                est, (lo, hi), p = boot_diff(sel(hi_t, c), sel(lo_t, c), "acc", rng)
                rows.append(dict(model=m, contrast=f"{hi_t} - {lo_t} [{c}]",
                                 est=est, lo=lo, hi=hi, p=p))
        for t in ("side", "missing"):
            a, b = sel(t, "blank-interlock"), sel(t, "interlock-intact-upright")
            n10, n01, p = mcnemar(a, b)
            est, (lo, hi), _ = boot_diff(a, b, "acc", rng)
            p2 = binomtest(n10, n10 + n01, .5).pvalue if n10 + n01 else np.nan
            rows.append(dict(model=m, contrast=f"blank - full [{t}] [{n10} vs {n01}] (two-sided p)",
                             est=est, lo=lo, hi=hi, p=p2))
        for (t, c), g in d.groupby(["task", "condition"]):
            ch = CHANCE.get(t, .25)
            k, n = int(g.acc.sum()), len(g)
            p = binomtest(k, n, ch).pvalue
            if p < 0.01 and k / n < ch:
                rows.append(dict(model=m, contrast=f"BELOW chance {t} [{c}] {k}/{n}",
                                 est=k / n - ch, lo=np.nan, hi=np.nan, p=p))
    res = pd.DataFrame(rows)
    res.to_csv(out / "exploratory.csv", index=False)
    dom = (df.assign(model=df.model.str.split("/").str[-1])
           .groupby(["model", "task", "condition", "domain"]).acc.agg(["mean", "count"])
           .round(3).reset_index())
    dom.to_csv(out / "domains.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500,
                           "display.max_colwidth", 80):
        print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
