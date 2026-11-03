"""Pre-registered main analysis (PREREG 2026-10-31, item set v2 / protocol P2).

Per model x task x condition: calibrated accuracy (primary), text accuracy,
95% cluster-bootstrap CI over source crops, one-sided binomial p vs chance.
Contrasts P1-P8 with bootstrap CIs (unpaired-by-condition differences are
paired by crop because every crop appears in every condition) and exact
McNemar for the item-paired contrasts P6 and P8. Holm-corrected within model.

Usage: python scripts/main_analysis.py --items data/items/main/items.jsonl \
          --runs "outputs/main/P2/*.jsonl" --out outputs/main/analysis
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from puzzlebench.analyze import load, score_runs

CHANCE = {"probe": .5, "probe_opt": .5, "probe_hole": .5, "grid": 1 / 24}
B = 10_000
FULL, SQ, BLANK = "interlock-intact-upright", "square-intact-upright", "blank-interlock"


def stem(iid):
    """Crop + item index, without task variant or condition, so missing,
    missing_rand and missing_v of the same geometry pair up."""
    dom, src, task, _ = iid.split("|")
    return f"{dom}|{src}|{task.replace('_rand', '').replace('_v', '')}"


def boot_mean(df, col, rng):
    """Cluster bootstrap over crops of the item-mean of `col`."""
    if len(df) == 0:
        return np.array([np.nan, np.nan])
    g = df.groupby("source")[col].agg(["sum", "count"])
    idx = rng.integers(len(g), size=(B, len(g)))
    s, c = g["sum"].values[idx].sum(1), g["count"].values[idx].sum(1)
    return np.percentile(s / c, [2.5, 97.5])


def boot_diff(a, b, col, rng):
    """CI of mean(a) - mean(b), resampling crops jointly (paired by crop)."""
    if len(a) == 0 or len(b) == 0:
        return np.nan, (np.nan, np.nan), np.nan
    ga = a.groupby("source")[col].agg(["sum", "count"])
    gb = b.groupby("source")[col].agg(["sum", "count"]).reindex(ga.index).fillna(0)
    idx = rng.integers(len(ga), size=(B, len(ga)))
    da = ga["sum"].values[idx].sum(1) / ga["count"].values[idx].sum(1)
    db = gb["sum"].values[idx].sum(1) / np.maximum(gb["count"].values[idx].sum(1), 1)
    d = da - db
    return d.mean(), np.percentile(d, [2.5, 97.5]), (d <= 0).mean()


def mcnemar(a, b):
    """Exact one-sided McNemar: is a better than b on the same item stems?"""
    if len(a) == 0 or len(b) == 0:
        return 0, 0, np.nan
    j = a.set_index(a.id.map(stem)).acc.to_frame("a").join(
        b.set_index(b.id.map(stem)).acc.to_frame("b"), how="inner")
    n10, n01 = int(((j.a == 1) & (j.b == 0)).sum()), int(((j.a == 0) & (j.b == 1)).sum())
    p = binomtest(n10, n10 + n01, .5, alternative="greater").pvalue if n10 + n01 else 1.0
    return n10, n01, p


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/main/analysis")
    ap.add_argument("--metric", default="acc_cal", choices=["acc_cal", "acc_text"])
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    items, runs = load(args.items, args.runs)
    mc, gr = score_runs(items, runs)
    gr = gr.assign(acc_cal=gr.acc_text)          # grid: exact match, no calibration
    df = pd.concat([mc, gr], ignore_index=True)
    df["acc"] = df[args.metric]

    cells = []
    for (m, t, c), g in df.groupby(["model", "task", "condition"]):
        ch = CHANCE.get(t, .25)
        lo, hi = boot_mean(g, "acc", rng)
        cells.append(dict(model=m.split("/")[-1], task=t, condition=c, n=len(g),
                          acc=g.acc.mean(), lo=lo, hi=hi, acc_text=g.acc_text.mean(),
                          p_vs_chance=binomtest(int(g.acc.sum()), len(g), ch,
                                                alternative="greater").pvalue))
    cells = pd.DataFrame(cells)
    cells.to_csv(out / "cells.csv", index=False)

    con = []
    for m, g in df.groupby("model"):
        sel = lambda t, c, d=None: g[(g.task == t) & (g.condition == c) & ((g.domain == d) if d else True)]
        rows = []
        for t in ("side", "missing"):
            seam = (sel(t, FULL), sel(t, "interlock-eroded-upright"))
            shape = (sel(t, FULL), sel(t, SQ))
            # P1: seam effect > shape effect  <=>  acc(square) - acc(eroded) > 0
            d, ci, p = boot_diff(shape[1], seam[1], "acc", rng)
            rows.append(dict(contrast=f"P1 seam>shape [{t}]", est=d, lo=ci[0], hi=ci[1], p=p))
            b = sel(t, BLANK)
            lo, hi = boot_mean(b, "acc", rng)
            rows.append(dict(contrast=f"P2 shape-only acc [{t}] (claim if hi < .35)",
                             est=b.acc.mean(), lo=lo, hi=hi, p=np.nan))
            d, ci, p = boot_diff(sel(t, "interlock-eroded-upright"), sel(t, "square-eroded-upright"), "acc", rng)
            rows.append(dict(contrast=f"P3 shape gain when eroded [{t}] (claim if hi <= .10)",
                             est=d, lo=ci[0], hi=ci[1], p=np.nan))
            for dom in ("natural", "histology", "oct", "fluorescence"):
                d, ci, p = boot_diff(sel(t, "square-eroded-upright", dom),
                                     sel(t, "square-eroded-rotated", dom), "acc", rng)
                rows.append(dict(contrast=f"P4 rotation cost [{t},{dom}]", est=d, lo=ci[0], hi=ci[1], p=p))
        s = g[g.task == "side"]
        rows.append(dict(contrast="P5 cal - text accuracy [side]",
                         est=s.acc_cal.mean() - s.acc_text.mean(), lo=np.nan, hi=np.nan, p=np.nan))
        n10, n01, p = mcnemar(sel("missing_rand", FULL), sel("missing", FULL))
        rows.append(dict(contrast=f"P6 missing_rand > missing (full cue) [{n10} vs {n01}]",
                         est=sel("missing_rand", FULL).acc.mean() - sel("missing", FULL).acc.mean(),
                         lo=np.nan, hi=np.nan, p=p))
        for t in ("probe_opt", "probe_hole"):
            lo, hi = boot_mean(sel(t, BLANK), "acc", rng)
            rows.append(dict(contrast=f"P7 in-context {t} (shape-only image)",
                             est=sel(t, BLANK).acc.mean(), lo=lo, hi=hi, p=np.nan))
        n10, n01, p = mcnemar(sel("missing_v", FULL), sel("missing", FULL))
        rows.append(dict(contrast=f"P8 missing_v > missing (full cue) [{n10} vs {n01}]",
                         est=sel("missing_v", FULL).acc.mean() - sel("missing", FULL).acc.mean(),
                         lo=np.nan, hi=np.nan, p=p))
        r = pd.DataFrame(rows)
        tested = r.p.notna()
        r.loc[tested, "p_holm"] = holm(r.loc[tested, "p"].values)
        r.insert(0, "model", m.split("/")[-1])
        con.append(r)
    con = pd.concat(con, ignore_index=True)
    con.to_csv(out / "contrasts.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 400)
    print(cells.round(3).to_string(index=False))
    print()
    print(con.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
