"""Frozen analysis for the exploratory precision check
(prereg/EXPLORATORY_PRECISION.md; written 2026-11-02 before any bf16 output).

Qwen3-VL-4B-Instruct at bf16 versus its existing 4-bit run, on the same
2,028 items (outputs/precision/subset_ids.txt). Calibration as in the main
analysis (mean-centring within model x domain x task x condition; every cell
here is complete). Inference is at the source-crop level: each of the 80
crops comes from a distinct source image and contributes several items.

  cells     accuracy per precision, crop-cluster bootstrap 95% CI
  gate      bf16 full-cue check: one-sided binomial p < 0.01 vs chance,
            missing or side (descriptive of bf16; not evidence of a change)
  paired    bf16 minus 4-bit per cell: crop-cluster bootstrap CI and a
            two-sided crop-level sign-flip permutation p, Holm over 9 cells;
            classified by the frozen rule (equivalent within +-0.10 /
            difference / inconclusive); item-level discordant counts and
            choice agreement are descriptive
  contrasts P6, P8 and the probe gradient for bf16 (descriptive)

    PYTHONPATH=src python scripts/analyze_precision.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from puzzlebench.analyze import score_runs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/precision/analysis"
Q4 = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
BF16 = "Qwen/Qwen3-VL-4B-Instruct"
RUNS = {Q4: ["outputs/main/P2/Qwen3-VL-4B-Instruct-4bit.jsonl",
             "outputs/audit/probe_nbr/Qwen3-VL-4B-Instruct-4bit.jsonl"],
        BF16: ["outputs/precision/Qwen3-VL-4B-Instruct-bf16.jsonl",
               "outputs/precision/probe_nbr_Qwen3-VL-4B-Instruct-bf16.jsonl"]}
FULL, BLANK = "interlock-intact-upright", "blank-interlock"
CELLS = [("missing", FULL), ("side", FULL), ("missing_rand", FULL), ("missing_v", FULL),
         ("missing", BLANK), ("probe", BLANK), ("probe_opt", BLANK), ("probe_hole", BLANK),
         ("probe_nbr", BLANK)]
CHANCE = {"probe": .5, "probe_opt": .5, "probe_hole": .5, "probe_nbr": .5}
MARGIN = 0.10
B = 10_000


def stem(iid):
    dom, src, task, _ = iid.split("|")
    return f"{dom}|{src}|{task.replace('_rand', '').replace('_v', '')}"


def crop_means(df, col):
    g = df.groupby("source")[col].agg(["sum", "count"])
    return g


def boot_ci(df, col, rng):
    g = crop_means(df, col)
    idx = rng.integers(len(g), size=(B, len(g)))
    return np.percentile(g["sum"].values[idx].sum(1) / g["count"].values[idx].sum(1), [2.5, 97.5])


def paired(a, b, col, rng):
    """a, b: same items (aligned by id). Crop-level paired difference a - b."""
    j = a.set_index("id")[[col, "source"]].join(b.set_index("id")[[col]], rsuffix="_b", how="inner")
    j["d"] = j[col] - j[f"{col}_b"]
    g = j.groupby("source")["d"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    est = s.sum() / c.sum()
    idx = rng.integers(len(g), size=(B, len(g)))
    ci = np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])
    flips = rng.choice([-1, 1], size=(B, len(g)))
    null = (flips * s).sum(1) / c.sum()
    p = (1 + (np.abs(null) >= abs(est) - 1e-12).sum()) / (B + 1)
    n10 = int(((j[col] == 1) & (j[f"{col}_b"] == 0)).sum())
    n01 = int(((j[col] == 0) & (j[f"{col}_b"] == 1)).sum())
    return dict(est=est, lo=ci[0], hi=ci[1], p=p, n=len(j), bf16_only=n10, q4_only=n01)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def classify(r):
    diff = (r["lo"] > 0 or r["hi"] < 0) and r["p_holm"] < .05
    equiv = r["lo"] >= -MARGIN and r["hi"] <= MARGIN
    if diff and equiv:
        return "difference, smaller than 0.10"
    if diff:
        return "difference"
    if equiv:
        return "equivalent within +-0.10"
    return "inconclusive"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    ids = {l.strip() for l in open(ROOT / "outputs/precision/subset_ids.txt") if l.strip()}
    items = pd.concat([pd.DataFrame([json.loads(l) for l in open(ROOT / p)]) for p in
                       ("data/items/main/items.jsonl", "data/items/audit_probe_nbr/items.jsonl")])
    items = items.drop_duplicates("id").set_index("id")
    runs = pd.DataFrame([json.loads(l) for m in RUNS for p in RUNS[m] for l in open(ROOT / p)])
    runs = runs[runs.id.isin(ids)]
    assert set(runs.model) == {Q4, BF16}, set(runs.model)
    for m in (Q4, BF16):
        got = runs[runs.model == m]
        assert got.id.nunique() == len(got) == len(ids), (m, len(got), got.id.nunique(), len(ids))
    mc, _ = score_runs(items, runs)
    by = {m: mc[mc.model == m] for m in (Q4, BF16)}

    cells, pairs = [], []
    for t, c in CELLS:
        ch = CHANCE.get(t, .25)
        sel = {m: by[m][(by[m].task == t) & (by[m].condition == c)] for m in by}
        for m, g in sel.items():
            for col in ("acc_cal", "acc_text"):
                lo, hi = boot_ci(g, col, rng)
                cells.append(dict(precision="bf16" if m == BF16 else "4bit", task=t, condition=c,
                                  metric=col, n=len(g), acc=g[col].mean(), lo=lo, hi=hi,
                                  p_vs_chance=binomtest(int(g[col].sum()), len(g), ch,
                                                        alternative="greater").pvalue))
        agree = (sel[BF16].set_index("id").cal_answer
                 == sel[Q4].set_index("id").cal_answer.reindex(sel[BF16].id)).mean()
        for col in ("acc_cal", "acc_text"):
            r = paired(sel[BF16], sel[Q4], col, rng)
            pairs.append(dict(task=t, condition=c, metric=col, cal_choice_agreement=agree, **r))
    cells, pairs = pd.DataFrame(cells), pd.DataFrame(pairs)
    for col in ("acc_cal", "acc_text"):
        k = pairs.metric == col
        pairs.loc[k, "p_holm"] = holm(pairs.loc[k, "p"].values)
    pairs["verdict"] = pairs.apply(classify, axis=1)
    cells.to_csv(OUT / "cells.csv", index=False)
    pairs.to_csv(OUT / "paired.csv", index=False)

    gate = {}
    for t in ("missing", "side"):
        for col in ("acc_cal", "acc_text"):
            r = cells[(cells.precision == "bf16") & (cells.task == t) & (cells.condition == FULL)
                      & (cells.metric == col)].iloc[0]
            gate[f"{t} {col}"] = dict(acc=r.acc, p=r.p_vs_chance)
    passes = any(v["p"] < .01 for k, v in gate.items() if k.endswith("acc_cal"))

    b = by[BF16]
    con = {}
    for name, (ta, tb) in {"P6 missing_rand - missing (full cue)": ("missing_rand", "missing"),
                           "P8 missing_v - missing (full cue)": ("missing_v", "missing")}.items():
        a = b[(b.task == ta) & (b.condition == FULL)].assign(id=lambda d: d.id.map(stem))
        c = b[(b.task == tb) & (b.condition == FULL)].assign(id=lambda d: d.id.map(stem))
        con[name] = paired(a, c, "acc_cal", rng)
    for ta, tb in (("probe", "probe_opt"), ("probe_opt", "probe_hole"), ("probe_opt", "probe_nbr")):
        a, c = b[(b.task == ta) & (b.condition == BLANK)], b[(b.task == tb) & (b.condition == BLANK)]
        d = a.groupby("source").acc_cal.mean() - c.groupby("source").acc_cal.mean().reindex(
            a.groupby("source").acc_cal.mean().index)
        idx = rng.integers(len(d), size=(B, len(d)))
        lo, hi = np.percentile(d.values[idx].mean(1), [2.5, 97.5])
        con[f"gradient {ta} - {tb} (blank, crop means)"] = dict(est=float(d.mean()), lo=lo, hi=hi)
    rep = dict(gate_bf16=gate, bf16_passes_full_cue_check=passes, contrasts_bf16=con,
               note="Gate = descriptive of bf16. Precision effects only from paired.csv.")
    (OUT / "summary.json").write_text(json.dumps(rep, indent=1, default=float))
    pd.set_option("display.width", 220)
    print(cells[cells.metric == "acc_cal"].round(3).to_string(index=False))
    print(pairs.round(3).to_string(index=False))
    print(json.dumps(rep, indent=1, default=float))


if __name__ == "__main__":
    main()
