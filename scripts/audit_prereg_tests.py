"""Pre-submission audit checks (2026-11-03; changes no reported result).

1. P1 and P4 with the pre-registered test. PREREG says "Paired contrasts by
   exact McNemar test on items"; main_analysis.py gives P6 and P8 an exact
   one-sided McNemar test but P1 and P4 a one-sided crop-bootstrap p. Here
   P1 (square-intact vs interlock-eroded) and P4 (square-eroded upright vs
   rotated, per domain) get the exact one-sided McNemar test, P6 and P8 as in
   main_analysis.py, with Holm over the same 12 tests per model.
2. Side-item uniqueness sensitivity. verify_items.py flags two side items
   (div2k/0868 side1, oct/705 side1) whose wrong side reaches pixel IoU
   0.60-0.61; the generator's parametric knob IoU gives 0.593 and 0.598
   (below tau = 0.6). The parametric values are recomputed here, and the side
   contrasts are recomputed without the two items (calibration as in the main
   analysis: within cells that include them).

Local models use acc_cal, Gemini acc_text, as in the paper. Writes
outputs/audit/p1p4_mcnemar.csv and outputs/audit/side_uniqueness_sensitivity.csv.

    PYTHONPATH=src python scripts/audit_prereg_tests.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from main_analysis import FULL, SQ, BLANK, holm, mcnemar
from puzzlebench.analyze import load, score_runs
from puzzlebench.solver import OPPOSITE, SIDES, knob_iou
from puzzlebench.tasks import sample_geometry

ITEMS = ROOT / "data/items/main/items.jsonl"
OUT = ROOT / "outputs/audit"
FLAGGED = {"natural|div2k/0868|side1|": "right", "oct|oct/705|side1|": "left"}
DOMAINS = ("natural", "histology", "oct", "fluorescence")
ERODED, SQ_ER, SQ_ER_ROT = ("interlock-eroded-upright", "square-eroded-upright",
                            "square-eroded-rotated")


def scored(runs, metric):
    items, rr = load(str(ITEMS), runs)
    mc, gr = score_runs(items, rr)
    gr = gr.assign(acc_cal=gr.acc_text)
    df = pd.concat([mc, gr], ignore_index=True)
    df["acc"] = df[metric]
    return df


def prereg_tests(df, metric):
    rows = []
    for m, g in df.groupby("model"):
        sel = lambda t, c, d=None: g[(g.task == t) & (g.condition == c) & ((g.domain == d) if d else True)]
        r = []
        for t in ("side", "missing"):
            r.append((f"P1 seam>shape [{t}]",) + mcnemar(sel(t, SQ), sel(t, ERODED)))
            for dom in DOMAINS:
                r.append((f"P4 rotation cost [{t},{dom}]",)
                         + mcnemar(sel(t, SQ_ER, dom), sel(t, SQ_ER_ROT, dom)))
        r.append(("P6 missing_rand > missing (full cue)",) + mcnemar(sel("missing_rand", FULL), sel("missing", FULL)))
        r.append(("P8 missing_v > missing (full cue)",) + mcnemar(sel("missing_v", FULL), sel("missing", FULL)))
        ph = holm(np.array([x[3] for x in r]))
        for (name, n10, n01, p), h in zip(r, ph):
            rows.append(dict(model=m.split("/")[-1], metric=metric, contrast=name,
                             n10=n10, n01=n01, p_mcnemar=p, p_holm=h))
    return rows


def oracle_ious():
    seeds = {}
    for line in open(ITEMS):
        it = json.loads(line)
        seeds[it["source"]] = it["seed"]
    rows = []
    for key, wrong in FLAGGED.items():
        src = key.split("|")[1]
        geo, part = sample_geometry(src, int(seeds[src]), n_missing=2)
        a, s, b = geo.side_items[1]
        for sd in SIDES:
            ka, kna = part.side_profile(a, sd)
            kb, knb = part.side_profile(b, OPPOSITE[sd])
            rows.append(dict(item=key + "*", side=sd, true_side=s, piece_a=ka, piece_b=kb,
                             complementary={ka, kb} == {"tab", "blank"},
                             knob_iou=knob_iou(kna, knb)))
    return rows


def side_sensitivity(df, metric):
    contrasts = [("full cue", FULL, None), ("shape removed", FULL, SQ),
                 ("content removed (blank - full)", BLANK, FULL),
                 ("seams degraded without shape", SQ, SQ_ER),
                 ("P1 seam>shape", SQ, ERODED), ("P3 shape gain when eroded", ERODED, SQ_ER)]
    rows = []
    for m, g in df[df.task == "side"].groupby("model"):
        flag = g.id.map(lambda i: i[:i.rindex("|") + 1] in FLAGGED)
        for keep, sub in (("all 160", g), ("without 2 flagged", g[~flag])):
            for name, c1, c2 in contrasts:
                a = sub[sub.condition == c1].acc.mean()
                b = sub[sub.condition == c2].acc.mean() if c2 else 0.0
                rows.append(dict(model=m.split("/")[-1], metric=metric, items=keep,
                                 contrast=name, n=int((sub.condition == c1).sum()), est=a - b))
    out = pd.DataFrame(rows)
    piv = out.pivot_table(index=["model", "metric", "contrast"], columns="items", values="est").reset_index()
    piv["change"] = piv["without 2 flagged"] - piv["all 160"]
    return piv


def main():
    gem = scored(sorted(glob.glob(str(ROOT / "outputs/gemini/*_3.8flash_low.jsonl"))), "acc_text")
    loc = scored(sorted(glob.glob(str(ROOT / "outputs/main/P2/*.jsonl"))), "acc_cal")
    pd.DataFrame(prereg_tests(gem, "acc_text") + prereg_tests(loc, "acc_cal")).to_csv(
        OUT / "p1p4_mcnemar.csv", index=False)
    sens = pd.concat([side_sensitivity(gem, "acc_text"), side_sensitivity(loc, "acc_cal")])
    sens.to_csv(OUT / "side_uniqueness_sensitivity.csv", index=False)
    pd.DataFrame(oracle_ious()).to_csv(OUT / "side_uniqueness_oracle.csv", index=False)
    print(pd.read_csv(OUT / "p1p4_mcnemar.csv").round(4).to_string())
    print(sens.round(4).to_string())
    print(pd.read_csv(OUT / "side_uniqueness_oracle.csv").round(3).to_string())


if __name__ == "__main__":
    main()
