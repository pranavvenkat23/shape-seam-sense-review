"""Score model outputs and the classical solvers per domain x task x condition.

Metrics for multiple-choice tasks (side, missing):
  text   greedy answer parsed from generated text (unparsable counts wrong)
  lik    argmax of option log-probabilities
  cal    argmax after removing each option's mean log-probability within the
         (model, domain, task, condition) cell -- label-free correction for
         option/position bias (e.g. always answering "right")
Grid task: exact match and per-slot accuracy of the parsed arrangement.

Usage: python -m puzzlebench.analyze --items data/items/pilot/items.jsonl \
          --runs outputs/pilot/*.jsonl
"""

import argparse
import glob
import json

import numpy as np
import pandas as pd

from .parsing import parse_final

MC_TASKS = ["side", "missing", "missing_rand", "probe", "probe_opt", "probe_hole",
            "side_v", "missing_v", "probe_nbr"]   # probe_nbr: 11-01 audit control
CHANCE = {"side": 0.25, "missing": 0.25, "grid_exact": 1 / 24, "grid_slot": 0.25}


def load(items_path, run_globs):
    items = pd.DataFrame([json.loads(l) for l in open(items_path)]).set_index("id")
    runs = []
    for g in run_globs:
        for p in glob.glob(g):
            runs += [json.loads(l) for l in open(p)]
    runs = pd.DataFrame(runs)
    return items, runs


def score_runs(items, runs):
    df = runs.merge(items, left_on="id", right_index=True, how="left")
    # API runs have no option log-probs and may reason before answering:
    # re-parse their text with the final-answer extractor
    api = df.scores.isna()
    df.loc[api, "parsed"] = [parse_final(t, k, c or []) for t, k, c in
                             zip(df.text[api], df.task[api], df.choices[api])]
    mc = df[df.task.isin(MC_TASKS)].copy()
    # calibrated answers (only for runs that recorded option log-probs)
    cal_ans = {}
    for key, g in mc.groupby(["model", "domain", "task", "condition"]):
        if g.scores.isna().any():
            continue
        S = pd.DataFrame(list(g.scores), index=g.index)
        S = S.sub(S.max(axis=1), axis=0)
        S = S - np.log(np.exp(S).sum(axis=1)).values[:, None]   # log-softmax over options
        S = S - S.mean(axis=0)
        cal_ans.update(S.idxmax(axis=1).to_dict())
    mc["cal_answer"] = pd.Series(cal_ans, dtype=object)
    has_lp = mc.lik_answer.notna()
    mc["acc_text"] = (mc.parsed == mc.answer).astype(float)
    mc["acc_lik"] = (mc.lik_answer == mc.answer).astype(float).where(has_lp)
    mc["acc_cal"] = (mc.cal_answer == mc.answer).astype(float).where(has_lp)
    mc["parse_ok"] = mc.parsed.notna().astype(float)

    gr = df[df.task == "grid"].copy()
    gr["acc_text"] = (gr.parsed == gr.answer).astype(float)
    def slot_acc(r):
        if not isinstance(r.parsed, str):
            return 0.0
        return np.mean([a == b for a, b in zip(r.parsed.split(","), r.answer.split(","))])
    gr["acc_slot"] = gr.apply(slot_acc, axis=1) if len(gr) else []
    gr["parse_ok"] = gr.parsed.notna().astype(float)
    return mc, gr


def solver_table(items):
    it = items.reset_index()
    it["content_ok"] = (it.content_solver == it.answer).astype(float)
    # shape oracle: unique by construction whenever outlines carry knobs
    it["shape_ok"] = np.where(it.shape == "interlock", 1.0, np.nan)
    return it.groupby(["task", "domain", "condition"])[["content_ok"]].mean().unstack("domain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    items, runs = load(args.items, args.runs)
    mc, gr = score_runs(items, runs)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print("== classical content solver accuracy (chance 0.25 side/missing, 1/24 grid)")
    print(solver_table(items).round(2))
    for model, g in mc.groupby("model"):
        print(f"\n== {model}: multiple-choice (n per cell = {int(g.groupby(['task','domain','condition']).size().median())})")
        t = g.groupby(["task", "condition", "domain"])[["acc_text", "acc_lik", "acc_cal"]].mean()
        print(t.unstack("domain").round(2))
        print("parse rate:", g.parse_ok.mean().round(3))
        sides = g[g.task == "side"]
        if len(sides):
            print("side-task answer distribution (text):",
                  sides.parsed.value_counts(normalize=True).round(2).to_dict())
    for model, g in gr.groupby("model"):
        print(f"\n== {model}: 2x2 grid (exact / per-slot)")
        print(g.groupby(["condition", "domain"])[["acc_text", "acc_slot"]].mean().unstack("domain").round(2))
        print("parse rate:", g.parse_ok.mean().round(3))


if __name__ == "__main__":
    main()
