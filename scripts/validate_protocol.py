"""Check a protocol's validity criteria (PREREG, 2026-10-31: V1-V3).

V1  strict parse: the reply starts with a valid answer         (gate: >= 0.95)
V2  multiple choice: median probability mass on option tokens at the first
    generated position (gate: >= 0.90); grid: reply starts with a digit (>= 0.95)
V3  agreement with P0 answers where P0 was itself valid         (report: >= 0.80)

Usage: python scripts/validate_protocol.py --items data/items/pilot3/items.jsonl \
          --runs outputs/protocol_val/P1/*.jsonl --p0 outputs/screen/*.jsonl
"""
import argparse
import glob
import json
import re

import numpy as np
import pandas as pd


def strict(text, task, choices):
    t = re.sub(r"^[\s\*\"'`:]+", "", text)
    if task == "grid":
        m = re.match(r"([1-4])\D{0,3}([1-4])\D{0,3}([1-4])\D{0,3}([1-4])", t)
        return ",".join(m.groups()) if m else None
    for c in choices:
        if re.match(rf"{re.escape(c)}(?![A-Za-z0-9])", t, flags=re.I if len(c) > 1 else 0):
            return c
    return None


def load(paths):
    rows = []
    for g in paths:
        for p in glob.glob(g):
            rows += [json.loads(l) for l in open(p)]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--p0", nargs="*", default=[])
    args = ap.parse_args()
    items = pd.DataFrame([json.loads(l) for l in open(args.items)]).set_index("id")
    df = load(args.runs).merge(items[["task", "choices", "answer"]], left_on="id", right_index=True)
    df["strict"] = [strict(t, k, c or []) for t, k, c in zip(df.text, df.task, df.choices)]
    df["v1"] = df.strict.notna()
    df["mass"] = [np.exp(np.logaddexp.reduce(list(s.values()))) if isinstance(s, dict) else np.nan
                  for s in df.scores]
    df["digit"] = df.text.str.lstrip(" *:").str.match(r"[1-4]")
    rows = []
    p0 = load(args.p0).merge(items[["task", "choices"]], left_on="id", right_index=True) \
        if args.p0 else None
    if p0 is not None:
        p0["strict"] = [strict(t, k, c or []) for t, k, c in zip(p0.text, p0.task, p0.choices)]
    for (m, t), g in df.groupby(["model", "task"]):
        r = dict(model=m.split("/")[-1], task=t, n=len(g), V1=g.v1.mean(),
                 V2=(g.digit.mean() if t == "grid" else g.mass.median()),
                 acc_strict=(g.strict == g.answer).mean())
        r["valid"] = r["V1"] >= 0.95 and r["V2"] >= (0.95 if t == "grid" else 0.90)
        if p0 is not None:
            q = p0[(p0.model == m) & (p0.task == t)]
            if len(q):
                p0_valid = q.strict.notna().mean()
                j = g.merge(q[["id", "strict"]], on="id", suffixes=("", "_p0"))
                r["P0_V1"] = p0_valid
                r["V3_agree"] = (j.strict == j.strict_p0).mean() if p0_valid >= 0.95 and len(j) else np.nan
                r["n_V3"] = len(j)
        rows.append(r)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 200, "display.max_rows", 100)
    print(out.round(3).to_string(index=False))
    bad = df[~df.v1]
    if len(bad):
        print("\nnon-strict replies (first 12):")
        for _, b in bad.head(12).iterrows():
            print(f"  {b.model.split('/')[-1]:26s} {b.task:9s} {b.text[:70]!r}  top={b.top_tokens[:3]}")


if __name__ == "__main__":
    main()
