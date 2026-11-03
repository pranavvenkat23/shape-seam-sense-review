"""Model-free controls that bound what a shortcut could achieve.

1. Parity baseline (coarse shape): uses only whether each side is a tab or a
   blank, ignoring knob size and position. This is the information the probe
   task shows a model can perceive. Expected accuracy = 1 / (number of options
   consistent with tab/blank parity), with ties broken at random.
2. Colour-statistics baseline (missing task): pick the option whose global
   colour statistics are closest to those of the four neighbours. It needs no
   seam or shape information, so if it does well, missing-task success does
   not imply seam use.

Regenerates geometry and pieces exactly as build_items does (same sources and
seeds). Writes outputs/controls/{parity,colour}.csv and prints summaries.

Usage: python scripts/controls.py --items data/items/pilot3/items.jsonl --n 8 [--version 2]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from puzzlebench.sources import DOMAINS
from puzzlebench.solver import SIDES, OPPOSITE
from puzzlebench.tasks import (GRID, CELL, CONDITIONS, cond_name, sample_geometry,
                               square_partition, _missing_options)

COMP = {"tab": "blank", "blank": "tab"}


def kind(part, rc, s):
    return part.side_profile(rc, s)[0]


def parity_rows(geo, part, base):
    rows = []
    for k, (a, s, b) in enumerate(geo.side_items):
        ok = [t for t in SIDES if kind(part, a, t) == COMP.get(kind(part, b, OPPOSITE[t]))]
        assert s in ok
        rows.append(dict(base, task="side", k=k, n_consistent=len(ok)))
    for k, (hole, nbrs, options, ans, _) in enumerate(geo.missing_items):
        need = {sd: COMP[kind(part, nbrs[sd], OPPOSITE[sd])] for sd in SIDES}
        ok = [o for o in options if all(kind(part, o, sd) == need[sd] for sd in SIDES)]
        assert hole in ok
        rows.append(dict(base, task="missing", k=k, n_consistent=len(ok)))
    for k, (tl, shown, truth) in enumerate(geo.grid_items):
        n = 0
        for perm in itertools.permutations(range(4)):
            p = [shown[i] for i in perm]            # TL, TR, BL, BR
            pairs = [(p[0], "right", p[1]), (p[2], "right", p[3]),
                     (p[0], "bottom", p[2]), (p[1], "bottom", p[3])]
            n += all(kind(part, x, sd) == COMP.get(kind(part, y, OPPOSITE[sd]))
                     for x, sd, y in pairs)
        rows.append(dict(base, task="grid", k=k, n_consistent=n))
    for r in rows:
        r["acc_parity"] = 1.0 / r["n_consistent"]
    return rows


def stats(piece):
    m = piece.rgba[..., 3] > 0
    px = piece.rgba[..., :3][m].astype(float)
    hist = np.histogramdd(px, bins=(8, 8, 8), range=[(0, 256)] * 3)[0].ravel()
    return px.mean(0), hist / hist.sum()


def colour_rows(geo, image, ipart, base, version):
    spart = square_partition(GRID, CELL)
    rotated = np.ascontiguousarray(np.rot90(image, geo.rot_k))
    rows = []
    for cond in CONDITIONS:
        if cond["content"] == "blank":
            continue
        img = rotated if cond["orient"] == "rotated" else image
        part = ipart if cond["shape"] == "interlock" else spart
        for k, (hole, nbrs, options, ans, _) in enumerate(geo.missing_items):
            nb = [stats(p) for p in _missing_options(img, part, cond, list(nbrs.values()), None, False)]
            nb_mean = np.mean([m for m, _ in nb], 0)
            nb_hist = np.mean([h for _, h in nb], 0)
            op = [stats(p) for p in _missing_options(img, part, cond, options, hole,
                                                     version >= 2)]
            d_mean = [np.linalg.norm(m - nb_mean) for m, _ in op]
            d_hist = [0.5 * np.sum((h - nb_hist) ** 2 / (h + nb_hist + 1e-9)) for _, h in op]
            rows.append(dict(base, condition=cond_name(cond), task="missing", k=k,
                             acc_mean_rgb=float(np.argmin(d_mean) == ans),
                             acc_hist=float(np.argmin(d_hist) == ans)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/items/pilot3/items.jsonl")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/controls")
    ap.add_argument("--version", type=int, default=1, help="item-set version for distractors")
    ap.add_argument("--exclude", default="", help="items.jsonl whose sources build_items skipped")
    ap.add_argument("--tag", default="", help="suffix for output file names")
    args = ap.parse_args()
    items = [json.loads(l) for l in open(args.items)]
    want = {(i["domain"], i["source"]): i["seed"] for i in items}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    par, col = [], []
    excluded = {json.loads(l)["source"] for l in open(args.exclude)} if args.exclude else set()
    for d_i, dom in enumerate(DOMAINS):
        srcs = ((sid, img) for sid, img in DOMAINS[dom](10**6, GRID * CELL, seed=args.seed)
                if sid not in excluded)
        for s_i, (sid, img) in enumerate(itertools.islice(srcs, args.n)):
            geo_seed = args.seed * 1_000_003 + d_i * 10_007 + s_i
            assert want.get((dom, sid)) == geo_seed, (dom, sid)
            geo, ipart = sample_geometry(sid, geo_seed, n_missing=2 if args.version >= 2 else 1)
            base = dict(domain=dom, source=sid)
            par += parity_rows(geo, ipart, base)
            col += colour_rows(geo, img, ipart, base, args.version)
    par, col = pd.DataFrame(par), pd.DataFrame(col)
    tag = args.tag or ("" if args.version == 1 else f"_v{args.version}")
    par.to_csv(out / f"parity{tag}.csv", index=False)
    col.to_csv(out / f"colour{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print("== parity (tab/blank only) baseline: expected accuracy; chance side/missing .25, grid .042")
    print(par.groupby(["task", "domain"]).acc_parity.mean().unstack().round(2))
    print(par.groupby("task").agg(acc=("acc_parity", "mean"),
                                  unique=("n_consistent", lambda x: (x == 1).mean())).round(2))
    print("\n== colour-statistics baseline, missing task (chance .25)")
    print(col.groupby(["condition", "domain"])[["acc_mean_rgb", "acc_hist"]].mean()
          .unstack("domain").round(2))


if __name__ == "__main__":
    main()
