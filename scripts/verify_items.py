"""Independent check of answer keys, uniqueness and cross-condition pairing
(evidence audit, 2026-11-01; exploratory, changes nothing).

For every confirmatory crop the geometry is regenerated from its seed. The
answer keys in data/items/main/items.jsonl are checked against it, and
uniqueness is re-tested from the rendered partition label map with a pixel
IoU fit test written here (not the parametric knob IoU of ShapeOracle):
side s of piece a and the opposite side of piece b fit if a's knob/notch
region and b's notch/knob region, placed as neighbours, overlap with
IoU >= 0.6. Writes outputs/audit/independent/items_check.txt and
fit_margins.csv.

    PYTHONPATH=src python scripts/verify_items.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from puzzlebench.solver import OFFSET, SIDES
from puzzlebench.tasks import CELL, sample_geometry

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/audit/independent"
OPP = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
LETTERS = "ABCD"


def square(rc):
    return slice(rc[0] * CELL, (rc[0] + 1) * CELL), slice(rc[1] * CELL, (rc[1] + 1) * CELL)


def side_region(labels, grid, rc, side):
    """Pixels (absolute coordinates) of rc's knob (inside the neighbour's square)
    or notch (inside rc's square, taken by the neighbour) on `side`."""
    nb = (rc[0] + OFFSET[side][0], rc[1] + OFFSET[side][1])
    ia, ib = rc[0] * grid + rc[1], nb[0] * grid + nb[1]
    m = np.zeros(labels.shape, bool)
    ys, xs = square(nb)
    m[ys, xs] |= labels[ys, xs] == ia
    ys, xs = square(rc)
    m[ys, xs] |= labels[ys, xs] == ib
    return m, nb


def fit_iou(labels, grid, a, s, b):
    """IoU between a's region on side s and b's region on side OPP[s], with b
    moved to a's neighbour position."""
    A, n = side_region(labels, grid, a, s)
    B, m = side_region(labels, grid, b, OPP[s])
    dy, dx = (n[0] - b[0]) * CELL, (n[1] - b[1]) * CELL
    Bs = np.zeros_like(B)
    ys, xs = np.nonzero(B)
    ys, xs = ys + dy, xs + dx
    ok = (ys >= 0) & (ys < B.shape[0]) & (xs >= 0) & (xs < B.shape[1])
    Bs[ys[ok], xs[ok]] = True
    u = (A | Bs).sum()
    return float((A & Bs).sum() / u) if u else 0.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in open(ROOT / "data/items/main/items.jsonl")]
    by_crop = defaultdict(list)
    for it in items:
        by_crop[(it["domain"], it["source"], it["seed"])].append(it)
    lines, margins = [], []
    bad_key = bad_unique = 0
    pair_bad = 0
    for (dom, src, seed), its in by_crop.items():
        geo, part = sample_geometry(src, int(seed), n_missing=2)
        labels, grid = part.labels, part.grid
        # answer keys
        for it in its:
            k = int("".join(ch for ch in it["id"].split("|")[2] if ch.isdigit()) or 0)
            t = it["task"]
            if t in ("missing", "missing_rand", "missing_v"):
                exp = LETTERS[geo.missing_items[k][3]]
            elif t == "side":
                exp = geo.side_items[k][1]
            else:
                continue
            if it["answer"] != exp:
                bad_key += 1
                lines.append(f"KEY MISMATCH {it['id']}: {it['answer']} vs {exp}")
        # cross-condition pairing: same task instance -> same answer everywhere
        inst = defaultdict(set)
        for it in its:
            inst["|".join(it["id"].split("|")[:3])].add(it["answer"])
        pair_bad += sum(len(v) > 1 for v in inst.values())
        # uniqueness from the label map
        for k, (a, s, b) in enumerate(geo.side_items):
            ious = {sd: fit_iou(labels, grid, a, sd, b) for sd in SIDES}
            wrong = max(v for sd, v in ious.items() if sd != s)
            margins.append(dict(task="side", crop=src, k=k, true_iou=ious[s], max_wrong=wrong))
            if ious[s] < 0.6 or wrong >= 0.6:
                bad_unique += 1
                lines.append(f"SIDE NOT UNIQUE {src} side{k}: {ious}")
        for k, (hole, nbrs, options, ans, _) in enumerate(geo.missing_items):
            scores = []
            for o in options:
                # option o in the hole: its side s must fit the neighbour on s
                scores.append(min(fit_iou(labels, grid, nbrs[sd], OPP[sd], o) for sd in SIDES))
            wrong = max(v for i, v in enumerate(scores) if i != ans)
            margins.append(dict(task="missing", crop=src, k=k, true_iou=scores[ans], max_wrong=wrong))
            if scores[ans] < 0.6 or wrong >= 0.6:
                bad_unique += 1
                lines.append(f"MISSING NOT UNIQUE {src} missing{k}: {scores} ans={ans}")
    mg = pd.DataFrame(margins)
    mg.to_csv(OUT / "fit_margins.csv", index=False)
    summary = [f"crops: {len(by_crop)} (distinct sources: {len({c[1] for c in by_crop})})",
               f"answer-key mismatches: {bad_key}",
               f"task instances whose answer differs across conditions: {pair_bad}",
               f"items not unique under the pixel IoU test: {bad_unique}",
               "fit margins (true fit IoU; best wrong candidate's IoU, min over sides for missing):",
               mg.groupby("task")[["true_iou", "max_wrong"]].describe().round(3).to_string()]
    txt = "\n".join(summary + lines)
    (OUT / "items_check.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
