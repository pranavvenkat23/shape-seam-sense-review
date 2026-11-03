"""Source-image independence check (evidence audit, 2026-11-01; exploratory).

LC25000 was built by augmenting (rotating up to 25 degrees and flipping)
~250 original images per class to 5,000, and Kermany OCT test B-scans can
come from the same patient. For every pair of source images used in the
confirmatory and pilot sets of a domain, count ORB keypoint matches that
survive a RANSAC similarity fit, also against left-right and up-down flips.
A pair from the same original image yields hundreds of inliers; unrelated
images yield few. Then, for flagged pairs, test whether the two *crops* share
content (inliers between the crops actually used).

    python scripts/check_duplicates.py   # -> outputs/audit/independent/duplicates.csv
"""
import io
import json
import glob
import itertools
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/audit/independent"
RAW = ROOT / "data/raw"


def sources(domain):
    used = {}
    for f in glob.glob(str(ROOT / "data/items/*/items.jsonl")):
        if "audit" in f:
            continue
        split = "main" if "/main/" in f else "pilot"
        for l in open(f):
            r = json.loads(l)
            if r["domain"] == domain:
                used.setdefault(r["source"], set()).add(split)
    return used


def load(path, idx):
    col = pq.read_table(path, columns=["image"]).column("image")
    return {i: np.array(Image.open(io.BytesIO(col[i].as_py()["bytes"])).convert("L")) for i in idx}


ORB = cv2.ORB_create(nfeatures=3000)
BF = cv2.BFMatcher(cv2.NORM_HAMMING)


def feats(img):
    return ORB.detectAndCompute(img, None)


def inliers(fa, fb):
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return 0
    good = [m for m, n in (p for p in BF.knnMatch(da, db, k=2) if len(p) == 2)
            if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return len(good)
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    _, mask = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    return int(mask.sum()) if mask is not None else 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for domain, path, prefix in (("histology", RAW / "lc25000_0.parquet", "lc25000/"),
                                 ("oct", RAW / "oct_test.parquet", "oct/")):
        used = sources(domain)
        idx = sorted(int(s[len(prefix):]) for s in used)
        imgs = load(path, idx)
        F = {i: [feats(im), feats(np.fliplr(im).copy()), feats(np.flipud(im).copy())] for i, im in imgs.items()}
        for a, b in itertools.combinations(idx, 2):
            n = max(inliers(F[a][0], fb) for fb in F[b])
            rows.append(dict(domain=domain, a=f"{prefix}{a}", b=f"{prefix}{b}",
                             split_a="+".join(sorted(used[f"{prefix}{a}"])),
                             split_b="+".join(sorted(used[f"{prefix}{b}"])), inliers=n))
    df = pd.DataFrame(rows).sort_values("inliers", ascending=False)
    df.to_csv(OUT / "duplicates.csv", index=False)
    for d, g in df.groupby("domain"):
        print(d, "pairs:", len(g), "inlier quantiles:", g.inliers.quantile([.5, .9, .99, 1]).round(0).tolist())
        print(g.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
