"""Non-learned solvers used to verify uniqueness and to measure how much
information the displayed pieces carry.

Shape: two sides fit if one is a tab, the other a blank, and their knob
silhouettes overlap with IoU >= tau. tau < 1 deliberately treats near-identical
knobs as interchangeable, so an instance only counts as unique if no *visually
similar* alternative assembly exists.

Content: a prediction-based seam dissimilarity (Pomeranz et al., 2011)
computed along the straight cell boundary, skipping rows where either piece has
no pixels. It ignores piece outlines entirely.
"""

from functools import lru_cache
from itertools import permutations

import numpy as np

SIDES = ("top", "right", "bottom", "left")
OPPOSITE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}
OFFSET = {"top": (-1, 0), "bottom": (1, 0), "left": (0, -1), "right": (0, 1)}

_MASK_RES = 64


@lru_cache(maxsize=100_000)
def _knob_mask(knob):
    return knob.mask(_MASK_RES)


def knob_iou(k1, k2):
    m1, m2 = _knob_mask(k1), _knob_mask(k2)
    return (m1 & m2).sum() / max(1, (m1 | m2).sum())


def sides_fit(prof_a, prof_b, tau):
    """prof = (kind, knob) from Partition.side_profile."""
    (ka, kna), (kb, knb) = prof_a, prof_b
    if {ka, kb} != {"tab", "blank"}:
        return False
    return knob_iou(kna, knb) >= tau


class ShapeOracle:
    """Answers fit queries between pieces drawn from one or more partitions.
    A piece is identified by (partition_id, (row, col))."""

    def __init__(self, partitions, tau):
        self.parts = partitions
        self.tau = tau

    def profile(self, pid, side):
        part_id, rc = pid
        return self.parts[part_id].side_profile(rc, side)

    def fits(self, pa, side, pb):
        """Does piece pb fit against `side` of piece pa?"""
        return sides_fit(self.profile(pa, side), self.profile(pb, OPPOSITE[side]),
                         self.tau)


# ---------- uniqueness counts per task ----------

def count_side_solutions(oracle, pa, pb):
    """Number of sides of pa against which pb fits."""
    return sum(oracle.fits(pa, s, pb) for s in SIDES)


def count_missing_solutions(oracle, hole_neighbours, options):
    """hole_neighbours: {side_of_hole: piece}; options: list of pieces.
    Returns the indices of options that fit every neighbour."""
    ok = []
    for i, o in enumerate(options):
        if all(oracle.fits(o, s, nb) for s, nb in hole_neighbours.items()):
            ok.append(i)
    return ok


def count_grid_solutions(oracle, pieces, n, limit=2):
    """Count assemblies of `pieces` into an n x n grid in which every internal
    adjacency fits (stops after `limit`). Backtracking over slots."""
    slots = [(r, c) for r in range(n) for c in range(n)]
    placed = {}
    used = [False] * len(pieces)
    found = []

    def rec(k):
        if len(found) >= limit:
            return
        if k == len(slots):
            found.append(tuple(placed[s] for s in slots))
            return
        r, c = slots[k]
        for i, p in enumerate(pieces):
            if used[i]:
                continue
            if c > 0 and not oracle.fits(pieces[placed[(r, c - 1)]], "right", p):
                continue
            if r > 0 and not oracle.fits(pieces[placed[(r - 1, c)]], "bottom", p):
                continue
            used[i] = True
            placed[(r, c)] = i
            rec(k + 1)
            used[i] = False
            del placed[(r, c)]

    rec(0)
    return found


# ---------- content (seam) dissimilarity ----------

def _strip(piece, side, depth):
    """Return the `depth` columns/rows of a piece just inside its cell boundary
    on `side`, ordered outward->inward, plus a validity mask. Shapes:
    (L, depth, 3) and (L, depth)."""
    rgba, pad = piece.rgba, piece.pad
    cell = rgba.shape[0] - 2 * pad
    a = rgba.astype(np.float32)
    lo, hi = pad, pad + cell
    if side == "right":
        cols = [hi - 1 - j for j in range(depth)]
        block = a[lo:hi, cols]
    elif side == "left":
        cols = [lo + j for j in range(depth)]
        block = a[lo:hi, cols]
    elif side == "bottom":
        rows = [hi - 1 - j for j in range(depth)]
        block = a[rows, lo:hi].transpose(1, 0, 2)
    else:
        rows = [lo + j for j in range(depth)]
        block = a[rows, lo:hi].transpose(1, 0, 2)
    return block[..., :3], block[..., 3] > 0


def _first_valid(rgb, valid):
    """For each line position, the first two valid pixels moving inward from
    the boundary (handles eroded seams). Returns (p0, p1, ok, offset)."""
    L, D = valid.shape
    idx = np.argmax(valid, axis=1)
    ok = valid[np.arange(L), idx] & (idx + 1 < D)
    ok &= valid[np.arange(L), np.minimum(idx + 1, D - 1)]
    p0 = rgb[np.arange(L), idx]
    p1 = rgb[np.arange(L), np.minimum(idx + 1, D - 1)]
    return p0, p1, ok, idx


def seam_dissimilarity(pa, side, pb, depth=24, p=0.3):
    """Lower = more likely that pb continues pa's content across `side`.
    Prediction-based: extrapolate each piece's boundary gradient across the
    gap and compare with the other piece. Symmetric."""
    ra, va = _strip(pa, side, depth)
    rb, vb = _strip(pb, OPPOSITE[side], depth)
    a0, a1, oka, offa = _first_valid(ra, va)
    b0, b1, okb, offb = _first_valid(rb, vb)
    ok = oka & okb
    if ok.sum() < 4:
        return np.inf
    gap = (offa + offb + 1).astype(np.float32)[:, None]
    pred_b = a0 + (a0 - a1) * gap
    pred_a = b0 + (b0 - b1) * gap
    d = np.abs(pred_b - b0) ** p + np.abs(pred_a - a0) ** p
    return float(d[ok].mean())


def solve_side_by_content(pa, pb):
    scores = {s: seam_dissimilarity(pa, s, pb) for s in SIDES}
    return min(scores, key=scores.get), scores


def solve_missing_by_content(hole_neighbours, options):
    """hole_neighbours: {side_of_hole: Piece}; options: list of Piece."""
    costs = []
    for o in options:
        costs.append(sum(seam_dissimilarity(o, s, nb) for s, nb in hole_neighbours.items()))
    return int(np.argmin(costs)), costs


def solve_grid_by_content(pieces, n):
    """Exhaustive for n == 2 (24 permutations)."""
    best, best_cost = None, np.inf
    for perm in permutations(range(len(pieces))):
        cost = 0.0
        for k, i in enumerate(perm):
            r, c = divmod(k, n)
            if c + 1 < n:
                cost += seam_dissimilarity(pieces[i], "right", pieces[perm[k + 1]])
            if r + 1 < n:
                cost += seam_dissimilarity(pieces[i], "bottom", pieces[perm[k + n]])
        if cost < best_cost:
            best, best_cost = perm, cost
    return best, best_cost
