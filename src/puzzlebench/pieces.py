"""Interlocking jigsaw partition of an image.

The canvas is divided into a G x G grid of square cells. Every interior edge
between two cells carries one knob: a disc joined to the edge by a neck. The
knob region is assigned to the "tab" cell and carved out of the "blank" cell,
so the pieces form an exact partition of the canvas and every tab is the
precise complement of its partner's blank.

Knob geometry is stored in a local edge frame (u along the edge in [0, 1],
v perpendicular to it, positive towards the blank side, both in units of the
cell size), which lets us compare any two edges' shapes directly.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Knob:
    t: float      # centre position along the edge, fraction of cell size
    r: float      # disc radius, fraction of cell size
    h: float      # distance from edge line to disc centre
    w: float      # neck half-width

    @property
    def reach(self):
        return self.h + self.r

    def mask(self, n):
        """Rasterise the knob in the edge frame on an n x n grid spanning
        u in [0, 1], v in [0, 0.5]. Used for shape comparison."""
        u = (np.arange(n) + 0.5) / n
        v = (np.arange(n) + 0.5) / n * 0.5
        U, V = np.meshgrid(u, v)
        disc = (U - self.t) ** 2 + (V - self.h) ** 2 <= self.r ** 2
        neck = (np.abs(U - self.t) <= self.w) & (V >= 0) & (V <= self.h)
        return disc | neck


R_RANGE = (0.11, 0.16)      # disc radius
NECK_RANGE = (0.02, 0.06)   # gap between edge line and disc
MAX_REACH = 2 * R_RANGE[1] + NECK_RANGE[1]


def sample_knob(rng):
    r = rng.uniform(*R_RANGE)
    return Knob(t=rng.uniform(0.35, 0.65), r=r, h=r + rng.uniform(*NECK_RANGE),
                w=r * rng.uniform(0.45, 0.85))


@dataclass
class Edge:
    a: tuple          # (row, col) of first cell
    b: tuple          # (row, col) of second cell, to the right of or below a
    knob: Knob
    tab_is_a: bool    # True if the knob belongs to cell a (protrudes into b)

    @property
    def horizontal_neighbours(self):
        return self.a[0] == self.b[0]


@dataclass
class Partition:
    grid: int
    cell: int
    labels: np.ndarray            # (H, W) int, cell index r * grid + c
    edges: dict = field(default_factory=dict)   # ((r,c),(r2,c2)) -> Edge

    def cell_index(self, rc):
        return rc[0] * self.grid + rc[1]

    def side_profile(self, rc, side):
        """Return ('flat' | 'tab' | 'blank', Knob | None) for a cell side.
        side in {'top', 'right', 'bottom', 'left'}."""
        r, c = rc
        nb = {"top": (r - 1, c), "bottom": (r + 1, c),
              "left": (r, c - 1), "right": (r, c + 1)}[side]
        key = (min(rc, nb), max(rc, nb))
        e = self.edges.get(key)
        if e is None:
            return "flat", None
        owns = (e.a == rc) == e.tab_is_a
        return ("tab" if owns else "blank"), e.knob


def _knob_pixels(edge, cell, shape):
    """Boolean canvas mask of the knob region for an edge."""
    H, W = shape
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    k = edge.knob
    (ra, ca), sign = edge.a, (1.0 if edge.tab_is_a else -1.0)
    if edge.horizontal_neighbours:
        # shared vertical line at x = (ca + 1) * cell; u runs down the edge
        x0, y0 = (ca + 1) * cell, ra * cell
        u = (ys - y0) / cell
        v = sign * (xs - x0) / cell
    else:
        # shared horizontal line at y = (ra + 1) * cell; u runs along it
        x0, y0 = ca * cell, (ra + 1) * cell
        u = (xs - x0) / cell
        v = sign * (ys - y0) / cell
    disc = (u - k.t) ** 2 + (v - k.h) ** 2 <= k.r ** 2
    neck = (np.abs(u - k.t) <= k.w) & (v >= -0.01) & (v <= k.h)
    return disc | neck


def make_partition(grid, cell, rng, max_tries=200):
    """Sample knobs for every interior edge, rejecting layouts where two knob
    regions come closer than a small margin."""
    H = W = grid * cell
    pairs = []
    for r in range(grid):
        for c in range(grid):
            if c + 1 < grid:
                pairs.append(((r, c), (r, c + 1)))
            if r + 1 < grid:
                pairs.append(((r, c), (r + 1, c)))
    margin = max(2, int(0.03 * cell))
    edges = {}
    occupied = np.zeros((H, W), bool)
    for key in pairs:
        for _ in range(max_tries):
            e = Edge(key[0], key[1], sample_knob(rng), bool(rng.integers(2)))
            px = _knob_pixels(e, cell, (H, W))
            grown = ndimage.binary_dilation(px, iterations=margin)
            if not (grown & occupied).any():
                occupied |= px
                edges[key] = e
                break
        else:
            raise RuntimeError("could not place knob without collisions")
    labels = np.zeros((H, W), np.int32)
    ys, xs = np.mgrid[0:H, 0:W]
    labels[:] = (ys // cell) * grid + (xs // cell)
    for e in edges.values():
        px = _knob_pixels(e, cell, (H, W))
        owner = e.a if e.tab_is_a else e.b
        labels[px] = owner[0] * grid + owner[1]
    return Partition(grid, cell, labels, edges)


def square_partition(grid, cell):
    H = W = grid * cell
    ys, xs = np.mgrid[0:H, 0:W]
    return Partition(grid, cell, ((ys // cell) * grid + (xs // cell)).astype(np.int32))


@dataclass
class Piece:
    rc: tuple
    rgba: np.ndarray       # (S, S, 4) uint8, S = cell + 2 * pad
    pad: int               # offset of the cell's top-left corner inside rgba


def max_pad(cell):
    return int(np.ceil(MAX_REACH * cell)) + 2


def cut_piece(image, part, rc, erode_px=0, blank_fill=None):
    """Extract a piece as RGBA on a fixed-size canvas centred on its cell.

    erode_px removes a band of that width along the piece boundary (the
    "seam" manipulation). blank_fill replaces image content with a flat
    colour (the content-off control).
    """
    cell, pad = part.cell, max_pad(part.cell)
    S = cell + 2 * pad
    r, c = rc
    y0, x0 = r * cell - pad, c * cell - pad
    mask = np.zeros((S, S), bool)
    rgb = np.zeros((S, S, 3), np.uint8)
    H, W = part.labels.shape
    ys0, xs0 = max(0, y0), max(0, x0)
    ys1, xs1 = min(H, y0 + S), min(W, x0 + S)
    sub = part.labels[ys0:ys1, xs0:xs1] == part.cell_index(rc)
    mask[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = sub
    rgb[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = image[ys0:ys1, xs0:xs1]
    if erode_px > 0:
        mask = ndimage.binary_erosion(mask, iterations=erode_px)
    if blank_fill is not None:
        rgb[:] = blank_fill
    alpha = np.where(mask, 255, 0).astype(np.uint8)
    return Piece(rc, np.dstack([rgb, alpha]), pad)
