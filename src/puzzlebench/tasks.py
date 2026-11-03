"""Build puzzle items from a source crop under every cue condition.

Geometry is sampled once per source crop and shared by all conditions, so
conditions differ only in the manipulated cue:

  shape    interlock | square    piece outlines carry tab/blank geometry or not
  seam     intact | eroded       pixels continue across the cut or a band is removed
  orient   upright | rotated     source rotated by k*90 deg before cutting
  content  image | blank         real pixels or a flat fill (shape-only control)

Only pieces from interior grid cells are used, so every piece has a knob on
all four sides and flat border edges never reveal a piece's position.
"""

from dataclasses import dataclass, field, asdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from .pieces import make_partition, square_partition, cut_piece, max_pad
from .solver import (SIDES, OFFSET, OPPOSITE, ShapeOracle, count_side_solutions,
                     count_missing_solutions, count_grid_solutions,
                     solve_side_by_content, solve_missing_by_content,
                     solve_grid_by_content)

GRID = 6
CELL = 112
TAU = 0.6
ERODE_FRAC = 0.07
BG = (255, 255, 255)
OUTLINE = (255, 0, 255)
BLANK_FILL = (185, 185, 185)
LABEL_H = 34

CONDITIONS = [
    dict(shape=s, seam=m, orient=o, content="image")
    for s in ("interlock", "square") for m in ("intact", "eroded")
    for o in ("upright", "rotated")
] + [dict(shape="interlock", seam="intact", orient="upright", content="blank")]


def cond_name(c):
    if c["content"] == "blank":
        return "blank-interlock"
    return f'{c["shape"]}-{c["seam"]}-{c["orient"]}'


def interior_cells(grid=GRID):
    return [(r, c) for r in range(1, grid - 1) for c in range(1, grid - 1)]


# ---------------- geometry (condition independent) ----------------

@dataclass
class Geometry:
    source_id: str
    seed: int
    rot_k: int
    side_items: list = field(default_factory=list)     # (A, side, B)
    missing_items: list = field(default_factory=list)  # (hole, neighbours{side: rc}, options[rc], answer_idx)
    grid_items: list = field(default_factory=list)     # (block top-left, order[rc] shown, answer slots)
    probe_items: list = field(default_factory=list)    # (rc, side, 'tab' | 'blank')


def sample_geometry(source_id, seed, n_side=2, n_missing=1, n_grid=1, max_tries=60):
    rng = np.random.default_rng(seed)
    part = make_partition(GRID, CELL, rng)
    oracle = ShapeOracle({0: part}, TAU)
    pid = lambda rc: (0, rc)
    inner = interior_cells()
    inner_set = set(inner)
    g = Geometry(source_id, seed, rot_k=int(rng.integers(1, 4)))

    # side task: B adjacent to A, both interior, geometrically unique
    sides_wanted = list(rng.permutation(SIDES))
    for _ in range(max_tries):
        if len(g.side_items) >= n_side:
            break
        a = inner[rng.integers(len(inner))]
        s = sides_wanted[len(g.side_items) % 4]
        b = (a[0] + OFFSET[s][0], a[1] + OFFSET[s][1])
        if b not in inner_set or any(it[0] == a for it in g.side_items):
            continue
        if count_side_solutions(oracle, pid(a), pid(b)) == 1:
            g.side_items.append((a, s, b))

    # missing-piece task: centre hole of a 3x3 block, 3 distractors from the
    # remaining interior cells, none of which fits all four neighbours
    for _ in range(max_tries):
        if len(g.missing_items) >= n_missing:
            break
        r0, c0 = (int(v) for v in rng.integers(1, GRID - 3, size=2))
        block = {(r0 + i, c0 + j) for i in range(3) for j in range(3)}
        hole = (r0 + 1, c0 + 1)
        nbrs = {s: (hole[0] + OFFSET[s][0], hole[1] + OFFSET[s][1]) for s in SIDES}
        pool = [rc for rc in inner if rc not in block]
        if len(pool) < 3:
            continue
        distractors = [pool[i] for i in rng.choice(len(pool), 3, replace=False)]
        options = distractors + [hole]
        order = list(rng.permutation(4))
        options = [options[i] for i in order]
        ans = options.index(hole)
        fits = count_missing_solutions(oracle, {s: pid(rc) for s, rc in nbrs.items()},
                                       [pid(o) for o in options])
        if fits == [ans]:
            g.missing_items.append((hole, nbrs, options, ans, (r0, c0)))

    # 2x2 reassembly task: unique assembly under shape
    for _ in range(max_tries):
        if len(g.grid_items) >= n_grid:
            break
        r0, c0 = (int(v) for v in rng.integers(1, GRID - 2, size=2))
        block = [(r0, c0), (r0, c0 + 1), (r0 + 1, c0), (r0 + 1, c0 + 1)]
        shown = [block[i] for i in rng.permutation(4)]
        sols = count_grid_solutions(oracle, [pid(rc) for rc in shown], 2, limit=2)
        truth = tuple(shown.index(rc) for rc in block)
        if len(sols) == 1 and sols[0] == truth:
            g.grid_items.append(((r0, c0), shown, truth))

    # shape-perception probe: is a given side of a piece a tab or a blank?
    # balanced: two tabs and two blanks per source
    want = ["tab", "tab", "blank", "blank"]
    for _ in range(max_tries * 4):
        if not want:
            break
        rc = inner[rng.integers(len(inner))]
        s = SIDES[rng.integers(4)]
        kind, _ = part.side_profile(rc, s)
        if kind in want and not any(p[:2] == (rc, s) for p in g.probe_items):
            want.remove(kind)
            g.probe_items.append((rc, s, kind))
    return g, part


# ---------------- rendering ----------------

def _font(size=22):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _outline(alpha, width=2):
    m = alpha > 0
    ring = ndimage.binary_dilation(m, iterations=width) & ~m
    return ring


def _paste_piece(canvas, rgba, xy):
    """Paste RGBA piece and draw a thin outline just outside its mask."""
    im = Image.fromarray(rgba)
    canvas.paste(im, xy, im.split()[3])
    ring = _outline(rgba[..., 3])
    ys, xs = np.nonzero(ring)
    px = canvas.load()
    W, H = canvas.size
    for y, x in zip(ys + xy[1], xs + xy[0]):
        if 0 <= x < W and 0 <= y < H:
            px[x, y] = OUTLINE


def _label(draw, text, center_x, top):
    f = _font()
    w = draw.textlength(text, font=f)
    draw.text((center_x - w / 2, top + 4), text, fill=(0, 0, 0), font=f)


def _cut(image, part, rc, cond):
    erode = int(round(ERODE_FRAC * CELL)) if cond["seam"] == "eroded" else 0
    fill = BLANK_FILL if cond["content"] == "blank" else None
    return cut_piece(image, part, rc, erode_px=erode, blank_fill=fill)


# ---------------- content-matched distractors (item set v2) ----------------
# Each distractor keeps its own cell's outline but shows the true piece's
# pixels under a transform, so global colour/texture statistics match the
# answer by construction. Colour-matched windows from elsewhere in the image
# were tried first and left a 0.75 colour shortcut on natural images
# (notes/RESEARCH_LOG.md, 2026-10-31).
TRANSFORMS = {"fliplr": np.fliplr, "flipud": np.flipud, "rot180": lambda a: np.rot90(a, 2)}


def _donor_cut(img, part, rc, hole, transform, cond):
    """Piece with the outline of cell rc but the hole cell's pixels (padding
    included) under `transform`."""
    pad = max_pad(CELL)
    (hy, hx), (cy, cx) = (hole[0] * CELL, hole[1] * CELL), (rc[0] * CELL, rc[1] * CELL)
    donor = img.copy()
    donor[cy - pad:cy + CELL + pad, cx - pad:cx + CELL + pad] = \
        TRANSFORMS[transform](img[hy - pad:hy + CELL + pad, hx - pad:hx + CELL + pad])
    return _cut(donor, part, rc, cond)


def render_row(pieces, labels, gap=28):
    S = pieces[0].rgba.shape[0]
    W = len(pieces) * S + (len(pieces) + 1) * gap
    H = S + LABEL_H + gap
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    for i, (p, lab) in enumerate(zip(pieces, labels)):
        x = gap + i * (S + gap)
        _label(d, lab, x + S / 2, 0)
        _paste_piece(canvas, p.rgba, (x, LABEL_H))
    return canvas


def render_board(image, part, cells, hole, cond):
    """Assemble `cells` in place (pieces abut as in the original) leaving
    `hole` empty; returns an image of the board region."""
    pad = cut_piece(image, part, cells[0]).pad
    rows = [rc[0] for rc in cells]
    cols = [rc[1] for rc in cells]
    r0, c0 = min(rows), min(cols)
    n_r, n_c = max(rows) - r0 + 1, max(cols) - c0 + 1
    H, W = n_r * CELL + 2 * pad, n_c * CELL + 2 * pad
    rgb = np.full((H, W, 3), BG, np.uint8)
    mask = np.zeros((H, W), bool)
    for rc in cells:
        if rc == hole:
            continue
        p = _cut(image, part, rc, cond)
        y, x = (rc[0] - r0) * CELL, (rc[1] - c0) * CELL
        m = p.rgba[..., 3] > 0
        rgb[y:y + p.rgba.shape[0], x:x + p.rgba.shape[1]][m] = p.rgba[..., :3][m]
        mask[y:y + p.rgba.shape[0], x:x + p.rgba.shape[1]] |= m
    rgba = np.dstack([rgb, np.where(mask, 255, 0).astype(np.uint8)])
    canvas = Image.new("RGB", (W + 8, H + 8), BG)
    _paste_piece(canvas, rgba, (4, 4))
    return canvas


def stack_vertical(top, bottom, gap=20):
    W = max(top.width, bottom.width)
    canvas = Image.new("RGB", (W, top.height + bottom.height + gap), BG)
    canvas.paste(top, ((W - top.width) // 2, 0))
    canvas.paste(bottom, ((W - bottom.width) // 2, top.height + gap))
    return canvas


def compose(placements):
    """Composite pieces at cell positions. placements: list of (Piece, (r, c)),
    drawn in order (later pieces cover earlier ones where they overlap, as a
    wrongly placed physical piece would). Returns an outlined image."""
    pad = placements[0][0].pad
    r0 = min(rc[0] for _, rc in placements)
    c0 = min(rc[1] for _, rc in placements)
    n_r = max(rc[0] for _, rc in placements) - r0 + 1
    n_c = max(rc[1] for _, rc in placements) - c0 + 1
    H, W = n_r * CELL + 2 * pad, n_c * CELL + 2 * pad
    rgb = np.full((H, W, 3), BG, np.uint8)
    mask = np.zeros((H, W), bool)
    for p, (r, c) in placements:
        y, x = (r - r0) * CELL, (c - c0) * CELL
        m = p.rgba[..., 3] > 0
        S = p.rgba.shape[0]
        rgb[y:y + S, x:x + S][m] = p.rgba[..., :3][m]
        mask[y:y + S, x:x + S] |= m
    rgba = np.dstack([rgb, np.where(mask, 255, 0).astype(np.uint8)])
    canvas = Image.new("RGB", (W + 8, H + 8), BG)
    _paste_piece(canvas, rgba, (4, 4))
    return canvas


def render_panels(panels, labels, gap=28):
    """Arrange four panel images in a 2x2 grid, each centred in a cell of the
    same size, with a label above it."""
    w = max(p.width for p in panels)
    h = max(p.height for p in panels)
    W = 2 * w + 3 * gap
    H = 2 * (h + LABEL_H) + 3 * gap
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    for i, (p, lab) in enumerate(zip(panels, labels)):
        r, c = divmod(i, 2)
        x = gap + c * (w + gap)
        y = gap + r * (h + LABEL_H + gap)
        _label(d, lab, x + w / 2, y)
        canvas.paste(p, (x + (w - p.width) // 2, y + LABEL_H + (h - p.height) // 2))
    # thin separators so panels read as distinct alternatives
    d.line([(W // 2, gap // 2), (W // 2, H - gap // 2)], fill=(160, 160, 160), width=2)
    d.line([(gap // 2, H // 2), (W - gap // 2, H // 2)], fill=(160, 160, 160), width=2)
    return canvas


# ---------------- prompts ----------------

PROMPTS = {
    "side": ("The image shows two jigsaw pieces cut from the same picture, labelled 1 and 2. "
             "Both pieces are shown in their original orientation (they are not rotated). "
             "Piece 2 connects to exactly one side of piece 1. Which side of piece 1 does "
             "piece 2 attach to? Answer with one word: top, right, bottom, or left."),
    "missing": ("The top of the image shows part of a jigsaw puzzle with one piece missing "
                "(the empty space in the middle). Below are four candidate pieces labelled A, B, "
                "C and D, shown in their correct orientation (they are not rotated). Which piece "
                "fills the empty space? Answer with a single letter: A, B, C, or D."),
    "grid": ("The image shows four jigsaw pieces labelled 1, 2, 3 and 4, shown in their correct "
             "orientation (they are not rotated). Together they form a 2x2 block. Give the "
             "arrangement as four numbers in the order top-left, top-right, bottom-left, "
             "bottom-right, separated by commas (for example: 3,1,4,2). Answer with the four "
             "numbers only."),
    "side_v": ("The image shows four panels labelled A, B, C and D. Each panel shows the same two "
               "jigsaw pieces joined in a different way. Only one panel shows the pieces joined "
               "correctly, as they were cut from the original picture. Which panel is correct? "
               "Answer with a single letter: A, B, C, or D."),
    "missing_v": ("The image shows four panels labelled A, B, C and D. Each panel shows the same part "
                  "of a jigsaw puzzle with a different piece placed in the middle position. Only one "
                  "panel has the correct piece in the middle. Which panel is correct? Answer with a "
                  "single letter: A, B, C, or D."),
}
PROBE_PROMPT = ("The image shows a single jigsaw piece. Look at its {side} side. Does the {side} "
                "side have a tab (a knob that sticks out) or a blank (a hole cut into the piece)? "
                "Answer with one word: tab or blank.")
# in-context probes (v2): same composite image as the missing-piece item
PROBE_OPT_PROMPT = ("The top of the image shows part of a jigsaw puzzle with one piece missing. "
                    "Below are four candidate pieces labelled A, B, C and D. Look at candidate "
                    "piece {letter}. Does its {side} side have a tab (a knob that sticks out) or a "
                    "blank (a hole cut into the piece)? Answer with one word: tab or blank.")
PROBE_HOLE_PROMPT = ("The top of the image shows part of a jigsaw puzzle with one piece missing "
                     "(the empty space in the middle). Look at the {side} edge of the empty space. "
                     "Does the neighbouring piece on that edge have a knob sticking into the empty "
                     "space, or a notch cut into the neighbouring piece? Answer with one word: "
                     "knob or notch.")
SIDE_CHOICES = list(SIDES)
LETTERS = ["A", "B", "C", "D"]


def _missing_options(img, part, cond, options, hole, matched):
    """Option pieces for the missing task. matched=False (v1): every option
    shows its own cell's pixels. matched=True (v2): distractors keep their own
    outline but show the answer's pixels flipped or rotated."""
    if not matched:
        return [_cut(img, part, rc, cond) for rc in options]
    tf = iter(TRANSFORMS)
    return [_cut(img, part, rc, cond) if rc == hole else _donor_cut(img, part, rc, hole, next(tf), cond)
            for rc in options]


def build_items(source_id, image, seed, out_dir, domain, version=1):
    """Render every item of this source under every condition. Returns item
    dicts (one per task instance x condition) and writes PNGs to out_dir.

    version 1: the pilot item sets. version 2 gives missing/missing_v
    distractors the answer's own pixels flipped or rotated (content-matched),
    keeps the v1 random-content missing item as `missing_rand` (full-cue and
    square-intact-upright only), and adds in-context shape probes
    (`probe_opt`, `probe_hole`) on the missing-item image."""
    geo, ipart = sample_geometry(source_id, seed, n_missing=2 if version >= 2 else 1)
    spart = square_partition(GRID, CELL)
    rotated = np.ascontiguousarray(np.rot90(image, geo.rot_k))
    matched = version >= 2
    items = []
    for cond in CONDITIONS:
        img = rotated if cond["orient"] == "rotated" else image
        part = ipart if cond["shape"] == "interlock" else spart
        cname = cond_name(cond)
        base = dict(domain=domain, source=source_id, seed=seed, condition=cname, **cond)
        if version >= 2:
            base["item_version"] = 2

        for k, (a, s, b) in enumerate(geo.side_items):
            pa, pb = _cut(img, part, a, cond), _cut(img, part, b, cond)
            iid = f"{domain}|{source_id}|side{k}|{cname}"
            path = out_dir / f"{iid.replace('|', '__').replace('/', '-')}.png"
            render_row([pa, pb], ["1", "2"]).save(path)
            pred, _ = solve_side_by_content(pa, pb)
            items.append(dict(base, id=iid, task="side", image=str(path),
                              prompt=PROMPTS["side"], choices=SIDE_CHOICES, answer=s,
                              content_solver=pred))

        upright_interlock = cond["shape"] == "interlock" and cond["orient"] == "upright"
        for k, (hole, nbrs, options, ans, (r0, c0)) in enumerate(geo.missing_items):
            cells = [(r0 + i, c0 + j) for i in range(3) for j in range(3)]
            board = render_board(img, part, cells, hole, cond)
            nb_pieces = {sd: _cut(img, part, rc, cond) for sd, rc in nbrs.items()}
            variants = [("missing", matched)]
            if version >= 2 and cname in ("interlock-intact-upright", "square-intact-upright"):
                variants.append(("missing_rand", False))
            for task, mt in variants:
                opts = _missing_options(img, part, cond, options, hole, mt)
                iid = f"{domain}|{source_id}|{task}{k}|{cname}"
                path = out_dir / f"{iid.replace('|', '__').replace('/', '-')}.png"
                stack_vertical(board, render_row(opts, LETTERS)).save(path)
                pred, _ = solve_missing_by_content(nb_pieces, opts)
                items.append(dict(base, id=iid, task=task, image=str(path),
                                  prompt=PROMPTS["missing"], choices=LETTERS,
                                  answer=LETTERS[ans], content_solver=LETTERS[pred]))
                if task != "missing" or version < 2 or not upright_interlock:
                    continue
                # in-context probes on this exact image: one tab and one blank
                # among option sides, one knob and one notch among hole edges
                rng = np.random.default_rng([seed, k, 23])
                pairs = [(i, sd) for i in range(4) for sd in SIDES]
                rng.shuffle(pairs)
                for want in ("tab", "blank"):
                    i, sd = next((i, sd) for i, sd in pairs
                                 if ipart.side_profile(options[i], sd)[0] == want)
                    items.append(dict(base, id=f"{domain}|{source_id}|probe_opt{k}{want}|{cname}",
                                      task="probe_opt", image=str(path),
                                      prompt=PROBE_OPT_PROMPT.format(letter=LETTERS[i], side=sd),
                                      choices=["tab", "blank"], answer=want,
                                      content_solver=None, probe_side=sd))
                edges = {sd: ("knob" if ipart.side_profile(nbrs[sd], OPPOSITE[sd])[0] == "tab"
                              else "notch") for sd in SIDES}
                order = list(rng.permutation(SIDES))
                for want in ("knob", "notch"):
                    sd = next((s for s in order if edges[s] == want), None)
                    if sd is None:
                        continue
                    items.append(dict(base, id=f"{domain}|{source_id}|probe_hole{k}{want}|{cname}",
                                      task="probe_hole", image=str(path),
                                      prompt=PROBE_HOLE_PROMPT.format(side=sd),
                                      choices=["knob", "notch"], answer=want,
                                      content_solver=None, probe_side=sd))

        for k, (tl, shown, truth) in enumerate(geo.grid_items):
            ps = [_cut(img, part, rc, cond) for rc in shown]
            iid = f"{domain}|{source_id}|grid{k}|{cname}"
            path = out_dir / f"{iid.replace('|', '__').replace('/', '-')}.png"
            render_row(ps, ["1", "2", "3", "4"]).save(path)
            perm, _ = solve_grid_by_content(ps, 2)
            items.append(dict(base, id=iid, task="grid", image=str(path),
                              prompt=PROMPTS["grid"], choices=None,
                              answer=",".join(str(i + 1) for i in truth),
                              content_solver=",".join(str(i + 1) for i in perm)))
        # verification ("perception") variants: candidate assemblies are rendered
        # and the model only has to recognise the correct one
        for k, (a, s, b) in enumerate(geo.side_items):
            pa, pb = _cut(img, part, a, cond), _cut(img, part, b, cond)
            order = list(np.random.default_rng([seed, k, 11]).permutation(SIDES))
            panels = [compose([(pa, (0, 0)), (pb, OFFSET[sd])]) for sd in order]
            iid = f"{domain}|{source_id}|side_v{k}|{cname}"
            path = out_dir / f"{iid.replace('|', '__').replace('/', '-')}.png"
            render_panels(panels, LETTERS).save(path)
            pred, _ = solve_side_by_content(pa, pb)
            items.append(dict(base, id=iid, task="side_v", image=str(path),
                              prompt=PROMPTS["side_v"], choices=LETTERS,
                              answer=LETTERS[order.index(s)],
                              content_solver=LETTERS[order.index(pred)]))

        for k, (hole, nbrs, options, ans, (r0, c0)) in enumerate(geo.missing_items):
            cells = [(r0 + i, c0 + j) for i in range(3) for j in range(3) if (r0 + i, c0 + j) != hole]
            ctx = [(_cut(img, part, rc, cond), rc) for rc in cells]
            opts = _missing_options(img, part, cond, options, hole, matched)
            panels = [compose(ctx + [(o, hole)]) for o in opts]
            iid = f"{domain}|{source_id}|missing_v{k}|{cname}"
            path = out_dir / f"{iid.replace('|', '__').replace('/', '-')}.png"
            render_panels(panels, LETTERS).save(path)
            nb_pieces = {sd: _cut(img, part, rc, cond) for sd, rc in nbrs.items()}
            pred, _ = solve_missing_by_content(nb_pieces, opts)
            items.append(dict(base, id=iid, task="missing_v", image=str(path),
                              prompt=PROMPTS["missing_v"], choices=LETTERS,
                              answer=LETTERS[ans], content_solver=LETTERS[pred]))

        if cond["shape"] == "interlock" and cond["orient"] == "upright":
            for k, (rc, sd, kind) in enumerate(geo.probe_items):
                p = _cut(img, part, rc, cond)
                iid = f"{domain}|{source_id}|probe{k}|{cname}"
                path = out_dir / f"{iid.replace('|', '__').replace('/', '-')}.png"
                render_row([p], [""]).save(path)
                items.append(dict(base, id=iid, task="probe", image=str(path),
                                  prompt=PROBE_PROMPT.format(side=sd), choices=["tab", "blank"],
                                  answer=kind, content_solver=None, probe_side=sd))
    return items, geo
