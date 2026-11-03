"""Exploratory robustness checks for the paper audit (added 2026-11-01, after
all confirmatory results were known; nothing here changes a pre-registered
analysis). Writes outputs/audit/*.csv and prints a summary.

1. colour: model-free colour-histogram baseline recomputed on the exact
   missing_rand and missing items of the confirmatory set (v2 geometry), and
   per-item model accuracy split by whether the baseline is right. Also P6
   restricted to holes the baseline gets wrong on missing_rand.
2. parse: share of local-model replies that parse to a valid option, per
   model x task (P2 protocol), and for Gemini.
3. cluster: P6 and P8 re-tested with a crop-level sign-flip permutation test
   (two holes share each crop, which the item-level McNemar test ignores).
4. rotation floor: Gemini accuracy in the P4 condition (square, eroded) per
   domain, upright vs rotated, against chance.
5. metric: calibrated vs text accuracy for the key local cells.
6. parity split: shape-only (blank) accuracy on items where tab/blank parity
   alone fixes the answer vs items where it leaves 2+ candidates, to ask
   whether a model uses knob geometry beyond parity.
7. gemini seam use: square-intact vs square-eroded (upright), paired on
   every crop that has both (40 original crops; 80 after the 11-01 extension) (does seam continuity help when shape is absent?).
8. seam solver accuracy per task x condition (how much seam evidence each
   condition leaves), and knob necks severed by the 8-px erosion.
9. probe_nbr control (outputs/audit/probe_nbr/, run by
   scripts/run_audit_probe.sh): the hole-probe edge asked about with the
   tab/blank wording and the neighbour piece's own side as reference, on the
      same images. Paired with probe_hole and compared with probe_opt. Items
   from scripts/build_probe_nbr.py.
10. review checks (11-01): review_gemini_contrasts.csv: Gemini item-paired
   contrasts (crop-cluster bootstrap, 10,000 resamples): full - square-intact
   (shape removed), square-intact - square-eroded upright (seams degraded,
   no shape), blank - full (content removed), and square-eroded upright -
   rotated per task over natural+OCT and all domains, plus both tasks pooled.
   review_cal_null.csv: per local cell, the expected calibrated accuracy if
   scores carried no item information, sum_o P(cal predicts o) P(answer o).
   review_gap_baseline.csv (items: review_gap_items.csv): model-free
   verification baseline from piece masks only (gap_baseline below).


    PYTHONPATH=src python scripts/audit_checks.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from puzzlebench.analyze import load, score_runs
from puzzlebench.sources import DOMAINS
from puzzlebench.tasks import (GRID, CELL, CONDITIONS, cond_name, sample_geometry,
                               square_partition, _missing_options)
from controls import stats

ITEMS = ROOT / "data/items/main/items.jsonl"
LOCAL = sorted(str(p) for p in (ROOT / "outputs/main/P2").glob("*.jsonl"))
G = ROOT / "outputs/gemini"
GEMINI_ORIG = [str(G / f"{n}_3.8flash_low.jsonl") for n in
               ("main", "extra_probes", "extra_missing_v", "extra_orient", "extra_grid")]
OUT = ROOT / "outputs/audit"
FULL, SQI = "interlock-intact-upright", "square-intact-upright"


def colour_items():
    """Colour-histogram baseline on the confirmatory missing / missing_rand items."""
    items = [json.loads(l) for l in open(ITEMS)]
    want = {(i["domain"], i["source"]): i["seed"] for i in items}
    excluded = {json.loads(l)["source"] for l in open(ROOT / "data/items/pilot3/items.jsonl")}
    spart = square_partition(GRID, CELL)
    conds = {cond_name(c): c for c in CONDITIONS}
    rows = []
    for d_i, dom in enumerate(DOMAINS):
        srcs = ((sid, img) for sid, img in DOMAINS[dom](10**6, GRID * CELL, seed=1)
                if sid not in excluded)
        for s_i, (sid, img) in enumerate(itertools.islice(srcs, 20)):
            seed = 1 * 1_000_003 + d_i * 10_007 + s_i
            assert want[(dom, sid)] == seed, (dom, sid)
            geo, ipart = sample_geometry(sid, seed, n_missing=2)
            for cname in (FULL, SQI):
                cond = conds[cname]
                part = ipart if cond["shape"] == "interlock" else spart
                for k, (hole, nbrs, options, ans, _) in enumerate(geo.missing_items):
                    nb = [stats(p) for p in _missing_options(img, part, cond, list(nbrs.values()), None, False)]
                    nb_hist = np.mean([h for _, h in nb], 0)
                    for task, matched in (("missing", True), ("missing_rand", False)):
                        op = [stats(p) for p in _missing_options(img, part, cond, options, hole, matched)]
                        d = [0.5 * np.sum((h - nb_hist) ** 2 / (h + nb_hist + 1e-9)) for _, h in op]
                        rows.append(dict(id=f"{dom}|{sid}|{task}{k}|{cname}",
                                         colour_ok=float(np.argmin(d) == ans)))
    return pd.DataFrame(rows).set_index("id")


def signflip(diff_by_crop, rng, B=10000):
    """One-sided crop-level sign-flip permutation p for mean(diff) > 0."""
    d = np.asarray(diff_by_crop, float)
    obs = d.mean()
    flips = rng.choice([-1.0, 1.0], size=(B, len(d)))
    return obs, (np.sum((flips * d).mean(1) >= obs) + 1) / (B + 1)


def crop_pairs(mc, model, t_hi, t_lo, metric):
    a = mc[(mc.model == model) & (mc.task == t_hi) & (mc.condition == FULL)]
    b = mc[(mc.model == model) & (mc.task == t_lo) & (mc.condition == FULL)]
    a = a.assign(k=a.id.str.extract(r"\|[a-z_]+(\d)\|")[0])
    b = b.assign(k=b.id.str.extract(r"\|[a-z_]+(\d)\|")[0])
    m = a.merge(b, on=["domain", "source", "k"], suffixes=("_hi", "_lo"))
    m["d"] = m[f"{metric}_hi"] - m[f"{metric}_lo"]
    return m


def gap_baseline(items):
    """Model-free check for the verification tasks (11-01 review): from the
    piece masks alone, pick the candidate assembly that leaves the fewest
    uncovered pixels, the one that overlaps its neighbours least, or the one
    with the least of both. Ties count fractionally. Square pieces always fit,
    so only interlocking conditions are informative."""
    from puzzlebench.pieces import cut_piece
    from puzzlebench.solver import OFFSET, SIDES
    from puzzlebench.tasks import ERODE_FRAC
    dummy = np.zeros((GRID * CELL, GRID * CELL, 3), np.uint8)

    def masks(placements, pad):
        r0 = min(rc[0] for _, rc in placements); c0 = min(rc[1] for _, rc in placements)
        n_r = max(rc[0] for _, rc in placements) - r0 + 1
        n_c = max(rc[1] for _, rc in placements) - c0 + 1
        H, W = n_r * CELL + 2 * pad, n_c * CELL + 2 * pad
        out = []
        for p_, (r, c) in placements:
            m = np.zeros((H, W), bool)
            y, x = (r - r0) * CELL, (c - c0) * CELL
            S = p_.rgba.shape[0]
            m[y:y + S, x:x + S] = p_.rgba[..., 3] > 0
            out.append(m)
        return out

    def pick(scores, correct):
        scores = np.asarray(scores, float)
        best = np.flatnonzero(scores == scores.min())
        return float(correct in best) / len(best)

    rows = []
    crops = items.reset_index()[["source", "seed", "domain"]].drop_duplicates()
    for sid, seed, dom in crops.itertuples(index=False):
        geo, ipart = sample_geometry(sid, int(seed), n_missing=2)
        for seam in ("intact", "eroded"):
            er = int(round(ERODE_FRAC * CELL)) if seam == "eroded" else 0
            cut = lambda rc: cut_piece(dummy, ipart, rc, erode_px=er)
            for k, (hole, nbrs, options, ans, (r0, c0)) in enumerate(geo.missing_items):
                cells = [(r0 + i, c0 + j) for i in range(3) for j in range(3) if (r0 + i, c0 + j) != hole]
                ctx = [(cut(rc), rc) for rc in cells]
                uncov, over = [], []
                for o in options:   # distractors keep their own outline; pixels do not matter here
                    ms = masks(ctx + [(cut(o), hole)], ctx[0][0].pad)
                    union_ctx = np.logical_or.reduce(ms[:-1])
                    uncov.append(-(union_ctx | ms[-1]).sum())   # fewer uncovered = larger union
                    over.append((union_ctx & ms[-1]).sum())
                comb = [u - min(uncov) + v for u, v in zip(uncov, over)]   # extra uncovered + overlap
                rows.append(dict(task="missing_v", seam=seam, domain=dom, gap=pick(uncov, ans),
                                 overlap=pick(over, ans), both=pick(comb, ans)))
            for k, (a, s_, b) in enumerate(geo.side_items):
                pa, pb = cut(a), cut(b)
                uncov, over = [], []
                for sd in SIDES:
                    ma, mb = masks([(pa, (0, 0)), (pb, OFFSET[sd])], pa.pad)
                    # gap = uncovered pixels in a band of half-width pad around the
                    # shared edge, over the edge's length
                    dr, dc = OFFSET[sd]
                    pad = pa.pad
                    ay, ax = -min(0, dr) * CELL + pad, -min(0, dc) * CELL + pad
                    if dr:
                        ey = ay + (CELL if dr > 0 else 0)
                        band = (slice(ey - pad, ey + pad), slice(ax, ax + CELL))
                    else:
                        ex = ax + (CELL if dc > 0 else 0)
                        band = (slice(ay, ay + CELL), slice(ex - pad, ex + pad))
                    uncov.append((~(ma | mb))[band].sum()); over.append((ma & mb).sum())
                comb = [u + v for u, v in zip(uncov, over)]
                ci = SIDES.index(s_)
                rows.append(dict(task="side_v", seam=seam, domain=dom, gap=pick(uncov, ci),
                                 overlap=pick(over, ci), both=pick(comb, ci)))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    items, runs = load(str(ITEMS), LOCAL)
    mc, gr = score_runs(items, runs)
    mc["model"] = mc.model.str.split("/").str[-1]
    gr["model"] = gr.model.str.split("/").str[-1]
    models = sorted(mc.model.unique())

    # 1. colour shortcut on the confirmatory items
    col = colour_items()
    col.to_csv(OUT / "colour_items.csv")
    rows = []
    for cname in (FULL, SQI):
        for task in ("missing_rand", "missing"):
            ids = [i for i in col.index if i.endswith(cname) and f"|{task}" in i
                   and (task == "missing_rand" or "missing_rand" not in i)]
            rows.append(dict(model="colour baseline", task=task, condition=cname,
                             acc=col.loc[ids, "colour_ok"].mean(), n=len(ids)))
    for m in models:
        for cname in (FULL, SQI):
            for task in ("missing_rand", "missing"):
                g = mc[(mc.model == m) & (mc.task == task) & (mc.condition == cname)]
                g = g.join(col, on="id")
                hit, miss = g[g.colour_ok == 1], g[g.colour_ok == 0]
                for metric in ("acc_cal", "acc_text"):
                    t = [[hit[metric].sum(), len(hit) - hit[metric].sum()],
                         [miss[metric].sum(), len(miss) - miss[metric].sum()]]
                    rows.append(dict(model=m, task=task, condition=cname, metric=metric,
                                     acc_colour_right=hit[metric].mean(), n_right=len(hit),
                                     acc_colour_wrong=miss[metric].mean(), n_wrong=len(miss),
                                     fisher_p_greater=fisher_exact(t, alternative="greater")[1]))
    colour = pd.DataFrame(rows)
    colour.to_csv(OUT / "colour_split.csv", index=False)

    # P6 on holes where the colour baseline fails on missing_rand
    p6c = []
    for m in models:
        for metric in ("acc_cal", "acc_text"):
            pr = crop_pairs(mc, m, "missing_rand", "missing", metric)
            pr = pr.join(col, on="id_hi")
            for subset, s in (("all", pr), ("colour wrong on rand", pr[pr.colour_ok == 0]),
                              ("colour right on rand", pr[pr.colour_ok == 1])):
                b, c = int(((s.d) > 0).sum()), int(((s.d) < 0).sum())
                p = binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else np.nan
                p6c.append(dict(model=m, metric=metric, subset=subset, n=len(s),
                                rand=s[f"{metric}_hi"].mean(), matched=s[f"{metric}_lo"].mean(),
                                n10=b, n01=c, p_mcnemar=p))
    p6c = pd.DataFrame(p6c)
    p6c.to_csv(OUT / "p6_by_colour.csv", index=False)

    # 2. parse rates
    pr_rows = []
    for (m, t), g in pd.concat([mc, gr]).groupby(["model", "task"]):
        pr_rows.append(dict(model=m, task=t, n=len(g), parse_ok=g.parse_ok.mean()))
        # both extensions (the second, extra_complete, from 11-01; outputs before
    # it are kept in outputs/audit_snapshot_1101_pre_ext2/)
    gext = [str(p) for p in (G / "extra_missing_ext_3.8flash_low.jsonl",
                             G / "extra_complete_3.8flash_low.jsonl") if p.exists()]
    gi, grun = load(str(ITEMS), GEMINI_ORIG + gext)
    gmc, ggr = score_runs(gi, grun)
    for (m, t), g in pd.concat([gmc, ggr]).groupby(["model", "task"]):
        pr_rows.append(dict(model=m.split("/")[-1], task=t, n=len(g), parse_ok=g.parse_ok.mean()))
    parse = pd.DataFrame(pr_rows)
    parse.to_csv(OUT / "parse_rates.csv", index=False)

    # 3. crop-clustered permutation tests for P6 and P8
    cl = []
    for m in models:
        for name, hi in (("P6", "missing_rand"), ("P8", "missing_v")):
            for met in ("acc_cal", "acc_text"):
                pr = crop_pairs(mc, m, hi, "missing", metric)
                by_crop = pr.groupby(["domain", "source"]).d.mean()
                est, p = signflip(by_crop.values, rng)
                cl.append(dict(model=m, contrast=name, metric=metric, n_crops=len(by_crop),
                               est=est, p_signflip=p))
    gmc["model"] = gmc.model.str.split("/").str[-1]
    for name, hi in (("P6", "missing_rand"), ("P8", "missing_v")):
        pr = crop_pairs(gmc, "gemini-3.8-flash", hi, "missing", "acc_text")
        by_crop = pr.groupby(["domain", "source"]).d.mean()
        est, p = signflip(by_crop.values, rng)
        cl.append(dict(model="gemini-3.8-flash", contrast=name, metric="acc_text",
                       n_crops=len(by_crop), est=est, p_signflip=p))
    cluster = pd.DataFrame(cl)
    cluster.to_csv(OUT / "cluster_tests.csv", index=False)

    # 4. Gemini rotation floor (P4 condition: square pieces, eroded seams)
    rot = []
    for (t, c, d), g in gmc[gmc.condition.str.startswith("square-eroded")].groupby(
            ["task", "condition", "domain"]):
        k = int(g.acc_text.sum())
        rot.append(dict(task=t, condition=c, domain=d, n=len(g), acc=g.acc_text.mean(),
                        p_above_chance=binomtest(k, len(g), 0.25, alternative="greater").pvalue))
    rot = pd.DataFrame(rot)
    rot.to_csv(OUT / "gemini_rotation_floor.csv", index=False)

    # 5. calibrated vs text accuracy, key local cells
    key = [("missing", FULL), ("missing", "blank-interlock"), ("missing_rand", FULL),
           ("missing_v", FULL), ("side", FULL), ("probe_hole", "blank-interlock"),
           ("probe_opt", "blank-interlock"), ("probe", "blank-interlock")]
    met = []
    for m in models:
        for t, c in key:
            g = mc[(mc.model == m) & (mc.task == t) & (mc.condition == c)]
            met.append(dict(model=m, task=t, condition=c, n=len(g),
                            acc_cal=g.acc_cal.mean(), acc_text=g.acc_text.mean(),
                            p_text_vs_chance=binomtest(int(g.acc_text.sum()), len(g),
                                                       0.5 if t.startswith("probe") else 0.25,
                                                       alternative="greater").pvalue))
    metric = pd.DataFrame(met)
    metric.to_csv(OUT / "cal_vs_text.csv", index=False)

    # 6. parity split on shape-only items
    par = pd.read_csv(ROOT / "outputs/controls/parity_main.csv")
    par = par[par.task.isin(["missing", "side"])]
    ps = []
    gmc_all = gmc.assign(acc_cal=gmc.acc_text)
    for src, df in (("local", mc), ("gemini", gmc_all)):
        g = df[df.condition == "blank-interlock"].copy()
        g = g[g.task.isin(["missing", "side"])]
        g["k"] = g.id.str.extract(r"\|[a-z_]+(\d)\|")[0].astype(int)
        g = g.merge(par, on=["domain", "source", "task", "k"])
        g["parity_unique"] = g.n_consistent == 1
        for (m, t, u), h in g.groupby(["model", "task", "parity_unique"]):
            metric_col = "acc_text" if src == "gemini" else "acc_cal"
            ps.append(dict(model=m, task=t, parity_unique=u, n=len(h),
                           acc=h[metric_col].mean(), parity_expected=h.acc_parity.mean(),
                           p_vs_parity=binomtest(int(h[metric_col].sum()), len(h),
                                                 h.acc_parity.mean(), alternative="greater").pvalue))
    parity = pd.DataFrame(ps)
    parity.to_csv(OUT / "parity_split.csv", index=False)

        # 7. Gemini seam use without shape (paired crops)
    sq = []
    for t in ("missing", "side"):
        a = gmc[(gmc.task == t) & (gmc.condition == "square-intact-upright")]
        b = gmc[(gmc.task == t) & (gmc.condition == "square-eroded-upright")]
        a = a.set_index(a.id.str.replace("square-intact-upright", "X"))
        b = b.set_index(b.id.str.replace("square-eroded-upright", "X"))
        j = a[["acc_text", "source"]].join(b[["acc_text"]].add_suffix("_e"), how="inner")
        d = j.acc_text - j.acc_text_e
        crop = j.assign(d=d).groupby("source").d.mean().values
        bs = [rng.choice(crop, len(crop)).mean() for _ in range(10000)]
        n10, n01 = int((d > 0).sum()), int((d < 0).sum())
        sq.append(dict(task=t, n=len(j), intact=j.acc_text.mean(), eroded=j.acc_text_e.mean(),
                       diff=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                       n10=n10, n01=n01,
                       p=binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue))
    seam = pd.DataFrame(sq)
    seam.to_csv(OUT / "gemini_seam_use.csv", index=False)

    # 8. seam solver per condition; erosion vs knob necks
    it = items.reset_index()
    it = it[it.task.isin(["side", "missing", "missing_rand", "grid"])]
    solver = (it.assign(ok=(it.content_solver == it.answer).astype(float))
              .groupby(["task", "condition"]).ok.mean().unstack(0))
    solver.to_csv(OUT / "seam_solver_by_condition.csv")
    from puzzlebench.tasks import ERODE_FRAC
    er = int(round(ERODE_FRAC * CELL))
    ws, rs = [], []
    for sid, seed in it[["source", "seed"]].drop_duplicates().itertuples(index=False):
        _, ipart = sample_geometry(sid, int(seed), n_missing=2)
        for e in ipart.edges.values():
            ws.append(e.knob.w * CELL)
            rs.append(e.knob.r * CELL)
    ws, rs = np.array(ws), np.array(rs)
    knobs = pd.DataFrame([dict(n_knobs=len(ws), erode_px=er, frac_neck_severed=(ws <= er).mean(),
                               min_head_diameter_after=2 * rs.min() - 2 * er)])
    knobs.to_csv(OUT / "erosion_knobs.csv", index=False)

    # 9. probe_nbr control vs probe_hole / probe_opt
    nbr_files = sorted(str(p) for p in (OUT / "probe_nbr").glob("*.jsonl"))
    nb_rows = []
    if nbr_files:
        ni, nr = load(str(ROOT / "data/items/audit_probe_nbr/items.jsonl"), nbr_files)
        nmc, _ = score_runs(ni, nr)
        nmc["model"] = nmc.model.str.split("/").str[-1]
        nmc["pid"] = nmc.id.str.replace("|probe_nbr", "|probe_hole", regex=False)
        hole = mc[mc.task == "probe_hole"].set_index("id")
        for (m, c), g in nmc.groupby(["model", "condition"]):
            h = hole[(hole.model == m)].reindex(g.pid)
            opt = mc[(mc.model == m) & (mc.task == "probe_opt") & (mc.condition == c)]
            for nmet in ("acc_cal", "acc_text"):
                x, y = g[nmet].values, h[nmet].values
                n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
                nb_rows.append(dict(model=m, condition=c, metric=nmet, n=len(g),
                                    probe_nbr=x.mean(), probe_hole=np.nanmean(y),
                                    probe_opt=opt[nmet].mean(), nbr_says_tab=(g.parsed == "tab").mean(),
                                    n10=n10, n01=n01,
                                    p_nbr_gt_hole=binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue
                                    if n10 + n01 else np.nan,
                                    p_nbr_vs_chance=binomtest(int(np.nansum(x)), len(x), 0.5,
                                                              alternative="greater").pvalue))
                # option probe minus control, cluster bootstrap over shared crops
                a = opt.groupby("source")[nmet].mean()
                b = g.groupby("source")[nmet].mean()
                crops = a.index.intersection(b.index)
                d = (a[crops] - b[crops]).values
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
                nb_rows[-1].update(opt_minus_nbr=d.mean(), lo=np.percentile(bs, 2.5),
                                   hi=np.percentile(bs, 97.5), n_crops=len(crops))
    nbr = pd.DataFrame(nb_rows)
    nbr.to_csv(OUT / "probe_nbr.csv", index=False)

    # 10. review checks (11-01, exploratory): Gemini contrasts that change one
    # cue cleanly, and the rotation cost pooled over the upright domains
    def paired(t, c_hi, c_lo, domains=None):
        g = gmc[gmc.task == t]
        if domains:
            g = g[g.domain.isin(domains)]
        a = g[g.condition == c_hi].assign(k=lambda x: x.id.str.replace(c_hi, "X"))
        b = g[g.condition == c_lo].assign(k=lambda x: x.id.str.replace(c_lo, "X"))
        j = a.merge(b[["k", "acc_text"]], on="k", suffixes=("", "_lo"))
        j["d"] = j.acc_text - j.acc_text_lo
        crop = j.groupby("source").d.mean().values
        bs = [crop[rng.integers(0, len(crop), len(crop))].mean() for _ in range(10000)]
        n10, n01 = int((j.d > 0).sum()), int((j.d < 0).sum())
        return dict(task=t, hi=c_hi, lo=c_lo, domains="+".join(domains or ["all"]), n=len(j),
                    acc_hi=j.acc_text.mean(), acc_lo=j.acc_text_lo.mean(), diff=j.d.mean(),
                    ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), n10=n10, n01=n01,
                    p_two=binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else np.nan)
    rv = []
    for t in ("missing", "side"):
        rv.append(paired(t, FULL, SQI))                                     # shape, seams intact
        rv.append(paired(t, SQI, "square-eroded-upright"))                 # seams, no shape
        rv.append(paired(t, "blank-interlock", FULL))                      # content removed
        for doms in (["natural", "oct"], None):
            rv.append(paired(t, "square-eroded-upright", "square-eroded-rotated", doms))
    for doms in (["natural", "oct"], None):                                # both tasks pooled
        g = gmc[gmc.condition.str.startswith("square-eroded") & gmc.task.isin(["missing", "side"])]
        g = g[g.domain.isin(doms)] if doms else g
        g = g.assign(k=g.id.str.replace("square-eroded-upright", "X").str.replace("square-eroded-rotated", "X"))
        u, r_ = g[g.condition.str.endswith("upright")], g[g.condition.str.endswith("rotated")]
        j = u.merge(r_[["k", "acc_text"]], on="k", suffixes=("", "_lo"))
        j["d"] = j.acc_text - j.acc_text_lo
        crop = j.groupby("source").d.mean().values
        bs = [crop[rng.integers(0, len(crop), len(crop))].mean() for _ in range(10000)]
        rv.append(dict(task="missing+side", hi="square-eroded-upright", lo="square-eroded-rotated",
                       domains="+".join(doms or ["all"]), n=len(j), acc_hi=j.acc_text.mean(),
                       acc_lo=j.acc_text_lo.mean(), diff=j.d.mean(), ci_lo=np.percentile(bs, 2.5),
                       ci_hi=np.percentile(bs, 97.5), n10=int((j.d > 0).sum()), n01=int((j.d < 0).sum())))
    review = pd.DataFrame(rv)
    review.to_csv(OUT / "review_gemini_contrasts.csv", index=False)
    # label-free chance level of calibrated accuracy: if scores carried no item
    # information, accuracy would be sum_o P(predict o) P(answer o) per cell
    cn = []
    for (m, t, d, c), g in mc[mc.task.isin(["side", "missing", "side_v", "missing_v", "missing_rand"])].groupby(
            ["model", "task", "domain", "condition"]):
        q = g.cal_answer.value_counts(normalize=True)
        pa = g.answer.value_counts(normalize=True)
        cn.append(dict(model=m, task=t, domain=d, condition=c, n=len(g),
                       null_acc=float(sum(q.get(o, 0) * pa.get(o, 0) for o in set(q.index) | set(pa.index)))))
    cal_null = pd.DataFrame(cn)
    cal_null.to_csv(OUT / "review_cal_null.csv", index=False)
    gapb = gap_baseline(items)
    gapb.to_csv(OUT / "review_gap_items.csv", index=False)
    gap_summary = gapb.groupby(["task", "seam"])[["gap", "overlap", "both"]].mean().reset_index()
    gap_summary.to_csv(OUT / "review_gap_baseline.csv", index=False)

    pd.set_option("display.width", 220, "display.max_rows", 200)
    for name, df in (("colour split", colour), ("P6 by colour", p6c), ("parse", parse),
                     ("cluster", cluster), ("rotation floor", rot), ("cal vs text", metric), ("parity split", parity),
                     ("gemini seam use", seam), ("seam solver", solver.reset_index()),
                     ("erosion", knobs), ("probe_nbr control", nbr), ("review gemini", review),
                     ("gap baseline", gap_summary)):
        print(f"\n== {name}")
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
