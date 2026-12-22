"""Paper figures → paper/figures/.

fig1: example missing-piece boards, one crop per domain (rows) under the cue
conditions (columns), cropped from the confirmatory item images.
fig5: one complete missing item and its missing_v version, exactly as shown.

Usage: python scripts/make_figures.py fig1
"""
import sys
from pathlib import Path

import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.text import Text
from PIL import Image

# AAAI: no Type 3 fonts, CID/Identity-H fonts converted to outlines (even in
# figures), and figure text >= 9 pt as printed. Figures are drawn at their
# printed width (column 3.3125 in) where possible; fig1 is printed at 0.9 x its
# 7 in width, so its text is 10 pt.
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]})
COLW = 3.3125


def _outline_text(fig):
    """Draw all text as vector outlines, so figure PDFs embed no fonts."""
    for t in fig.findobj(Text):
        t.set_path_effects([patheffects.Normal()])

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
IMG = ROOT / "data" / "items" / "main" / "img"

EXAMPLES = [("natural", "div2k-0849", "Natural"), ("histology", "lc25000-4345", "H&E"),
            ("oct", "oct-705", "OCT"), ("fluorescence", "bbbc039-IXMtest_B21_s3_w141E", "Fluor.")]
CONDS = [("interlock-intact-upright", "full cue"), ("square-intact-upright", "no shape"),
         ("interlock-eroded-upright", "eroded seam"), ("interlock-intact-rotated", "rotated"),
         ("blank-interlock", "shape only")]
BOARD = 3 * 112 + 2 * 45 + 8          # board side in a missing-item image (tasks.render_board)


def board(dom, src, cond):
    im = Image.open(IMG / f"{dom}__{src}__missing0__{cond}.png")
    x0 = (im.width - BOARD) // 2
    return im.crop((x0, 0, x0 + BOARD, BOARD))


def fig1():
    fig, axes = plt.subplots(len(EXAMPLES), len(CONDS), figsize=(7.0, 5.7))
    for i, (dom, src, label) in enumerate(EXAMPLES):
        for j, (cond, title) in enumerate(CONDS):
            ax = axes[i, j]
            ax.imshow(board(dom, src, cond))
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(label, fontsize=10)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.95, bottom=0.005, wspace=0.03, hspace=0.03)
    OUT.mkdir(parents=True, exist_ok=True)
    _outline_text(fig)
    fig.savefig(OUT / "fig1_examples.pdf")
    fig.savefig(OUT / "fig1_examples.png", dpi=150)


def fig5():
    stem = "natural__div2k-0849__{}0__interlock-intact-upright.png"
    ims = [Image.open(IMG / stem.format(t)) for t in ("missing", "missing_v")]
    titles = ["Construction (MISSING):\nwhich piece fills the hole?",
              "Verification (MISSING-V):\nwhich panel is correct?"]
    # stacked so the figure fits one column next to its appendix text
    fig, axes = plt.subplots(2, 1, figsize=(COLW, 6.6),
                             gridspec_kw=dict(height_ratios=[ims[0].height / ims[0].width,
                                                             ims[1].height / ims[1].width]))
    for ax, im, t in zip(axes, ims, titles):
        ax.imshow(im)
        ax.set_title(t, fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#999999")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.005, hspace=0.12)
    _outline_text(fig)
    fig.savefig(OUT / "fig5_full_item.pdf")
    fig.savefig(OUT / "fig5_full_item.png", dpi=150)


# ---------------- result figures (read the pre-registered analysis output) ----
# cells.csv from scripts/main_analysis.py: local models (acc = calibrated) and,
# if present, the Gemini reference (acc = text accuracy, separate protocol).
import json
import numpy as np
import pandas as pd

LOCAL_CELLS = ROOT / "outputs" / "main" / "analysis" / "all" / "cells.csv"
GEMINI_CELLS = ROOT / "outputs" / "gemini" / "analysis_full80" / "cells.csv"  # 11-01 extension
if not GEMINI_CELLS.exists():
    GEMINI_CELLS = ROOT / "outputs" / "gemini" / "analysis" / "cells.csv"
# categorical slots 1-4 of the validated reference palette;
# marker shapes are the secondary encoding (two slots are < 3:1 on white)
MODELS = [("Qwen3-VL-4B-Instruct-4bit", "Qwen3-VL-4B", "#2a78d6", "o"),
          ("Qwen3-VL-8B-Instruct-4bit", "Qwen3-VL-8B", "#eb6834", "s"),
          ("Qwen3.5-9B-4bit", "Qwen3.5-9B", "#1baf7a", "^"),
          ("gemma-4-12B-it-4bit", "Gemma-4-12B", "#eda100", "D")]
GEMINI = ("gemini-3.8-flash", "Gemini 3.8 Flash (ref.)", "#0b0b0b", "*")
# exploratory second reference (prereg/EXPLORATORY_GPT55.md); missing, 4 conditions; fig2 only
GPT55_JSON = ROOT / "outputs" / "openai" / "analysis" / "gpt-5.5.json"
GPT55 = ("gpt-5.5", "GPT-5.5 (ref., expl.)", "#e87ba4", "P")
INK, MUTED = "#0b0b0b", "#8a8984"
COND_ORDER = [("interlock-intact-upright", "full cue"), ("interlock-intact-rotated", "rotated"),
              ("interlock-eroded-upright", "eroded"), ("interlock-eroded-rotated", "eroded, rot."),
              ("square-intact-upright", "\u2212shape"), ("square-intact-rotated", "\u2212shape, rot."),
              ("square-eroded-upright", "\u2212shape, eroded"),
              ("square-eroded-rotated", "\u2212shape, eroded, rot."), ("blank-interlock", "shape only")]
CHANCE = {"probe": .5, "probe_opt": .5, "probe_hole": .5, "probe_nbr": .5, "grid": 1 / 24}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
                     "xtick.labelcolor": INK, "ytick.labelcolor": INK, "legend.frameon": False})


def cells():
    d = pd.read_csv(LOCAL_CELLS)
    if GEMINI_CELLS.exists():
        d = pd.concat([d, pd.read_csv(GEMINI_CELLS)], ignore_index=True)
    return d


def gpt55_cells():
    if not GPT55_JSON.exists():
        return pd.DataFrame()
    r = json.loads(GPT55_JSON.read_text())
    return pd.DataFrame([dict(model=GPT55[0], task="missing", condition=c, n=v["n"], acc=v["acc"],
                              lo=v["lo"], hi=v["hi"]) for c, v in r["cells"].items()])


def present(d):
    have = set(d.model)
    return [m for m in MODELS + [GEMINI, GPT55] if m[0] in have]


def _style(ax, ymax=1.0):
    ax.set_ylim(0, ymax)
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, color="#e8e7e3", linewidth=0.5)
    ax.set_axisbelow(True)


def _dot(ax, x, row, m, filled=True):
    _, _, col, mk = m
    ax.errorbar(x, row.acc, yerr=[[row.acc - row.lo], [row.hi - row.acc]], fmt="none",
                ecolor=col, elinewidth=1.2, capsize=0)
    ax.plot(x, row.acc, mk, color=col, markersize=5 if mk != "*" else 8,
            markerfacecolor=col if filled else "white", markeredgewidth=1.0)


def fig2():
    """Construction accuracy by cue condition (side, missing), with CIs."""
    d = pd.concat([cells(), gpt55_cells()], ignore_index=True)
    ms = present(d)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, task, title in zip(axes, ["missing", "side"], ["Missing piece", "Side"]):
        for j, (cond, _) in enumerate(COND_ORDER):
            for i, m in enumerate(ms):
                r = d[(d.model == m[0]) & (d.task == task) & (d.condition == cond)]
                if len(r):
                    _dot(ax, j + (i - (len(ms) - 1) / 2) * 0.14, r.iloc[0], m)
        ax.axhline(.25, color=MUTED, linestyle="--", linewidth=0.8)
        ax.set_xticks(range(len(COND_ORDER)), [c[1] for c in COND_ORDER], fontsize=9,
                      rotation=35, ha="right", rotation_mode="anchor")
        ax.set_title(title, fontsize=9, loc="left")
        _style(ax)
    axes[0].set_ylabel("Accuracy\n(local: calibrated)")
    handles = [plt.Line2D([], [], marker=m[3], color=m[2], linestyle="", markersize=5,
                          label=m[1]) for m in ms]
    handles.append(plt.Line2D([], [], color=MUTED, linestyle="--", linewidth=0.8,
                              label="chance"))
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=9,
               columnspacing=1.2, handletextpad=0.2, borderaxespad=0.1,
               bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(left=0.1, right=0.995, top=0.775, bottom=0.325, wspace=0.05)
    _save(fig, "fig2_conditions")


def gemini_matched_same_holes():
    """Gemini's full-cue missing accuracy on the holes it also saw as missing_rand."""
    sys.path.insert(0, str(ROOT / "src"))
    from puzzlebench.parsing import parse_final
    items = {r["id"]: r for r in map(json.loads, open(ROOT / "data/items/main/items.jsonl"))}
    ok = {}
    for f in (ROOT / "outputs" / "gemini").glob("*_3.8flash_low.jsonl"):
        for r in map(json.loads, open(f)):
            if r["id"] in items:
                it = items[r["id"]]
                ok[r["id"]] = parse_final(r["text"], it["task"], it["choices"]) == it["answer"]
    rand = [i for i in ok if items[i]["task"] == "missing_rand"
            and items[i]["condition"] == "interlock-intact-upright"]
    return np.mean([ok[i.replace("|missing_rand", "|missing")] for i in rand])


def fig3():
    """The color shortcut: random vs content-matched distractors on the same holes."""
    d = cells()
    d.loc[(d.model == GEMINI[0]) & (d.task == "missing")
          & (d.condition == "interlock-intact-upright"), "acc"] = gemini_matched_same_holes()
    ms = present(d)
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 2.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    for cj, (cond, lab) in enumerate([("interlock-intact-upright", "full cue"),
                                      ("square-intact-upright", "no shape")]):
        for i, m in enumerate(ms):
            pts = []
            for k, task in enumerate(["missing_rand", "missing"]):
                r = d[(d.model == m[0]) & (d.task == task) & (d.condition == cond)]
                if len(r):
                    pts.append((cj * 2.6 + k, r.iloc[0].acc))
            if len(pts) == 2:
                (x0, y0), (x1, y1) = pts
                ax.plot([x0, x1], [y0, y1], color=m[2], linewidth=1.2)
                for x, y in pts:
                    ax.plot(x, y, m[3], color=m[2], markersize=5 if m[3] != "*" else 8)
        ax.text(cj * 2.6 + 0.5, 0.06, lab, ha="center", fontsize=9)
    ax.set_xticks([0, 1, 2.6, 3.6], ["rand", "matched", "rand", "matched"], fontsize=9)
    for t in ax.get_xticklabels():
        t.set_fontfamily(["Arial Narrow", "DejaVu Sans"])
    ax.set_xlim(-0.45, 4.1)
    ax.axhline(.25, color=MUTED, linestyle="--", linewidth=0.8)
    ax.set_ylabel("Accuracy")
    ax.set_title("Models", fontsize=9, loc="left")
    _style(ax)
    ax = axes[1]
    c = pd.read_csv(ROOT / "outputs/audit/colour_items.csv")     # all 160 holes, both versions
    c[["domain", "source", "slot", "condition"]] = c.id.str.split("|", expand=True)
    c = c.rename(columns={"colour_ok": "acc_hist"})
    is_rand = c.slot.str.startswith("missing_rand")
    v1, v2 = c[is_rand], c[~is_rand]
    full = "interlock-intact-upright"
    doms = ["natural", "histology", "oct", "fluorescence"]
    names = dict(zip(doms, ["Natural", "H&E", "OCT", "Fluor."]))   # as in fig1
    for j, dom in enumerate(doms):
        a = v1[(v1.condition == full) & (v1.domain == dom)].acc_hist.mean()
        b = v2[(v2.condition == full) & (v2.domain == dom)].acc_hist.mean()
        ax.plot([0, 1], [a, b], color=MUTED, linewidth=1)
        ax.text(-0.08, a, names[dom], ha="right", va="center", fontsize=9, zorder=3,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))  # over chance line
    ax.plot([0] * 4, [v1[(v1.condition == full) & (v1.domain == x)].acc_hist.mean() for x in doms],
            "o", color=INK, markersize=3.5)
    ax.plot([1] * 4, [v2[(v2.condition == full) & (v2.domain == x)].acc_hist.mean() for x in doms],
            "o", color=INK, markersize=3.5)
    ax.set_xlim(-1.05, 1.5)
    ax.set_xticks([0, 1], ["rand", "matched"], fontsize=9)
    for t in ax.get_xticklabels():
        t.set_fontfamily(["Arial Narrow", "DejaVu Sans"])
    ax.axhline(.25, color=MUTED, linestyle="--", linewidth=0.8)
    ax.set_title("Color baseline", fontsize=9, loc="left")
    _style(ax)
    ax.set_yticklabels([])
    handles = [plt.Line2D([], [], marker=m[3], color=m[2], markersize=4, label=m[1]) for m in ms]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.01),
               columnspacing=1.0, handletextpad=0.3)
    fig.subplots_adjust(left=0.15, right=0.99, top=0.91, bottom=0.36, wspace=0.08)
    _save(fig, "fig3_shortcut")


def fig4():
    """Perception vs use on the shape-only image: isolated probe, option probe,
    hole probe, and shape-only missing-piece accuracy (parity reference)."""
    d = cells()
    ms = present(d)
    steps = [("probe", "isolated\npiece"), ("probe_opt", "candidate\nin context"),
             ("probe_hole", "hole edge\nknob/notch"), ("missing", "missing\nchoice")]
    # audit control (exploratory): the hole edge asked about as the neighbour's
    # own side, tab/blank wording (outputs/audit/probe_nbr_analysis)
    nbr = ROOT / "outputs/audit/probe_nbr_analysis/cells.csv"
    if nbr.exists():
        d = pd.concat([d, pd.read_csv(nbr)], ignore_index=True)
        steps.insert(2, ("probe_nbr", "same edge\ntab/blank"))
    cond = "blank-interlock"
    fig, ax = plt.subplots(figsize=(COLW, 2.34))
    for i, m in enumerate(ms):
        xs, ys = [], []
        for j, (task, _) in enumerate(steps):
            r = d[(d.model == m[0]) & (d.task == task) & (d.condition == cond)]
            x = j + (i - (len(ms) - 1) / 2) * 0.1
            if len(r):
                _dot(ax, x, r.iloc[0], m)
                xs.append(x), ys.append(r.iloc[0].acc)
            else:                        # step not run for this model: break the line
                xs.append(x), ys.append(np.nan)
        ax.plot(xs, ys, color=m[2], linewidth=0.8, alpha=0.6)
    for j, (task, _) in enumerate(steps):
        ch = CHANCE.get(task, .25)
        ax.plot([j - .3, j + .3], [ch, ch], color=MUTED, linestyle="--", linewidth=0.8)
    par = pd.read_csv(ROOT / "outputs/controls/parity_main.csv")
    p = par[par.task == "missing"].acc_parity.mean()
    xm = len(steps) - 1
    ax.plot([xm - .3, xm + .3], [p, p], color=INK, linewidth=1.2)
    ax.text(xm + .3, p - .07, f"parity ref. {p:.2f}", ha="right", fontsize=9)
    ax.set_xticks(range(len(steps)), [s[1] for s in steps], fontsize=9)
    for t in ax.get_xticklabels():       # five two-line labels: narrow face, still 9 pt
        t.set_fontfamily(["Arial Narrow", "DejaVu Sans"])
    ax.set_xlim(-0.45, len(steps) - 0.55)
    ax.set_ylabel("Accuracy (shape-only image)")
    _style(ax, 1.05)
    handles = [plt.Line2D([], [], marker=m[3], color=m[2], linestyle="", markersize=4,
                          label=m[1]) for m in ms]
    ax.legend(handles=handles, fontsize=9, loc="lower left", handletextpad=0.2,
              borderaxespad=0.2, labelspacing=0.25)
    fig.subplots_adjust(left=0.135, right=0.995, top=0.97, bottom=0.235)
    _save(fig, "fig4_perception")


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    _outline_text(fig)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["fig1"]:
        globals()[name]()
