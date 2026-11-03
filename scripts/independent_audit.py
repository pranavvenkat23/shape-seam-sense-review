"""Independent recomputation of the headline results (evidence audit, added
2026-11-01 after all results were known; exploratory, changes nothing).

Reads only data/items/main/items.jsonl (plus the probe_nbr items) and the raw
per-item model records, and re-implements parsing, calibration, accuracy,
paired contrasts and crop-cluster bootstraps WITHOUT importing the project's
analysis or parsing code, so that its numbers can be compared with the
pre-registered pipeline (scripts/main_analysis.py) and the paper.

    python scripts/independent_audit.py   # -> outputs/audit/independent/
"""
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/audit/independent"
FULL, BLANK, SQI, SQE, SQER, ILE = ("interlock-intact-upright", "blank-interlock",
                                    "square-intact-upright", "square-eroded-upright",
                                    "square-eroded-rotated", "interlock-eroded-upright")
RNG = np.random.default_rng(12345)


def read(p):
    return [json.loads(l) for l in open(p)]


def strict_parse(text, choices):
    """Local models answer in a few tokens: first word, case-insensitive."""
    t = re.sub(r"[*`\"'.,:;!()\[\]]", " ", text or "").strip()
    t = re.sub(r"^(answer|the answer is)\s+", "", t, flags=re.I).strip()
    if not t:
        return None
    w = t.split()[0]
    for c in choices:
        if w.lower() == c.lower():
            return c
    return None


def final_parse(text, choices):
    """API replies reason first: take the last bolded option, else the last
    standalone option token in the final 300 characters."""
    text = text or ""
    opts = "|".join(re.escape(c) for c in choices)
    flags = 0 if all(len(c) == 1 for c in choices) else re.I
    bold = re.findall(rf"\*\*\s*(?:answer:?\s*)?({opts})\s*\*\*", text, flags | re.I if flags else 0)
    if bold:
        b = bold[-1]
        return next(c for c in choices if c.lower() == b.lower())
    tail = text[-300:]
    hits = re.findall(rf"(?<![A-Za-z])({opts})(?![A-Za-z])", tail, flags)
    if hits:
        return next(c for c in choices if c.lower() == hits[-1].lower())
    return None


def calibrate(recs):
    """recs: records of one model x domain x task x condition cell with option
    log-probs. Log-softmax over options, subtract each option's cell mean,
    argmax. Returns {id: answer}."""
    opts = list(recs[0]["scores"].keys())
    S = np.array([[r["scores"][o] for o in opts] for r in recs], float)
    S = S - S.max(1, keepdims=True)
    S = S - np.log(np.exp(S).sum(1, keepdims=True))
    S = S - S.mean(0, keepdims=True)
    return {r["id"]: opts[int(i)] for r, i in zip(recs, S.argmax(1))}


def crop_of(iid):
    return "|".join(iid.split("|")[:2])


def boot(diff_by_crop, B=10000):
    d = np.asarray(diff_by_crop, float)
    bs = d[RNG.integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def exact_one_sided(n10, n01):
    from math import comb
    n = n10 + n01
    return sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else float("nan")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    items = {r["id"]: r for r in read(ROOT / "data/items/main/items.jsonl")}
    items.update({r["id"]: r for r in read(ROOT / "data/items/audit_probe_nbr/items.jsonl")})
    report = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        report.append(s)

    # ---------- 1. integrity of raw records ----------
    say("== integrity")
    local_files = sorted(glob.glob(str(ROOT / "outputs/main/P2/*.jsonl")))
    nbr_files = sorted(glob.glob(str(ROOT / "outputs/audit/probe_nbr/*.jsonl")))
    gem_files = sorted(glob.glob(str(ROOT / "outputs/gemini/*_3.8flash_low.jsonl")))
    acc = defaultdict(dict)        # acc[(model, metric)][id] = 0/1
    ans_text, ans_cal = {}, {}
    for f in local_files + nbr_files:
        recs = read(f)
        m = recs[0]["model"].split("/")[-1]
        ids = [r["id"] for r in recs]
        dup = len(ids) - len(set(ids))
        unknown = sum(i not in items for i in ids)
        say(f"{Path(f).parent.name}/{Path(f).name}: {len(ids)} records, {dup} duplicate ids, "
            f"{unknown} unknown ids, protocols {dict(Counter(r['protocol'] for r in recs))}")
        agree = 0
        cells = defaultdict(list)
        for r in recs:
            it = items[r["id"]]
            if it["task"] == "grid":
                continue
            p = strict_parse(r["text"], it["choices"])
            agree += p == r.get("parsed")
            acc[(m, "text")][r["id"]] = float(p == it["answer"])
            if r.get("scores"):
                cells[(it["domain"], it["task"], it["condition"])].append(r)
        say(f"   strict re-parse agrees with logged parse on {agree}/{sum(items[i]['task'] != 'grid' for i in ids)}")
        for key, rs in cells.items():
            for i, a in calibrate(rs).items():
                acc[(m, "cal")][i] = float(a == items[i]["answer"])
    for f in gem_files:
        recs = read(f)
        ids = [r["id"] for r in recs]
        say(f"gemini/{Path(f).name}: {len(ids)} records, {len(ids) - len(set(ids))} duplicate ids, "
            f"{sum(i not in items for i in ids)} unknown ids")
    # Gemini: own final-answer parser vs the logged parse_final at analysis time
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from puzzlebench.parsing import parse_final  # only to measure agreement
    g_agree = g_n = 0
    disagree = []
    seen = set()
    for f in gem_files:
        for r in read(f):
            it = items[r["id"]]
            if it["task"] == "grid" or r["id"] in seen:
                continue
            seen.add(r["id"])
            mine = final_parse(r["text"], it["choices"])
            theirs = parse_final(r["text"], it["task"], it["choices"])
            g_n += 1
            g_agree += mine == theirs
            if mine != theirs:
                disagree.append(dict(id=r["id"], mine=mine, theirs=theirs, answer=it["answer"],
                                     tail=(r["text"] or "")[-160:]))
            acc[("gemini", "text")][r["id"]] = float(mine == it["answer"])
            acc[("gemini", "text_pf")][r["id"]] = float(theirs == it["answer"])
    say(f"gemini: independent final-answer parse agrees with parse_final on {g_agree}/{g_n}")
    json.dump(disagree, open(OUT / "gemini_parse_disagreements.json", "w"), indent=1)

    # ---------- 2. coverage ----------
    say("== coverage (local models should answer the same item set)")
    sets = {m: set(d) for (m, k), d in acc.items() if k == "text" and m != "gemini"}
    base = None
    for m, s in sorted(sets.items()):
        main = {i for i in s if items[i]["task"] != "probe_nbr"}
        if base is None:
            base = main
        say(f"   {m}: {len(main)} main MC items, same set as first model: {main == base}")

    # ---------- 3. headline cells ----------
    def cell(m, metric, task, cond, domains=None):
        d = acc[(m, metric)]
        v = [d[i] for i in d if items[i]["task"] == task and items[i]["condition"] == cond
             and (domains is None or items[i]["domain"] in domains)]
        return (float(np.mean(v)), len(v)) if v else (float("nan"), 0)

    def paired(m, metric, t_hi, c_hi, t_lo, c_lo, domains=None):
        d = acc[(m, metric)]
        pairs = []
        for i in d:
            it = items[i]
            if it["task"] != t_hi or it["condition"] != c_hi:
                continue
            if domains and it["domain"] not in domains:
                continue
            j = i.replace(f"|{t_hi}", f"|{t_lo}", 1).replace(c_hi, c_lo)
            if j in d:
                pairs.append((crop_of(i), d[i], d[j]))
        n10 = sum(a > b for _, a, b in pairs)
        n01 = sum(a < b for _, a, b in pairs)
        by = defaultdict(list)
        for c, a, b in pairs:
            by[c].append(a - b)
        est, lo, hi = boot([np.mean(v) for v in by.values()])
        return dict(n=len(pairs), est=est, lo=lo, hi=hi, n10=n10, n01=n01, p1=exact_one_sided(n10, n01))

    models = sorted(sets)
    say("== local headline cells (calibrated / text)")
    for m in models:
        row = []
        for task, cond in (("missing", FULL), ("missing", BLANK), ("side", FULL), ("missing_rand", FULL),
                           ("missing_v", FULL), ("missing_v", SQI), ("missing", SQI), ("probe", BLANK),
                           ("probe_opt", BLANK), ("probe_hole", BLANK), ("probe_nbr", BLANK)):
            c, n = cell(m, "cal", task, cond)
            t, _ = cell(m, "text", task, cond)
            row.append(f"{task}/{cond.split('-')[0]}={c:.3f}/{t:.3f}(n={n})")
        say(f"{m}: " + "; ".join(row))
    say("== local paired contrasts (calibrated): P6, P8, square-piece verification")
    for m in models:
        for name, a in (("P6 rand-matched", ("missing_rand", FULL, "missing", FULL)),
                        ("P8 v-missing full", ("missing_v", FULL, "missing", FULL)),
                        ("v-missing square", ("missing_v", SQI, "missing", SQI))):
            for metric in ("cal", "text"):
                r = paired(m, metric, *a)
                say(f"   {m} {name} [{metric}]: est {r['est']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] "
                    f"{r['n10']} vs {r['n01']}, p1={r['p1']:.4f}, n={r['n']}")

    say("== Gemini (independent parse; parse_final in brackets)")
    for task in ("missing", "side"):
        for cond in (FULL, BLANK, SQI, ILE, SQE, SQER):
            a, n = cell("gemini", "text", task, cond)
            b, _ = cell("gemini", "text_pf", task, cond)
            say(f"   {task} {cond}: {a:.3f} [{b:.3f}] n={n}")
    for metric in ("text", "text_pf"):
        for name, a, doms in (("shape removed (full-sqi)", ("missing", FULL, "missing", SQI), None),
                              ("shape removed side", ("side", FULL, "side", SQI), None),
                              ("content removed (full-blank)", ("missing", FULL, "missing", BLANK), None),
                              ("content removed side", ("side", FULL, "side", BLANK), None),
                              ("seams degraded (sqi-sqe)", ("missing", SQI, "missing", SQE), None),
                              ("seams degraded side", ("side", SQI, "side", SQE), None),
                              ("P3 missing (ile-sqe)", ("missing", ILE, "missing", SQE), None),
                              ("P3 side", ("side", ILE, "side", SQE), None),
                              ("rotation missing nat+oct", ("missing", SQE, "missing", SQER), ["natural", "oct"]),
                              ("rotation side nat+oct", ("side", SQE, "side", SQER), ["natural", "oct"]),
                              ("P8 v-missing", ("missing_v", FULL, "missing", FULL), None),
                              ("P6 rand-matched", ("missing_rand", FULL, "missing", FULL), None)):
            r = paired("gemini", metric, *a, domains=doms)
            say(f"   [{metric}] {name}: {r['est']:+.3f} [{r['lo']:+.3f},{r['hi']:+.3f}] "
                f"{r['n10']} vs {r['n01']}, n={r['n']}")
    # P1 as pre-registered: (full - eroded) - (full - square), crop-cluster bootstrap
    for task in ("missing", "side"):
        d = acc[("gemini", "text")]
        by = defaultdict(list)
        for i in d:
            it = items[i]
            if it["task"] == task and it["condition"] == FULL:
                e, s = i.replace(FULL, ILE), i.replace(FULL, SQI)
                if e in d and s in d:
                    by[crop_of(i)].append((d[i] - d[e]) - (d[i] - d[s]))
        est, lo, hi = boot([np.mean(v) for v in by.values()])
        say(f"   P1 seam loss - shape loss [{task}]: {est:+.3f} [{lo:+.3f},{hi:+.3f}] crops={len(by)}")
    (OUT / "report.txt").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
