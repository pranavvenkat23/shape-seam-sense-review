"""Independent audit of the exploratory GPT-5.5 evaluation (added 2026-11-01
after its results were known; exploratory, changes nothing).

Mirrors scripts/independent_audit.py for the GPT-5.5 records, which that audit
predates. Reads only the item specifications, the item PNGs, the saved batch
request files and the raw records. Does NOT import scripts/analyze_gpt55.py:
parsing (independent_audit.final_parse), accuracy, crop-cluster bootstrap and
exact McNemar are re-implemented, then compared with
outputs/openai/analysis/gpt-5.5.json.

Checks: record integrity (unique ids, all 640 planned items, model snapshot,
status, settings); that every request sent the item's own image bytes and
prompt with the frozen settings; that pilot crops are disjoint from the
confirmatory crops; cross-condition pairing (same answer key across
conditions); parse agreement; cells and contrasts.

    python scripts/independent_audit_gpt55.py  # -> outputs/audit/independent/gpt55_report.txt
"""
import base64
import glob
import hashlib
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

from independent_audit import crop_of, final_parse, read

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/audit/independent"
RUNS = ROOT / "outputs/openai/main_gpt55.jsonl"
FULL, BLANK, SQI, SQE = ("interlock-intact-upright", "blank-interlock",
                         "square-intact-upright", "square-eroded-upright")
SETTINGS = {"reasoning_effort": "low", "image_detail": "high", "max_output_tokens": 16000,
            "temperature": "not set"}
RNG = np.random.default_rng(777)


def boot(vals, B=10000):
    v = np.asarray(vals, float)
    bs = v[RNG.integers(0, len(v), (B, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mcnemar2(n10, n01):
    n = n10 + n01
    k = min(n10, n01)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        report.append(s)

    items = {r["id"]: r for r in read(ROOT / "data/items/main/items.jsonl")}
    planned = [r["id"] for f in ("stage1", "stage2") for r in read(ROOT / f"data/items/openai_main/{f}.jsonl")]
    recs = read(RUNS)
    ids = [r["id"] for r in recs]

    say("== integrity")
    say(f"records {len(recs)}, unique ids {len(set(ids))}, planned {len(planned)} "
        f"(unique {len(set(planned))}), planned == recorded: {set(planned) == set(ids)}")
    say(f"unknown ids {sum(i not in items for i in ids)}; tasks {dict(Counter(items[i]['task'] for i in ids))}")
    say(f"conditions {dict(Counter(items[i]['condition'] for i in ids))}")
    say(f"crops per condition: { {c: len({crop_of(i) for i in ids if items[i]['condition'] == c}) for c in (FULL, BLANK, SQI, SQE)} }")
    say(f"response_model {dict(Counter(r.get('response_model') for r in recs))}; "
        f"status {dict(Counter(r.get('status') for r in recs))}; tier {dict(Counter(r.get('tier') for r in recs))}")
    say(f"settings as frozen: {sum(r.get('settings') == SETTINGS for r in recs)}/{len(recs)}; "
        f"max output tokens used {max(r['usage']['out'] for r in recs)}")

    say("== requests sent (batch input files)")
    sent, ok_img, ok_prompt, ok_body = {}, 0, 0, 0
    for f in sorted(glob.glob(str(ROOT / "outputs/openai/main_gpt55.*.batch_input.jsonl"))):
        for l in open(f):
            q = json.loads(l)
            sent.setdefault(q["custom_id"], []).append(q)
    for i in ids:
        q = sent[i][-1]
        b = q["body"]
        content = b["input"][0]["content"]
        img = next(c for c in content if c["type"] == "input_image")
        txt = next(c for c in content if c["type"] == "input_text")
        png = base64.b64decode(img["image_url"].split(",", 1)[1])
        ok_img += hashlib.sha256(png).digest() == hashlib.sha256((ROOT / items[i]["image"]).read_bytes()).digest()
        ok_prompt += txt["text"] == items[i]["prompt"]
        ok_body += (b["model"] == "gpt-5.5-2026-04-23" and b["reasoning"] == {"effort": "low"}
                    and img.get("detail") == "high" and b["max_output_tokens"] == 16000
                    and b.get("store") is False and "temperature" not in b and len(b["input"]) == 1
                    and [c["type"] for c in content] == ["input_image", "input_text"])
    say(f"ids with a saved request {sum(i in sent for i in ids)}/{len(ids)}; submitted more than once "
        f"{sum(len(sent[i]) > 1 for i in ids if i in sent)}")
    say(f"image bytes identical to item PNG {ok_img}/{len(ids)}; prompt identical {ok_prompt}/{len(ids)}; "
        f"frozen request settings {ok_body}/{len(ids)}")

    pilot = {r["source"] for r in read(ROOT / "data/items/openai_pilot/items.jsonl")}
    conf = {items[i]["source"] for i in ids}
    say(f"pilot sources {len(pilot)}, confirmatory sources {len(conf)}, overlap {len(pilot & conf)}")

    say("== pairing (same task instance has the same answer key in all four conditions)")
    keyed = defaultdict(set)
    for i in ids:
        keyed[i.rsplit("|", 1)[0]].add(items[i]["answer"])
    say(f"instances {len(keyed)}, with one answer in all conditions {sum(len(v) == 1 for v in keyed.values())}")
    say(f"answer letters {dict(Counter(items[i]['answer'] for i in ids))}")

    say("== parsing and accuracy")
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from puzzlebench.parsing import parse_final  # only to measure agreement
    acc, agree, unparsed = {}, 0, 0
    for r in recs:
        it = items[r["id"]]
        mine = final_parse(r["text"], it["choices"])
        agree += mine == parse_final(r["text"], "missing", it["choices"])
        unparsed += mine is None
        acc[r["id"]] = float(mine == it["answer"])
    say(f"independent parse agrees with parse_final {agree}/{len(recs)}; unparsed {unparsed}; "
        f"reply lengths {dict(Counter(len((r['text'] or '').strip()) for r in recs))}")
    ref = json.loads((ROOT / "outputs/openai/analysis/gpt-5.5.json").read_text())
    for c in (FULL, BLANK, SQI, SQE):
        by = defaultdict(list)
        for i in acc:
            if items[i]["condition"] == c:
                by[crop_of(i)].append(acc[i])
        m, lo, hi = boot([np.mean(v) for v in by.values()])
        k = int(sum(sum(v) for v in by.values()))
        say(f"   {c}: {m:.3f} [{lo:.3f}, {hi:.3f}] k={k}/{sum(map(len, by.values()))} "
            f"| analysis {ref['cells'][c]['acc']:.3f} [{ref['cells'][c]['lo']:.3f}, {ref['cells'][c]['hi']:.3f}]")
    for (name, a, b), rc in zip((("shape removed", FULL, SQI), ("content removed", FULL, BLANK),
                                 ("seams degraded", SQI, SQE), ("shape vs content", BLANK, SQI)),
                                ref["contrasts"]):
        by, n10, n01 = defaultdict(list), 0, 0
        for i in acc:
            if items[i]["condition"] == a:
                j = i[: -len(a)] + b
                n10 += acc[i] > acc[j]
                n01 += acc[i] < acc[j]
                by[crop_of(i)].append(acc[i] - acc[j])
        m, lo, hi = boot([np.mean(v) for v in by.values()])
        say(f"   {name}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] {n10} vs {n01}, p2={mcnemar2(n10, n01):.4f} "
            f"| analysis {rc['est']:+.3f} [{rc['lo']:+.3f}, {rc['hi']:+.3f}] {rc['n10']} vs {rc['n01']}, p={rc['p']:.4f}")
    (OUT / "gpt55_report.txt").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
