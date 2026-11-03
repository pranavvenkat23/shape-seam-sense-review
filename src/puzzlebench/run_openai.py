"""Query an OpenAI model (Responses API) on puzzle items, text answers only.

Added 2026-11-01 for the exploratory GPT-5.5 evaluation (prereg/EXPLORATORY_GPT55.md).
Reads the key from OPENAI_API_KEY (environment or .env; never printed).

Two modes, both resumable and capped:
  sync    one request at a time (standard prices). Used for the cost check.
  submit  writes a Batch input file for the items not yet done, checks that its
          worst-case cost fits under the global cap, uploads it and creates a
          batch (batch prices). The batch and its worst-case cost are booked in
          outputs/openai/batches.json, so submitted-but-unfinished requests
          count against the cap.
  collect downloads a finished batch's results into the output file.

Spend accounting (global_spent) = every logged record priced at the rate it
was billed at + worst-case cost of batches not yet collected + untracked
spend (lost calls, booked at the worst case). The cap is checked against
spent + worst case of the next request(s).

  python -m puzzlebench.run_openai sync --items ... --out ... --budget_usd 1
  python -m puzzlebench.run_openai submit --items ... --out ... --budget_usd 10
  python -m puzzlebench.run_openai collect --out ...   # all finished batches for this file
"""

import argparse
import base64
import json
import os
import time
from pathlib import Path

from .parsing import parse_answer

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "openai"

# Frozen inference settings (prereg/EXPLORATORY_GPT55.md). Verified against
# developers.openai.com/api/docs/{models/gpt-5.5,pricing,guides/reasoning,
# guides/images-vision,guides/batch} on 2026-11-01.
MODEL = "gpt-5.5-2026-04-23"
REASONING_EFFORT = "low"          # closest to Gemini's thinking level LOW
IMAGE_DETAIL = "high"             # 948x718 px stays unresized: 690 patches -> 828 tokens
MAX_OUTPUT_TOKENS = 16000         # reasoning + visible output; incomplete -> scored wrong
PRICES = {"standard": (5.00, 30.00), "batch": (2.50, 15.00)}   # USD per 1M (in, out)
MAX_INPUT_TOKENS = 1200           # image (<= 828 + margin) + prompt, for worst-case bounds
GLOBAL_BUDGET = 25.00             # total OpenAI spending cap used for the reported runs (USD)
TIMEOUT_S = 300


def worst_case(tier):
    pi, po = PRICES[tier]
    return (MAX_INPUT_TOKENS * pi + MAX_OUTPUT_TOKENS * po) / 1e6


def load_key():
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "OPENAI_API_KEY":
                return v.strip().strip('"').strip("'")
    raise SystemExit("OPENAI_API_KEY not set (environment or .env)")


def record_cost(r):
    u = r.get("usage") or {}
    pi, po = PRICES[r.get("tier", "standard")]
    cached = u.get("cached", 0)
    return ((u.get("in", 0) - cached) * pi + cached * pi / 10 + u.get("out", 0) * po) / 1e6


def _ledger():
    p = OUT_DIR / "batches.json"
    return (json.load(open(p)) if p.exists() else {}), p


def book_untracked(usd, note):
    p = OUT_DIR / "untracked_spend.json"
    d = json.load(open(p)) if p.exists() else {"usd": 0.0}
    d["usd"] = round(d["usd"] + usd, 4)
    d.setdefault("log", []).append([time.strftime("%Y-%m-%d %H:%M"), usd, note])
    json.dump(d, open(p, "w"), indent=1)


def global_spent():
    tot = 0.0
    for p in OUT_DIR.glob("*.jsonl"):
        if p.name.endswith(".batch_input.jsonl"):
            continue
        tot += sum(record_cost(json.loads(l)) for l in open(p))
    ledger, _ = _ledger()
    tot += sum(b["worst_case_usd"] for b in ledger.values() if not b.get("collected"))
    extra = OUT_DIR / "untracked_spend.json"
    if extra.exists():
        tot += json.load(open(extra))["usd"]
    return tot


def body(it):
    img = base64.b64encode(open(ROOT / it["image"], "rb").read()).decode()
    return {"model": MODEL, "store": False, "max_output_tokens": MAX_OUTPUT_TOKENS,
            "reasoning": {"effort": REASONING_EFFORT},
            "input": [{"role": "user", "content": [
                {"type": "input_image", "image_url": f"data:image/png;base64,{img}",
                 "detail": IMAGE_DETAIL},
                {"type": "input_text", "text": it["prompt"]}]}]}


def to_record(it, resp, tier):
    """resp: Responses API object as a dict."""
    text = ""
    for o in resp.get("output") or []:
        for c in o.get("content") or []:
            if c.get("type") == "output_text":
                text += c.get("text", "")
    u = resp.get("usage") or {}
    usage = {"in": u.get("input_tokens", 0),
             "cached": (u.get("input_tokens_details") or {}).get("cached_tokens", 0),
             "out": u.get("output_tokens", 0),
             "reasoning": (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)}
    return dict(id=it["id"], model=MODEL, response_model=resp.get("model"),
                response_id=resp.get("id"), status=resp.get("status"),
                incomplete=(resp.get("incomplete_details") or {}).get("reason"),
                tier=tier, text=text, parsed=parse_answer(text, it["task"], it["choices"]),
                scores=None, lik_answer=None, usage=usage,
                settings=dict(reasoning_effort=REASONING_EFFORT, image_detail=IMAGE_DETAIL,
                              max_output_tokens=MAX_OUTPUT_TOKENS, temperature="not set"),
                time=time.strftime("%Y-%m-%d %H:%M:%S"))


def load_items(path, out, flt, limit):
    items = [json.loads(l) for l in open(path)]
    if flt:
        items = [it for it in items if flt in it["id"]]
    if limit:
        items = items[:limit]
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    return [it for it in items if it["id"] not in done]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sync", "submit", "collect", "status"])
    ap.add_argument("--items")
    ap.add_argument("--out", required=True)
    ap.add_argument("--filter", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--budget_usd", type=float, default=0.5, help="cap for this output file")
    ap.add_argument("--global_budget_usd", type=float, default=GLOBAL_BUDGET)
    ap.add_argument("--batch_id", default="", help="collect/status: one batch (default: all pending for --out)")
    ap.add_argument("--chunk", type=int, default=40, help="submit: requests per batch")
    args = ap.parse_args()
    from openai import OpenAI
    client = OpenAI(api_key=load_key(), timeout=TIMEOUT_S, max_retries=0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "sync":
        todo = load_items(args.items, out, args.filter, args.limit)
        file_cost = sum(record_cost(json.loads(l)) for l in open(out)) if out.exists() else 0.0
        print(f"{len(todo)} to run; file ${file_cost:.3f} of ${args.budget_usd:.2f}; "
              f"all OpenAI ${global_spent():.3f} of ${args.global_budget_usd:.2f}; "
              f"worst case per request ${worst_case('standard'):.3f}", flush=True)
        with open(out, "a") as f:
            for n, it in enumerate(todo):
                if file_cost + worst_case("standard") > args.budget_usd:
                    print("file budget reached; stopping", flush=True)
                    return
                if global_spent() + worst_case("standard") > args.global_budget_usd:
                    print("global budget reached; stopping", flush=True)
                    return
                for attempt in range(4):
                    try:
                        resp = client.responses.create(**body(it)).model_dump()
                        break
                    except Exception as e:
                        code = getattr(e, "status_code", None)
                        if isinstance(code, int) and 400 <= code < 500 and code != 429:
                            raise SystemExit(f"non-retryable error {code}: {str(e)[:300]}")
                        if "timeout" in e.__class__.__name__.lower():
                            book_untracked(worst_case("standard"), f"timeout {it['id']}")
                        wait = 20 * (attempt + 1)
                        print(f"error ({e.__class__.__name__}: {str(e)[:150]}), retry in {wait}s",
                              flush=True)
                        time.sleep(wait)
                else:
                    print("giving up for now; rerun to resume", flush=True)
                    return
                rec = to_record(it, resp, "standard")
                file_cost += record_cost(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"[{n + 1}/{len(todo)}] ${file_cost:.4f} {rec['status']} "
                      f"in={rec['usage']['in']} out={rec['usage']['out']} "
                      f"(reasoning {rec['usage']['reasoning']}) {it['id']} -> {rec['text'].strip()[-60:]!r}",
                      flush=True)

    elif args.mode == "submit":
        # Submit in chunks; each chunk is booked at its worst case until it is
        # collected, so spent + all pending worst cases never exceeds the cap.
        todo = load_items(args.items, out, args.filter, args.limit)
        ledger, lp = _ledger()
        pending = {i for b in ledger.values() if not b.get("collected") for i in b["ids"]}
        todo = [it for it in todo if it["id"] not in pending]
        file_spent = sum(record_cost(json.loads(l)) for l in open(out)) if out.exists() else 0.0
        file_pending = sum(b["worst_case_usd"] for b in ledger.values()
                           if not b.get("collected") and b["out"] == str(out))
        print(f"{len(todo)} requests to submit in chunks of {args.chunk}; worst case per "
              f"request ${worst_case('batch'):.3f}; all OpenAI booked ${global_spent():.3f} "
              f"of ${args.global_budget_usd:.2f}", flush=True)
        for k in range(0, len(todo), args.chunk):
            chunk = todo[k:k + args.chunk]
            wc = len(chunk) * worst_case("batch")
            if file_spent + file_pending + wc > args.budget_usd or \
                    global_spent() + wc > args.global_budget_usd:
                print(f"cap reached: {len(todo) - k} requests left unsubmitted; collect "
                      f"finished batches and rerun submit", flush=True)
                break
            tag = f"{out.stem}.{time.strftime('%H%M%S')}.{k}"
            inp = OUT_DIR / f"{tag}.batch_input.jsonl"
            with open(inp, "w") as f:
                for it in chunk:
                    f.write(json.dumps({"custom_id": it["id"], "method": "POST",
                                        "url": "/v1/responses", "body": body(it)}) + "\n")
            fobj = client.files.create(file=open(inp, "rb"), purpose="batch")
            b = client.batches.create(input_file_id=fobj.id, endpoint="/v1/responses",
                                      completion_window="24h")
            ledger[b.id] = dict(out=str(out), items=args.items, ids=[it["id"] for it in chunk],
                                worst_case_usd=round(wc, 4),
                                submitted=time.strftime("%Y-%m-%d %H:%M"), collected=False)
            json.dump(ledger, open(lp, "w"), indent=1)
            file_pending += wc
            print(f"submitted batch {b.id} ({len(chunk)} requests, worst case ${wc:.2f})", flush=True)

    elif args.mode in ("status", "collect"):
        ledger, lp = _ledger()
        ids = [args.batch_id] if args.batch_id else \
            [k for k, v in ledger.items() if not v.get("collected") and v["out"] == str(out)]
        for bid in ids:
            collect_one(client, bid, args.mode, out, ledger, lp)


def collect_one(client, batch_id, mode, out, ledger, lp):
    b = client.batches.retrieve(batch_id)
    print(f"{b.id}: {b.status}; counts {b.request_counts}", flush=True)
    if mode == "status" or b.status not in ("completed", "expired", "cancelled"):
        return
    entry = ledger[b.id]
    items = {json.loads(l)["id"]: json.loads(l) for l in open(entry["items"])}
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    n = 0
    with open(out, "a") as f:
        if b.output_file_id:
            for line in client.files.content(b.output_file_id).text.splitlines():
                r = json.loads(line)
                if r["custom_id"] in done or not r.get("response"):
                    continue
                rec = to_record(items[r["custom_id"]], r["response"]["body"], "batch")
                f.write(json.dumps(rec) + "\n")
                n += 1
    errs = 0
    if b.error_file_id:
        errs = len(client.files.content(b.error_file_id).text.splitlines())
    entry.update(collected=True, collected_at=time.strftime("%Y-%m-%d %H:%M"),
                 n_results=n, n_errors=errs, status=b.status)
    json.dump(ledger, open(lp, "w"), indent=1)
    print(f"collected {n} results, {errs} errors", flush=True)


if __name__ == "__main__":
    main()
