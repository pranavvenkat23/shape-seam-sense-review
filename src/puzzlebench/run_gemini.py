"""Query a Gemini model on puzzle items (text answers only).

Reads the API key from the GEMINI_API_KEY environment variable or from a
.env file in the project root. Resumable: items already in the output file
are skipped. Requests are paced to stay under a requests-per-minute budget,
token usage is logged per item, and the run stops once the estimated spend
(at the given per-million-token prices) reaches --budget_usd.

Usage:
  python -m puzzlebench.run_gemini --list_models --model x --items x --out x \
      --price_in 0 --price_out 0
  python -m puzzlebench.run_gemini --model <name> --items data/items/pilot/items.jsonl \
      --out outputs/pilot/gemini.jsonl --price_in 0.30 --price_out 2.50 --budget_usd 0.25
"""

import argparse
import json
import os
import time
from pathlib import Path

from .parsing import parse_answer

ROOT = Path(__file__).resolve().parents[2]


def load_key():
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == "GEMINI_API_KEY":
                return v.strip().strip('"').strip("'")
    raise SystemExit("GEMINI_API_KEY not set (environment or .env)")


def spent(out, price_in, price_out):
    if not out.exists():
        return 0.0
    tot = 0.0
    for l in open(out):
        u = json.loads(l).get("usage") or {}
        tot += u.get("in", 0) * price_in / 1e6
        tot += (u.get("out", 0) + u.get("thought", 0)) * price_out / 1e6
    return tot


# list prices (USD per 1M tokens; thinking billed as output), 2026-10-30
PRICES = {"gemini-3.8-flash": (0.75, 3.75)}
GLOBAL_BUDGET = 27.0     # total Gemini spending cap used for the reported runs (USD)
MAX_ITEM_USD = 0.05      # stop early enough that one more call cannot cross the cap
TIMEOUT_MS = 180_000     # a call with no response by then is abandoned and retried
LOST_CALL_USD = 0.02     # a timed-out call may still be billed; book this much for it


def book_untracked(usd, note, root=ROOT / "outputs" / "gemini"):
    p = root / "untracked_spend.json"
    d = json.load(open(p)) if p.exists() else {"usd": 0.0}
    d["usd"] = round(d["usd"] + usd, 4)
    d.setdefault("log", []).append([time.strftime("%Y-%m-%d %H:%M"), usd, note])
    json.dump(d, open(p, "w"), indent=1)


def global_spent(root=ROOT / "outputs" / "gemini"):
    """All Gemini spend so far: every logged record in outputs/gemini/*.jsonl
    (priced by its model) plus untracked_spend.json (calls made outside the
    runner, e.g. ad-hoc format checks)."""
    tot = 0.0
    for p in root.glob("*.jsonl"):
        for l in open(p):
            r = json.loads(l)
            u = r.get("usage")
            if not u:
                continue
            pi, po = PRICES.get(r.get("model"), max(PRICES.values()))
            tot += (u.get("in", 0) * pi + (u.get("out", 0) + u.get("thought", 0)) * po) / 1e6
    extra = root / "untracked_spend.json"
    if extra.exists():
        tot += json.load(open(extra))["usd"]
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rpm", type=float, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--filter", default="", help="substring an item id must contain")
    ap.add_argument("--thinking_budget", type=int, default=-1,
                    help="-1 = model default, 0 = off, N = max thinking tokens")
    ap.add_argument("--thinking_level", default="",
                    help="minimal|low|medium|high (Gemini 3.x; overrides --thinking_budget)")
    ap.add_argument("--price_in", type=float, required=True, help="USD per 1M input tokens")
    ap.add_argument("--price_out", type=float, required=True,
                    help="USD per 1M output tokens (thinking billed as output)")
    ap.add_argument("--budget_usd", type=float, default=1.0, help="cap for this output file")
    ap.add_argument("--global_budget_usd", type=float, default=GLOBAL_BUDGET,
                    help="cap on all Gemini spend so far, across every output file")
    ap.add_argument("--list_models", action="store_true")
    args = ap.parse_args()

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=load_key(),
                          http_options=types.HttpOptions(timeout=TIMEOUT_MS))
    if args.list_models:
        for m in client.models.list():
            if "generateContent" in (m.supported_actions or []):
                print(m.name)
        return
    items = [json.loads(l) for l in open(args.items)]
    if args.filter:
        items = [it for it in items if args.filter in it["id"]]
    if args.limit:
        items = items[: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to run", flush=True)

    gap = 60.0 / args.rpm
    if args.thinking_level:
        think = types.ThinkingConfig(thinking_level=args.thinking_level.upper())
    elif args.thinking_budget >= 0:
        think = types.ThinkingConfig(thinking_budget=args.thinking_budget)
    else:
        think = None
    cfg = types.GenerateContentConfig(temperature=0.0, max_output_tokens=8192,
                                      thinking_config=think)
    cost = spent(out, args.price_in, args.price_out)
    g0, c0 = global_spent(), cost
    print(f"spent so far: ${cost:.3f} of ${args.budget_usd:.2f} (this file); "
          f"${g0:.3f} of ${args.global_budget_usd:.2f} (all Gemini)", flush=True)
    with open(out, "a") as f:
        for n, it in enumerate(todo):
            if cost >= args.budget_usd:
                print(f"budget reached (${cost:.3f}); stopping", flush=True)
                return
            if g0 + (cost - c0) + MAX_ITEM_USD >= args.global_budget_usd:
                print(f"global budget reached (${g0 + cost - c0:.3f}); stopping", flush=True)
                return
            t_start = time.time()
            img = types.Part.from_bytes(data=open(it["image"], "rb").read(),
                                        mime_type="image/png")
            for attempt in range(5):
                try:
                    resp = client.models.generate_content(
                        model=args.model, contents=[img, it["prompt"]], config=cfg)
                    text = resp.text or ""
                    um = resp.usage_metadata
                    usage = {"in": um.prompt_token_count or 0,
                             "out": um.candidates_token_count or 0,
                             "thought": getattr(um, "thoughts_token_count", 0) or 0}
                    break
                except Exception as e:  # rate limits, transient errors
                    code = getattr(e, "code", None)
                    if isinstance(code, int) and 400 <= code < 500 and code != 429:
                        raise SystemExit(f"non-retryable error {code}: {str(e)[:200]}")
                    if "timeout" in e.__class__.__name__.lower():
                        book_untracked(LOST_CALL_USD, f"timeout {it['id']}")
                        g0 += LOST_CALL_USD
                    wait = 20 * (attempt + 1)
                    print(f"error ({e.__class__.__name__}: {str(e)[:120]}), retry in {wait}s",
                          flush=True)
                    time.sleep(wait)
            else:
                print("giving up for now; rerun to resume", flush=True)
                return
            rec = dict(id=it["id"], model=args.model, text=text,
                       parsed=parse_answer(text, it["task"], it["choices"]),
                       scores=None, lik_answer=None, usage=usage)
            cost += (usage["in"] * args.price_in
                     + (usage["out"] + usage["thought"]) * args.price_out) / 1e6
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 10 == 0:
                print(f"[{n + 1}/{len(todo)}] ${cost:.3f}  {it['id']} -> {text.strip()[:40]!r}",
                      flush=True)
            time.sleep(max(0.0, gap - (time.time() - t_start)))


if __name__ == "__main__":
    main()
