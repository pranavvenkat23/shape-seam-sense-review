"""Query a local MLX vision-language model on puzzle items.

For each item we record (1) the greedy text answer and (2) the log-probability
the model assigns to each option's first token at the first answer position.
The likelihood answer is more sensitive than the text answer when a model is
weak, and is immune to formatting failures.

Usage:
  python -m puzzlebench.run_mlx --model mlx-community/Qwen3-VL-4B-Instruct-4bit \
      --items data/items/pilot/items.jsonl --out outputs/pilot/qwen3vl4b.jsonl
"""

import argparse
import json
import re
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load, stream_generate, apply_chat_template

from .parsing import parse_answer, parse_final  # noqa: F401 (re-exported)


def choice_token_ids(tokenizer, choices):
    """Map each choice to the set of first-token ids of its common surface
    forms (bare, capitalised, leading space)."""
    ids = {}
    for c in choices:
        forms = {c, c.lower(), c.capitalize(), " " + c, " " + c.lower(), " " + c.capitalize()}
        s = set()
        for f in forms:
            toks = tokenizer.encode(f, add_special_tokens=False)
            if toks:
                s.add(toks[0])
        ids[c] = sorted(s)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=24)
    ap.add_argument("--conditions", default="", help="comma list; empty = all")
    ap.add_argument("--tasks", default="", help="comma list; empty = all")
    ap.add_argument("--ids", default="", help="file with one item id per line; empty = all")
    ap.add_argument("--prefill", default="",
                    help="text appended after the assistant turn opens, e.g. 'Answer:'")
    ap.add_argument("--protocol", default="P0", help="protocol label stored with each record")
    args = ap.parse_args()

    items = [json.loads(l) for l in open(args.items)]
    if args.conditions:
        keep = set(args.conditions.split(","))
        items = [it for it in items if it["condition"] in keep]
    if args.tasks:
        keep = set(args.tasks.split(","))
        items = [it for it in items if it["task"] in keep]
    if args.ids:
        keep = {l.strip() for l in open(args.ids) if l.strip()}
        items = [it for it in items if it["id"] in keep]
    if args.limit:
        items = items[: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out)}
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to run", flush=True)

    model, processor = load(args.model)
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    config = model.config
    cache_ids = {}
    t0 = time.time()
    with open(out, "a") as f:
        for n, it in enumerate(todo):
            prompt = apply_chat_template(processor, config, it["prompt"], num_images=1,
                                         enable_thinking=False) + args.prefill
            if n == 0:
                print("prompt tail:", repr(prompt[-120:]), flush=True)
            text, first_lp = "", None
            for res in stream_generate(model, processor, prompt, image=[it["image"]],
                                       max_tokens=args.max_tokens, temperature=0.0):
                if first_lp is None and res.logprobs is not None:
                    first_lp = res.logprobs
                text += res.text
            scores = None
            lp = first_lp if isinstance(first_lp, mx.array) else mx.array(first_lp)
            lp = lp.reshape(-1)
            lp = lp - mx.logsumexp(lp)   # normalise in case raw logits are returned
            if it["choices"]:
                key = tuple(it["choices"])
                if key not in cache_ids:
                    cache_ids[key] = choice_token_ids(tok, it["choices"])
                scores = {c: float(mx.logsumexp(lp[mx.array(ids)]).item())
                          for c, ids in cache_ids[key].items()}
            # top first tokens: lets us check what the scores actually measure
            top = mx.argsort(-lp)[:5].tolist()
            top_tokens = [[tok.decode([t]), round(float(lp[t].item()), 3)] for t in top]
            rec = dict(id=it["id"], model=args.model, protocol=args.protocol,
                       prefill=args.prefill, text=text,
                       parsed=parse_answer(text, it["task"], it["choices"]),
                       scores=scores,
                       lik_answer=max(scores, key=scores.get) if scores else None,
                       top_tokens=top_tokens)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 20 == 0:
                rate = (time.time() - t0) / (n + 1)
                print(f"[{n + 1}/{len(todo)}] {rate:.1f}s/item  {it['id']} -> {text.strip()[:40]!r}",
                      flush=True)
            mx.clear_cache()


if __name__ == "__main__":
    main()
