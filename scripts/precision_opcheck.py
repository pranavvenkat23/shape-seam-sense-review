"""Operational checks for the exploratory precision check
(prereg/EXPLORATORY_PRECISION.md). Looks at inputs and resources only, never
at accuracy.

  inputs   for every item in the 2,028-item subset, the two checkpoints'
           processors give identical input token ids, image-grid sizes and
           pixel tensors; option strings map to identical first-token ids.
  speed    the bf16 model answers 30 PILOT items (data/items/pilot4, disjoint
           from the confirmatory crops); logs s/item, peak MLX memory and
           swap before/after. Answers are not saved or scored.

    PYTHONPATH=src HF_HUB_OFFLINE=1 python scripts/precision_opcheck.py inputs
    PYTHONPATH=src HF_HUB_OFFLINE=1 python scripts/precision_opcheck.py speed
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm import apply_chat_template, load, stream_generate
from mlx_vlm.generate.dispatch import _prepare_generation_inputs

from puzzlebench.run_mlx import choice_token_ids

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/precision"
Q4 = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
BF16 = "Qwen/Qwen3-VL-4B-Instruct"
FULL, BLANK = "interlock-intact-upright", "blank-interlock"
SUBSET = {FULL: {"missing", "side", "missing_rand", "missing_v"},
          BLANK: {"missing", "probe", "probe_opt", "probe_hole"}}


def subset_items():
    main = [json.loads(l) for l in open(ROOT / "data/items/main/items.jsonl")]
    nbr = [json.loads(l) for l in open(ROOT / "data/items/audit_probe_nbr/items.jsonl")]
    items = [it for it in main if it["task"] in SUBSET.get(it["condition"], ())]
    items += [it for it in nbr if it["condition"] == BLANK]
    return items


def inputs():
    items = subset_items()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "subset_ids.txt").write_text("".join(it["id"] + "\n" for it in items))
    # lazy load: weights are not materialised; model.config and the processor
    # are exactly what run_mlx uses, and inputs go through the same function
    # stream_generate calls
    models, procs = {}, {}
    for m in (Q4, BF16):
        models[m], procs[m] = load(m, lazy=True)
    toks = {m: (p.tokenizer if hasattr(p, "tokenizer") else p) for m, p in procs.items()}
    bad, nimg = [], set()
    for k, it in enumerate(items):
        enc = {}
        for m in (Q4, BF16):
            prompt = apply_chat_template(procs[m], models[m].config, it["prompt"], num_images=1,
                                         enable_thinking=False)
            ids, pix, _, extra = _prepare_generation_inputs(
                models[m], procs[m], prompt, [str(ROOT / it["image"])], None, None, {})
            enc[m] = (prompt, np.array(ids), np.array(pix.astype(mx.float32)),
                      np.array(extra["image_grid_thw"]))
        a, b = enc[Q4], enc[BF16]
        same = (a[0] == b[0] and a[1].shape == b[1].shape and (a[1] == b[1]).all()
                and a[2].shape == b[2].shape and (a[2] == b[2]).all()
                and a[3].shape == b[3].shape and (a[3] == b[3]).all())
        if not same:
            bad.append(it["id"])
        nimg.add(int(np.prod(a[3]) // 4))
        if k % 200 == 0:
            print(f"[{k}/{len(items)}] mismatches so far: {len(bad)}", flush=True)
    choice_sets = {tuple(it["choices"]) for it in items}
    opt_same = all(choice_token_ids(toks[Q4], list(c)) == choice_token_ids(toks[BF16], list(c))
                   for c in choice_sets)
    rep = dict(items=len(items), input_mismatches=len(bad), mismatch_ids=bad[:20],
               option_token_ids_identical=opt_same, choice_sets=len(choice_sets),
               image_tokens_after_merge=sorted(nimg))
    (OUT / "opcheck_inputs.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def swap():
    return subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()


def speed():
    pilot = [json.loads(l) for l in open(ROOT / "data/items/pilot4/items.jsonl")]
    plan = [(FULL, "missing"), (FULL, "side"), (FULL, "missing_v"),
            (BLANK, "probe"), (BLANK, "probe_opt"), (BLANK, "probe_hole")]
    items = [it for c, t in plan for it in [x for x in pilot if x["condition"] == c and x["task"] == t][:5]]
    swap0 = swap()
    t0 = time.time()
    model, processor = load(BF16)
    load_s = time.time() - t0
    config = model.config
    times = []
    for it in items:
        prompt = apply_chat_template(processor, config, it["prompt"], num_images=1,
                                     enable_thinking=False)
        t = time.time()
        for _ in stream_generate(model, processor, prompt, image=[str(ROOT / it["image"])],
                                 max_tokens=24, temperature=0.0):
            pass
        mx.eval(mx.array(0))
        times.append(time.time() - t)
        mx.clear_cache()
    rep = dict(model=BF16, items=len(items), load_s=round(load_s, 1),
               s_per_item_mean=round(float(np.mean(times)), 2),
               s_per_item_max=round(float(np.max(times)), 2),
               s_per_item_by_task={f"{c}/{t}": round(float(np.mean(times[5 * i:5 * i + 5])), 2)
                                   for i, (c, t) in enumerate(plan)},
               peak_mlx_memory_gb=round(mx.get_peak_memory() / 1e9, 2),
               gpu_working_set_limit_gb=round(mx.device_info()["max_recommended_working_set_size"] / 1e9, 2),
               swap_before=swap0, swap_after=swap())
    (OUT / "opcheck_speed.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def pressure():
    lvl = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                         capture_output=True, text=True).stdout.strip()
    free = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    free = [l for l in free.splitlines() if "free percentage" in l]
    return int(lvl), (int(free[0].split()[-1].rstrip("%")) if free else None)


def swap_used_gb():
    s = swap()  # "total = ...M  used = ...M  free = ...M"
    return float(s.split("used = ")[1].split("M")[0]) / 1024


def soak(tag=""):
    """Amended operational check 2 (plan change log 2026-11-02 15:00).
    tag: suffix for a repeat run, so earlier results are kept."""
    pilot = [json.loads(l) for l in open(ROOT / "data/items/pilot4/items.jsonl")]
    types = [(FULL, "missing"), (FULL, "side"), (FULL, "missing_rand"), (FULL, "missing_v"),
             (BLANK, "missing"), (BLANK, "probe"), (BLANK, "probe_opt"), (BLANK, "probe_hole")]
    pools = {k: [x for x in pilot if (x["condition"], x["task"]) == k] for k in types}
    items = [(k, pools[k][r]) for r in range(20) for k in types]   # 8 types x 20, cycled
    model, processor = load(BF16)
    config = model.config
    trace = []
    for n, (k, it) in enumerate(items):
        prompt = apply_chat_template(processor, config, it["prompt"], num_images=1,
                                     enable_thinking=False)
        t = time.time()
        for _ in stream_generate(model, processor, prompt, image=[str(ROOT / it["image"])],
                                 max_tokens=24, temperature=0.0):
            pass
        dt = time.time() - t
        mx.clear_cache()
        lvl, free = pressure()
        trace.append(dict(n=n + 1, type=f"{k[0]}/{k[1]}", s=round(dt, 3), swap_gb=round(swap_used_gb(), 3),
                          pressure=lvl, free_pct=free, peak_gb=round(mx.get_peak_memory() / 1e9, 2)))
        if n % 20 == 19:
            print(json.dumps(trace[-1]), flush=True)
    with open(OUT / f"opcheck_soak{tag}_trace.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in trace)
    s = np.array([r["s"] for r in trace])
    late = trace[80:]
    per_type = {ty: float(np.mean([r["s"] for r in trace if r["type"] == ty])) for ty in
                {r["type"] for r in trace}}
    # projected full run: subset counts x per-type means (probe_nbr at probe_hole speed)
    counts = {f"{FULL}/missing": 160, f"{FULL}/side": 160, f"{FULL}/missing_rand": 160,
              f"{FULL}/missing_v": 160, f"{BLANK}/missing": 160, f"{BLANK}/probe": 320,
              f"{BLANK}/probe_opt": 320, f"{BLANK}/probe_hole": 294 + 294}
    proj_h = sum(per_type[k] * v for k, v in counts.items()) / 3600
    swap_growth = trace[-1]["swap_gb"] - trace[79]["swap_gb"]
    warn_frac = float(np.mean([r["pressure"] >= 2 for r in late]))
    critical = any(r["pressure"] >= 4 for r in trace)
    block_ratio = float(s[120:].mean() / s[:40].mean())
    rep = dict(items=len(trace), peak_mlx_memory_gb=trace[-1]["peak_gb"],
               swap_gb_at_1=trace[0]["swap_gb"], swap_gb_at_80=trace[79]["swap_gb"],
               swap_gb_at_160=trace[-1]["swap_gb"], swap_growth_80_160_gb=round(swap_growth, 3),
               pressure_warning_frac_81_160=warn_frac, pressure_critical_any=critical,
               free_pct_min=min(r["free_pct"] for r in trace if r["free_pct"] is not None),
               block_means_s=[round(float(s[i:i + 40].mean()), 2) for i in range(0, 160, 40)],
               last_vs_first_block=round(block_ratio, 2), per_type_mean_s=per_type,
               projected_full_run_h=round(proj_h, 2),
               criteria=dict(a_swap_stable=swap_growth <= 0.5,
                             b_pressure_ok=(not critical) and warn_frac <= 0.25,
                             c_speed_ok=block_ratio <= 1.5 and proj_h < 8))
    rep["proceed"] = all(rep["criteria"].values())
    (OUT / f"opcheck_soak{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    {"inputs": inputs, "speed": speed, "soak": soak}[sys.argv[1]](*sys.argv[2:])
