"""Main confirmatory run under protocol P2.

Reads the per-model x task protocol assignment (P0 = no prefill, P1 = "Answer:"
prefill; decided from format validation only, see PREREG 2026-10-31) and runs
each model sequentially, one local model at a time. Resumable: run_mlx skips
item ids already in the output file.

Verify tasks (side_v, missing_v) run only in VERIFY_CONDS, to save compute.

Usage: python scripts/run_main.py --assignment outputs/main/P2_assignment.json
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["Qwen3.5-9B-4bit", "gemma-4-12B-it-4bit", "Qwen3-VL-8B-Instruct-4bit",
          "Qwen3-VL-4B-Instruct-4bit"]
VERIFY = {"side_v", "missing_v"}
VERIFY_CONDS = "interlock-intact-upright,square-intact-upright,interlock-eroded-upright,blank-interlock"
PREFILL = {"P0": "", "P1": "Answer:"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assignment", default="outputs/main/P2_assignment.json")
    ap.add_argument("--items", default="data/items/main/items.jsonl")
    ap.add_argument("--out", default="outputs/main/P2")
    ap.add_argument("--models", default=",".join(MODELS))
    args = ap.parse_args()
    assign = json.load(open(ROOT / args.assignment))
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for m in args.models.split(","):
        tasks = assign[m]          # {task: "P0" | "P1" | "exclude"}
        # cheap tasks first, so partial results are usable if time runs short
        for verify in (False, True):
            for proto in ("P0", "P1"):
                ts = [t for t, p in tasks.items() if p == proto and (t in VERIFY) == verify]
                if not ts:
                    continue
                cmd = [str(ROOT / ".venv/bin/python"), "-m", "puzzlebench.run_mlx",
                       "--model", f"mlx-community/{m}", "--items", args.items,
                       "--out", str(out / f"{m}.jsonl"), "--tasks", ",".join(ts),
                       "--prefill", PREFILL[proto], "--protocol", proto]
                if verify:
                    cmd += ["--conditions", VERIFY_CONDS]
                with open(out / f"{m}.log", "a") as log:
                    log.write(f"\n### {proto} {ts}\n")
                    log.flush()
                    subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": "src"},
                                   stdout=log, stderr=subprocess.STDOUT, check=False)


if __name__ == "__main__":
    main()
