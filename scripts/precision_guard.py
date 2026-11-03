"""Run scripts/run_precision.sh under the watchdog fixed in the precision-check
plan (prereg/EXPLORATORY_PRECISION.md, change log 2026-11-02 15:00).

Every 30 s: memory-pressure level, free %, swap used -> outputs/precision/
guard.jsonl. Stops the run (resumable) if pressure is critical in 3
consecutive samples, warning-or-worse in 20 consecutive samples, or if in 2
consecutive 10-min windows the elapsed time exceeds 2x the time expected from
the soak check's per-task means for the items completed. Never changes
precision. Prints one final line: COMPLETED or STOPPED: <reason>.

    caffeinate -is .venv/bin/python scripts/precision_guard.py
"""
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/precision"
FILES = [OUT / "Qwen3-VL-4B-Instruct-bf16.jsonl", OUT / "probe_nbr_Qwen3-VL-4B-Instruct-bf16.jsonl"]
SAMPLE_S, WINDOW_S = 30, 600


def sysctl(k):
    return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True).stdout.strip()


def sample():
    free = [l for l in subprocess.run(["memory_pressure"], capture_output=True, text=True)
            .stdout.splitlines() if "free percentage" in l]
    sw = sysctl("vm.swapusage")
    return dict(t=round(time.time()), pressure=int(sysctl("kern.memorystatus_vm_pressure_level")),
                free_pct=int(free[0].split()[-1].rstrip("%")) if free else None,
                swap_gb=round(float(sw.split("used = ")[1].split("M")[0]) / 1024, 3))


def done_ids():
    ids = []
    for f in FILES:
        if f.exists():
            ids += [json.loads(l)["id"] for l in open(f) if l.strip()]
    return ids


def expected_s(iid, per_type):
    _, _, task, cond = iid.split("|")
    t = task.rstrip("0123456789")
    for suffix in ("knob", "notch", "tab", "blank"):
        t = t.removesuffix(suffix).rstrip("0123456789")
    t = {"probe_nbr": "probe_hole"}.get(t, t)
    return per_type[f"{cond}/{t}"]


def main():
    # per-task baseline from the soak check that cleared the run (latest repeat)
    soak = OUT / "opcheck_soak2.json" if (OUT / "opcheck_soak2.json").exists() else OUT / "opcheck_soak.json"
    assert json.load(open(soak))["proceed"], f"{soak.name} did not clear the run"
    per_type = json.load(open(soak))["per_type_mean_s"]
    log = open(OUT / "run.log", "a")
    proc = subprocess.Popen(["sh", str(ROOT / "scripts/run_precision.sh")], cwd=ROOT,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    guard = open(OUT / "guard.jsonl", "a")
    crit = warn = slow = 0
    seen = set(done_ids())
    w_start, w_exp = time.time(), 0.0
    reason = None
    while proc.poll() is None:
        time.sleep(SAMPLE_S)
        s = sample()
        new = [i for i in done_ids() if i not in seen]
        seen.update(new)
        w_exp += sum(expected_s(i, per_type) for i in new)
        s["items_done"] = len(seen)
        crit = crit + 1 if s["pressure"] >= 4 else 0
        warn = warn + 1 if s["pressure"] >= 2 else 0
        if time.time() - w_start >= WINDOW_S:
            ratio = (time.time() - w_start) / w_exp if w_exp else float("inf")
            s["window_ratio"] = round(ratio, 2)
            slow = slow + 1 if ratio > 2 else 0
            w_start, w_exp = time.time(), 0.0
        guard.write(json.dumps(s) + "\n")
        guard.flush()
        if crit >= 3:
            reason = "memory pressure critical in 3 consecutive samples"
        elif warn >= 20:
            reason = "memory pressure warning or worse for 10 min"
        elif slow >= 2:
            reason = "elapsed > 2x expected in 2 consecutive 10-min windows"
        if reason:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait()
            break
    final = f"STOPPED: {reason}" if reason else (
        "COMPLETED" if proc.returncode == 0 else f"STOPPED: run exited with code {proc.returncode}")
    guard.write(json.dumps(dict(t=round(time.time()), final=final, items_done=len(set(done_ids())))) + "\n")
    print(final, flush=True)


if __name__ == "__main__":
    main()
