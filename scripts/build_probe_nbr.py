"""Build the neighbour-side probe control (exploratory, added 2026-11-01 after
all results were known; PREREG change log 11-01 ~08:30).

For every probe_hole item in the shape-only (blank-interlock) and full-cue
(interlock-intact-upright) conditions, ask about the same edge of the same
image with the option-probe wording: the neighbouring piece is named by its
position relative to the empty space and asked about by its own side (the one
facing the gap), "tab or blank". knob -> tab, notch -> blank.

    python scripts/build_probe_nbr.py [--out data/items/audit_probe_nbr/items.jsonl]

Run scripts/run_audit_probe.sh afterwards (all four local models, P0).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("blank-interlock", "interlock-intact-upright")
POSITION = {"left": "to the left of", "right": "to the right of",
            "top": "directly above", "bottom": "directly below"}
OPPOSITE = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
ANSWER = {"knob": "tab", "notch": "blank"}
PROMPT = ("The top of the image shows part of a jigsaw puzzle with one piece missing "
          "(the empty space in the middle). Look at the piece {pos} the empty space. "
          "Does its {side} side, the side facing the empty space, have a tab (a knob that "
          "sticks out) or a blank (a hole cut into the piece)? Answer with one word: tab or blank.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(ROOT / "data/items/main/items.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data/items/audit_probe_nbr/items.jsonl"))
    a = ap.parse_args()
    out = []
    for line in open(a.items):
        r = json.loads(line)
        if r["task"] != "probe_hole" or r["condition"] not in CONDITIONS:
            continue
        sd = r["probe_side"]
        n = {k: r[k] for k in r if k not in ("id", "task", "image", "prompt", "choices",
                                             "answer", "content_solver", "probe_side")}
        n.update(id=r["id"].replace("|probe_hole", "|probe_nbr"), task="probe_nbr", image=r["image"],
                 prompt=PROMPT.format(pos=POSITION[sd], side=OPPOSITE[sd]), choices=["tab", "blank"],
                 answer=ANSWER[r["answer"]], content_solver=None, probe_side=sd, source_probe=r["id"])
        out.append(n)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for n in out:
            f.write(json.dumps(n) + "\n")
    print(f"wrote {a.out} ({len(out)} items)")


if __name__ == "__main__":
    main()
