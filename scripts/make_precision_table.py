"""Write paper/tables/precision.tex from the frozen precision-check outputs
(outputs/precision/analysis/{cells,paired}.csv, scripts/analyze_precision.py).
Exploratory; calibrated accuracy, with the raw-text verdict alongside.

    python scripts/make_precision_table.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "outputs/precision/analysis"
OUT = ROOT / "paper/tables/precision.tex"
ROWS = [("interlock-intact-upright", "missing", "Full cue", "missing"),
        ("interlock-intact-upright", "side", "Full cue", "side"),
        ("interlock-intact-upright", "missing_rand", "Full cue", "missing-rand"),
        ("interlock-intact-upright", "missing_v", "Full cue", "missing-v"),
        ("blank-interlock", "missing", "Shape only", "missing"),
        ("blank-interlock", "probe", "Shape only", "probe"),
        ("blank-interlock", "probe_opt", "Shape only", "probe-opt"),
        ("blank-interlock", "probe_hole", "Shape only", "probe-hole"),
        ("blank-interlock", "probe_nbr", "Shape only", "probe-nbr")]
SHORT = {"equivalent within +-0.10": "equiv.", "difference": "\\textbf{diff.}",
         "difference, smaller than 0.10": "\\textbf{diff.}$<$0.10", "inconclusive": "inconcl."}


def f(x):
    x = float(x)
    return f"{x:.2f}".replace("-", "$-$")


def main():
    cells = {(r["precision"], r["condition"], r["task"], r["metric"]): r
             for r in csv.DictReader(open(A / "cells.csv"))}
    paired = {(r["condition"], r["task"], r["metric"]): r
              for r in csv.DictReader(open(A / "paired.csv"))}
    lines = [r"\begin{table}[!h]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
             r"Cue & Task ($n$) & 4-bit & bf16 & bf16 $-$ 4-bit & Text \\", r"\midrule"]
    for cond, task, cue, name in ROWS:
        q4, bf = cells[("4bit", cond, task, "acc_cal")], cells[("bf16", cond, task, "acc_cal")]
        p, pt = paired[(cond, task, "acc_cal")], paired[(cond, task, "acc_text")]
        lines.append(f"{cue} & \\task{{{name}}} ({p['n']}) & {f(q4['acc'])} & {f(bf['acc'])} & "
                     f"{f(p['est'])} [{f(p['lo'])}, {f(p['hi'])}] {SHORT[p['verdict']]} & "
                     f"{SHORT[pt['verdict']]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Exploratory precision check for Qwen3-VL-4B (same items, prompts and "
              r"inputs; calibrated accuracy). Paired difference with 95\% crop-cluster bootstrap CI; "
              r"verdicts by the frozen rule on unrounded bounds: equiv.\ = CI within $\pm0.10$, bounds included (full-cue \task{missing} ends exactly at the margin); diff.\ = CI excludes 0 and "
              r"$p_\text{Holm}<0.05$ (crop-level sign-flip test, Holm over the nine cells); inconcl.\ = "
              r"neither. Text: verdict on raw-text accuracy.}",
              r"\label{tab:precision}", r"\end{table}"]
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
