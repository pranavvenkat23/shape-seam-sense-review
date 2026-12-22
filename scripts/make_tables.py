"""LaTeX table of the pre-registered contrasts (P1-P8) for every model.

Reads the per-model contrasts (outputs/main/analysis/<model>/contrasts.csv,
calibrated accuracy; the same files the text quotes) and
outputs/gemini/analysis/contrasts.csv (Gemini, text accuracy) and writes
paper/tables/contrasts.tex: one row per contrast, one column per model.
Also writes paper/tables/cal_vs_text.tex (key cells under both metrics, from
outputs/audit/cal_vs_text.csv and probe_nbr.csv; run scripts/audit_checks.py
first), and paper/tables/gpt55.tex (exploratory GPT-5.5 vs Gemini, from
outputs/openai/analysis/*.json; run scripts/analyze_gpt55.py first).

    python scripts/make_tables.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "outputs/main/analysis"
FILES = {"Qwen3-VL-4B-Instruct-4bit": A / "qwen3vl_4b/contrasts.csv",
         "Qwen3-VL-8B-Instruct-4bit": A / "qwen3vl_8b/contrasts.csv",
         "Qwen3.5-9B-4bit": A / "qwen35_9b/contrasts.csv",
         "gemma-4-12B-it-4bit": A / "gemma/contrasts.csv",
                  "gemini-3.8-flash": ROOT / "outputs/gemini/analysis/contrasts.csv"}
# after the 11-01 extension every P1-P4 cell has all 80 crops, so P3 is paired
FULL80 = ROOT / "outputs/gemini/analysis_full80/contrasts.csv"
if FULL80.exists():
    FILES["gemini-3.8-flash"] = FULL80
OUT = ROOT / "paper/tables/contrasts.tex"

MODELS = [("Qwen3-VL-4B-Instruct-4bit", "Qwen3-VL-4B"),
          ("Qwen3-VL-8B-Instruct-4bit", "Qwen3-VL-8B"),
          ("Qwen3.5-9B-4bit", "Qwen3.5-9B"),
          ("gemma-4-12B-it-4bit", "Gemma-4-12B"),
          ("gemini-3.8-flash", "Gemini (ref.)")]
# Gemini's P6/P8 rows pool items from different crop sets in the estimate
# column; on the paired items (80 full-cue holes on the original crops) the
# estimate is (n10 - n01) / 80.
GEMINI_PAIRED_N = 80


def label(c):
    m = re.match(r"(P\d) (.*?)(?: \[([^\]]*)\]|$)", c)
    pred, what, where = m.groups()
    where = where or ""
    names = {"seam>shape": "seam loss $-$ shape loss",
             "shape-only acc": "shape-only accuracy",
             "shape gain when eroded": "shape gain, eroded seams",
             "rotation cost": "rotation cost",
             "cal - text accuracy": "calibrated $-$ text acc.",
             "missing_rand > missing (full cue)": "\\task{missing-rand} $-$ \\task{missing}",
             "missing_v > missing (full cue)": "\\task{missing-v} $-$ \\task{missing}",
             "in-context probe_opt (shape-only image)": "option probe (shape only)",
             "in-context probe_hole (shape-only image)": "hole probe (shape only)"}
    task = where.split(",")[0]
    dom = where.split(",")[1] if "," in where else ""
    dom = {"oct": "OCT"}.get(dom, dom)
    if pred in ("P6", "P8"):
        where_txt = "full cue"
    elif pred == "P7":
        where_txt = "\\task{missing} image"
    else:
        where_txt = f"\\task{{{task}}}" + (f", {dom}" if dom else "")
    return pred, names.get(what, what), where_txt


def fmt(x, nd=2):
    if pd.isna(x):
        return "--"
    s = f"{x:.{nd}f}"
    if float(s) == 0:                    # no "-0.00" for small negatives
        s = s.lstrip("-")
    return s.replace("-", "$-$")


def fmt_p(p):
    if pd.isna(p):
        return "--"
    return "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def cell(r, key):
    est = r.est
    counts = re.search(r"\[(\d+) vs (\d+)\]$", r.contrast)
    if counts and key == "gemini-3.8-flash":
        n10, n01 = map(int, counts.groups())
        est = (n10 - n01) / GEMINI_PAIRED_N
    if not pd.isna(r.p_holm):
        return f"{fmt(est)} ({fmt_p(r.p_holm)})"
    if not pd.isna(r.lo):
        return f"{fmt(est)} [{fmt(r.lo)}, {fmt(r.hi)}]"
    return fmt(est)


def main():
    table = {}
    for key, _ in MODELS:
        df = pd.read_csv(FILES[key])
        if key == "gemini-3.8-flash" and not FULL80.exists():
            # P3 needs square-eroded, which was not extended: use the paired
            # original 40 crops (outputs/gemini/analysis_orig40) for P3 rows
            orig = pd.read_csv(ROOT / "outputs/gemini/analysis_orig40/contrasts.csv")
            p3 = df.contrast.str.startswith("P3")
            df = pd.concat([df[~p3], orig[orig.contrast.str.startswith("P3")]])
        for _, r in df[df.model == key].iterrows():
            table.setdefault(label(r.contrast), {})[key] = cell(r, key)
    # AAAI: tables 10 pt, 9 pt if necessary; long contrast labels wrap (left-aligned)
    cols = "lp{3.6cm}" + "c" * len(MODELS)
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\setlength{\tabcolsep}{3pt}",
             rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}", r"\toprule",
             " & ".join(["", "Contrast"] + [n for _, n in MODELS]) + r" \\",
             r"\midrule"]
    prev = None
    for (pred, what, where), cells in table.items():
        if prev is not None and pred != prev and pred in ("P5", "P6"):
            lines.append(r"\midrule")
        name = pred if pred != prev else ""
        prev = pred
        lines.append(" & ".join([name, rf"\raggedright {what}, {where}"]
                                + [cells.get(k, "--") for k, _ in MODELS]) + r" \tabularnewline")
    gem_note = (r"Gemini: text accuracy under its own protocol on 80 crops (P6--P8: 40 crops; P6 "
                r"and P8 use 80 paired items), not comparable to the local columns.}" if FULL80.exists() else
                r"Gemini: text accuracy under its own protocol on 40--80 crops, not "
                r"comparable to the local columns; P3 on the 40 original (paired) crops, "
                r"P6/P8 on their 80 paired items.}")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{All pre-registered contrasts. Tested contrasts: estimate "
              r"($p_\text{Holm}$; exact one-sided McNemar for P6 and P8, one-sided "
              r"cluster bootstrap otherwise, Holm within model). Threshold criteria "
              r"(P2, P3, P7): estimate [95\% cluster-bootstrap CI over crops]. Local "
              r"models: calibrated accuracy under the format rule; all four fail the full-cue "
              r"check, so their P1--P5 rows are reported without interpretation. " + gem_note,
              r"\label{tab:contrasts}", r"\end{table*}"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(table)} rows)")


KEY_CELLS = [("missing", "interlock-intact-upright", "\\task{missing}, full cue"),
             ("missing", "blank-interlock", "\\task{missing}, shape only"),
             ("missing_rand", "interlock-intact-upright", "\\task{missing-rand}, full cue"),
             ("missing_v", "interlock-intact-upright", "\\task{missing-v}, full cue"),
             ("side", "interlock-intact-upright", "\\task{side}, full cue"),
             ("probe", "blank-interlock", "\\task{probe} (isolated), shape only"),
             ("probe_opt", "blank-interlock", "\\task{probe-opt}, shape only"),
             ("probe_hole", "blank-interlock", "\\task{probe-hole}, shape only"),
             ("probe_nbr", "blank-interlock", "\\task{probe-nbr} (control), shape only")]


def cal_vs_text():
    audit = ROOT / "outputs/audit"
    d = pd.read_csv(audit / "cal_vs_text.csv")
    if (audit / "probe_nbr.csv").exists():
        n = pd.read_csv(audit / "probe_nbr.csv")
        n = n.pivot_table(index=["model", "condition"], columns="metric", values="probe_nbr").reset_index()
        d = pd.concat([d, n.assign(task="probe_nbr")], ignore_index=True)
    local = MODELS[:4]
    lines = [r"\begin{table*}[!t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}l" + "c" * len(local) + "@{}}", r"\toprule",
             " & ".join(["Cell"] + [n.replace("Qwen3-VL-", "Q3VL-").replace("Qwen3.5-", "Q3.5-")
                                    .replace("Gemma-4-12B", "Gemma") for _, n in local]) + r" \\",
             r"\midrule"]
    for task, cond, name in KEY_CELLS:
        cells = []
        for key, _ in local:
            r = d[(d.model == key) & (d.task == task) & (d.condition == cond)]
            cells.append("--" if r.empty else f"{r.acc_cal.iloc[0]:.2f} / {r.acc_text.iloc[0]:.2f}")
        lines.append(" & ".join([name] + cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Calibrated / raw-text accuracy for key cells of the local models "
              r"(chance 0.25 for \task{missing} and \task{side}, 0.50 for probes). "
              r"Every claim in the text holds under both metrics unless stated.}",
              r"\label{tab:caltext}", r"\end{table*}"]
    out = OUT.parent / "cal_vs_text.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


def gpt55_table():
    """Exploratory GPT-5.5 evaluation beside Gemini (same frozen script)."""
    import json
    src = ROOT / "outputs/openai/analysis"
    if not (src / "gpt-5.5.json").exists():
        return
    g, m = (json.loads((src / f).read_text()) for f in ("gpt-5.5.json", "gemini-3.8-flash.json"))
    conds = [("interlock-intact-upright", "Full cue"), ("blank-interlock", "Shape only (blank)"),
             ("square-intact-upright", "No shape"), ("square-eroded-upright", "No shape, eroded")]
    names = ["Shape removed (full $-$ no shape)", "Content removed (full $-$ blank)",
             "Seams (no shape $-$ no shape, eroded)", "Shape vs content (blank $-$ no shape)"]

    def ci(v, a="acc"):
        return f"{fmt(v[a])} [{fmt(v['lo'])}, {fmt(v['hi'])}]"
    lines = [r"\begin{table*}[!t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}lll@{}}", r"\toprule", r"\task{missing} & GPT-5.5 & Gemini \\",
             r"\midrule", r"\multicolumn{3}{@{}l}{\emph{Accuracy} ($n=160$ each)} \\"]
    for c, n in conds:
        lines.append(f"{n} & {ci(g['cells'][c])} & {ci(m['cells'][c])} \\\\")
    lines.append(r"\multicolumn{3}{@{}l}{\emph{Contrasts} (estimate [95\% CI] ($p_\text{Holm}$); bold: effect)} \\")
    for n, a, b in zip(names, g["contrasts"], m["contrasts"]):
        lines.append(f"\\multicolumn{{3}}{{@{{}}l}}{{{n}}} \\\\")
        lines.append(" & ".join(["", *((r"\textbf{%s}" if x["verdict"] == "effect" else "%s")
                                       % f"{ci(x, 'est')} ({fmt_p(x['p_holm'])})" for x in (a, b))]) + r" \\")
    lines += [r"\midrule", r"\multicolumn{3}{@{}l}{\emph{GPT-5.5 by domain} (natural / histology / OCT / fluor.; $n=40$)} \\"]
    for c, n in conds:
        d = g["by_domain"][c]
        lines.append(f"{n} & \\multicolumn{{2}}{{l}}{{{' / '.join(fmt(d[k][0]) for k in ('natural', 'histology', 'oct', 'fluorescence'))}}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Exploratory GPT-5.5 evaluation beside Gemini, both computed by the frozen script "
              r"(text accuracy; crop-cluster bootstrap CIs; exact McNemar, Holm over the four contrasts). "
              r"Bold: CI excludes 0 and $p_\text{Holm}<0.05$; otherwise inconclusive by the frozen "
              r"script's rule (see text for ``no cost''). "
              r"Gemini CIs can differ by 0.01 from the main text owing to bootstrap resampling.}",
              r"\label{tab:gpt55}", r"\end{table*}"]
    out = OUT.parent / "gpt55.tex"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
    cal_vs_text()
    gpt55_table()
