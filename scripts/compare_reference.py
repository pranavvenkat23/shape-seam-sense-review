"""Compare regenerated outputs with the copies in reference/ (the outputs
behind the paper). CSV and JSON numbers must agree to 1e-9; text files
(LaTeX tables, audit report) must be identical. Exit code 1 on any mismatch.

    python scripts/compare_reference.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"
PAIRS = [(f"outputs/main/analysis/{d}/{f}", f"analysis/{d}/{f}")
         for d in ("qwen3vl_4b", "qwen3vl_8b", "qwen35_9b", "gemma", "all")
         for f in ("cells.csv", "contrasts.csv")]
PAIRS += [(f"outputs/main/analysis/{d}/{f}", f"analysis/{d}/{f}")
          for d in ("qwen3vl_4b", "qwen3vl_8b", "qwen35_9b_expl_v2", "gemma")
          for f in ("exploratory.csv", "domains.csv")]
PAIRS += [(f"outputs/gemini/analysis_full80/{f}", f"gemini/analysis_full80/{f}")
          for f in ("cells.csv", "contrasts.csv", "exploratory.csv", "domains.csv")]
PAIRS += [(f"outputs/gemini/analysis_orig40/{f}", f"gemini/analysis_orig40/{f}")
          for f in ("cells.csv", "contrasts.csv")]
PAIRS += [(f"outputs/audit/probe_nbr_analysis/{f}", f"audit/probe_nbr_analysis/{f}")
          for f in ("cells.csv", "contrasts.csv")]
PAIRS += [("outputs/openai/analysis/gpt-5.5.json", "openai/gpt-5.5.json"),
          ("outputs/openai/analysis/gemini-3.8-flash.json", "openai/gemini-3.8-flash.json"),
          ("outputs/main/P2_assignment.json", "P2_assignment.json"),
          ("outputs/audit/independent/report.txt", "audit/independent/report.txt")]
PAIRS += [(f"outputs/audit/{f}", f"audit/{f}")
          for f in ("p1p4_mcnemar.csv", "side_uniqueness_sensitivity.csv", "side_uniqueness_oracle.csv",
                    "pf_probe_check.csv")]
PAIRS += [(f"outputs/precision/analysis/{f}", f"precision/{f}") for f in ("cells.csv", "paired.csv", "summary.json")]
PAIRS += [(f"paper/tables/{f}", f"paper_tables/{f}")
          for f in ("contrasts.tex", "cal_vs_text.tex", "gpt55.tex", "precision.tex")]


def same_json(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_json(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_json(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return bool(np.isclose(a, b, rtol=0, atol=1e-9, equal_nan=True))
    return a == b


def same_csv(p, q):
    a, b = pd.read_csv(p), pd.read_csv(q)
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return False
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            if not np.allclose(a[c], b[c], rtol=0, atol=1e-9, equal_nan=True):
                return False
        elif not a[c].astype(str).equals(b[c].astype(str)):
            return False
    return True


bad = 0
for new, ref in PAIRS:
    p, q = ROOT / new, REF / ref
    if p.suffix == ".csv":
        ok = same_csv(p, q)
    elif p.suffix == ".json":
        ok = same_json(json.loads(p.read_text()), json.loads(q.read_text()))
    else:
        ok = p.read_text() == q.read_text()
    bad += not ok
    print(("same     " if ok else "DIFFERENT"), new)
print(f"{len(PAIRS) - bad}/{len(PAIRS)} outputs match reference/")
sys.exit(1 if bad else 0)
