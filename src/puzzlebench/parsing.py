"""Answer parsing shared by the local (MLX) and API runners and the analysis."""

import re


def parse_answer(text, task, choices):
    t = text.strip()
    if task == "grid":
        nums = re.findall(r"[1-4]", t)
        return ",".join(nums[:4]) if len(nums) >= 4 else None
    if task in ("missing", "missing_rand", "side_v", "missing_v"):
        m = re.search(r"\b([ABCD])\b", t)
        return m.group(1) if m else None
    if task in ("probe", "probe_opt", "probe_nbr"):  # probe_nbr added 11-01 (audit control)
        m = re.search(r"\b(tab|blank)\b", t.lower())
        return m.group(1) if m else None
    if task == "probe_hole":
        m = re.search(r"\b(knob|notch)\b", t.lower())
        return m.group(1) if m else None
    m = re.search(r"\b(top|right|bottom|left)\b", t.lower())
    return m.group(1) if m else None


def parse_final(text, task, choices):
    """Final answer from a reply that may reason first (API models). Order:
    a short reply is parsed as is; otherwise the last bolded option, then the
    last "answer/piece/panel/side is X" phrase, then the last standalone option
    in the final line."""
    t = text.strip()
    if len(t) <= 12:
        return parse_answer(t, task, choices)
    if task == "grid":  # last "a,b,c,d" in the reply (added 10-31, before any API grid output)
        m = re.findall(r"([1-4])\s*,\s*([1-4])\s*,\s*([1-4])\s*,\s*([1-4])", t)
        return ",".join(m[-1]) if m else None
    letters = task in ("missing", "missing_rand", "side_v", "missing_v")
    # letters must be upper case (so the article "a" never matches); words any case
    alt = "|".join(re.escape(c) for c in choices) if letters else \
        "(?i:" + "|".join(re.escape(c) for c in choices) + ")"
    norm = (lambda s: s) if letters else str.lower
    for pat in (rf"\*\*\s*(?i:piece\s+|panel\s+)?({alt})\s*\*\*",
                rf"(?i:answer|piece|panel|side|option)\s+(?i:is|:)\s*\**\s*({alt})\b"):
        m = re.findall(pat, t)
        if m:
            return norm(m[-1])
    m = re.findall(rf"\b({alt})\b", t.splitlines()[-1])
    return norm(m[-1]) if m else None
