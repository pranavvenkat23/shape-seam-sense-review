# Exploratory check: does 4-bit quantisation explain the open-model results?

**Status.** Exploratory, planned on 2026-11-02 after all pre-registered
results and the GPT-5.5 evaluation were known; not part of
prereg/PREREG.md and labelled exploratory in the paper. **Frozen
2026-11-02 14:10 EST**, before any output of the
full-precision model on any item existed. The analysis code
(scripts/analyze_precision.py) and operational checks
(scripts/precision_opcheck.py) were written before the freeze; the analysis
was dry-run only on the existing 4-bit records (it reproduces the paper's
4-bit cells, e.g. P8 72 vs 12). Changes after this point are appended to the
change log; nothing above it is edited.

## Question
The four open models were run as 4-bit MLX conversions. On the items behind
the paper's open-model statements, does Qwen3-VL-4B at its released
precision (bf16) perform differently from its 4-bit conversion? Only the
precision of the language-model weights changes.

## Checkpoints (verified 2026-11-02 from Hugging Face metadata and the cached
4-bit files)
- Full precision: `Qwen/Qwen3-VL-4B-Instruct`, revision
  `ebb281ec70b05090aa6165b016eac8ec08e71b17` (bf16, 2 shards, 8.88 GB).
  Weights uploaded in commit d51ae92 (2025-10-11); later commits change only
  README/metadata. Loaded by repo id with `HF_HUB_OFFLINE=1` after download,
  so the cached revision above is used and records carry the repo id.
- Existing run: `mlx-community/Qwen3-VL-4B-Instruct-4bit`, revision
  `2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b`, converted 2025-10-15 21:43 UTC
  (after the last upstream commit) with mlx-vlm 0.3.4 from
  Qwen/Qwen3-VL-4B-Instruct. Affine 4-bit, group size 64, on the 253
  language-model linear/embedding tensors; vision encoder and norms bf16.
  Records outputs/main/P2/Qwen3-VL-4B-Instruct-4bit.jsonl and
  outputs/audit/probe_nbr/Qwen3-VL-4B-Instruct-4bit.jsonl are not re-run or
  modified.
- Same between the two (checked from files): image preprocessor settings,
  chat template text, generation config, vocab, model config apart from the
  quantisation entry. tokenizer.json and merges.txt differ by file hash
  (re-serialised at conversion); identity is tested in operational check 1.
- Why this model: NP (no prefill) for every task, so no elicitation choice
  differs; above-chance signal in the most cells (full-cue missing,
  shape-only missing, P6, P8).

## Run settings (matched)
Runner `puzzlebench.run_mlx` (as for the 4-bit run), mlx-vlm 0.7.11 /
mlx 0.32.4, `--protocol P0`, no prefill, greedy, 24 new tokens, option
first-token log-probabilities. Same item files, image PNGs and prompts.
Outputs: outputs/precision/Qwen3-VL-4B-Instruct-bf16.jsonl and
outputs/precision/probe_nbr_Qwen3-VL-4B-Instruct-bf16.jsonl (new directory).
Run under `caffeinate -is`, one local model at a time. Unavoidable
differences: weight precision (the point of the check) and therefore the
matmul kernels (quantised vs bf16).

## Operational checks (before any confirmatory item; never look at accuracy)
1. Inputs (all 2,028 items): through the exact code path stream_generate
   uses, the two checkpoints give identical rendered prompts, input token
   ids, image-grid sizes and pixel tensors, and identical first-token ids for
   every option string. Any mismatch: stop and report.
2. Resources: the bf16 model answers 30 PILOT items (data/items/pilot4,
   crops disjoint from the confirmatory set; answers neither saved nor
   scored). Logged: load time, s/item by task, peak MLX memory, swap before
   and after.
Memory (~10-10.5 GB) and speed (3-5 s/item, 2-3 h) are estimates. Proceed
only if peak memory stays below the GPU working-set limit (12.7 GB), swap
does not grow by more than 1 GB, and the projected run time is under 8 h.
Otherwise stop before changing anything. There is
no automatic switch to another precision (e.g. 8-bit); any such change is
a separate decision and is logged below.

## Items (fixed subset, 2,028 items; ids in outputs/precision/subset_ids.txt)
- Full cue (interlock-intact-upright): missing 160, side 160 (full-cue
  check), missing_rand 160 (P6), missing_v 160 (P8).
- Shape only (blank-interlock): missing 160, probe 320, probe_opt 320,
  probe_hole 294, probe_nbr 294.
Each is a complete calibration cell, so calibration is computed exactly as
in the main analysis. Order: full-cue missing and side first.

## Analysis (scripts/analyze_precision.py; exploratory)
Inference is at the source-image level: each of the 80 crops comes from a
distinct source image and contributes 2-8 items per cell.
- Per cell and precision: calibrated (primary) and raw-text accuracy with
  95% crop-cluster bootstrap CIs (10,000 resamples).
- bf16 full-cue gate: one-sided binomial p < 0.01 vs chance on missing or
  side (as pre-registered for every model).
- Paired precision comparison per cell: bf16 minus 4-bit on the same items;
  crop-cluster bootstrap CI; two-sided crop-level sign-flip permutation
  p (10,000); Holm across the 9 cells (separately per metric). Item-level
  discordant counts and agreement of calibrated choices are descriptive.
- For bf16 (descriptive): P6, P8 and the probe gradient (probe - probe_opt,
  probe_opt - probe_hole, probe_opt - probe_nbr).

## Verdict rules per cell (frozen)
- **Equivalent within +-0.10:** the 95% CI of bf16 minus 4-bit lies inside
  [-0.10, +0.10].
- **Difference:** the CI excludes 0 and p_Holm < .05 (a difference whose CI
  also lies inside the margin is reported as "difference, smaller than
  0.10").
- **Inconclusive:** anything else. Inconclusive cells are never described as
  unchanged or equivalent.

Why +-0.10, and its limits. Our open-model statements are about size: cells
at or near chance (e.g. hole probes 0.49-0.61 against 0.50), gaps of
0.12-0.31 between probes, and P8 and P6 effects of 0.37 and 0.13 for this
model. A shift smaller than 0.10 would not turn "near chance" into a clear
success or erase these gaps, so +-0.10 is the smallest margin that is
relevant to those statements; it is also the margin of the frozen GPT-5.5
rule. It is not informative for the borderline full-cue check (4-bit
missing 0.33, p = 0.020), where a shift of 0.02-0.03 could cross the
threshold; that is why the bf16 gate is reported on its own. Expected
precision: if the two precisions disagree on a fraction q of items, the
paired CI half-width is about 1.96 * sqrt(q / n) before clustering (q = 0.3:
about 0.085 for n = 160, 0.06 for n = 320), so equivalence at +-0.10 is
reachable only when the estimate is close to 0, and 160-item cells may well
be inconclusive.

## Gate versus precision effect
Passing the full-cue gate at bf16 describes bf16 only. It is not evidence
that precision changed performance; that requires a "difference" verdict in
the paired comparison. Example: bf16 at 0.35 passing the gate with a paired
CI including 0 is reported as "bf16 passes the gate; the paired comparison
does not show that precision changed accuracy".

## How outcomes change the paper (one or two sentences, limitations kept)
- All cells equivalent and bf16 fails the gate: for Qwen3-VL-4B, bf16 is
  equivalent within +-0.10 on these 2,028 items; other models not tested.
- Any difference: report those cells; state that the affected open-model
  statements hold for the 4-bit model and may not hold at full precision,
  and soften the abstract, introduction and conclusion accordingly.
- bf16 passes the gate: say so; "none of four open models passes" is
  qualified to "at 4-bit"; bf16 cue contrasts are not interpreted (not
  pre-registered for it).
- Inconclusive cells: give the estimates and say the check cannot tell.
- The 4-bit limitation stays in every case; pre-registered analyses,
  thresholds and existing outputs are unchanged.

## Cost
$0 (local); one 8.88 GB download from Hugging Face (approved
2026-11-02).

## Change log
- 2026-11-02 14:10 EST: frozen (replaces the unfrozen draft of the same day:
  operational checks before any confirmatory item, no automatic 8-bit
  fallback, margin-based verdict wording, source-level permutation test
  instead of item-level McNemar, gate separated from precision effects).
- 2026-11-02 ~14:20 EST: operational checks run (outputs/precision/
  opcheck_inputs.json, opcheck_speed.json). Check 1 passed: 2,028/2,028
  items with identical prompts, token ids, image grids and pixel tensors;
  option first-token ids identical. Check 2: peak MLX memory 9.88 GB (limit
  12.7), 2.35 s/item on 30 pilot items (projected ~1.5 h), but swap grew from
  0.28 GB to 5.25 GB, above the 1 GB criterion. Per the plan, stopped
  before any confirmatory item; no confirmatory bf16
  output exists. (Resident memory of other apps afterwards ~1 GB, i.e. macOS
  paged out idle app memory; speed was not degraded.)
- 2026-11-02 15:00 EST, amendment to operational check 2 only (decided
  after the swap result; the scientific plan above -- items,
  analysis, verdict rules, reporting -- is unchanged, and no confirmatory
  bf16 output exists). The +1 GB swap criterion is replaced by a longer
  pilot-only soak check and a watchdog on the full run. Criteria fixed before
  the soak check:
  - Soak: 160 PILOT items (data/items/pilot4), the subset's task types
    cycled so every 40-item block has the same mix (probe_hole stands in for
    probe_nbr, which has no pilot items); answers neither saved nor scored.
    Per item: seconds, swap used, kern.memorystatus_vm_pressure_level
    (1 normal, 2 warning, 4 critical), memory_pressure free %.
  - Proceed only if all hold: (a) swap stabilises: swap used grows by at
    most 0.5 GB between item 80 and item 160; (b) pressure never critical,
    and warning in at most 25% of samples over items 81-160; (c) sustained
    speed: the last 40-item block averages at most 1.5x the first block, and
    the projected full run is under 8 h. Otherwise stop and report.
  - Full-run watchdog (samples every 30 s; stops the run, which is
    resumable, and reports; restarting is a separate decision): stop if
    pressure is critical in 3 consecutive samples or warning-or-worse in 20
    consecutive samples (10 min); or if in 2 consecutive 10-min windows the
    elapsed time exceeds 2x the time expected from the soak's per-task
    means for the items completed. Swap, pressure and speed are logged
    throughout. No automatic change of precision.
- 2026-11-02 ~15:20 EST: soak check (outputs/precision/opcheck_soak.json,
  opcheck_soak_trace.jsonl): (a) swap growth items 80-160 +0.39 GB (pass);
  (b) pressure never critical, but warning in 31% of samples over items
  81-160 (criterion 25%: fail; per 40-item block 23, 14, 15, 10 warnings;
  longest warning run 7 items; free memory 16-20% throughout); (c) block
  means 2.89, 2.96, 2.81, 2.60 s, last/first 0.90, projected 1.56 h (pass).
  Not proceeding. No confirmatory bf16 output exists.
- 2026-11-02 ~15:45 EST: after other apps were closed, the soak check was repeated with the same criteria
  (outputs/precision/opcheck_soak2.json, _trace.jsonl; run 1 kept): swap
  growth -0.06 GB, no pressure warnings (0%), block means 2.89-2.97 s
  (ratio 1.03), projected 1.64 h. All criteria met; full run started under
  scripts/precision_guard.py (baseline speeds from soak 2).
- 2026-11-02 ~17:30 EST: full run COMPLETED under the watchdog (2,028/2,028
  items, ids identical to subset_ids.txt, no errors in run.log; 1.7 h).
  Watchdog: 195 samples, pressure warning in 4 (never critical, never 2 in a
  row), swap 1.75-3.56 GB, 10-min speed ratios 0.89-1.03 except one window
  at 2.94 (single window, not 2 consecutive; no stop). Analysis run once
  with the frozen script (outputs/precision/analysis/{cells,paired,summary}).
  Results, by the frozen rules:
  - Gate (bf16 only): calibrated full-cue missing 0.356 [0.275, 0.438],
    p = 0.0018 -> bf16 passes; raw text 0.25 (p = 0.53), side 0.27 / 0.25
    (n.s.). Paired missing: +0.03 [-0.04, +0.10] calibrated (upper bound
    exactly at the margin; equivalent under the frozen <= rule), -0.04
    [-0.10, +0.02] text: the paired comparison does not show that precision
    changed full-cue missing accuracy.
  - Difference: full-cue missing_v, calibrated 0.700 -> 0.475, -0.225
    [-0.30, -0.16], p_Holm < .001 (1 vs 37 items); text -0.09 [-0.14,
    -0.03], p_Holm = .046. Shape-only probe, text only: 0.71 -> 0.62, -0.09
    [-0.13, -0.06], p_Holm < .001 (calibrated +0.03, equivalent).
  - Inconclusive: full-cue missing_rand, text -0.075 [-0.14, -0.01],
    p_Holm = .20 (calibrated -0.02, equivalent).
  - Equivalent within +-0.10 (both metrics): full-cue side; shape-only
    missing, probe_opt, probe_hole, probe_nbr; probe (calibrated);
    missing_rand (calibrated); full-cue missing (as above).
  - bf16 descriptive: P8 0.12 [0.01, 0.23], p = .052 (4-bit 0.375);
    P6 0.08 [-0.01, 0.17], p = .10 (4-bit 0.13); probe gradient probe -
    probe_opt 0.10 [0.03, 0.16], probe_opt - probe_hole 0.19 [0.11, 0.27],
    probe_opt - probe_nbr 0.19 [0.11, 0.26]. Not interpreted as cue
    contrasts (not pre-registered for bf16).
  Paper (per "How outcomes change the paper"): bf16 4B passes the gate,
  stated with "4-bit" qualifying "none of four"; the 4B's P8 size holds for
  4-bit and is smaller at bf16; the shape-only and hole-probe findings are
  equivalent within +-0.10 for this model; other models not tested.
- 2026-11-02 ~18:00 EST: paper updated (Technical Appendix "Full-Precision
  Check", Table 7 from scripts/make_precision_table.py; one Limitations
  sentence; "smaller at bf16" on the 4B's P8; "two 4-bit open models" in the
  abstract and introduction; 4B P8 size listed as precision-dependent in the
  robustness paragraph). Main text still ends on page 7 (a few words trimmed
  elsewhere); 0 overfull boxes.
- 2026-11-02 ~18:30 EST: interpretation checked on unrounded bounds before
  release packaging (no new analysis). Two intervals end exactly at the
  margin: full-cue missing calibrated upper bound +0.100 and raw-text lower
  bound -0.100 (bootstrap values are multiples of 1/160); they are
  "equivalent" only because the frozen rule includes the bound, and the
  paper says so. Nearest other bound: probe_nbr calibrated upper +0.0972.
  bf16 P8 0.119 [0.006, 0.231], p = 0.052: reported as smaller than at 4-bit
  (driven by the missing_v difference) but not shown to be absent. Paper
  wording: the tested deficits "persist at bf16", which does not show that
  quantisation plays no role. Table caption states that verdicts use
  unrounded bounds. Plan, scripts and outputs added to the review package.
- 2026-11-02 17:46 EST: correction of time stamps only. The two entries
  above stamped "~18:00" and "~18:30" were written at about 17:38 and 17:42
  EST (estimated wrongly when written); their content is unchanged. The run
  completed at 17:31 EST (guard.jsonl final record).
