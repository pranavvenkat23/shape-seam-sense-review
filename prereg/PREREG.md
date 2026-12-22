# Pre-registration: cue reliance of VLMs in jigsaw reassembly

Written 2026-10-30, before inspecting any model output on the pilot set
(the generator and a six-item smoke test were run only to check that the
pipeline works). Changes after this point are logged at the bottom with
dates and reasons.

## Design (fixed)

- Domains: natural photographs (DIV2K val), H&E histology (LC25000),
  retinal OCT B-scans (Kermany 2018 test), fluorescence nuclei (BBBC039).
- Geometry: 6x6 grid, 112 px cells; only interior cells are used, so every
  piece has a knob on all four sides. Knob silhouettes count as
  "indistinguishable" at IoU >= 0.6. Every item has exactly one solution
  under the shape oracle at that tolerance.
- Tasks: side (which side of piece 1 does piece 2 attach to; 4-way),
  missing (which of 4 pieces fills a centre hole; 4-way), grid (arrange 4
  pieces into a 2x2 block; 24-way).
- Conditions (within-image, paired): shape {interlock, square} x seam
  {intact, eroded 7% of cell} x orientation {upright, rotated k*90}, plus
  blank-interlock (shape only).
- Primary metric: calibrated likelihood accuracy (label-free
  mean-centring of option log-probabilities within each cell). Text-parsed
  accuracy is reported alongside it.

## Go / no-go (pilot)

GO if at least one local model's pooled calibrated accuracy in the full-cue
condition (interlock-intact-upright) is above chance at binomial p < 0.01 on
the side or missing task. Otherwise we change difficulty (larger cells,
two-option variants) before any full run, and report that change here.

## Predictions

These are made for models that pass the full-cue above-chance check.

- **P1, seam dominance.** In every domain, removing the seam (intact ->
  eroded) costs more accuracy than removing the shape (interlock -> square).
- **P2, shape neglect.** Shape-only (blank-interlock) accuracy is within
  10 pp of chance on side and missing, even though the shape oracle solves
  100%.
- **P3, shape does not rescue.** Once seams are eroded, interlocking shapes
  add at most 10 pp over square pieces.
- **P4, orientation prior is domain-specific.** In the square-eroded
  condition, rotation lowers accuracy by >= 5 pp on natural images. Histology
  and fluorescence, which have no canonical orientation, show |delta| < 5 pp.
  OCT, which has a fixed layer order, behaves like natural images.
- **P5, layout bias.** On the side task, uncalibrated answers are biased
  towards "right", the direction in which piece 2 is displayed, and
  calibration raises accuracy.

## Change log

- 2026-10-31. Pilot, Qwen3-VL-4B, 1,152 items: calibrated accuracy was
  at chance in every task x condition (best: missing square-intact-upright,
  12/32, p = 0.08; grid exact 3.8% vs 4.2% chance; grid answer "1,2,3,4" in
  70% of items). This model fails the go criterion on its own. As the rule
  specifies, we screen the other local models (Qwen3-VL-8B, Qwen3.5-9B,
  Gemma-4-12B) on the full-cue, square and shape-only conditions before
  changing difficulty. The tab/blank probe task was added on 2026-10-30,
  before any probe output was seen. Its geometry is sampled after all other
  tasks, so existing pilot items are reproduced bit-identically.
- 2026-10-31. Screen of the four local models, conditions full-cue,
  square-intact-upright and blank-interlock:
  - **Go criterion met** on missing, full-cue: Qwen3.5-9B 18/32 calibrated
    (p = 0.0002), Qwen3-VL-8B 15/32 (p = 0.006). The difficulty change is not
    triggered. The verification format stays as a planned secondary analysis
    (perception vs construction), not as a replacement.
  - Side and grid are at chance for all four models in every screened
    condition. On side, the content solver gets 0.95 on the same items.
  - Probe (tab/blank, chance 0.5), calibrated: Gemma-4-12B 0.98-1.00,
    Qwen3.5-9B 1.00, Qwen3-VL-8B 0.80, Qwen3-VL-4B 0.77-0.80. Shape-only
    missing is at chance for every model (0.19-0.34).
  - **Measurement defect, Gemma-4-12B.** On 95/96 missing items and 53/96 grid
    items Gemma opens with an explanation ("To determine ..."). The 24-token
    limit cuts the answer off, and the first-token log-probs score that
    opening word, not an option. Gemma's missing and grid numbers are
    therefore invalid until the protocol is fixed. Side and probe parse
    normally (86% and 100%).
- 2026-10-31. Gemini cost check (gemini-3.8-flash, default thinking, 10
  full-cue items across the six tasks). Mean per item: 1,156 input, 47 output
  and 3,142 thinking tokens. That is $0.0128 per item at the listed
  $0.75/$3.75 per 1M tokens, so about 390 items for $5. Thinking is 96% of the
  cost.
- 2026-10-31. **Protocol P1 defined (answer prefill)**, written before any
  P1 output was seen. P0, the protocol behind all results above, opens the
  assistant turn empty, with max 24 new tokens. P1 is identical except that
  the text "Answer:" is appended after the assistant turn opens, so the first
  generated token should be the answer. The verification-format screen
  (old protocol) was stopped at 105/288 items for Qwen3-VL-8B, because its
  outputs showed the same explanation-first defect. Its outputs are kept in
  outputs/screen/ as P0. Validation on 48 items (data/items/pilot3/val_ids.txt:
  2 per task x domain, screened conditions), all four models. P1 is valid
  for a model x task only if:
  - V1: the strict parse (answer is the first token of the reply) succeeds
    on >= 95% of items.
  - V2 (multiple choice): the median probability mass on option tokens at
    the first generated position is >= 0.90. Grid: the reply starts with a
    digit on >= 95% of items.
  - V3 (reported, not a gate): where P0 was already valid, P0 and P1
    answers agree on >= 80% of items.
  If a model x task fails, it is excluded from that task's comparisons,
  with the failure reported. We do not tune the prefill per model. All
  final comparisons use one protocol for all models.
- 2026-10-31. **Item set v2 for the main (confirmatory) run.** Motivation,
  from model-free controls (scripts/controls.py): with v1 random-cell
  distractors, a colour-histogram matcher solves the missing task at 0.58-0.77
  (natural, histology, OCT), and pilot VLM successes concentrate on items it
  solves. Colour-matched windows from elsewhere in the image were tried and
  rejected, because natural images kept a 0.75 shortcut.
  - **Change:** missing/missing_v distractors keep their own (shape-oracle
    unique) outlines, but show the answer's pixels flipped left-right,
    flipped up-down or rotated 180°. The colour baseline is then 0.12-0.27
    (chance 0.25). The classical seam solver stays 1.00 with intact seams.
  - `missing_rand` keeps v1 distractors (full-cue and square-intact-upright
    only) for the shortcut analysis.
  - Two missing items per crop.
  - In-context probes on the missing image: `probe_opt` (tab/blank of an
    option side) and `probe_hole` (knob/notch on a hole edge), in the
    interlock-upright conditions.
  - The main run uses **fresh crops (build seed 1, 20 per domain)**, disjoint
    from the pilot crops used for design decisions.
  Added predictions (for models whose P1 output is valid):
  - **P6 (shortcut):** paired by item, accuracy on full-cue missing_rand
    exceeds full-cue missing (content-matched).
  - **P7 (perception without use):** a model with in-context probe accuracy
    ≥ 0.85 still scores ≤ chance + 10 pp on shape-only missing, where the
    parity baseline is ~0.89. If in-context probe accuracy is < 0.7, the
    shape failure is attributed to perception, and P7 is not claimed.
  - **P8 (perception > construction):** missing_v accuracy exceeds missing on
    the same items (paired), in the full-cue condition.
  Analysis plan: calibrated accuracy is primary.
- 2026-10-31. **P1 validation result, and protocol P2.** P1 passes V1 for
  every model x task, but it is not neutral. For Qwen3.5-9B it flattens the
  answer distribution and shifts answers toward "tab", "right" and "C": probe
  agreement with its valid P0 answers is 5/8, and accuracy falls from 1.00
  (P0) to 4/8. For the other models, probe agreement is 0.88-1.00. P0 is
  invalid for Gemma (missing, grid) and for Qwen3-VL-8B on missing (strict
  parse 0.59). No single elicitation is valid and neutral for every model. We
  therefore define **P2, "direct answer, minimal elicitation"**:
  - For each model x task, use P0 (no prefill) if P0 strict-parse is ≥ 0.95
    on the validation items. Otherwise use P1, if P1 passes V1 and V2.
    Otherwise exclude the model x task.
  - Both variants measure the same quantity: the model's first-token answer
    distribution under a direct-answer instruction.
  - The choice is made from answer format only, never from accuracy.
  - Validation set: data/items/pilot4/val_ids.txt (v2 design, pilot crops,
    8 per task x 9 tasks), run under both P0 and P1 for all four models,
    pooled with the pilot3 validation where the task exists there.
  - The paper reports which variant each model x task used, and P0-vs-P1
    agreement on the above-chance probe tasks as a sensitivity check.
- 2026-10-31 (refinement, before any main-set output). P2 is assigned per
  model x **task family**, not per task, so directly contrasted tasks share a
  protocol: {missing, missing_rand, missing_v}, {side, side_v},
  {probe, probe_opt, probe_hole}, {grid}. Strict-parse is pooled over the
  family's validation items. Motivation: per-task assignment would give
  Qwen3-VL-8B different protocols for missing (P0 invalid) and missing_rand
  (P0 valid), confounding P6. Contrasts across families (P7: probes vs
  missing) can still mix protocols. Where they do, this is reported.
  Implementation: scripts/p2_assign.py → outputs/main/P2_assignment.json.
- 2026-10-31. **Gemini plan, written before the
  main Gemini run.** No available Gemini model gives a direct answer: gemini-3.8-flash
  ignores thinking_budget=0 and LOW still thinks (~1.3k tokens on missing),
  MINIMAL is unsupported, Flash-Lite explains in text, and 2.5-flash is closed
  to new users. Gemini is therefore a separate reference ("frontier model with
  light reasoning", text answers only). It is not pooled with the local
  models, and only its within-model condition contrasts are interpreted.
  Plan: gemini-3.8-flash, thinking LOW, 10 crops per domain of the main set,
  side and missing in four conditions (full-cue, square-intact-upright,
  interlock-eroded-upright, blank) plus missing_rand at full cue, about 720
  items, about $3.6 at list price.
- 2026-10-31. The Gemini plan (~$3.60) was started. It is running as
  outputs/gemini/main_3.8flash_low.jsonl, items in
  outputs/gemini/main_items.jsonl, ordered by priority (full-cue, then blank,
  square, eroded; missing_rand last within full cue), so a cap stop still
  leaves the key cells complete. Hard cap $4.50 for this run, on top of about
  $0.18 already spent.
 95% CIs by cluster bootstrap
  over crops (10,000 resamples). Paired contrasts by exact McNemar test on
  items. Holm correction across the P1-P8 contrasts within each model.
  Domain-level results are secondary (about 40 missing items per domain x
  condition).
- 2026-10-31. The API budget was raised to $10. The Gemini plan is
  extended (same model and settings, same 40 crops) to complete all 720 main
  items, plus in-context probes (probe_opt, probe_hole; blank and full-cue;
  616 items) to test P7 in a frontier model, plus missing_v (full-cue and
  blank; 160 items) to test P8. Caps are in scripts/gemini_chain.sh (total
  ≤ $9.48 including earlier spend). Gemini answers are parsed with
  parsing.parse_final (final stated answer), defined before any of these
  outputs were scored.
- 2026-10-31 (~02:00). The API budget was raised to $15 total (all
  spend counts), with a target of staying under $14. The runner now enforces a
  global cap (run_gemini.py GLOBAL_BUDGET = 14, summed over every logged
  Gemini record plus outputs/gemini/untracked_spend.json), checked before
  every call with a $0.05 margin. Use of the extra budget, decided before any
  Gemini results were scored:
  - finish all 616 in-context probe items (P7);
  - add the orientation contrast for Gemini: side and missing in
    square-eroded-upright vs square-eroded-rotated, same 40 crops, 320 items
    (P4: the "sense" cue). This completes Gemini's shape/seam/sense profile.
  Queued as scripts/gemini_chain2.sh after chain 1.
- 2026-10-31 (~10:00). Note, no change to the design or analysis.
  - Formatting: the indented fragment "95% CIs by cluster bootstrap over
    crops ... Holm correction ... Domain-level results are secondary", which
    appears after the Gemini-plan entry, is the remainder of the v2
    entry's "Analysis plan" sentence. A text edit on 10-31 misplaced it.
    It was written before any main-set output existed and is left unedited.
  - First confirmatory model done (Qwen3.5-9B, P2). Its full-cue
    content-matched missing accuracy is at chance (0.26), as are side and
    grid. Under the original conditional ("predictions are made for models
    that pass the full-cue above-chance check"), P1-P5 are therefore not
    applicable to this model. They are still computed and reported, but not
    interpreted. P6-P8 are evaluated as specified.
  - Exploratory analyses added after seeing these results
    (scripts/exploratory.py) are written to a separate exploratory.csv:
    missing_v vs missing in non-full-cue conditions, the
    isolated/option/hole probe gradient, and below-chance cells. They will be
    labelled exploratory in the paper.
- 2026-10-31 (~17:15). The API budget was raised to $20 total (all
  spend counts; stay under ~$19). Runner global cap is now 18.9
  (run_gemini.GLOBAL_BUDGET). Spend at decision time: $12.47. Use of the extra
  budget, decided before any orientation-set (P3/P4) output was scored and
  without changing any existing analysis (scripts/gemini_chain3.sh):
  1. finish all 320 orientation items (P3/P4);
  2. missing in the four main conditions (full cue, blank, square-intact,
     interlock-eroded) on the other 40 main crops (10 per domain), 320 items,
     ordered condition-major so a cap stop leaves whole conditions. The
     primary Gemini analysis pools these with the original 40 crops for every
     missing cell and contrast (n = 160 per cell, 40 per domain x condition),
     whatever their result. Results on the original 40 crops (analysed
     10-31 ~14:40) are also reported. P6 and P8 stay on the original crops
     (missing_rand / missing_v were not extended);
  3. grid at full cue and blank on the original 40 crops (80 items), if
     budget remains.
  Parsing: for grid, parse_final now takes the last "a,b,c,d" in a long
  reply (previously the first four digits anywhere), defined before any API
  grid output existed; it does not affect earlier results.
- 2026-11-01 (~05:30). **Deviation, reported in the paper.** The 10-31
  ~17:15 entry pooled the Gemini missing extension into "every missing cell
  and contrast". P3 (interlock-eroded minus square-eroded) uses square-eroded,
  which was not extended, so the pooled P3 compares partly different crops.
  The paper reports P3 on the 40 original, paired crops (+0.22 [0.08, 0.38]:
  not supported) as the primary estimate and gives the pooled value (+0.24
  [0.12, 0.37]: would refute) alongside. All other Gemini conclusions are
  the same on the original crops (outputs/gemini/analysis_orig40/).
- 2026-11-01. **Exploratory audit checks, after all results were known**
  (scripts/audit_checks.py → outputs/audit/). None changes a pre-registered
  analysis: colour baseline on the confirmatory missing_rand items and the
  P6 gain split by it; parse rates; crop-level sign-flip tests for P6/P8;
  Gemini rotation floor per domain; calibrated vs text accuracy; shape-only
  accuracy split by tab/blank-parity uniqueness. Also corrected in the paper:
  calibration is per model x domain x task x condition cell (as the code has
  always done), not per model x task x condition as previously written.
- 2026-11-01 (~08:30). **Exploratory control, added after all results were
  known** (prompted by an external review). probe_nbr repeats the probe_hole
  edges in the same images with the option-probe wording (tab/blank, the
  neighbour's own side named by direction), on the four local models under P0
  (the protocol every probe already uses under P2). It does not change any
  pre-registered analysis or the P7 decision; it only qualifies how the P7
  outcome is described (outputs/audit/probe_nbr.csv). Also: the paper
  renames protocols P0/P1/P2 to NP/PF/"format rule" to avoid clashing with
  prediction labels P1-P8; records and code keep the original labels.
- 2026-11-01 (~09:00). **Second Gemini extension, fixed before any of its
  output exists; a deviation, reported in the paper.** The
  total Gemini budget was raised to $28 (runner global cap $27.00). Decided after all
  results were known, to complete the design rather than to change any
  result: the 10-31 extension covered only four missing conditions on the
  other 40 main crops, so P3 and P4 rested on 40 crops (20 items per domain
  x condition) and side on 40 crops. Items (outputs/gemini/
  extra_complete_items.jsonl, run in this order, condition-major, so a cap
  stop leaves whole conditions): (1) missing in square-eroded-upright and
  square-eroded-rotated on the other 40 crops (160); (2) side in full cue,
  square-intact and interlock-eroded on the other 40 crops (240); (3) side in
  blank, square-eroded-upright and square-eroded-rotated on the other 40
  crops (240). Same model, thinking level, prompts and parser as before.
  Analysis: the primary Gemini analysis pools all 80 crops for every missing
  and side cell in these six conditions and for P1-P4 (P3 is then paired on
  all 80 crops), written to a new directory (outputs/gemini/analysis_full80);
  outputs/gemini/analysis and analysis_orig40 are kept and the original-40
  results stay reported. P6, P8, probes and grid stay on the original crops.
  Whatever the results, they are reported, and there will be no further
  Gemini extension. If the cap stops a block early, completed conditions are
  pooled and incomplete ones are analysed on the original crops only, and
  this is stated.
- 2026-11-01 (~13:00). **Exploratory review checks, after all results were
  known** (scripts/audit_checks.py §10 and gap_baseline → outputs/audit/
  review_*.csv): Gemini single-cue contrasts, rotation cost pooled over the
  upright domains, the label-free chance level of calibrated accuracy, a
  model-free gap/overlap detector for the verification tasks, and the
  square-piece verification-vs-construction comparison for the local
  models. None changes a pre-registered analysis or decision.
- 2026-11-01 (~15:30). **Evidence audit, after all results were known**
  (scripts/independent_audit.py, verify_items.py, check_duplicates.py →
  outputs/audit/independent/). Independent recomputation, answer-key and
  uniqueness re-checks, source-independence check. No analysis, threshold
  or exclusion changed; two side items borderline under a pixel IoU re-test
  (0.60-0.61 vs τ = 0.6) are kept and disclosed.
- 2026-11-01 (~16:30). **Pointer, not an amendment:** a separate exploratory
  evaluation of GPT-5.5 as a second reference model was planned after all
  results were known. Its plan is frozen in prereg/EXPLORATORY_GPT55.md
  before any GPT-5.5 output exists; it is not part of this pre-registration.
- 2026-11-03. **Deviation found in a pre-submission audit, after all results
  were known; no analysis or decision changed.** The analysis plan says
  "Paired contrasts by exact McNemar test on items", but
  scripts/main_analysis.py (written before the main run) uses McNemar only for
  P6 and P8 and gives P1 and P4 a one-sided crop-bootstrap p. The pre-registered
  McNemar test for P1 and P4 (scripts/audit_prereg_tests.py →
  outputs/audit/p1p4_mcnemar.csv, Holm over the same 12 tests per model)
  changes no conclusion: Gemini P1 side p = 0.010, p_Holm = 0.11 (bootstrap
  0.011, 0.12); Qwen3.5-9B P8 p_Holm 0.24 (0.22); no P4 test survives Holm.
  The bootstrap values stay the reported ones; the paper states which test
  each contrast uses and reports the McNemar values. The same script
  recomputes the two borderline side items' parametric knob IoU (0.593,
  0.598; below τ = 0.6, so they meet the acceptance rule) and the side
  contrasts without them (changes ≤ 0.006 Gemini, ≤ 0.013 local models).
- 2026-12-22. **Correction to the "P1 validation result" entry of 2026-10-31,
  found while preparing the final paper; no analysis, assignment, or decision
  changed.** That entry compares Qwen3.5-9B's isolated-probe accuracy of 1.00
  under P0 with 4/8 under P1, but the two were scored differently (calibrated
  accuracy in the screen against raw text on the eight validation items).
  Scored the same way on the same eight items, raw text gives 7/8 under P0 and
  4/8 under P1 (uncalibrated likelihood: 7/8 and 5/8). The paper reports 7/8
  and 4/8. Counts for all four models: scripts/pf_probe_check.py ->
  outputs/audit/pf_probe_check.csv.
