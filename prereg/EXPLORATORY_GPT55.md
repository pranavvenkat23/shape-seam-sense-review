# Exploratory evaluation: GPT-5.5 as a second reference model

**Status.** Exploratory, added on 2026-11-01 after all pre-registered results
were known, at the suggestion of an internal review (the cue findings rested
on one model family). It is NOT part of the original pre-registration
(prereg/PREREG.md) and will be labelled exploratory in the paper. This plan
was frozen on 2026-11-01 (~16:30 EST), before any GPT-5.5 output on any item
existed. Changes after this point are appended below with dates and reasons;
nothing above the change log is edited.

## Model and inference settings (frozen)
- Model: `gpt-5.5-2026-04-23` (pinned dated snapshot; the alias `gpt-5.5`
  points to it), OpenAI Responses API (`/v1/responses`). The returned
  `model` field is logged per item.
- `reasoning.effort = "low"` (closest to Gemini's thinking level LOW).
- Image: the item PNG as a base64 data URL, `detail = "high"` (a 948x718
  image is not resized: 690 patches, 828 image tokens).
- Prompt: the item's prompt text, identical to the other models, after the
  image, in one user turn. No system prompt, no prefill.
- `max_output_tokens = 16000` (reasoning + answer); `temperature` not set
  (not documented for reasoning models); `store = false`.
- Text answers parsed by `parsing.parse_final` (the Gemini rule, fixed
  before any GPT output). Unparsable or incomplete responses count as wrong;
  their rate is reported.
- Sources verified 2026-11-01: developers.openai.com/api/docs/models/gpt-5.5
  (snapshot, Batch and image support), /pricing (standard $5/$30, batch
  $2.50/$15 per 1M input/output tokens), /guides/reasoning (reasoning tokens
  billed as output), /guides/images-vision (patch formula), /guides/batch
  (`/v1/responses` supported, 24 h window, 50% discount).

## Pilot (cost and format check; not used for inference)
12 items from the PILOT images (data/items/pilot4, disjoint from the
confirmatory crops): `missing`, 3 items in each of the 4 conditions below
(data/items/openai_pilot/items.jsonl), standard API, hard cap $1. Purpose:
confirm the request format and parsing, and measure tokens per item. The
only setting the pilot may change is `max_output_tokens` (raised if responses
are truncated), decided before any confirmatory request. Pilot accuracy is
not reported as a result.

## Confirmatory items
The confirmatory `missing` items (data/items/main) in four conditions, all
80 crops, 2 holes per crop (160 items per condition, 640 total):
1. full cue (interlock-intact-upright)
2. blank (blank-interlock): content removed, shape only
3. square-intact-upright: shape removed, content and seams intact
4. square-eroded-upright: shape removed, seams degraded

Run in two stages, both through the Batch API:
- Stage 1 (gate): the 160 full-cue items. Gate = the pre-registered full-cue
  check applied to the other models: one-sided binomial test of text
  accuracy against 0.25, p < 0.01. If GPT-5.5 fails, stop and report it as
  failing the check (no cue contrasts interpreted).
- Stage 2: the other 480 items, only if the gate is passed and the
  budget allows.

## Analysis (frozen; all exploratory)
- Per condition: text accuracy with 95% crop-cluster bootstrap CIs
  (10,000 resamples over the 80 crops).
- Item-paired contrasts, two-sided, crop-cluster bootstrap CIs, exact
  McNemar p, Holm across these four:
  (a) shape removed: full − square-intact
  (b) content removed: full − blank
  (c) seams degraded without shape: square-intact − square-eroded
  (d) shape alone vs content alone: blank − square-intact
- Wording of conclusions: an effect is called a cost/gain only if its CI
  excludes 0 and its Holm p < 0.05; "no cost" only if the CI's upper bound
  is below 0.10; otherwise "inconclusive". The same comparisons are reported
  for Gemini from existing data (outputs/audit/review_gemini_contrasts.csv)
  side by side; no pooling across models.
- Descriptive only: accuracy by domain (40 items per cell), rate of
  incomplete/unparsable responses, reasoning tokens.

## Power (simulation, latent-normal model with crop and item correlation)
With 160 paired items over 80 crops, Holm-level alpha 0.0125: power to
detect a difference of 0.20 is 0.97-0.99, of 0.15 is 0.76-0.91, of 0.10 is
0.38-0.57 (lower when accuracy is mid-range). Gemini-sized effects do not
guarantee these values for GPT-5.5. Contrasts below ~0.15 may therefore be
missed; such nulls are reported as inconclusive, not as absence. The sample
cannot be enlarged (all 80 confirmatory crops are used), and there will be
no extension.

## Reporting
Results are reported whatever their direction, including failure of the
gate, in the paper (labelled exploratory) and in notes/RESEARCH_LOG.md.

## Budget
Separate from the Gemini budget. Pilot: hard cap $1. Stages 1-2 only after a
budget is set based on the pilot. The runner books every submitted batch at
its worst-case cost (max input and max output tokens per request) until its
results are collected, so submitted-but-unfinished requests count against
the cap.

## Change log
- 2026-11-01 (~16:30): plan frozen.
- 2026-11-01 (~17:30): pilot done (outputs/openai/pilot_gpt55.jsonl, 12/12
  completed, returned model gpt-5.5-2026-04-23, 0 truncated, max 1,559 of
  16,000 output tokens, all answers bare letters parsed by parse_final,
  $0.408 at standard prices). No setting changed. Accuracy not inspected for
  inference. Runner change (not an evaluation change): batches are submitted
  in chunks of 40 requests, each booked at its worst case until collected.
- 2026-11-01 (~18:55): stage 1 done (160/160 completed, 0 failed, 0
  incomplete, 0 unparsed). Gate: full-cue text accuracy 0.637, one-sided
  binomial vs 0.25 p = 5.7e-25 -> passed. Stage 2 (480 items) launched under
  a $25 cap. OpenAI spend after stage 1: $3.22 (incl. pilot).
- 2026-11-01 (~21:05): stage 2 done (480/480; 640 total, 0 failed, 0
  incomplete, 0 unparsed; mean 1,015 reasoning tokens). Frozen analysis run
  unchanged (outputs/openai/analysis/gpt-5.5.json). Verdicts: shape removed
  +0.125 [0.000, 0.256], p_holm .094, inconclusive; content removed -0.037
  [-0.131, 0.056], inconclusive; seams +0.144 [0.044, 0.244], p_holm .022,
  effect; shape vs content +0.163 [0.056, 0.269], p_holm .022, effect. Total
  OpenAI spend $11.66 (incl. pilot). Reported in the paper as exploratory.
- 2026-12-22, note added while preparing the final paper; no verdict changed:
  the plan above calls a contrast "no cost" if the CI's upper bound is below
  0.10, but scripts/analyze_gpt55.py also requires the lower bound to be above
  -0.10. The paper reports the script's stricter rule and states the
  difference. By the plan's wording alone, content removal (-0.037
  [-0.131, 0.056]) would count as "no cost".
