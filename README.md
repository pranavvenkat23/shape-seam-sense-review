# Shape, Seam, or Sense? Code, protocols, and model outputs

Code and data for the paper *Shape, Seam, or Sense? Probing the Cues
Vision-Language Models Use to Reassemble Natural and Biomedical Images* by
Pranav Venkateswaran, accepted at the GSR-VLM workshop at AAAI-27
(non-archival).

The package contains the puzzle generator, the model runners, the scoring and
analysis code, the pre-registration with its dated change log, the item
specifications, and every saved model reply the paper's results are computed
from. Item images are not included: they are regenerated from the public
source datasets (see *Data*), two of which may not be redistributed.

## Quick reproduction (no datasets, no GPU, no API calls)

```sh
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./reproduce.sh
```

`reproduce.sh` recomputes, from the saved replies and item specifications:
the elicitation-protocol assignment, the pre-registered and exploratory
analyses for the four local models, the Gemini reference (all 80 crops and
the original 40), the neighbor-side probe control, the probe comparison with
and without the "Answer:" prefill, the exploratory GPT-5.5 evaluation, the
exploratory full-precision check of Qwen3-VL-4B, an independent recomputation
that does not use the analysis code, and the pre-registered McNemar test for
P1/P4 with the side-item uniqueness check. It then writes the paper's Tables
4-7 to `paper/tables/` and Figures 2, 3, and 5 to `paper/figures/`, and
compares the regenerated analysis outputs and tables with `reference/` (the
outputs behind the paper). It should end with
`41/41 outputs match reference/`. Runtime is under a minute on a laptop.

Some inputs to the tables and figures come from checks that need the item
images (color-histogram baseline, tab/blank parity reference, the audit's
calibrated-versus-text table). Their saved results are included in
`outputs/controls/` and `outputs/audit/`; the full pipeline below
regenerates them.

## Full pipeline from the source images

```sh
./scripts/get_data.sh                    # ~1 GB into data/raw/, checksum-verified
export PYTHONPATH=src
# regenerate the confirmatory items (specifications and images) into a new folder
python scripts/build_items.py --n 20 --seed 1 --version 2 \
    --exclude data/items/pilot3/items.jsonl --out data/items/main_rebuilt
python scripts/check_rebuilt_items.py    # specs identical to data/items/main; image hashes vs GPT-5.5 requests
mv data/items/main_rebuilt/img data/items/main/ && rm -r data/items/main_rebuilt
python scripts/controls.py --items data/items/main/items.jsonl --n 20 --seed 1 \
    --version 2 --exclude data/items/pilot3/items.jsonl --tag _main
python scripts/audit_checks.py           # exploratory checks -> outputs/audit/
python scripts/verify_items.py           # answer keys, pairing, uniqueness
python scripts/check_duplicates.py       # source-image independence
python scripts/build_probe_nbr.py        # neighbor-side probe items
python scripts/make_figures.py fig1 fig5 # Figures 1 and 4 (example items)
```

The `figN` names in `make_figures.py` are internal and do not all match the
paper's numbering:

| Paper | Function | File |
|---|---|---|
| Figure 1 | `fig1` | `fig1_examples.pdf` |
| Figure 2 | `fig2` | `fig2_conditions.pdf` |
| Figure 3 | `fig4` | `fig4_perception.pdf` |
| Figure 4 | `fig5` | `fig5_full_item.pdf` |
| Figure 5 | `fig3` | `fig3_shortcut.pdf` |

## Re-running the models (optional)

Not needed to reproduce the results; API runs are charged by the providers.
`pip install -r requirements-models.txt`, then:

- Local models (Apple silicon, 4-bit MLX checkpoints from `mlx-community`):
  `python scripts/run_main.py --assignment outputs/main/P2_assignment.json`.
  Format validation behind the assignment: `scripts/validate_protocol.py`,
  `scripts/p2_assign.py`; neighbor-side control: `scripts/run_audit_probe.sh`.
- Gemini 3.8 Flash (thinking level `LOW`, temperature 0):
  `python -m puzzlebench.run_gemini --help` (key in `GEMINI_API_KEY`).
- Precision check (exploratory; plan, operational checks and amendments in
  `prereg/EXPLORATORY_PRECISION.md`): Qwen3-VL-4B-Instruct at bf16
  (`Qwen/Qwen3-VL-4B-Instruct`, revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`,
  downloaded to the Hugging Face cache first; weights not included) on the
  2,028 items in `outputs/precision/subset_ids.txt`:
  `scripts/precision_opcheck.py inputs|speed|soak` (input identity and resource
  checks, no scoring), then `scripts/precision_guard.py` (runs
  `scripts/run_precision.sh` under the memory watchdog).
- GPT-5.5 (`gpt-5.5-2026-04-23`, reasoning effort `low`, image detail `high`,
  Batch API): `scripts/run_gpt55_stage.sh` (key in `OPENAI_API_KEY`).

Runners resume from existing output files and enforce spending caps.

## Layout

| Path | Contents |
|---|---|
| `src/puzzlebench/` | generator (`pieces`, `tasks`, `sources`), seam solver, answer parsing, scoring, model runners |
| `scripts/` | item building, analyses, audits, tables and figures |
| `prereg/PREREG.md` | pre-registration: design, predictions P1-P8, go/no-go rule, dated change log |
| `prereg/EXPLORATORY_GPT55.md` | frozen plan and change log of the exploratory GPT-5.5 evaluation |
| `prereg/EXPLORATORY_PRECISION.md` | frozen plan, operational-check amendments and results log of the exploratory precision check |
| `data/items/` | item specifications (`main` = confirmatory set; pilot sets used for exclusion and format validation) |
| `outputs/main/P2/` | replies and option log-probabilities of the four local models |
| `outputs/gemini/`, `outputs/openai/` | Gemini and GPT-5.5 replies with token usage |
| `outputs/precision/` | bf16 Qwen3-VL-4B replies, item subset, operational-check and watchdog logs, frozen analysis |
| `outputs/protocol_val/`, `outputs/screen/` | format-validation and screening replies |
| `outputs/audit/`, `outputs/controls/` | probe control replies, exploratory checks, model-free baselines, independent audit reports |
| `reference/` | copies of the outputs behind the paper, for comparison |

`outputs/openai/requests_manifest.csv` lists, for each GPT-5.5 request, the
SHA-256 of the image and prompt that were sent and the inference settings.
The request files themselves are not included because they embed
dataset-derived images; `scripts/independent_audit_gpt55.py` (which reads
them) is included with its saved report in `outputs/audit/independent/`.

## Data

| Domain | Source (mirror used) | Terms |
|---|---|---|
| Natural | DIV2K validation (Agustsson & Timofte 2017; `deepinv/DIV2K`) | academic research only |
| H&E histology | LC25000 (Borkowski et al. 2019; `1aurent/LC25000`, shard 0) | no license stated; described as freely available to AI researchers |
| Retinal OCT | Kermany et al. 2018, test split (`zacharielegault/Kermany2017-OCT`) | CC BY 4.0 |
| Fluorescence | BBBC039 (Caicedo et al. 2019; Ljosa et al. 2012; `niccogreek/bbbc039-cellpose`) | CC0 |

`scripts/get_data.sh` downloads pinned revisions from Hugging Face and checks
them against the checksums of the copies used. Source crops are drawn from
the files present, so the BBBC039 download is restricted to the 199 files
listed in `data/raw/bbbc039/sha256.txt` (the files used in the paper).

## Licenses

- **Code** (`src/`, `scripts/`, `reproduce.sh`): MIT, see `LICENSE`. The code
  is original to this project; it depends on the packages in the requirements
  files under their own licenses.
- **Source datasets**: not included and not covered by `LICENSE`; each keeps
  the terms in the *Data* table above.
- **Saved model outputs** (`outputs/`, `reference/`): not covered by
  `LICENSE`. They were generated with Qwen3-VL-4B/8B-Instruct and Qwen3.5-9B
  (Apache-2.0 models), Gemma-4-12B-it (Gemma Terms of Use), Gemini 3.8 Flash
  (Gemini API terms) and GPT-5.5 (OpenAI API terms), and are provided so that
  the paper's results can be checked and reproduced.

## Notes

- The pre-registration files are the dated records kept during the project.
  They were lightly edited for anonymous review and wording (for example,
  notes on budget approvals); dates, criteria, decisions, and results are
  unchanged. Later corrections are added as dated entries at the end.
- Bootstrap intervals use fixed seeds; exact agreement with `reference/` was
  tested with the pinned versions in `requirements.txt`.
