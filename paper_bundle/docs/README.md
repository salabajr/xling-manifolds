# Cross-Lingual Concept Manifolds — Phase 0

Infrastructure + a **bilingual-competence decision gate** for a study of whether the *same*
concept (day-of-week, year) lives in a shared representational manifold across English and
Chinese inside a Qwen dense model. **Phase 0 is plumbing + a go/no-go gate only** — no
alignment / steering / patching / SAE analysis (those are Phases 1–5; see `PHASE0_HANDOFF.md`).

## The one decision Phase 0 makes

> *Does the dev model answer day-of-week and year queries correctly in **both** English and
> Chinese?* If not, the project premise is ill-posed at this model size and we escalate to a
> larger model before writing any analysis code.

The gate is produced by `src/sanity.py` → `results/phase0/sanity_report.md`.

> **Phase 0 result (Qwen3-1.7B, GPU bf16 run):** ZH-days 100%, EN-years 100%, ZH-years 83%, but
> **EN-days 36%** (a constant "Wednesday" prediction). A follow-up diagnostic (`src/diagnose.py`)
> **demonstrated** this is an **English-elicitation artifact**, not a capacity limit: on the same
> instruct model the native **chat template recovers EN-days to 100%/100%** (raw-completion 36%,
> alt-phrasing 43–71%) — open-vocab, it predicts the exact successor for all 7 days. **Do NOT
> escalate to 7B.** See `results/phase0/elicitation_diagnostic.md`. The Phase-1 dev-model /
> extraction-format choice (instruct vs `Qwen3-1.7B-Base`) is a recorded `TODO(human)` in
> `preregistration.md` §1.

## Layout

```
configs/         phase0_dev.yaml (GPU canonical) · phase0_dev_cpu.yaml (local CPU) · phase0_mock.yaml (offline test)
concepts/        days.yaml, years.yaml  — EN/ZH value registries + index alignment (+ tokenizations, auto-filled)
templates/       days_{en,zh}.txt, years_{en,zh}.txt — extraction templates (ZH carries back-translations)
src/             models.py · tokenization.py · extract.py · metrics.py · sanity.py · utils.py (+ Phase 1-5 stubs)
results/phase0/  tokenization_report.{md,csv} · sanity_report.{md,csv} · manifest_*.json
cache/           gitignored fp32 activation cache, keyed by run_id = <code_rev>_<config_hash>
docs/            verified_dependencies.md — primary-source-verified TransformerLens/Qwen/nnsight notes
tests/           unit + offline-integration tests
```

## Setup

This repo ships with an isolated conda env at `.conda-env` (Python 3.11). To recreate elsewhere:

```bash
conda create -p ./.conda-env python=3.11 -y
./.conda-env/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build on GPU boxes
./.conda-env/bin/pip install -r requirements.txt
```

Set `HF_HOME=./.hf_cache` to keep model downloads local. The Qwen3-1.7B tokenizer is tiny
(~15 MB) and downloads independently of the ~4 GB weights.

## Run Phase 0

```bash
PY=./.conda-env/bin/python

# 0) Fast offline integration test — no downloads, no GPU (proves the plumbing end-to-end)
$PY -m src.run_phase0 --config configs/phase0_mock.yaml

# 1) Tokenization verification + report (real Qwen tokenizer; fills concept registries)
$PY -m src.tokenization --config configs/phase0_dev_cpu.yaml

# 2) Activation extraction + fp32 cache (days EN/ZH at the readout position, ...)
$PY -m src.extract --config configs/phase0_dev_cpu.yaml

# 3) THE GATE — bilingual competence verdict
$PY -m src.sanity --config configs/phase0_dev_cpu.yaml      # -> results/phase0/sanity_report.md

# Or run all three in order:
$PY -m src.run_phase0 --config configs/phase0_dev_cpu.yaml

# On a GPU/slurm box use the canonical bf16 config:
$PY -m src.run_phase0 --config configs/phase0_dev.yaml
```

Run the tests:

```bash
./.conda-env/bin/python -m pytest tests/ -q
```

## Key design decisions (Phase 0 fixed these; see `preregistration.md`)

- **Backend adapter.** `src/models.py` exposes one `ModelHandle` interface over three backends
  (`transformer_lens`, `nnsight`, `mock`). Call sites never import a backend; switching the
  config `model.name`/`model.backend` swaps backends with no code changes.
- **Primary extraction position = the readout token** (first token *after* the concept span).
  Reading inside a multi-token Chinese span (e.g. `三` in `星期三`) would capture "three", not
  "Wednesday". Comparison positions (`last_concept`, `span_mean`) are also computed.
- **Multi-token scoring = sum of log-probs** over the target's tokens (teacher-forced), **not**
  first-token: Chinese day words `星期一/星期二/…` all share their first token `星期` and differ
  only at the 2nd token, so first-token scoring cannot tell them apart. (Verified on the real
  tokenizer — see `docs/verified_dependencies.md` and the tokenization report.)
- **Numerics.** Weights load in `bf16` (GPU); cached activations and LM-head logits are always
  cast to `fp32` before any computation. The CPU config uses `fp32` weights (more precise).
- **Reproducibility.** Every run writes a manifest (`results/phase0/manifest_*.json`) with the
  code revision, config hash, model name+revision, dtype, device, and resolved config. The
  activation cache is keyed by `run_id = <code_rev>_<config_hash>`, so stale activations can
  never silently feed changed code.

## Acceptance criteria status (handoff §11)

| # | Criterion | Status / evidence |
|---|---|---|
| 1 | `python -m src.sanity` runs e2e → `sanity_report.md` w/ PASS/FAIL | ✅ logic + mock run; **real verdict** from the GPU job (`phase0_dev.yaml`) → `results/phase0/sanity_report.md` |
| 2 | Model loads via the adapter; config swaps backends w/o code change | ✅ Qwen3-1.7B loaded via TL; `mock`/`nnsight`/tokenizer-only share one interface |
| 3 | `days.yaml`/`years.yaml` have **real** tokenizations (not null) | ✅ filled by `tokenization.py` w/ real Qwen tokens (days `星期X`=2 toks, etc.) |
| 4 | `tokenization_report.{md,csv}` w/ per-value EN/ZH counts + positions | ✅ `results/phase0/tokenization_report.{md,csv}` |
| 5 | `extract.py` → `(n_values,n_layers,d_model)` fp32 NaN-free cache + sidecar | ✅ shape/dtype/finite asserts; run_id-keyed `.pt`+`.meta.json`; real days tensors from the GPU run |
| 6 | Re-run hits cache; code change flips run_id → recompute | ✅ `run_id=<code_rev>_<config_hash>`; read-time shape/dtype validation; unit-tested |
| 7 | `metrics.py` fp32 + unit tests | ✅ `tests/test_metrics.py` (logit-diff-with-self=0, etc.); all tests pass |
| 8 | `preregistration.md` w/ Phase-0 fields filled + `TODO(human)` | ✅ `preregistration.md` |
| 9 | Every run writes a reproducibility manifest | ✅ `results/phase0/manifest_*.json` per stage |
| 10 | `.gitignore` excludes `cache/`; no large dumps committed | ✅ `.gitignore` ignores `cache/`, `*.pt`, envs, `.hf_cache/` |

The canonical bf16 evidence for #1/#5 is produced by `scripts/run_phase0.sbatch` (config `phase0_dev.yaml`, `device: cuda`). `phase0_dev_cpu.yaml` is the local fp32-equivalent (same model + data; CPU is ~75 min so the GPU job is preferred). The offline `mock` run already proves the #1/#5/#6 *machinery* mechanically.

## Human-gated checkpoints (flagged, not auto-decided)

These are surfaced in the reports / this README for a human to decide — Phase 0 does **not**
silently resolve them:

1. **Final PASS/FAIL bar.** `sanity.py` recommends a verdict against a provisional ≥80% bar but
   a human sets the real threshold.
2. **One-language-only competence.** If the model is fluent in EN but not ZH (or vice versa),
   the cross-lingual question is ill-posed → escalate to `Qwen2.5-7B-Instruct` before Phase 1.
3. **Chinese template naturalness.** ✅ CLEARED 2026-05-30 — a Mandarin speaker reviewed
   `templates/*_zh.txt` (back-translations) and confirmed naturalness (one minor BT edit, days_zh
   line 27). This was the gate on confirmatory H1 claims.
4. **Base vs instruct dev model.** `Qwen/Qwen3-1.7B` (instruct) is the configured default and is
   TransformerLens-supported. `Qwen/Qwen3-1.7B-Base` is better for raw completion and is the
   checkpoint the Qwen-Scope SAEs (Phase 5) target — but it needs `backend: nnsight`.
5. **Final pre-registration thresholds** (`preregistration.md` `TODO(human)` items).
