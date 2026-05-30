# Phase 0 Implementation Handoff — Cross-Lingual Concept Manifolds

> This file began as the implementation brief that this repository was built from.
> It now also includes post-run amendments where Phase 0 evidence sharpened the plan.
> The companion full research plan (`cross_lingual_manifolds_research_plan.md`, §4/§5/§6/§9)
> is the source of truth for anything ambiguous; it lives outside this repo and is referenced
> below. See `docs/verified_dependencies.md` for primary-source-verified third-party specifics
> (TransformerLens / Qwen / nnsight) gathered before implementation.

**Audience:** Claude Code (autonomous implementation agent).
**Scope:** Phase 0 ONLY — infrastructure, data scaffolding, and a bilingual-competence sanity gate. **Do not implement H1–H5 analysis (PCA alignment, steering, patching, SAEs).** Those are later phases. Phase 0 exists to make later phases possible and to decide go/no-go on the dev model.

**Companion document:** the full research plan (`cross_lingual_manifolds_research_plan.md`). Read §4 (models), §5 (tokenization), §6 (concepts/datasets), §9 (repo structure/conventions) before starting. This handoff is self-contained for Phase 0 but the plan is the source of truth for anything ambiguous.

---

## 0. The one thing to get right

Phase 0 is plumbing plus a **decision gate**: *does the dev model actually answer day-of-week and year queries correctly in BOTH English and Chinese?* If it truly does not, the entire project's premise ("the same concept exists in both languages inside this model") is ill-posed at this model size, and we escalate to a larger model before writing any analysis code. If a failure is narrow and has the shape of a prompt-format artifact, investigate elicitation first rather than treating model size as the only explanation. Everything below serves that decision.

Build for reuse: the activation-extraction and caching layer you write here is the foundation every later phase depends on, so prioritize correctness and a clean interface over cleverness.

### Post-run amendment: current Phase 0 gate state

The canonical GPU run on `Qwen/Qwen3-1.7B` produced:

- ZH-days: 100%
- EN-years: 100%
- ZH-years: 83%
- EN-days: 36%, with failures collapsing toward a near-constant "Wednesday" answer

This should be classified as **`FAIL -- INVESTIGATE ELICITATION`**, not immediate **`FAIL -- ESCALATE`**. The model demonstrates Chinese day succession and English year succession, so the weak cell is almost certainly an English day prompt-format artifact from raw-completion prompting of an instruct model.

Recommended next action before Phase 1:

1. Run a cheap confirmatory diagnostic on the current instruct checkpoint: alternate EN-day phrasing such as `"The day after Monday is"` and the model's proper chat template.
2. Record whether the diagnostic proves elicitation sensitivity in `results/phase0/sanity_report.md` and `preregistration.md`.
3. Decide the Phase 1 dev checkpoint independently of that diagnostic. `Qwen/Qwen3-1.7B-Base` is better aligned with raw-completion activation extraction and with Qwen-Scope SAEs for H5; `Qwen/Qwen3-1.7B` remains convenient through TransformerLens. Record the base-vs-instruct decision explicitly.
4. Do **not** spend on 7B unless the diagnostic still shows a real bilingual competence gap.

---

## 1. Environment and dependencies

- Python 3.11+. Use a virtualenv or uv.
- Core deps: `torch` (CUDA build matching the box), `transformer_lens`, `nnsight`, `transformers`, `numpy`, `scipy`, `pyyaml`, `pandas`, and `wandb` (tracking; can run in offline/disabled mode for Phase 0).
- **Model loading strategy (per plan §4):** primary path is **TransformerLens** for Qwen dense models; keep an `nnsight` fallback for models TransformerLens doesn't support. Write a thin adapter (`src/models.py`) so the rest of the code never imports TransformerLens or nnsight directly — it asks the adapter for "a model I can run and hook." This matters because later phases switch models (Qwen2.5-7B-Instruct, Qwen3-8B, Qwen3-14B) and we don't want call sites coupled to a backend.

**Dev model for Phase 0:** **Qwen3-1.7B** (TransformerLens-supported) OR **Qwen3-1.7B-Base** (raw-completion-friendly and aligned with Qwen-Scope SAEs for H5) OR **Qwen2.5-1.5B / Qwen2.5-3B** if Qwen3-1.7B gives any loading trouble. Pick whichever loads cleanly first; make it a config field, not a constant. Qwen3 models may require `trust_remote_code=True`.

**Base vs instruct decision:** do not let the sanity-gate prompt format silently decide the experiment model. The gate may use chat templates or alternate phrasing to prove competence in an instruct checkpoint. Phase 1 activation extraction may still use bare-completion prompts, chat-formatted prompts, or a base checkpoint, but that extraction-format/model decision must be recorded in `preregistration.md` before H1 starts.

**Numerics (per plan §4, non-negotiable even in Phase 0):** load weights in `bf16` for forward passes; **cast any cached activations to `fp32`**; **cast LM-head logits to `fp32` before computing anything from them** (Qwen's head is `bf16` and small differences vanish otherwise). Bake this into the extraction/logit utilities now so later phases inherit it.

---

## 2. Repository skeleton to create

Create this structure (matches plan §9). Empty `__init__.py` where needed; stubs are fine for files later phases own, but the four starred files must be **functional** in Phase 0.

```
xling-manifolds/
  README.md                      # short: what this is, how to run Phase 0
  pyproject.toml / requirements.txt
  .gitignore                     # MUST ignore cache/ and any large activation dumps
  configs/
    phase0_dev.yaml          (*) # the Phase 0 run config (model, concepts, positions, paths)
  concepts/
    days.yaml                (*) # value registry EN/ZH + verified tokenizations (you generate)
    years.yaml               (*) # same, for years
  templates/
    days_en.txt                  # >=10 syntactically varied EN templates + readout suffix
    days_zh.txt                  # >=10 syntactically varied, natural ZH templates + readout
    years_en.txt
    years_zh.txt
  src/
    __init__.py
    models.py                (*) # backend-agnostic loader + residual-stream hook interface
    tokenization.py          (*) # verify & record tokenizations; compute concept-span + readout positions
    extract.py               (*) # activation extraction + fp32 on-disk cache keyed by run_id
    metrics.py               (*) # logit-diff utilities (fp32), accuracy, per-language logit normalization
    sanity.py                (*) # the bilingual-competence gate harness
    align.py                     # STUB (Phase 1) — leave a docstring describing intended contents
    steer.py                     # STUB (Phase 2)
    patch.py                     # STUB (Phase 3/4)
    spherical.py                 # STUB (Phase 4)
    sae.py                       # STUB (Phase 5)
  cache/                         # gitignored; created at runtime
  results/
    phase0/                      # sanity-gate outputs land here
  preregistration.md         (*) # you scaffold it; humans fill the final thresholds
  notebooks/                     # empty; exploration only later
```

Starred (`*`) = must work in Phase 0. Unstarred `src/` files = create as stubs with a one-paragraph docstring stating their future responsibility (from the plan), so the architecture is visible but no behavior is faked.

---

## 3. Conventions to enforce (from plan §9 — apply from the first commit)

- **Config-driven, not hardcoded.** Every Phase 0 run is driven by `configs/phase0_dev.yaml`. Model name, concept list, extraction positions, prompt counts, and output paths are all config fields. No magic constants in code.
- **Position is a config field, never hardcoded.** See §5 below.
- **Cache-poisoning guard.** Cached activation filenames MUST embed a `run_id = <git-commit-hash>_<config-hash>`. If code or config changes, the key changes, so stale activations can't silently feed new code. Provide a `utils` helper that computes this. Never key the cache on config alone.
- **Determinism.** Fix all seeds (torch, numpy, python `random`). Pin the model revision/commit hash in the config. Record dtype in run metadata.
- **Every run writes a manifest.** A small JSON in `results/phase0/` per run: timestamp, git SHA, config hash, model name+revision, dtype, device, and the resolved config. This is how we reproduce numbers later.
- **wandb optional in Phase 0** (offline/disabled is fine) but wire the hook so later phases can flip it on.

---

## 4. `src/models.py` — backend-agnostic model + hooks (FUNCTIONAL)

Implement a small interface that hides TransformerLens vs nnsight:

- `load_model(name: str, revision: str, dtype="bf16", device="cuda") -> ModelHandle`
- `ModelHandle` must expose, at minimum:
  - `tokenize(text: str) -> list[int]` and a way to get token strings (for tokenization verification).
  - `run_with_resid_cache(prompts: list[str], layers: list[int], positions: ...) -> activations` — returns residual-stream activations at the requested layers and token positions. **Return `fp32`.**
  - `get_logits(prompt: str) -> fp32 tensor` — final-position logits, cast to `fp32`.
  - `n_layers`, `d_model`, and the residual-stream hook-point naming for the chosen backend.
- Internally: if `name` is TransformerLens-supported, use `HookedTransformer`; else use nnsight `LanguageModel`. Expose the *same* methods either way.

Keep it minimal — Phase 0 only needs residual-stream reads and final logits. Do **not** build a general hook framework; later phases will extend this deliberately.

---

## 5. `src/tokenization.py` — verify tokenizations & resolve positions (FUNCTIONAL)

This is the heart of Phase 0's correctness, because of the EN/ZH tokenization asymmetry (plan §5).

Implement:
- `verify_concept_tokenizations(concept_registry, model_handle)`: for every concept value in both languages, tokenize it in context of each template, record the token ids, the token strings, and the **token count**. Write these back into the concept registry YAML (the `*_tok` fields). **Do not assume tokenizations — emit the actual ones.**
- `resolve_positions(prompt, concept_value, language, template) -> dict`: return the token index of (a) the **readout token = first token of the prompt suffix, immediately AFTER the concept span** [PRIMARY], (b) the **last token of the concept span** [comparison], and (c) the index range of the full concept span (for the mean-over-span comparison). These three positions are what Phase 1's position-sensitivity analysis will use; Phase 0 just needs to compute them correctly and expose them.

**Why the readout token is primary (plan §5):** at the token after the concept, the model has finished composing the concept and must hold it to predict the answer — the most likely site of a language-agnostic representation before vocabulary routing. Reading inside a multi-token Chinese span (e.g. 三 in 星期三) risks capturing "the number three," not "Wednesday."

Emit a human-readable report (`results/phase0/tokenization_report.md` or `.csv`): per concept value, the EN and ZH token counts and the resolved positions, so a human can eyeball the asymmetry.

---

## 6. Concept registry + templates (DATA — you generate, humans review)

### 6.1 Concept registry (`concepts/days.yaml`, `concepts/years.yaml`)

Single source of truth mapping each concept value to both languages plus verified tokenizations and the EN↔ZH alignment. Schema (per plan §6):

```yaml
concept: days
geometry: circle          # expected topology (for later phases)
values:
  - id: mon
    index: 0              # ordinal position (defines the EN<->ZH value matching)
    en: "Monday"
    zh: "星期一"
    zh_variant: "周一"     # collect the common variant too
    en_tok: null          # filled by tokenization.py
    zh_tok: null          # filled by tokenization.py
  - id: tue
    index: 1
    en: "Tuesday"
    zh: "星期二"
    zh_variant: "周二"
    ...
readout_tokens:           # for later logit-diff metrics (Phase 2); collect now
  en: ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
  zh: ["星期一","星期二","星期三","星期四","星期五","星期六","星期日"]
```

- **days:** all 7, EN + ZH (星期一…星期日) and the 周一…周日 variant.
- **years:** a fixed range (default **1900–2025**, configurable). EN value "1985"; ZH value "1985年". Record both with and without 年 if tokenization differs meaningfully — note it in the report. `geometry: line`.

The `index` field is the ground-truth EN↔ZH value matching that ALL later phases rely on (Monday↔星期一 because both are index 0). Keep it in the data, not in code.

### 6.2 Templates (`templates/<concept>_<lang>.txt`)

≥10 templates per concept per language, each with a `{value}` slot and a defined **readout suffix** (the text after the value that elicits the answer, e.g. for days EN: `"... What day is it? It is"` → readout tokens are the day names). Requirements from plan §5/§9:

- **Vary syntax, not just filler.** For Chinese (limited word-order flexibility), this means restructuring whole sentences: "今天是X。" / "今天星期几？是X。" / "X是今天。" — not swapping adjectives.
- **Every Chinese template must be grammatically natural.** Awkward ZH deflates later alignment.
- **Back-translation check:** for each ZH template, produce its EN back-translation as a comment in the file (or a sidecar) so a human reviewer can flag unnatural/mistranslated templates. Flag, don't silently fix.
- Keep the concept value at a position where a clean concept-span + readout token exist (so `tokenization.py` can resolve positions).

**Hand these to a Chinese-reading human for review before Phase 1.** Note in the README that template naturalness is a human-gated checkpoint.

---

## 7. `src/extract.py` — activation extraction + cache (FUNCTIONAL)

- `extract_concept_activations(concept, language, layers, position_kind, config) -> cached tensor`:
  for each value, run its N templates through `models.run_with_resid_cache` at the requested layers and the resolved position (`position_kind` ∈ {`readout`, `last_concept`, `span_mean`}), average over templates → one `fp32` vector per (value, layer). Cache to `cache/<run_id>/<concept>_<language>_<position_kind>.pt` (or `.npy`), with a sidecar JSON recording shape, layers, position_kind, value order, and the source config hash.
- **Cache discipline:** check for an existing valid cache (matching `run_id`) before recomputing; never recompute silently; log cache hits/misses.
- Phase 0 only needs to extract for the dev model, days + years, at the readout position (plus optionally the two comparison positions to prove the position machinery works). It does **not** analyze them — it just proves extraction + caching works end-to-end and the shapes are right.

Sanity assertion: extracted tensor shape == (n_values, n_layers, d_model), dtype fp32, no NaNs/Infs.

---

## 8. `src/metrics.py` — logit utilities (FUNCTIONAL, used by sanity gate)

Phase 2 will lean on these; build them now because the sanity gate needs the logit path:

- `target_logits(prompt, target_tokens, model_handle) -> fp32 dict`: final-position logits for the given target tokens, **fp32**.
- `logit_difference(prompt, token_a, token_b) -> float` (fp32).
- `normalized_logit_difference(prompt, target_vocab, token_a, token_b) -> float`: the raw logit diff divided by the **std of logits over the concept vocabulary in that language** (plan §7/Concern #5 — prevents per-language token-entropy artifacts). Phase 0 can implement and unit-test it on toy inputs even though it's mainly a Phase 2 tool.
- `top_k_accuracy(prompt, correct_token, k) -> bool`: secondary sanity metric.

Multi-token targets: many ZH day/year tokens are multi-token. Define and document a consistent convention (e.g., score the first token of the target, OR sum log-probs over the target's tokens). Pick one, document it in a docstring, use it everywhere. State the choice in `preregistration.md`.

---

## 9. `src/sanity.py` — THE BILINGUAL-COMPETENCE GATE (FUNCTIONAL, the deliverable)

This produces the go/no-go decision. For the dev model, days + years, both languages:

1. For each concept value, build a direct elicitation prompt in each language (e.g. EN: "Today is Monday. Tomorrow is" → expect "Tuesday"; ZH equivalent). Use the simplest unambiguous prompts; this is testing the *model*, not our templates.
   - For instruct checkpoints, include a diagnostic mode that can compare raw completion, alternate bare-completion phrasing, and the model's chat template. The competence gate only needs to prove the model can perform the task honestly; it does not have to use the same prompt format later chosen for activation extraction.
2. Score whether the model gets it right, using `metrics.py` (top-1 / top-k accuracy and the correct-vs-adjacent logit difference).
3. Aggregate per (concept × language): accuracy, mean logit diff, mean normalized logit diff.
4. Write `results/phase0/sanity_report.md` (+ a CSV): a table of per-concept, per-language competence, plus the per-language token-count summary from the tokenization report, plus a clear **PASS/FAIL verdict per the gate criterion below**.

**Gate criterion (state it in the report):**
- **PASS** if the dev model answers both concepts in **both** languages at clearly-above-chance accuracy (suggest a provisional bar of ≥80% top-1 on days and ≥80% on a coarse year task, but the human sets the final bar — surface the numbers, recommend a verdict, let a human confirm).
- **FAIL / INVESTIGATE ELICITATION** if one cell fails in a way that contradicts the surrounding evidence (for example, a constant high-prior answer with near-zero margins while the same model passes the same language on another concept and the same concept in another language). In this case, run the prompt-format diagnostic before spending on a larger model.
- **FAIL / ESCALATE** if a language or concept is genuinely weak after the elicitation diagnostic (or if failures are diffuse rather than format-shaped): the cross-lingual question is ill-posed at this size → the recommendation is to escalate to a larger model (Qwen2.5-7B-Instruct) before Phase 1. Do not paper over a failure; report it plainly.

This preserves plan §10's gate intent while adding one post-run refinement: distinguish a real competence failure from an elicitation artifact before escalating compute.

---

## 10. `preregistration.md` — Phase 0 already determines:

- Dev model + revision (fill from the run).
- Base-vs-instruct decision for Phase 1, including whether the dev model is chosen for TransformerLens convenience, raw-completion behavior, or Qwen-Scope SAE alignment.
- Gate prompt format vs Phase 1 extraction prompt format. If the gate uses a chat template or alternate phrasing to prove competence, explicitly record whether activation extraction will use chat-formatted prompts, bare-completion prompts, or a base checkpoint.
- **Primary extraction position = readout token (post-concept)**; comparison positions listed.
- Multi-token target-scoring convention (fill from your §8 choice).
- Pre-registered PRIMARY ENDPOINTS (copy the two from plan §8; mark layer/threshold `TODO(human)`).
- Shape-intrinsic vs embedding-dependent metric split, null model, concept controls (`TODO(human)` thresholds).
- Logit-diff normalization method (fill from §8).
- Seeds used.

The point: by end of Phase 0 the prereg is a real file capturing every decision Phase 0 fixed, with only human-judgment thresholds left as TODOs.

---

## 11. Acceptance criteria (Phase 0 is "done" when ALL hold)

1. `python -m src.sanity --config configs/phase0_dev.yaml` runs end-to-end and writes `results/phase0/sanity_report.md` with a PASS/FAIL verdict.
2. The dev model loads through `src/models.py` via the backend adapter; switching the model name in the config swaps backends without touching call sites.
3. `concepts/days.yaml` and `concepts/years.yaml` exist, are populated with EN/ZH values + the `index` alignment, and have **real** tokenizations filled in by `tokenization.py` (not `null`).
4. `results/phase0/tokenization_report.{md,csv}` shows per-value EN vs ZH token counts and resolved readout/last-concept/span positions.
5. `src/extract.py` produces a correctly-shaped (`n_values, n_layers, d_model`), fp32, NaN-free cached activation tensor for at least days-EN and days-ZH at the readout position, with a `run_id`-keyed filename and a sidecar manifest.
6. Re-running with unchanged code+config hits the cache (logged); changing code changes the `run_id` and forces recompute.
7. `metrics.py` logit utilities operate in fp32 and have at least minimal unit tests (e.g., logit diff of a token with itself is 0; normalized variant runs).
8. `preregistration.md` exists, with Phase-0-determined fields filled and human-judgment thresholds marked `TODO(human)`, including the dev-model and extraction-format decisions.
9. Every run wrote a reproducibility manifest (git SHA, config hash, model revision, dtype) to `results/phase0/`.
10. `.gitignore` excludes `cache/`; no large activation dumps are committed.

Before Phase 1 starts, also close these handoff blockers:

- A native Chinese reader has signed off that the ZH templates are natural. Back-translations and automated review are useful triage, not a substitute for this check.
- The completed Phase 0 baseline has been committed before diagnostic/model-switch changes are made, so later comparisons have a clean provenance boundary.
- If the EN-days artifact is discussed later, it is described as an elicitation artifact diagnosed and controlled with the confirmatory prompt-format numbers, not buried as an unexplained failed gate.

---

## 12. Explicit non-goals for Phase 0 (do NOT do these yet)

- No PCA, Procrustes, CKA, distance-matrix correlation, or any H1 alignment analysis.
- No steering vectors, ActAdd, geodesic/spherical steering (H2/H3).
- No activation patching, denoising/noising (H4).
- No SAEs, Ising grouping (H5).
- No multi-model runs — Phase 0 is the dev model only. (Leave the adapter ready for it, but don't run 7B/8B/14B.)
- Don't optimize performance or parallelize beyond what's trivially correct; correctness and a clean extraction/caching interface matter more than speed at this stage.

If you finish early, the highest-value extra is **hardening and testing** the extraction/caching/tokenization layer (more unit tests, edge cases in position resolution for multi-token ZH values) — because every later phase depends on it — rather than starting Phase 1 analysis.

---

## 13. Where to ask vs. decide

- **Decide autonomously:** repo layout details, function signatures, the backend-adapter internals, test structure, the multi-token scoring convention (just document it), provisional sanity bars (surface numbers + recommend).
- **Flag for a human (write into the report/README, don't block):** final PASS/FAIL bar; any case where the dev model is competent in one language but not the other; Chinese template naturalness (needs a Chinese reader); the final pre-registration thresholds. These are judgment calls the plan reserves for humans.

**Verify any third-party specifics against primary sources** (exact TransformerLens model names, whether the chosen Qwen needs `trust_remote_code`, Qwen tokenizer behavior) rather than trusting this document's summaries — the plan and this handoff are guides, not citable ground truth.
