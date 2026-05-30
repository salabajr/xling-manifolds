# Pre-Registration — Cross-Lingual Concept Manifolds

This file fixes the decisions made in **Phase 0** before any H1–H5 analysis is run. Fields marked
`TODO(human)` are judgment calls the research plan reserves for a human (handoff §10/§13) and must
be filled **before** the corresponding analysis phase. Everything else below is locked by Phase 0.

> Source of truth for endpoint *wording* and the full metric battery is the research plan §7/§8.
> This scaffold mirrors those sections; copy the exact endpoint statements from plan §8 into the
> `TODO(human)` slots.

---

## 1. Model (locked by Phase 0)

- **Dev model:** `Qwen/Qwen3-1.7B` (instruct/post-trained; in TransformerLens `OFFICIAL_MODEL_NAMES`).
  - Architecture (verified): 28 layers, `d_model=2048`, `vocab≈151936`, native bf16.
  - **Pinned revision (full SHA):** `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
  - Backend: TransformerLens (`from_pretrained_no_processing`, faithful residual stream / no lossy
    bf16 LayerNorm folding). nnsight is the fallback for non-TL models.
  - Base alternative (flagged for humans): `Qwen/Qwen3-1.7B-Base` — better raw completion + the
    checkpoint the Qwen-Scope SAEs target; needs `backend: nnsight`. `TODO(human)`: choose
    base-vs-instruct for Phase 1+ and record whether this choice is driven by TransformerLens
    convenience, raw-completion behavior, or SAE alignment.
  - `TODO(human)`: record the Phase 1 extraction prompt format separately from the gate prompt
    format. A chat-template or alternate-phrasing gate diagnostic proves competence, but should
    not silently determine whether H1 extraction uses chat-formatted prompts, bare-completion
    prompts, or a base checkpoint.
- **Numerics:** weights bf16 (GPU); **all cached activations and logits cast to fp32** before any
  computation. (Local CPU runs use fp32 weights — strictly more precise.)

## 2. Extraction position (locked)

- **PRIMARY = `readout`** — the first token of the prompt suffix, immediately AFTER the concept span.
  Rationale: the model has finished composing the concept and must hold it to predict what comes
  next — the most likely site of a language-agnostic representation before vocabulary routing.
- **Comparison positions:** `last_concept` (last token of the span) and `span_mean` (mean over the
  span). Reading *inside* a multi-token Chinese span (e.g. `三` in `星期三`) risks capturing "three",
  not "Wednesday" — hence the readout token is primary.
- Position is a config field (`extraction.primary_position`), never hardcoded.

## 3. Multi-token target-scoring convention (locked)

- **`sum_logprob`** — score a target by the **sum of log-probs over its tokens** (teacher-forced
  continuation), located by character offset. **NOT first-token**, because the Qwen tokenizer splits
  Chinese day words as `星期 | X` — all seven share their first token `星期` and differ only at the
  2nd token, so first-token scoring cannot distinguish them. Years are per-digit (`1985 -> 1,9,8,5`),
  also multi-token. (Verified on the real tokenizer.)
- Implemented in `src/metrics.py` (`sequence_logprob`, `closed_set_accuracy`); used everywhere.

## 4. Logit-difference normalization (locked)

- **Normalized logit difference** = `(logit_a − logit_b) / std(logits over the concept vocabulary in
  that language)` (handoff §8; plan Concern #5). Normalizing by the per-language spread removes the
  per-language token-entropy artifact. For multi-token targets the analogue is the
  **margin** `score_correct − score_best_distractor`, normalized by the std of candidate scores.
- Implemented in `src/metrics.py` (`normalized_logit_difference`, `closed_set_accuracy`→`norm_margin`).

## 5. Determinism (locked)

- **Seed = 0** (config `seed`), applied to `random`, `numpy`, `torch` via `utils.set_all_seeds`.
- **`run_id = <code_revision>_<config_hash>`** embedded in every cache filename + manifest.
- Every run writes a reproducibility manifest to `results/phase0/` (git SHA, config hash, model
  name+revision, dtype, device, library versions, resolved config).

## 6. Concepts & alignment (locked)

- Concepts: `days` (geometry: circle, 7 values) and `years` (geometry: line, 1900–2025, configurable).
- EN↔ZH alignment is the registry `index` field (Monday↔星期一 because both are index 0). It lives in
  the data, not in code.
- ZH variant (`周X`) is collected alongside `星期X`.
- Chinese template naturalness is a **`TODO(human)`** review checkpoint (`templates/*_zh.txt` carry
  back-translations).

## 7. Phase 0 gate (the only result Phase 0 produces)

- **Day task:** cyclic successor/predecessor, closed-set top-1 over 7 days (chance 1/7).
- **Year task:** successor, closed-set top-1 over a ±`candidate_window` year window.
- **Provisional bar:** ≥ 80% per concept per language. `TODO(human)`: final PASS/FAIL bar.
- **PASS** iff both concepts clear the bar in BOTH languages.
- **FAIL/INVESTIGATE ELICITATION** if a single weak cell contradicts surrounding evidence and has
  a prompt-format failure shape. Run status: EN-days weak (36%) while ZH-days, EN-years, and
  ZH-years pass; failures collapsed toward a constant "Wednesday".
  - **RESOLVED (diagnostic, job 25107, `src/diagnose.py` → `results/phase0/elicitation_diagnostic.md`):**
    on the SAME instruct model, the native **chat template recovers EN-days to 100%/100%** (vs
    raw-completion 36%, alt-phrasing 43%/71%); open-vocab, chat-template predicts the exact
    successor for all 7 days. **Confirmed elicitation artifact — NOT a capacity limit. Do NOT
    escalate to 7B.**
- **FAIL/ESCALATE** only if a language or concept remains genuinely weak after the elicitation
  diagnostic, or failures are diffuse rather than format-shaped. Escalation target:
  `Qwen2.5-7B-Instruct`. `TODO(human)`: confirm verdict + escalation. (Per the diagnostic above,
  escalation is currently NOT indicated.)

---

## 8. PRE-REGISTERED PRIMARY ENDPOINTS (H1+ — `TODO(human)`, copy exact wording from plan §8)

> These bind the later phases. Fill the layer / effect-size / threshold blanks from plan §8 BEFORE
> running the corresponding analysis. Do not retrofit thresholds after seeing results.

- **Primary endpoint 1 — `TODO(human)`** (e.g. cross-lingual alignment of the day manifold at layer
  `TODO`, measured by `TODO` exceeding `TODO` relative to the null model).
- **Primary endpoint 2 — `TODO(human)`** (e.g. causal cross-lingual patching effect at the readout
  position at layer `TODO`, logit-difference shift ≥ `TODO`).

## 9. Metric battery & controls (H1+ — `TODO(human)` thresholds)

- **Shape-intrinsic vs embedding-dependent split:** shape-intrinsic (RSA / distance-matrix
  correlation, CKA, Procrustes residual) vs embedding-dependent (raw cosine / linear map quality).
  Report both; the primary claim rests on shape-intrinsic measures. `TODO(human)`: thresholds.
- **Null model:** shuffled EN↔ZH value correspondence (break the `index` matching). `TODO(human)`:
  significance criterion vs null.
- **Concept controls:** within-concept ordinal structure (days are cyclic, years linear) must be
  recovered above the null; report a non-cyclic control. `TODO(human)`: thresholds.

## 10. Run record (filled per run)

- Phase 0 run: see `results/phase0/manifest_*.json` and `results/phase0/sanity_report.md` for the
  resolved config, run_id, model revision, dtype, and the produced verdict.
