# Pre-Registration — Cross-Lingual Concept Manifolds

This file fixes the decisions made in **Phase 0** before any H1–H5 analysis is run. Fields marked
`TODO(human)` are judgment calls the research plan reserves for a human (handoff §10/§13) and must
be filled **before** the corresponding analysis phase. Everything else below is locked by Phase 0.

> Source of truth for endpoint *wording* and the full metric battery is the research plan §7/§8.
> This scaffold mirrors those sections; copy the exact endpoint statements from plan §8 into the
> `TODO(human)` slots.

---

## 1. Model (Phase 0 dev model; Phase 1 dev model DECIDED below)

- **Phase 0 gate dev model:** `Qwen/Qwen3-1.7B` (instruct; TransformerLens). Pinned SHA
  `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. 28 layers, `d_model=2048`, `vocab≈151936`, bf16.

- **Phase 1 dev model — DECIDED (2026-05-30): `Qwen/Qwen3-1.7B-Base` + PLAIN (bare-completion)
  extraction.**
  - Pinned base SHA: `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`. Backend: **nnsight** (base is NOT
    in TransformerLens `OFFICIAL_MODEL_NAMES`; same architecture as the instruct checkpoint).
  - **Reasoning (decided on H1 merits, not on what made the gate green):** the chat template is what
    let the *instruct* model pass the gate, but extracting activations from chat-wrapped prompts means
    the EN and ZH chat wrappers tokenize differently and contaminate the core EN-vs-ZH comparison
    (plan §5 confound). The base model takes plain prompts natively, so the confound disappears at the
    source rather than needing a control. Bonus: base is the Qwen-Scope SAE target for H5.
  - **Extraction format = bare-completion** (the `templates/*.txt` as-is; no chat template). Recorded
    separately from the gate format, per the handoff's "don't let the gate format silently decide
    extraction" requirement.
  - Trade-off accepted: dev (base) ≠ primary (Qwen2.5-7B-Instruct), i.e. we cross the base/instruct
    line between dev and primary. Acceptable (different stages); flagged so Phase 1 watches for
    representation-placement surprises.
  - **Precondition §0.1 (re-validation) — OUTCOME (2026-05-30, slurm job 25160): DID NOT pass.**
    Base+plain gate: days-EN **21%** ❌, days-ZH 100% ✅, years-EN 100% ✅, years-ZH 100% ✅
    (`results/phase0_base/sanity_report.md`). A follow-up diagnostic (job 25170,
    `results/phase0_base/elicitation_diagnostic.md`) showed the EN-days weakness is **NOT** a phrasing
    artifact — raw/alt/chat all ~14-29% on base — i.e. this 1.7B *base* model genuinely struggles with
    English day-succession *behavior*, while nailing ZH-days and EN-years (and the instruct sibling
    does EN-days 100% via chat). **Decision (human, 2026-05-30):** proceed to Phase 1 marked
    PRELIMINARY, because the gate tests next-token *behavior* whereas H1 measures representation
    *geometry* — run Phase 1 to measure the EN day-map directly rather than infer it from the quiz.
    A parallel instruct+plain run (`configs/phase1_instruct.yaml`) is included to test whether the weak
    EN day-map is base-specific. **Phase 1 outputs remain PRELIMINARY** until `met` is flipped.
  - **Precondition §0.3 (ZH-template native-reader sign-off): CLEARED 2026-05-30** — a Mandarin
    speaker confirmed `templates/days_zh.txt` / `years_zh.txt` / `fluency_zh.txt` read naturally
    (one minor back-translation edit, days_zh line 27). `zh_template_signoff: true`.
  - **Precondition §0.1 re-validation — resolved BY GEOMETRY (human to confirm):** the behavioral
    gate did not pass EN-days on base+plain, but the Phase 1 run directly showed the EN day-ring is a
    clean closed curve, shape-shared with ZH above the null (`results/phase1/h1_report.md`). The gate
    failure is a known elicitation artifact, not a representational gap, so the re-validation INTENT
    (usable day representations in both languages) is satisfied. `dev_model_revalidated: by_geometry`.
  - **Remaining before flipping `met: true` (→ drop PRELIMINARY):** (a) designate + run the negative
    control concept (§9); (b) fill the pre-registered thresholds (§8/§9).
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
- Chinese template naturalness: **CLEARED 2026-05-30** (Mandarin-speaker sign-off; minor BT edit on
  days_zh line 27). Was a `TODO(human)` review checkpoint (`templates/*_zh.txt` carry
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

## 8. PRE-REGISTERED PRIMARY ENDPOINTS

> Status note: these are pre-registered for the CONFIRMATORY runs (primary model Qwen2.5-7B-Instruct
> and scale-ladder validation). The dev-model Phase 1 run is exploratory/PRELIMINARY and does not
> count as confirmatory. Thresholds below were fixed before the confirmatory runs.
>
> **Pre-registered position on the behavioral gate (recorded 2026-05-30):** H1 may be reported as
> CONFIRMATORY even though the base+plain Phase-0 day-gate FAILED behaviorally (EN-days ~21%), because
> H1 tests **representational geometry**, not **elicited next-token behavior** — and these were shown
> to dissociate (a clean closed EN day-ring coexists with weak day-succession behavior). The
> confirmatory endpoint is the geometric one (RSA ≥ 0.50 AND p < 0.001), evaluated on the confirmatory
> model; the behavioral gate is NOT a gate on H1's confirmatory status.

> **AMENDMENT 2026-05-31 (recorded BEFORE the confirmatory 7B run; reason: a dev-run review found a
> metric error).** The original Primary endpoint 1 specified **cosine** distance. Cosine distance is
> **not invariant to a point-cloud translation**, and Phase-1 found a large EN↔ZH **language-offset** (a
> translation) — so raw-cosine RSA conflates shape with that offset (on the dev run, centering moved the
> cosine RSA by Δ=0.10: euclidean 0.68, centered-cosine 0.88 vs raw 0.78). This amendment therefore:
> (1) makes the **canonical** primary-endpoint distance a **translation-invariant** one — **Euclidean**
> (or centered-cosine) — and the verdict is taken on the canonical; (2) **retains the original cosine
> endpoint**, reported side-by-side, for pre-registration continuity; (3) adds the **order-aware ring
> test** as the topological endpoint (replacing bare ring-closure, which is order-privileged); (4) makes
> the **noun-floor saturation gate (<0.30)** a hard precondition on any RSA-magnitude claim, and adds the
> **days−control RSA gap** as a reported endpoint. NOTE: correlation distance is **not** translation-
> invariant for a cloud shift (it is per-vector) and is NOT a valid canonical — Euclidean/centered only.

- **Primary endpoint 1 — Shared day-manifold shape (H1) [AMENDED].**
  Cross-lingual alignment of the day-of-week manifold at the **peak-alignment layer selected on a
  held-out split** (not the test split), measured by **EN↔ZH distance-matrix (RSA) correlation
  (Spearman, index-matched)** on the **readout-token** position, **≥ 0.50** AND **exceeding the
  label-shuffled null at p < 0.001** (≥ 1000 shuffles; primary uses 2000). The endpoint is met only if
  BOTH conditions hold **on the CANONICAL translation-invariant distance (Euclidean / centered-cosine)**.
  The original **cosine** result is reported alongside for continuity but does NOT define the verdict.

- **Primary endpoint 1b — Days-specific topology (order-aware ring) [ADDED].**
  The semantic day-order traces a **special-short closed tour** vs a permutation null of random orderings
  (lower-tail p), in **BOTH** languages, at **p < 0.001** (≥ 1000 random orderings) — AND a structured
  control (kinship) does NOT pass. This is the order-sensitive, RSA-independent topological endpoint
  (bare ring-closure is order-privileged and is demoted to a secondary descriptor).

- **Endpoint 1c — Saturation precondition + gap [ADDED].**
  No RSA-magnitude claim stands unless the **noun floor RSA < 0.30** (saturation gate). The
  **days − kinship RSA gap** is reported; days RSA that is not above a structured control is labeled
  exploratory, not a positive.

- **Primary endpoint 2 — Causal cross-lingual steering (H2; Phase 2).**
  Cross-lingual steering of a **linear** concept (years or age — chosen because circular concepts are
  predicted to fail under naive additive steering), EN→ZH, at the pre-registered layer, measured by
  **normalized logit-difference shift ≥ 1.0 SD** (raw logit-diff divided by the std of logits over
  the concept vocabulary in the target language), AND exceeding the **equal-norm random-vector
  control** at p < 0.01. Accuracy reported as a secondary sanity check.

> **§H2 AMENDMENT (recorded 2026-06-01, BEFORE the rerun; reason: the first 7B steering run surfaced a
> sharper hypothesis than the original prediction).** The original "days resists naive steering" framing
> was too coarse. First-run data: years steers cleanly cross-lingually (beats random + unrelated, ≈
> within-language, off-target preserved); days produced LARGER effects than years (0.66→2.09) but BROKE
> off-target preservation at every coefficient (KL up to 2.34). So days does not *resist* — the naive
> off-manifold chord **steers violently while destroying fluency**. The reframed, sharper hypothesis:
> *off-manifold steering of a circular concept is DESTRUCTIVE, not weak; a norm-matched on-manifold
> (geodesic) step should steer days while PRESERVING off-target.*
>
> **PRE-COMMITTED interpretation grid (fixed before the rerun — do not move after seeing numbers):**
> 1. years clean **AND** days-geodesic preserves off-target where the naive chord breaks it ⇒
>    **geometry-dictated steering** (off-manifold = destructive; on-manifold necessary). Strongest
>    outcome; motivates H3 (spherical steering).
> 2. years clean **AND** days breaks off-target under BOTH naive and geodesic ⇒ circular concept **not
>    cleanly steerable by additive methods** (honest negative paired with the years positive).
> 3. years clean **AND** days steers cleanly (beats random + off-target preserved) at some LOWER
>    coefficient ⇒ days IS steerable but needs gentler steering (dissociation = coefficient-sensitivity).
> 4. years clean **AND** days shows no effect beating control at any coefficient ⇒ the original
>    *resistance* dissociation.
> Gate requires **degradation ≠ resistance**: a concept that "fails" with a large effect + broken
> off-target is DESTRUCTION (cases 1/2), not resistance (case 4). The verdict must not conflate them.
> Years is the known-good ANCHOR: it must reproduce its clean result, else a refactor bug is suspected.

## 9. Metric battery & controls

- **Shape-intrinsic vs embedding-dependent split.** The primary claim rests on shape-intrinsic
  measures.
  - *Shape-intrinsic (primary):* RSA / distance-matrix correlation **≥ 0.50** above null;
    CKA (linear and RBF) **≥ 0.60**; intrinsic dimensionality of EN and ZH point clouds within
    **±1** of each other and consistent with the expected topology (days ≈ 2, years ≈ 1).
  - *Embedding-dependent (reported, NOT gating):* raw (uncentered) cross-lingual decoding r, and
    centered cross-lingual decoding r. **Interpretation rule:** a LARGE gap between high shape-intrinsic
    correlation and LOW raw-decoding r is the "shared shape, differently embedded" finding, not a
    failure. Report the centered-vs-uncentered pair explicitly; do not gate on raw decoding.

- **Null model.** Shuffled EN↔ZH value correspondence (break the `index` matching), ≥ 1000 shuffles.
  **Significance criterion: real metric in the top 0.1% of the null distribution (p < 0.001),
  reported as a z-score / percentile.** This binds every shape-intrinsic metric reported as a result.

- **Concept controls.**
  - *Positive / structure recovery:* the concept's ordinal structure must be recovered above null via
    the **order-aware ring test** (semantic order is a special-short closed tour vs a permutation null,
    p < 0.001) in BOTH languages — days cyclic, years monotone (a line is also a short tour). Bare
    simple-closed-curve closure is a secondary descriptor only (order-privileged). Within-language
    ordinal-prediction r ≥ 0.70.
  - *Floor / saturation gate (REQUIRED): `nouns`* — arbitrary unrelated concrete nouns, index-matched
    EN↔ZH, no shared structure. Must show distance-matrix correlation **< 0.30** (near-null). If the
    floor scores high, the metric **spuriously aligns unstructured vocab → saturated/broken**, and no
    positive geometry claim stands until recalibrated. This is the absolute saturation gate.
  - *Structure-specificity control: `kinship`* (NOT a "< 0.30 negative control"). Relational but
    non-ordinal; the **informative quantity is the kinship-vs-days/years GAP**, not kinship's absolute
    value. Pre-committed interpretation grid:
    - noun floor near-null **AND** kinship **clearly below** days/years ⇒ the days/years signal is
      **structural** (the metric tracks ordinal/relational geometry, not generic semantics);
    - kinship **comparable to** days/years ⇒ the metric tracks **generic shared semantics** and the
      geometry claim is **weaker** — report honestly either way;
    - 1:1 mapping handled per `concepts/kinship.yaml` (English age-modifier forms where Chinese
      lexicalizes; bare brother/sister and other 1-to-many terms excluded — no silent mis-pairing).

## 10. Run record (filled per run)

- Phase 0 run: see `results/phase0/manifest_*.json` and `results/phase0/sanity_report.md` for the
  resolved config, run_id, model revision, dtype, and the produced verdict.
