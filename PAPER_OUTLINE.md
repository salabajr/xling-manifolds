# Paper Outline — Cross-Lingual Concept Manifolds

**Working title:** *Readable, Usable, Steerable: Shared Cross-Lingual Concept Geometry and a
Geometry-Aware Steering Primitive in a Multilingual LLM.*

**Status of every result: PRELIMINARY (`met=false`).** Headline model **Qwen2.5-7B-Instruct**, injection/
readout layer 19 (H2/H3) / held-out-selected layer (H1). Dev/cross-scale companion: Qwen3-1.7B-Base.
This is a drafting skeleton: each section gives the **CLAIM** (with the exact, defensible numbers), the
**SOURCE** doc/section to pull prose from, the **TABLE/FIGURE** slot (real file paths), and **TO-WRITE**
gaps. Honesty guardrails are inlined — do not let the abstract drift past them.

> **Three honesty guardrails that must survive into the final text:**
> 1. **H1 does NOT confirm on the strict pre-registered bars** (RSA saturates cross-lingually). The
>    defensible positives are **RSA-independent** (decode co-location + order-aware ring topology).
> 2. **H3 is a QUALIFIED GO** — direction-dependent (days EN→ZH fails) and **not uniquely circular**
>    (years also benefits). Never "H3 confirmed," "geometry dictates the intervention," or "on-manifold
>    solves days."
> 3. **`met=false` everywhere** — nothing is a confirmatory claim; a human ratifies.

---

## Abstract — TO-WRITE

Assemble from the three one-line results. The arc and the load-bearing numbers:
- **Readable:** a probe trained on day/year activations in one language reads them in the other
  *uncentered* (years ~0.995; **days 0.66–0.85 at 7B**, up from ~0.1 at 1.7B — *strengthens with scale*);
  days carries order-specific ring topology in both languages (order-aware p≈0.003; kinship control fails).
- **Methodological negative (a contribution, not a caveat):** cross-lingual **RSA magnitude saturates** —
  unstructured nouns align at ~0.46 EN↔ZH at both scales, and days RSA ≈ kinship RSA — so RSA magnitude is
  the *wrong instrument* for "shared manifold" claims.
- **Usable:** a steering vector built in one language causally moves the model's prediction in the other —
  cleanly for the **linear** concept (years, both directions, beats random + unrelated, ≈ within-language),
  fragilely for the **circular** concept (days steers but degrades fluency outside a narrow window).
- **Steerable:** a norm-preserving, on-manifold (spherical Slerp) intervention is a **cleaner steering
  primitive** than naive additive — most strikingly **days ZH→EN (clean ceiling 2.236 vs 0.578)** — but
  the benefit is **direction-dependent** (days EN→ZH fails) and **not uniquely circular** (years also
  improves). Power-checked (spherical preserves activation norm; additive does not).

**One-sentence contribution:** *we give a controlled, cross-lingual, causal account of how a multilingual
LLM represents two ordinal concepts — showing the geometry is cross-lingually readable and causally usable,
that magnitude-based similarity metrics saturate cross-lingually, and that a norm-preserving steering
primitive is cleaner than additive steering though only direction-dependently.*

---

## 1. Introduction — TO-WRITE (claims exist; narrative does not)

**Contributions (pull verbatim-ish, then write the connective tissue):**
1. Cross-lingual concept **sharing** is decode-confirmed for days & years and **strengthens with scale**
   (a small Platonic-convergence signal measured by decode-vs-scale, NOT RSA-vs-scale).
2. A **methodological negative**: cross-lingual RSA magnitude saturates (noun floor ~0.46 at both scales);
   the field's default similarity instrument cannot support shared-manifold magnitude claims.
3. **Causal usability** dissociates by concept geometry: linear (years) steers cleanly cross-lingually;
   circular (days) is steerable but fragile (coefficient-sensitive; off-manifold additive steering
   *destroys fluency*, it does not merely fail).
4. A **geometry-aware steering primitive** (norm-preserving spherical Slerp) is *cleaner* than additive —
   qualified, direction-dependent, not uniquely circular — established under a power check.

**SOURCE:** the three `PHASE{1,2,3}_METHOD_AND_FINDINGS.md` one-line results + bottom lines.
**TO-WRITE:** the single H1→H2→H3 narrative thread (the docs are siloed); the framing that the *negative*
(RSA saturation) is part of the contribution; a figure-1 teaser (use `h1_days_circle_en_zh` ring).

---

## 2. Related Work — TO-WRITE (reference slots)

- **Activation steering / ActAdd:** Turner et al. (additive steering; the baseline here).
- **Spherical / geometry-aware steering:** You, Deng, Chen — *Spherical Steering: Geometry-Aware Activation
  Rotation* (ICML 2026, arXiv 2602.08169; repo chili-lab/Spherical-Steering). **Note our deviations:** we
  omit their task-specific confidence gate (truthfulness-specific) and anchor at layer 19; this is
  concept-successor steering, not truthfulness — see Methods.
- **Concept geometry / circular & clock features:** the days-of-week ring / "clock" feature line (Engels et
  al.–style circular features); intrinsic-dimensionality of concept representations.
- **Cross-lingual / multilingual representations & the "shared semantic space" / language-neutral
  component** literature; the **Platonic Representation Hypothesis** (convergence with scale) — we report a
  decode-vs-scale signal consistent with it.
- **Representational similarity tooling:** RSA, CKA (Kornblith et al.), SVCCA, Procrustes — *and the
  saturation caveat we surface.*

---

## 3. Setup & Shared Methods — pull from PHASE0_HANDOFF.md + preregistration.md

**CLAIM/CONTENT:**
- **Model & numerics:** Qwen2.5-7B-Instruct (TransformerLens, bf16 weights → **fp32** for all
  activation/logit math); dev companion Qwen3-1.7B-Base (nnsight). One `ModelHandle` over three backends.
- **Concepts:** days (7, circle), years (linear), + controls kinship (relational, structure-specificity)
  and nouns (floor). Index-matched EN↔ZH registries; kinship 1:1 mapping handled honestly (excluded, not
  mis-paired).
- **Extraction position = readout token** (first token *after* the concept span) — reading inside a
  multi-token ZH span (`三` in `星期三`) would capture "three," not "Wednesday."
- **Multi-token scoring = sum of log-probs** (teacher-forced) — ZH day words `星期X` share their first
  token, so first-token scoring cannot separate them.
- **Determinism & reproducibility:** every run writes a manifest (code/source hash, config hash, model
  revision, dtype); activation cache keyed by `run_id = <code_hash>_<config_hash>` so stale activations
  never feed changed code.
- **Pre-registration discipline:** endpoints + thresholds fixed before confirmatory runs; amendments
  recorded with dates + reasons (the cosine→Euclidean translation-invariance fix; the §H2 reframe).
- **Controls philosophy (the spine):** every causal/representational claim is gated on a **random-equal-
  norm** control and (where relevant) an **unrelated-concept** control; the informative quantity is the
  **gap to controls**, not absolute magnitude.

**SOURCE:** `PHASE0_HANDOFF.md`, `README.md` §"Key design decisions," `preregistration.md` §§1–9.
**TO-WRITE:** condense into one ~1-page Methods; move the rest to Appendix A.

---

## 4. H1 — Shared Cross-Lingual Concept Geometry (Readability) — pull from PHASE1_METHOD_AND_FINDINGS.md §3–4

> **Honest headline:** strict bars NOT met; report the **reframe**. The held-out RSA is **0.657** (§3A),
> NOT the best-layer 0.78. Lead with the RSA-independent positives.

**CLAIM 4.1 — Decode co-location (primary positive, strengthens with scale):**
days 0.66–0.85 (7B, both directions) uncentered, up from ~0.1 at 1.7B; years ~0.995. → cross-lingual
*sharing* that does not depend on the saturated metric.
**CLAIM 4.2 — Days-specific ring topology (RSA-independent):** order-aware ring p≈0.003 in BOTH languages;
kinship control fails (~0.056). Days carries order-specific cyclic structure RSA cannot fake (at p<0.05).
**CLAIM 4.3 — Methodological negative:** noun-floor RSA ~0.46 at BOTH scales (gate was <0.30) → RSA
saturates cross-lingually; days RSA (0.85) ≈ kinship (0.85) → not days-specific.
**CLAIM 4.4 — Behavior↔geometry dissociation:** base model fails EN day-succession (~21%, across raw/alt/
chat) yet carries the ring geometry → behavioral failure *despite* representational structure.
**RETIRED (do not carry forward):** the shared language-offset axis — dev-only (cos 0.64→0.45, transfer
0.50→0.32 at 7B; per-concept centering at 7B).

**TABLES (from `reports/h1_report.md`, `tables/h1_metrics.csv` — 7B):**
- T1 two-family metrics (RSA/CKA/idim/Procrustes/SVCCA), days vs years.
- T2 controls grid (years / days / kinship / nouns) — *the table that tempers the headline.*
- T3 cross-lingual decode (uncentered→centered), days vs years, both directions.
- T4 order-aware ring p (days/years/kinship/nouns, EN/ZH).
- T5 **cross-scale** (1.7B-Base vs 7B-Instruct) — the negative's robustness + the decode strengthening.

**FIGURES:** `figures/main/h1_days_circle_en_zh.pdf` (the two rings + path overlay — **Figure 1 candidate**),
`figures/main/h1_alignment_vs_layer.pdf` (shape vs embedding + null band), `figures/main/
h1_pivot_asymmetry_vs_layer.pdf`. Cross-scale dev companions in `figures/supplementary/`.
**TO-WRITE:** frame T2 (saturation) as a *result*, not an apology; state the held-out-selection protocol.

---

## 5. H2 — Causal Cross-Lingual Steering (Usability) — pull from PHASE2_METHOD_AND_FINDINGS.md §3

**CLAIM 5.1 — Years: clean cross-lingual causal steering ✅.** EN→ZH effect **0.520** (c=8), ZH→EN
**0.482** (c=12); beats random (all 15 draws) AND unrelated (0.52 vs 0.24; 0.48 vs 0.14), ≈ within-language
ceiling, off-target preserved, broad coefficient range, reproduced across reruns. No strong English-pivot
asymmetry for steering.
**CLAIM 5.2 — Days: steerable but FRAGILE (the dissociation = coefficient-sensitivity).** Clean only in a
narrow low-coef window (EN→ZH c=0.5 → 0.102; ZH→EN c=1–2 → 0.578); above it, naive additive steering moves
days *while destroying fluency* (large effect + off-target BROKEN). **Degradation ≠ resistance** — the
verdict never conflates them.
**CLAIM 5.3 — The in-H2 geodesic test was UNDERPOWERED** (adjacent-day chord ≈ tangent), so it neither
supports nor refutes geometry-aware steering → motivates H3. **H2 does not predict an H3 win.**

**TABLES (from `reports/h2_report.md`, `tables/h2_metrics.csv`):** years clean table (claim coef/effect/
beats-random/beats-unrelated/within/off-target); days fragility table (clean window/breaks-at/high-coef
behavior).
**FIGURES:** `figures/main/h2_steering_vs_coefficient.pdf`, `figures/main/h2_steering_effect_by_concept.pdf`,
`figures/supplementary/h2_days_naive_vs_geodesic.pdf` (the underpowered geodesic — keep in supp).
**TO-WRITE:** the linear/circular dissociation as the bridge from "readable" (H1) to "the geometry
*matters* for intervention" (H3).

---

## 6. H3 — Geometry-Aware (Norm-Preserving) Steering — pull from PHASE3_METHOD_AND_FINDINGS.md §3

> **Use the one-line result verbatim:** *Qualified GO — norm-preserving spherical steering is a cleaner
> cross-lingual steering primitive than naive additive, especially for days ZH→EN, but the evidence is
> direction-dependent and not uniquely circular-specific because years also benefits.*

**CLAIM 6.1 — Days ZH→EN: the win ✅.** Spherical clean ceiling **2.236** (off-target preserved across the
whole t=0.05→0.2 sweep, concept-specific: unrelated −0.296) vs additive **0.578** — 3.9× cleaner.
**CLAIM 6.2 — Days EN→ZH: the FAILURE ❌ (keep prominent).** Spherical clean ceiling **0.000** — large raw
effects (up to 2.365) but off-target BROKEN at *every* fraction. On-manifold steering does **not** solve
days globally; the win is one-directional.
**CLAIM 6.3 — Years also benefits (positive control / You-style replication, and the catch).** Spherical >
additive in both directions (0.656 vs 0.520; **1.158 vs 0.482**). Faithful-implementation control — **but**
it means the benefit is **not uniquely circular** (a linear concept improves too).
**CLAIM 6.4 — Circular-specificity is partial.** Largest gain is on days ZH→EN (3.9×) > years EN→ZH (1.26×),
but years ZH→EN (2.40×) is comparable → leans circular, not isolated.
**CLAIM 6.5 — Power check.** Spherical norm ratio **1.00** everywhere; additive **1.05–1.32**. Methods
genuinely distinct → the win and the failure are real method effects, not re-implementation artifacts. This
is the power the H2 geodesic test lacked.

**TABLE (the headline table — from `reports/h3_report.md`, `tables/h3_metrics.csv`):** per-direction clean
ceilings (days/years × EN→ZH/ZH→EN: additive ceiling, spherical ceiling, cleaner?, power norm-ratio).
**FIGURES:** `figures/main/h3_days_naive_vs_onmanifold_pareto.pdf` (**the money figure** — effect vs
off-target KL, additive red / spherical blue, o=clean/x=broken; ZH→EN spherical climbs while `o`, EN→ZH
spherical all `x`), `figures/main/h3_steering_vs_knob_by_method.pdf`.
**TO-WRITE:** state the open **direction-asymmetry** (candidate causes: ZH multi-token target tokenization,
EN/ZH sub-manifold anisotropy, layer-19 specificity) as future work, not an explanation.

---

## 7. Discussion — TO-WRITE

- **The arc:** cross-lingual concept geometry is *readable* (H1 decode), *causally usable* (H2 years), and
  *cleaner to steer on-manifold* (H3 days ZH→EN) — three complementary legs, each controlled.
- **Two honest negatives carry weight:** (i) RSA magnitude saturates cross-lingually (a tooling lesson);
  (ii) the H3 benefit is direction-dependent and not uniquely circular (a scoped, not sweeping, claim).
- **Scale:** decode-vs-scale strengthens (Platonic-convergence-consistent); RSA floor does not un-saturate
  with scale — so report decode-vs-scale, not RSA-vs-scale. No run larger than 7B is claimed.
- **Why geometry-aware steering helps when it helps:** norm preservation avoids the off-manifold blow-up
  that destroys fluency — but *generally* (years too), so frame as "norm-preservation is a cleaner
  primitive," not "circular geometry dictates the intervention."

## 8. Limitations — consolidate the three §6 sections

Merge: small n (RSA noise); RSA saturation / days≈kinship; coarse permutation p (N=15 → finest ~0.06);
single layer + single knob grid; within-language is a noisy ceiling; H3 direction-asymmetry unexplained;
confidence-gate omission + layer-19 = documented deviations from You et al.; **`met=false`** (PRELIMINARY,
human-ratified).

## 9. Conclusion — TO-WRITE
One paragraph: readable + usable + (qualified) steerable, with the saturation lesson and the scoped H3.

---

## Appendices (supplements, mostly already written)

- **A. Reproducibility** — run_ids, manifests (`manifests/`), determinism, cache keying, the `--regen`
  CPU report path; exact sbatch commands per phase.
- **B. Full metric battery & controls** — `preregistration.md` §9; full per-concept tables from the
  `*_metrics.csv`.
- **C. Pre-registration & amendments** — `preregistration.md` §8 + the dated amendments (integrity).
- **D. Full per-knob steering sweeps** — `tables/h2_metrics.csv`, `tables/h3_metrics.csv`.
- **E. Cross-scale (1.7B vs 7B) detail + dev/instruct figures** — `figures/supplementary/`.
- **F. Method docs (as-written, for full provenance)** — `docs/PHASE{0,1,2,3}_*` in the bundle.

---

## What is ready vs what must be written

| Paper element | Status | Source |
|---|---|---|
| Methods (setup, extraction, scoring, controls, reproducibility) | **ready** (condense) | PHASE0_HANDOFF, README, prereg |
| H1/H2/H3 Results prose + all numbers | **ready** (edit per-phase docs) | PHASE1/2/3 findings docs |
| All tables | **ready** (CSV→LaTeX) | `tables/*.csv`, reports |
| All figures | **ready** | `figures/` (this bundle) |
| Pre-registration / integrity appendix | **ready** | preregistration.md |
| Abstract, Intro narrative, Related Work, Discussion, Conclusion | **TO-WRITE** | this outline's slots |
| Consolidated Limitations | **TO-WRITE** (merge 3×§6) | the three findings docs |
| H3 direction-asymmetry probe | **OPTIONAL** (new experiment) | future work |
