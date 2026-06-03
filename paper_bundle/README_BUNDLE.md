# Paper Bundle — Cross-Lingual Concept Manifolds

Everything needed to draft the paper. **All results PRELIMINARY (`met=false`).** Headline model
**Qwen2.5-7B-Instruct**; dev/cross-scale companion Qwen3-1.7B-Base.

**Start here:** `PAPER_OUTLINE.md` — section-by-section skeleton with claims, exact numbers, table/figure
slots, and the honesty guardrails (H1 does not confirm on strict bars; H3 is a *qualified*, direction-
dependent, not-uniquely-circular GO; `met=false` throughout).

## Contents

```
PAPER_OUTLINE.md            the drafting skeleton (read first)
README_BUNDLE.md            this file

docs/                       method & findings docs (Results/Methods prose source)
  PHASE0_HANDOFF.md           setup, tokenization, scoring convention, determinism
  PHASE1_METHOD_AND_FINDINGS.md   H1 (shared geometry / readability) — reframe: RSA-independent positives
  PHASE2_METHOD_AND_FINDINGS.md   H2 (causal steering / usability) — years clean, days fragile
  PHASE3_METHOD_AND_FINDINGS.md   H3 (geometry-aware steering) — qualified GO
  preregistration.md          pre-committed endpoints + dated amendments (integrity appendix)
  README.md                   project/Phase-0 overview

reports/                    rendered result reports (numeric tables, 7B headline)
  h1_report.md  h2_report.md  h3_report.md

tables/                     per-condition metrics (CSV → LaTeX tables), 7B headline
  h1_metrics.csv  h2_metrics.csv  h3_metrics.csv

figures/main/               7B headline figures (PDF)
  h1_days_circle_en_zh.pdf            shared EN/ZH day ring + path overlay  (Figure-1 candidate)
  h1_alignment_vs_layer.pdf           shape vs embedding alignment + null band, per layer
  h1_pivot_asymmetry_vs_layer.pdf     EN↔ZH decode asymmetry per layer
  h2_steering_vs_coefficient.pdf      effect & off-target vs coefficient (years clean / days fragile)
  h2_steering_effect_by_concept.pdf   per-concept steering effect
  h3_days_naive_vs_onmanifold_pareto.pdf   THE money figure: effect vs off-target KL, additive vs spherical
                                           (o = off-target preserved, x = broken)
  h3_steering_vs_knob_by_method.pdf   effect & off-target vs knob, both methods, both concepts

figures/supplementary/      cross-scale + underpowered-control companions
  h1_dev1.7B_days_circle_en_zh.pdf    dev-model ring (cross-scale: days co-location strengthens 1.7B→7B)
  h1_dev1.7B_alignment_vs_layer.pdf
  h1_instruct_days_circle_en_zh.pdf   instruct-model reproduction (behavior↔geometry dissociation)
  h2_days_naive_vs_geodesic_underpowered.pdf   the H2 geodesic test (chord≈tangent → underpowered; → H3)

manifests/                  reproducibility manifests (source/config hash, model revision, dtype)
  manifest_phase1_*.json  manifest_phase2_*.json  manifest_phase3_*.json
```

## The defensible headline numbers (cross-check against reports/ + tables/)

- **H1 (readability):** decode co-location days **0.66–0.85** at 7B (uncentered, both dirs; ~0.1 at 1.7B),
  years ~0.995; days order-aware ring p≈**0.003** EN/ZH (kinship control fails ~0.056); held-out RSA
  **0.657** (clears ≥0.50, misses p<0.001). **Negative:** noun-floor RSA ~**0.46** at both scales → RSA
  magnitude saturates cross-lingually; days RSA ≈ kinship.
- **H2 (usability):** years EN→ZH **0.520** / ZH→EN **0.482** (clean, beats random + unrelated, ≈
  within-language); days clean only in a narrow low-coef window (EN→ZH 0.102 @ c0.5; ZH→EN 0.578 @ c2),
  degrades (not resists) above it.
- **H3 (steerability, QUALIFIED GO):** days ZH→EN spherical clean ceiling **2.236** vs additive **0.578**
  (3.9×, off-target preserved, concept-specific) ✅; days EN→ZH spherical **0.000** (off-target broken at
  every fraction) ❌; years also cleaner under spherical both dirs (0.656 vs 0.520; 1.158 vs 0.482) →
  positive control / You-replication, **not uniquely circular**; power check: spherical norm ratio 1.00,
  additive 1.05–1.32.

## Reproduce

`sbatch scripts/run_phase{1,2,3}_*.sbatch` (GPU, seed=0, deterministic). Report-only regen (no GPU):
`python -m src.run_phase3 --config configs/phase3_7b.yaml --regen`.
