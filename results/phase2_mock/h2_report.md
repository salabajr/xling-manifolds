# H2 Report — Cross-Lingual Causal Steering (EN↔ZH)

> 🟠 **PRELIMINARY (`met=False`).** Run on `mock`, injection layer 3. Every effect is reported against the random-equal-norm control (the Phase-1 saturation trap: an uncontrolled effect is not a concept effect).

### Phase 2 gate verdict: **PRELIMINARY — ANCHOR-FAIL — investigate**
> PRELIMINARY (met=false; human ratifies). Years (the known-good anchor) did NOT produce a clean control-gated cross-lingual steering effect (state=null). Before interpreting days, investigate the refactor/pipeline — years was clean in the prior run, so a regression is the likely cause.

## Primary result — years-vs-days dissociation (control-gated)

Effect = Δ[ sumlogprob(v+1) − sumlogprob(v) ] (steered − unsteered), mean over pairs/prompts; **positive = the cross-lingual +1 vector pushed the target language toward '+1'.** The CLAIM row is the control-gated **passing** coefficient (largest effect that beats the random null AND preserves off-target); if none passes, the max-effect coef is shown DESCRIPTIVELY. Controls are evaluated at the claim coefficient. The random p is a COARSE permutation estimate ((#{null≥real}+1)/(N+1)); 'beats random' = the real effect exceeds ALL N draws.

| concept | direction | claim coef | claim effect | random μ±σ | perm p | beats all random? | off-target ok? | (max-effect coef) |
|---|---|---|---|---|---|---|---|---|
| days | en2zh | 1.0 *(no coef beat control; descriptive)* | 0.000 | 0.000±0.000 | 1.000 | NO | yes | 1.0 (eff 0.000) |
| days | zh2en | 2.0 *(no coef beat control; descriptive)* | -0.002 | -0.000±0.003 | 0.571 | NO | NO (degraded) | 2.0 (eff -0.002) |
| years | en2zh | 4.0 *(no coef beat control; descriptive)* | 0.005 | -0.000±0.007 | 0.429 | NO | yes | 4.0 (eff 0.005) |
| years | zh2en | 4.0 *(no coef beat control; descriptive)* | -0.003 | 0.001±0.008 | 0.714 | NO | yes | 4.0 (eff -0.003) |

**Degradation ≠ resistance (read this):** a concept that fails the gate can fail in two OPPOSITE ways — *no effect* (genuine resistance) or *large effect that breaks off-target* (destruction). The 'off-target ok?' column distinguishes them. Days here is the latter.

## Controls (per concept × direction, at the claim/max-effect coefficient)

| concept | direction | coef | real (off-tgt) | unrelated | within-lang (off-tgt) | geodesic eff (off-tgt) |
|---|---|---|---|---|---|---|
| days | en2zh | 1.0 | 0.000 (ok) | 0.000 | 0.000 (ok) | 0.000 (NOT>ctrl, off-tgt ok) |
| days | zh2en | 2.0 | -0.002 (BROKEN) | 0.002 | 0.009 (ok) | 0.000 (NOT>ctrl, off-tgt BROKEN) |
| years | en2zh | 4.0 | 0.005 (ok) | 0.007 | 0.000 (ok) | — |
| years | zh2en | 4.0 | -0.003 (ok) | 0.000 | -0.000 (ok) | — |

**Reading the controls:** a clean effect should (a) beat the random-norm null, (b) exceed the unrelated-concept vector (concept-specific), (c) sit below the within-language upper bound, AND (d) **preserve off-target** (else it's destruction, not steering). For days the crux is the **geodesic off-target**: if the norm-matched on-manifold geodesic steers days while preserving off-target where the naive chord BREAKS it → manifold geometry dictates the intervention.

## Pre-committed interpretation grid (fixed before the run — preregistration.md §H2)

- **years clean + days geodesic preserves off-target where naive breaks** → *geometry-dictated steering*: off-manifold steering of the circular concept is **destructive, not weak**; the on-manifold step is necessary. (Strongest outcome; motivates H3.)
- **years clean + days breaks off-target under BOTH naive and geodesic** → circular concept **not cleanly steerable by additive methods** — an honest negative paired with the years positive.
- **years clean + days steers cleanly at some LOW coef** → days IS steerable but needs gentler steering; the dissociation is in coefficient-sensitivity.
- **years clean + days no effect at any coef** → the original *resistance* dissociation.

## Figures
- `figures/steering_effect_by_concept.{png,pdf}` — years vs days, both directions, random band.
- `figures/steering_vs_coefficient.{png,pdf}` — effect vs coefficient, per concept, control band.
- `figures/days_naive_vs_geodesic.{png,pdf}` — naive chord vs on-manifold step (days).

## Human-gated
- H3 (geometry-aware/spherical steering) recommendation: **motivated** — days resists naive steering (no effect); geometry-aware steering is the next test — human decides; not auto-launched.
- ZH steer-prompt naturalness: same native-reader loop as Phase 1 (`templates/steer_*_zh.txt`).