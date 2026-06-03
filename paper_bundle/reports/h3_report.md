# H3 Report — Geometry-Aware (On-Manifold) Cross-Lingual Steering

> 🟠 **PRELIMINARY (`met=False`).** Run on `Qwen/Qwen2.5-7B-Instruct`, layer 19. On-manifold = norm-preserving spherical Slerp (You et al., arXiv 2602.08169), exact rotation; confidence gate omitted (task-specific to truthfulness, not concept-successor steering). **§0 honesty: prior phases did NOT predict an H3 win; this tests an open question.**

### Phase 3 gate verdict: **PRELIMINARY — QUALIFIED GO — direction-dependent (one days direction FAILS)**
> PRELIMINARY (met=false; human ratifies). Norm-preserving spherical steering is a CLEANER cross-lingual steering primitive than naive additive — but DIRECTION-DEPENDENT. For days it helps in [zh2en] (clean ceiling 2.236 vs additive 0.578) yet FAILS in [en2zh] (spherical breaks off-target at every fraction there). ⚠️ The days EN→ZH failure is real and not buried. Years ALSO benefits under spherical (2/2 directions) — a useful POSITIVE CONTROL / You-style cross-lingual replication, but it means the benefit is NOT uniquely due to circular geometry (the linear concept improves too). The days gain does exceed the years gain (leans circular-specific) but does not isolate it. NOT 'geometry dictates the intervention'; NOT 'on-manifold solves days' (EN→ZH fails).

### Per-direction clean ceilings (days is the crux — directions reported separately)

| concept | direction | additive ceiling | spherical ceiling | spherical cleaner? |
|---|---|---|---|---|
| days | en2zh | 0.102 | 0.000 | ❌ **NO — direction fails** |
| days | zh2en | 0.578 | 2.236 | ✅ yes |
| years | en2zh | 0.520 | 0.656 | ✅ yes |
| years | zh2en | 0.482 | 1.158 | ✅ yes |

**Reading the three distinctions (do not collapse them):**
- **Direction-dependent failure (prominent, not buried):** days helps in `[zh2en]` but FAILS in `[en2zh]`. Where it fails, spherical breaks off-target at every Slerp fraction — on-manifold steering does **not** 'solve days' globally.
- **General norm-preservation benefit (You-style replication):** spherical also beats additive for the LINEAR anchor *years* (2/2 directions). This is a useful positive control / cross-lingual replication of You et al. — **but it weakens the claim that the benefit is uniquely due to circular geometry**, because a non-circular concept improves too.
- **Circular-specific benefit (partial):** the days gain does exceed the years gain, so the effect leans circular but is **not isolated** to circular geometry.

## Primary result — days: naive additive vs on-manifold spherical (the crux)

Per method: the CLEAN CEILING = max steering effect achieved while beating the random-norm control AND preserving off-target. On-manifold 'helps' iff days' spherical clean ceiling is materially above additive's. Power check (methods genuinely distinct) is by construction: spherical preserves norm, additive does not.

| concept | direction | method | clean ceiling | #clean knobs | unrelated | within-lang | norm ratio (power check) |
|---|---|---|---|---|---|---|---|
| days | en2zh | additive | 0.102 | 1 | 0.005 | 0.039 |  |
| days | en2zh | spherical | 0.000 | 0 | -0.026 | 1.380 | add 1.17 / sph 1.00 |
| days | zh2en | additive | 0.578 | 2 | -0.055 | 1.357 |  |
| days | zh2en | spherical | 2.236 | 4 | -0.296 | 1.298 | add 1.05 / sph 1.00 |
| years | en2zh | additive | 0.520 | 2 | 0.238 | 0.436 |  |
| years | en2zh | spherical | 0.656 | 3 | 0.201 | 0.925 | add 1.32 / sph 1.00 |
| years | zh2en | additive | 0.482 | 3 | 0.139 | 0.489 |  |
| years | zh2en | spherical | 1.158 | 4 | -0.027 | 0.281 | add 1.14 / sph 1.00 |

## Per-knob sweep (effect vs off-target, both methods)

| concept | direction | method | knob | effect | beats random? | off-target | KL |
|---|---|---|---|---|---|---|---|
| days | en2zh | additive | 0.5 | 0.102 | YES | ok | 0.010 |
| days | en2zh | additive | 1 | 0.188 | YES | BROKEN | 0.028 |
| days | en2zh | additive | 2 | 0.365 | YES | BROKEN | 0.065 |
| days | en2zh | additive | 4 | 0.661 | YES | BROKEN | 0.171 |
| days | en2zh | spherical | 0.05 | 1.117 | YES | BROKEN | 0.069 |
| days | en2zh | spherical | 0.1 | 1.875 | YES | BROKEN | 0.128 |
| days | en2zh | spherical | 0.15 | 2.281 | YES | BROKEN | 0.176 |
| days | en2zh | spherical | 0.2 | 2.365 | YES | BROKEN | 0.251 |
| days | zh2en | additive | 0.5 | 0.134 | YES | BROKEN | 0.024 |
| days | zh2en | additive | 1 | 0.320 | YES | ok | 0.032 |
| days | zh2en | additive | 2 | 0.578 | YES | ok | 0.038 |
| days | zh2en | additive | 4 | 1.071 | YES | BROKEN | 0.173 |
| days | zh2en | spherical | 0.05 | 0.871 | YES | ok | 0.050 |
| days | zh2en | spherical | 0.1 | 1.571 | YES | ok | 0.156 |
| days | zh2en | spherical | 0.15 | 1.959 | YES | ok | 0.292 |
| days | zh2en | spherical | 0.2 | 2.236 | YES | ok | 0.510 |
| years | en2zh | additive | 4 | 0.387 | YES | ok | 0.039 |
| years | en2zh | additive | 8 | 0.520 | YES | ok | 0.124 |
| years | en2zh | additive | 12 | 0.515 | YES | BROKEN | 0.646 |
| years | en2zh | spherical | 0.05 | 0.402 | YES | ok | 0.030 |
| years | en2zh | spherical | 0.1 | 0.652 | YES | ok | 0.117 |
| years | en2zh | spherical | 0.15 | 0.656 | YES | ok | 0.240 |
| years | en2zh | spherical | 0.2 | 0.607 | YES | BROKEN | 0.334 |
| years | zh2en | additive | 4 | 0.209 | YES | ok | 0.017 |
| years | zh2en | additive | 8 | 0.366 | YES | ok | 0.184 |
| years | zh2en | additive | 12 | 0.482 | YES | ok | 0.380 |
| years | zh2en | spherical | 0.05 | 0.417 | YES | ok | 0.008 |
| years | zh2en | spherical | 0.1 | 0.777 | YES | ok | 0.060 |
| years | zh2en | spherical | 0.15 | 1.020 | YES | ok | 0.108 |
| years | zh2en | spherical | 0.2 | 1.158 | YES | ok | 0.282 |

## Figures
- `figures/days_naive_vs_onmanifold_pareto.{png,pdf}` — THE money figure: steering effect vs off-target degradation (KL), naive additive vs spherical, days. On-manifold dominance = result.
- `figures/steering_vs_knob_by_method.{png,pdf}` — effect & off-target vs knob, both methods.

## Human-gated
- Post-H3 recommendation: draft the paper with the QUALIFIED claim — spherical is a cleaner cross-lingual steering primitive (esp. days ZH→EN), but report it as direction-dependent and not uniquely circular-specific (years also benefits). Do NOT claim 'geometry dictates the intervention' or 'on-manifold solves days'. Human decides; not auto-launched.
- Confidence-gate omission + layer-19 choice are documented deviations from You et al. (note in any writeup — they affect direct comparability to their truthfulness results).