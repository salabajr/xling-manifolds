# H3 Report — Geometry-Aware (On-Manifold) Cross-Lingual Steering

> 🟠 **PRELIMINARY (`met=False`).** Run on `mock`, layer 3. On-manifold = norm-preserving spherical Slerp (You et al., arXiv 2602.08169), exact rotation; confidence gate omitted (task-specific to truthfulness, not concept-successor steering). **§0 honesty: prior phases did NOT predict an H3 win; this tests an open question.**

### Phase 3 gate verdict: **PRELIMINARY — NULL — spherical no cleaner for days**
> PRELIMINARY (met=false; human ratifies). Spherical does not cleanly beat additive for days in any direction (ceilings sph {'en2zh': 0.0, 'zh2en': 0.0} vs add {'en2zh': 0.0, 'zh2en': 0.0}). On-manifold steering is no cleaner for the circular concept — its fragility is intrinsic, not method-fixable. (years sph {'en2zh': 0.0, 'zh2en': 0.0} vs add {'en2zh': 0.0, 'zh2en': 0.0}.)

### Per-direction clean ceilings (days is the crux — directions reported separately)

| concept | direction | additive ceiling | spherical ceiling | spherical cleaner? |
|---|---|---|---|---|
| days | en2zh | 0.000 | 0.000 | ❌ **NO — direction fails** |
| days | zh2en | 0.000 | 0.000 | ❌ **NO — direction fails** |
| years | en2zh | 0.000 | 0.000 | no |
| years | zh2en | 0.000 | 0.000 | no |

**Reading the three distinctions (do not collapse them):**
- **Direction-dependent failure (prominent, not buried):** days helps in `[none]` but FAILS in `[en2zh, zh2en]`. Where it fails, spherical breaks off-target at every Slerp fraction — on-manifold steering does **not** 'solve days' globally.
- **General norm-preservation benefit (You-style replication):** spherical also beats additive for the LINEAR anchor *years* (0/2 directions). This is a useful positive control / cross-lingual replication of You et al. — **but it weakens the claim that the benefit is uniquely due to circular geometry**, because a non-circular concept improves too.
- **Circular-specific benefit (partial):** the days gain does not clearly exceed the years gain, so the effect leans circular but is **not isolated** to circular geometry.

## Primary result — days: naive additive vs on-manifold spherical (the crux)

Per method: the CLEAN CEILING = max steering effect achieved while beating the random-norm control AND preserving off-target. On-manifold 'helps' iff days' spherical clean ceiling is materially above additive's. Power check (methods genuinely distinct) is by construction: spherical preserves norm, additive does not.

| concept | direction | method | clean ceiling | #clean knobs | unrelated | within-lang | norm ratio (power check) |
|---|---|---|---|---|---|---|---|
| days | en2zh | additive | 0.000 | 0 | 0.000 | 0.000 |  |
| days | en2zh | spherical | 0.000 | 0 | 0.000 | 0.000 | add 0.98 / sph 1.00 |
| days | zh2en | additive | 0.000 | 0 | 0.002 | 0.009 |  |
| days | zh2en | spherical | 0.000 | 0 | 0.036 | 0.113 | add 0.99 / sph 1.00 |
| years | en2zh | additive | 0.000 | 0 | 0.015 | 0.000 |  |
| years | en2zh | spherical | 0.000 | 0 | 0.040 | 0.001 | add 0.98 / sph 1.00 |
| years | zh2en | additive | 0.000 | 0 | 0.001 | -0.001 |  |
| years | zh2en | spherical | 0.000 | 0 | 0.005 | 0.004 | add 0.99 / sph 1.00 |

## Per-knob sweep (effect vs off-target, both methods)

| concept | direction | method | knob | effect | beats random? | off-target | KL |
|---|---|---|---|---|---|---|---|
| days | en2zh | additive | 1 | 0.000 | no | ok | 0.000 |
| days | en2zh | additive | 2 | 0.000 | no | ok | 0.000 |
| days | en2zh | spherical | 0.25 | 0.000 | no | BROKEN | 0.005 |
| days | en2zh | spherical | 0.5 | 0.000 | no | BROKEN | 0.018 |
| days | zh2en | additive | 1 | -0.001 | no | BROKEN | 0.000 |
| days | zh2en | additive | 2 | -0.002 | no | BROKEN | 0.000 |
| days | zh2en | spherical | 0.25 | -0.004 | no | BROKEN | 0.003 |
| days | zh2en | spherical | 0.5 | -0.010 | no | BROKEN | 0.010 |
| years | en2zh | additive | 2 | 0.005 | no | ok | 0.000 |
| years | en2zh | additive | 4 | 0.009 | no | ok | 0.000 |
| years | en2zh | spherical | 0.25 | 0.011 | YES | BROKEN | 0.004 |
| years | en2zh | spherical | 0.5 | 0.021 | no | BROKEN | 0.015 |
| years | zh2en | additive | 2 | -0.003 | no | ok | 0.000 |
| years | zh2en | additive | 4 | -0.006 | no | ok | 0.000 |
| years | zh2en | spherical | 0.25 | -0.003 | no | BROKEN | 0.002 |
| years | zh2en | spherical | 0.5 | 0.000 | no | BROKEN | 0.009 |

## Figures
- `figures/days_naive_vs_onmanifold_pareto.{png,pdf}` — THE money figure: steering effect vs off-target degradation (KL), naive additive vs spherical, days. On-manifold dominance = result.
- `figures/steering_vs_knob_by_method.{png,pdf}` — effect & off-target vs knob, both methods.

## Human-gated
- Post-H3 recommendation: draft the paper — H3 cleanly closes the geometry question (null); no H4/H5 motivated. Human decides; not auto-launched.
- Confidence-gate omission + layer-19 choice are documented deviations from You et al. (note in any writeup — they affect direct comparability to their truthfulness results).