# Phase 3 (H3) — Method & Findings, Step by Step

**Status: PRELIMINARY (`met=false`; human ratifies).** Headline model `Qwen/Qwen2.5-7B-Instruct` (TL,
bf16→fp32), injection layer 19. Head-to-head: **naive additive** steering (ActAdd chord, Phase 2) vs
**on-manifold spherical** steering (norm-preserving Slerp rotation; You et al., arXiv 2602.08169). Every
effect is reported against the **random-equal-norm control** and **off-target preservation** (the Phase-1
saturation trap and the degradation-≠-resistance rule carry over). The two methods are confirmed
**genuinely distinct** by a power check (spherical preserves the activation norm; additive does not), so a
null would be a real null, not an underpowered re-run of Phase 2's chord≈tangent problem.

> **One-line result (PRELIMINARY) — Qualified GO:** *norm-preserving spherical steering is a cleaner
> cross-lingual steering primitive than naive additive steering, especially for days ZH→EN, but the
> evidence is direction-dependent and not uniquely circular-specific because years also benefits.*
> Concretely: for **days ZH→EN**, spherical reaches a **clean ceiling of 2.236** (off-target preserved
> across the whole sweep, concept-specific) vs additive's **0.578** — a 3.9× cleaner effect. **But days
> EN→ZH FAILS under spherical** (clean ceiling **0.000** — off-target BROKEN at *every* Slerp fraction,
> despite large raw effects), so on-manifold steering does **not** "solve days" globally. And the **linear
> anchor (years) ALSO gets cleaner under spherical in both directions** — a useful You-style positive
> control / replication, but it means the benefit is **not uniquely due to circular geometry**. Not "H3
> confirmed"; not "geometry dictates the intervention."

---

## 1. The question and the central commitments

**H3:** does a **geometry-aware, norm-preserving** intervention (rotate the activation *along the sphere*
toward the contrast direction, holding ‖h‖ fixed) steer the **circular** concept (days) **cleaner** —
higher control-gated, off-target-preserving effect — than the naive additive chord that Phase 2 found
destroys fluency above a narrow window? Years (linear) is the anchor: spherical should be **no worse**, and
serves as a positive control for the method.

**§0 honesty (carried from the handoff).** Prior phases did **not** predict an H3 win. Phase 2's geodesic
contrast was *underpowered* (adjacent-day chord ≈ tangent), so it neither supported nor refuted
geometry-aware steering — it left the question **open**. H3 is that open question, properly powered (the
power check below). This document does not treat a positive as foreordained.

Commitments (inherited from Phase 0/1/2 discipline):
1. **Controls gate every claim.** A "cleaner" effect must beat the random-equal-norm control AND preserve
   off-target. The **clean ceiling** = max effect achieved while *both* hold.
2. **Degradation ≠ resistance.** A large effect with broken off-target is **destruction**, never counted as
   a clean steer. (This is exactly what sinks days EN→ZH under spherical — see §3.)
3. **Report per-direction, never pooled.** EN→ZH and ZH→EN are reported separately; the verdict is **not
   allowed** to average them into a flat GO (a fixed gate bug — §2 Step 5).
4. **Power check before interpreting.** The two methods must be geometrically distinct or the comparison is
   meaningless. Spherical preserves ‖h‖ (ratio ≈ 1.00); additive changes it (1.05–1.32).
5. **`met` stays human-ratified.** All outputs PRELIMINARY.

---

## 2. Pipeline, step by step (what the code does, and where)

Orchestrated by `src/run_phase3.py` (`run()`), config-driven (`configs/phase3_{mock,dev,7b}.yaml`). Reuses
the Phase 0/1 extraction+cache for the value-activations the steering vectors are built from; only the
steered forward passes are new. One model load; outputs to `results/phase3/`.

**Step 1 — The two interventions** (`src/spherical.py`, `src/models.py::_apply_steer`). Both use the SAME
per-pair contrast **direction** `μ = unit(h[v+1] − h[v])` built from the Phase-1 cached activations at the
injection layer (per-pair, averaging the EFFECT not the vector — the Phase-2 telescoping fix carries over).
- **Naive additive (ActAdd):** `h' = h + c·v` — changes the norm (the stated cause of off-target
  degradation).
- **On-manifold spherical (Slerp):** rotate the unit activation toward μ by Slerp fraction `t∈[0,1]`,
  `ĥ' = sin((1−t)θ)/sinθ·ĥ + sin(tθ)/sinθ·μ`, then rescale `h' = ‖h‖·ĥ'` — **norm-preserving by
  construction** (θ = angle between ĥ and μ). Verified against You et al. (exact Slerp; their
  task-specific confidence gate is omitted as it is specific to truthfulness, not concept-successor
  steering — a documented deviation, along with the layer-19 anchor).

**Step 2 — Injection hook** (`src/models.py::run_with_steering`, `..._multivec`). Same residual-stream hook
at layer 19, **prompt positions only** (`steer_n_prompt`), now method-threaded. The random control's N
null draws are **batched** (`run_with_steering_multivec`: B vectors in one forward) — validated
bit-exact against single-vector forwards (`test_multivec_batched_matches_single`); this is what turned a
2-hour timeout into a ~23-minute run.

**Step 3 — Eval** (`run_phase3._concept_effect`, shared with Phase 2). Inject the source-language `v→v+1`
contrast into a neutral, concept-eliciting prompt in the **target** language; score each candidate by
sum-of-log-probs of its continuation (handles multi-token ZH `星期X`). Effect = Δ[sumlogprob(v+1) −
sumlogprob(v)] (steered − unsteered), averaged over pairs and prompts. Knob **sweep** per method: additive
coefficients span the Phase-2 clean window and the onset of destruction; spherical sweeps **low** Slerp
fractions `t∈{0.05,0.1,0.15,0.2}` (the first run showed t≥0.25 destroys the representation).

**Step 4 — Control suite** (the gate): random-equal-norm (permutation p, "beats all N" at N=15),
unrelated-concept (kinship, norm-matched — concept-specificity), within-language (upper bound), off-target
preservation (KL + non-concept top-1) — all computed **for both methods**.

**Step 5 — Power check + per-direction verdict** (`_power_check`, `_gate3`). The power check confirms the
methods are distinct (norm ratios). `_gate3` computes a **per-direction clean ceiling** for days and years
and classifies the outcome WITHOUT collapsing directions:
- *Direction-dependent failure* — any days direction where spherical is not cleaner (days EN→ZH);
- *General norm-preservation benefit* — spherical also beats additive on the **linear** anchor years
  (a You-style replication; weakens circular-uniqueness);
- *Circular-specific benefit (partial)* — whether the days gain exceeds the years gain.
> **Gate-bug fixed (this phase):** the prior `_gate3` took `max` over directions, which let the strong
> days ZH→EN result carry a **flat "GO — geometry helps"** and hid the EN→ZH failure and the
> years-also-benefits nuance. The gate now reports per-direction ceilings and **cannot emit a flat GO when
> a days direction fails**. Results pickle (`h3_results.pkl`) is persisted so the report regenerates on CPU
> (`run_phase3 --regen`) after any verdict/text edit — no GPU re-extraction.

---

## 3. KEY FINDINGS (job 25738; numbers to check, all from `results/phase3/`)

### Per-direction clean ceilings — the crux (days), with years as the anchor/positive-control

| concept | direction | additive ceiling | spherical ceiling | spherical cleaner? | power (add / sph norm ratio) |
|---|---|---|---|---|---|
| **days** | **ZH→EN** | 0.578 | **2.236** | ✅ **yes — 3.9×, off-target preserved** | 1.05 / 1.00 |
| **days** | **EN→ZH** | 0.102 | **0.000** | ❌ **NO — direction FAILS** | 1.17 / 1.00 |
| years | EN→ZH | 0.520 | 0.656 | yes (1.26×) | 1.32 / 1.00 |
| years | ZH→EN | 0.482 | 1.158 | yes (2.40×) | 1.14 / 1.00 |

**(A) Days ZH→EN — the win ✅ (spherical is a cleaner steering primitive).**
Spherical steers days to a **clean ceiling of 2.236** at `t=0.2` with off-target **preserved across the
entire sweep** (t=0.05→0.2: effects 0.871→2.236, off-target `ok` every step), and it is **concept-specific**
(the norm-matched kinship/unrelated vector gives −0.296, i.e. it moves days, not a generic shift). Naive
additive caps at a **clean** 0.578 (c=2) and **breaks** off-target by c=4 (effect 1.071 but off-target
BROKEN). So where the naive chord must choose between a small clean effect and a large destructive one,
norm-preserving rotation delivers a **large effect that stays clean** — exactly the predicted mechanism.

**(B) Days EN→ZH — the FAILURE ❌ (prominent, not buried).**
In the other direction spherical **does not work**: clean ceiling **0.000**. It produces *large* raw
effects (t=0.05→0.2: 1.117, 1.875, 2.281, 2.365) but **off-target is BROKEN at EVERY Slerp fraction** (KL
0.069→0.251). Norm-preservation does **not** rescue EN→ZH — this is **destruction**, the same failure mode
the naive chord shows past its narrow window (additive EN→ZH is clean only at c=0.5, eff 0.102). **On-
manifold steering therefore does NOT "solve days" globally** — the circular concept is cleanly steerable by
spherical rotation in **one** direction only. This asymmetry is the single most important qualifier on the
result and must travel with any headline.

**(C) Years — cleaner under spherical in BOTH directions (You-style positive control, and the catch).**
The **linear** anchor also improves: spherical clean ceiling 0.656 vs additive 0.520 (EN→ZH) and **1.158 vs
0.482** (ZH→EN). This is a useful **positive control / cross-lingual replication of You et al.** — the
norm-preserving method is generally cleaner, confirming the implementation is faithful. **But it directly
weakens the claim that the spherical benefit is uniquely due to *circular* geometry:** a concept with **no**
ring structure benefits too. The honest reading is *"norm-preservation is a generally cleaner steering
primitive,"* not *"geometry dictates the intervention for the circular concept."*

**(D) Is any of it circular-*specific*? Partially.**
The largest single gain is on the circular concept (days ZH→EN, 3.9×), and it exceeds the years EN→ZH gain
(1.26×) — so the effect **leans** circular. But years ZH→EN gains 2.40×, comparable to the days win, so the
benefit is **not isolated** to circular geometry. Circular-specificity is suggestive, not established.

**(E) Power check — the comparison is real.**
Spherical norm ratio is **1.00** in every cell (norm preserved to float precision); additive is **1.05–1.32**
(norm grows with the coefficient). The two methods are genuinely geometrically distinct, so the days ZH→EN
win and the EN→ZH failure are both real method effects, not re-implementation artifacts. This is the power
the Phase-2 geodesic test lacked.

**Gate verdict:** `PRELIMINARY — QUALIFIED GO — direction-dependent (one days direction FAILS)`.

---

## 4. Bottom line

- **Qualified GO.** Norm-preserving spherical steering **is a cleaner cross-lingual steering primitive than
  naive additive** — most dramatically for **days ZH→EN** (clean ceiling 2.236 vs 0.578, off-target
  preserved, concept-specific). The Phase-2 mechanism hypothesis (off-manifold = destructive; on-manifold
  preserves fluency) is **supported in that cell**.
- **Direction-dependent — days EN→ZH fails.** Spherical breaks off-target at every fraction in EN→ZH (clean
  ceiling 0.000). On-manifold steering does **not** solve days globally; the win is one-directional.
- **Not uniquely circular.** Years (linear) also gets cleaner under spherical in both directions — a
  genuine You-style positive-control replication, but it means the benefit is a **general norm-preservation**
  effect, not proof that **circular geometry** is what's being exploited. Circular-specificity is at best
  partial (the largest gain is on days, but a years direction gains comparably).
- **What we explicitly do NOT claim:** not "H3 confirmed"; not "geometry dictates the intervention"; not
  "on-manifold solves days." The power check rules out an underpowered-null artifact, but cannot upgrade a
  direction-dependent, not-uniquely-circular result into a clean confirmatory one.
- **`met=false`.** Nothing claimed as confirmatory; human ratifies.

---

## 5. How to check my work

- **Reproduce (GPU):** `sbatch scripts/run_phase3_7b.sbatch` → `results/phase3/h3_report.md`,
  `h3_metrics.csv`, `h3_results.pkl`, `figures/*`, manifest. Same run_id ⇒ same numbers (seed=0,
  deterministic). **Regenerate the report only (CPU, no GPU):** `python -m src.run_phase3 --config
  configs/phase3_7b.yaml --regen` (re-emits verdict/report/figures from the persisted pickle).
- **The crux check:** `h3_report.md` "Per-direction clean ceilings" table — days **ZH→EN** spherical 2.236
  (4 clean knobs, off-target `ok` throughout) vs additive 0.578; days **EN→ZH** spherical **0.000** (0 clean
  knobs — off-target BROKEN at every fraction in the per-knob sweep). If EN→ZH shows a nonzero clean
  ceiling, the off-target gate regressed.
- **The years positive control / catch:** years spherical ceilings (0.656 EN→ZH, 1.158 ZH→EN) should both
  exceed additive (0.520, 0.482). This is what makes the effect **not** uniquely circular — read §3C.
- **Concept-specificity:** days ZH→EN spherical "unrelated" (kinship) effect is **−0.296** — the vector
  steers days, not a generic direction.
- **Power check:** the "norm ratio" column — spherical 1.00 everywhere, additive 1.05–1.32. Methods
  distinct; unit-tested in `tests/test_spherical.py` (norm preservation, Slerp identity at t=0, rotates
  toward target, batched==single, additive-changes-norm power check).
- **Money figure:** `figures/days_naive_vs_onmanifold_pareto.{png,pdf}` — effect vs off-target KL, additive
  (red) vs spherical (blue), days; `o` = off-target preserved, `x` = broken. The ZH→EN spherical curve
  climbs while staying `o`; the EN→ZH spherical curve is all `x`.
- **Verdict gate:** `src/run_phase3.py::_gate3` — per-direction clean ceilings; cannot emit a flat GO if a
  days direction fails. Sanity-checked against synthetic NULL / both-help / one-fails inputs.

## 6. Known limitations / threats to validity

- **Direction asymmetry is unexplained.** Why spherical cleanly steers days ZH→EN but destroys fluency
  EN→ZH is not established here — could be tokenization (multi-token ZH `星期X` as the *target* vs source),
  anisotropy of the EN vs ZH day sub-manifold, or layer-19 specificity. Reported as an open finding, not
  explained.
- **Coarse permutation p** (N=15 → finest p ≈ 1/16 ≈ 0.06); reported as "beats all N draws," not a precise
  p. Would raise N for a confirmatory claim.
- **One layer, one knob grid.** Layer 19 is a project anchor (You et al. gave no Qwen default); the
  spherical clean window is entirely below t=0.25. The result is not swept over layers.
- **Confidence-gate omission + layer-19** are documented deviations from You et al.; they affect direct
  comparability to their truthfulness-task results (this is concept-successor steering).
- **Within-language is a noisy ceiling** (it itself breaks off-target at some knobs) — indicative, not a
  hard bound.
- **Small value sets** (days 7; years a contiguous 11-year window).
- **`met=false`** — PRELIMINARY until human ratification. The power check makes the null/qualified-GO
  distinction trustworthy, but does not make the result confirmatory.
