# Phase 2 (H2) — Method & Findings, Step by Step

**Status: PRELIMINARY (`met=false`; human ratifies).** Headline model `Qwen/Qwen2.5-7B-Instruct` (TL,
bf16→fp32), injection layer 19; dev mechanics on `Qwen3-1.7B`. Every steering effect is reported against
the **random-equal-norm control** (the Phase-1 saturation trap: an uncontrolled cross-lingual effect is
not a concept effect). Written so a human can independently check the work.

> One-line result (PRELIMINARY): **cross-lingual causal steering works cleanly for the LINEAR concept
> (years) — a steering vector built in one language moves the model's prediction in the other, beating
> the random-norm AND unrelated-concept controls, at ≈the within-language ceiling, across a broad
> coefficient range. The CIRCULAR concept (days) is steerable but FRAGILE — clean only in a narrow
> low-coefficient window (years tolerates ~4–8× more steering before off-target degrades); above it,
> naive additive steering moves days *violently while destroying fluency* (degradation, NOT resistance).
> The in-H2 on-manifold (geodesic) contrast did NOT beat the naive chord — but that test was
> underpowered (adjacent-day chord ≈ tangent), so whether geometry-aware steering fixes the fragility is
> OPEN (→ H3). The causal years result complements the Phase-1 decode finding.**

---

## 1. The question and the central commitments

**H2:** does a steering signal derived in ONE language *causally* move the model's behavior in the OTHER
language along a concept? And does the **geometry** of the concept (linear years vs circular days)
predict how steering behaves?

The sharp prediction Phase 1 set up: years (linear, decode-co-located) should steer cross-lingually
cleanly; days (circular) should resist naive additive steering, because a straight v→v+1 chord cuts
*through* the ring rather than moving along it.

Commitments (inherited from Phase 0/1 discipline):
1. **Controls gate every claim.** Phase 1 showed cross-lingual similarity is *saturated* (even unrelated
   nouns align), so an uncontrolled "steering worked" is invalid: a random equal-norm vector, or an
   unrelated-concept vector, might move the output too. The effect must beat them.
2. **Off-target preservation is mandatory.** A "steering effect" that is really the model degrading into
   nonsense is not a success — so we measure whether off-target tokens survive (handoff §6.4).
3. **Report the dissociation, not a pooled effect.** The primary outcome is years-vs-days, both directions.
4. **`met` stays human-ratified.** Dev runs PRELIMINARY; the 7B headline is the result of record.

---

## 2. Pipeline, step by step (what the code does, and where)

Orchestrated by `src/run_phase2.py` (`run()`), config-driven (`configs/phase2_{mock,dev,7b}.yaml`). Reuses
the Phase 0/1 extraction+cache for the value-activations the steering vectors are built from; the steered
forward passes are new. One model load; outputs to `results/phase2/`; reproducibility manifest as before.

**Step 1 — Steering vectors** (`src/steer.py`). Built from the Phase-1 cached value-activations at the
injection layer. The naive additive (ActAdd, Turner et al.) vector is the **per-pair contrast**
`h[v+1]−h[v]`. *(Methodological landmine, fixed: a single "mean +1 successor vector" averaged AROUND a
circular concept **telescopes to exactly zero** — Σ of consecutive differences around a closed loop = 0.
The first days run hit this: a zero vector → zero effect everywhere, and the auto-verdict misread it as a
"dissociation." Fix: use **per-pair contrast vectors and average the EFFECT**, never the vector.)*

**Step 2 — Injection hook** (`src/models.py: run_with_steering`). Adds `coefficient × vector` to the
residual stream at layer 19, **only at the prompt positions** (`steer_n_prompt`) — NOT the teacher-forced
answer tokens, so injection doesn't contaminate the value being scored. TL `run_with_hooks` for 7B
(validated by a real-model smoke), nnsight for the dev model, mock for offline tests. fp32 logits out.

**Step 3 — Eval (ActAdd-style)** (`run_phase2._concept_effect`). Inject the source-language `v→v+1`
contrast into a **neutral, concept-eliciting prompt in the target language** (`templates/steer_*_{en,zh}`,
e.g. ZH "我最喜欢的一天是" / "my favorite day is"). Score each candidate value by **sum-of-log-probs**
of its continuation (the Phase-0 multi-token convention — handles ZH `星期X` which share their first
token). Effect = Δ[ sumlogprob(v+1) − sumlogprob(v) ] (steered − unsteered), averaged over consecutive
pairs and prompts. Neutral prompts avoid the successor-task ceiling. Coefficient **sweep** (per-concept).

**Step 4 — Control suite** (the gate; `_random_band`, `_offtarget`, controls in `run()`):
- **Random equal-norm** (required): per-pair random vectors matched to the real vector's norm; permutation
  p = (#{null ≥ real}+1)/(N+1); "beats random" = exceeds ALL N draws (coarse at N=15 — reported as such).
- **Unrelated-concept** (kinship vector, norm-matched): the effect must be concept-specific, not generic.
- **Within-language upper bound** (target-language vector): the ceiling for cross-lingual steering.
- **Off-target preservation** (KL + non-concept top-1) — computed for **every** condition.

**Step 5 — Verdict** (`_gate`). Classifies each concept as **clean / degrades / null** — the key
distinction: a concept that "fails" with a *large effect + broken off-target* is **destruction**, not
*resistance* (no effect). The verdict never conflates them. Years is the known-good **anchor** (must
reproduce its clean result, else a refactor regression is suspected).

---

## 3. KEY FINDINGS (job 25310; numbers to check, all from `results/phase2/`)

**(A) Years — clean cross-lingual causal steering ✅ (concept-specific, robust, reproduced):**

| direction | claim coef | effect | beats random? | beats unrelated? | ≈ within-lang? | off-target |
|---|---|---|---|---|---|---|
| EN→ZH | 8 | **0.520** | yes (all 15) | yes (0.52 vs 0.24) | yes (0.44) | preserved (KL 0.12) |
| ZH→EN | 12 | **0.482** | yes | yes (0.48 vs 0.14) | yes (0.49) | preserved (KL 0.38) |

Clean across a **broad** coefficient range (c=4–8/12); only the very top (c=12 EN→ZH) degrades. EN→ZH ≈
ZH→EN, so **no strong English-pivot asymmetry** for steering (the stark asymmetry in an earlier buggy run
was an artifact, retired). **Identical across two independent reruns** — the anchor held; the refactors
introduced no regression.

**(B) Days — steerable but FRAGILE (the real dissociation = coefficient-sensitivity):**

| direction | clean window | clean effect | breaks at | high-coef behavior |
|---|---|---|---|---|
| EN→ZH | only c=0.5 | 0.102 (beats unrelated 0.005) | c≥1 | c=4: eff 0.66 but **off-target BROKEN** (KL 0.17) |
| ZH→EN | c=1–2 | 0.578 (beats unrelated −0.05) | c≥4 | c=4: eff 1.07 but **off-target BROKEN** (KL 0.17) |

Days *does* steer cleanly and concept-specifically — but only in a **narrow low-coefficient window**, and
**degrades into destruction** above it (large effect, off-target collapses). **Years tolerates ~4–8× more
steering strength before off-target degrades.** That fragility is the honest days result, consistent with
circular geometry being harder to steer without falling off-manifold.

**(C) The on-manifold (geodesic) crux test — NOT supported, and underpowered:**
- EN→ZH c=0.5: geodesic eff 0.115 **off-target BROKEN** (KL 0.049) vs naive 0.102 **clean** (KL 0.010) —
  geodesic *worse*.
- ZH→EN c=2: geodesic 0.391 (clean) vs naive 0.578 (clean) — geodesic weaker, both clean.
- So the norm-matched on-manifold step did **not** beat the naive chord. **Caveat (load-bearing):** at
  *adjacent*-day granularity the naive chord is a secant between real activations — already nearly
  on-manifold — and the synthetic 2-D-PCA tangent is not clearly *more* on-manifold. chord ≈ tangent, so
  this in-H2 contrast **had no power** to test the geometry hypothesis. It does not settle the question.

**(D) Verdict:** `PRELIMINARY — PARTIAL — both steer cleanly` (dissociation = coefficient-sensitivity).

---

## 4. Bottom line

- **Years cross-lingual causal steering is clean and real** — concept-specific (beats unrelated), at the
  within-language ceiling, robust across coefficients, reproduced. A solid **causal complement** to the
  Phase-1 decode finding (cross-lingual concept representations are not just *readable* across languages,
  they are *causally usable*: a years vector built in EN moves the model's ZH prediction, and vice versa).
- **Days is steerable but fragile** — a genuine **coefficient-sensitivity dissociation**: the circular
  concept tolerates far less steering than the linear one before naive additive steering destroys fluency.
- **The "geometry dictates the intervention" claim is NOT established** — the geodesic didn't beat the
  naive chord, but the in-H2 test was underpowered (chord≈tangent at adjacent steps). **Open question → H3**
  (a properly powered spherical / large-geodesic test). H2 does **not** predict an H3 win.
- **`met=false`.** Nothing claimed as confirmatory.

---

## 5. How to check my work

- **Reproduce:** `sbatch scripts/run_phase2_7b.sbatch` → `results/phase2/h2_report.md`, `h2_metrics.csv`,
  `figures/*`, manifest. Same run_id ⇒ same numbers.
- **The anchor check:** years should come back ≈0.52 (EN→ZH @ c8) / 0.48 (ZH→EN @ c12), off-target
  preserved, beating unrelated — across reruns. If years shifts, a refactor broke something.
- **The degradation-≠-resistance distinction** (the single most important honesty point): `h2_report.md`
  "Controls" table — days' high-coef rows show large effect with **off-target BROKEN**; that's destruction,
  not resistance. The verdict's `_concept_state` (clean/degrades/null) encodes it; unit-tested in
  `tests/test_steer.py::test_concept_state_distinguishes_degradation_from_resistance`.
- **Controls:** `h2_metrics.csv` has, per concept×direction×coef, the effect, random band, beats-all flag,
  off-target KL/top1, and the unrelated/within/geodesic rows. The claim coef is the control-gated *passing*
  coef (beats random AND off-target preserved), not the max-effect coef.
- **The geodesic caveat:** `_concept_effect` uses per-pair vectors (no telescoping); `steer.geodesic_step`
  is a 2-D-PCA tangent norm-matched to the naive chord — read §3C before trusting the geodesic comparison.
- **Tests:** `tests/test_steer.py` (run via `scripts/validate_phase2.sbatch`) — steering hook moves the
  intended logit, random control wired, self-diff 0, off-target identity, degradation/resistance states.
- **Pre-registration:** `preregistration.md §H2` records (before the rerun) the reframed hypothesis and the
  pre-committed interpretation grid.

## 6. Known limitations / threats to validity

- **Coarse permutation p** (N=15 random draws → finest p ≈ 1/16 ≈ 0.06). Reported as "beats all N draws,"
  not a precise p; fine for PRELIMINARY, would bump N for a confirmatory claim.
- **The geodesic test was underpowered** (§3C) — the central reason H3 exists; do not read the geodesic
  null as a powered negative.
- **Within-language is a noisy ceiling** — at some coefficients the within-language vector itself breaks
  off-target, so treat it as indicative, not a hard bound.
- **Dev/instruct: headline is 7B-Instruct + plain extraction** (matches Phase 1's confirmatory model).
- **Small value sets** (days 7; years a contiguous 11-year window for the steering eval).
- **`met=false`** — PRELIMINARY until human ratification.
