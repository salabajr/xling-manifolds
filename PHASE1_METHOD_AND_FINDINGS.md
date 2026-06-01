# Phase 1 (H1) — Method & Findings, Step by Step

**Status: PRELIMINARY (exploratory dev-model run; NOT confirmatory).** Dev model `Qwen/Qwen3-1.7B-Base`,
bare-completion prompts, nnsight backend, bf16 weights → fp32 analysis. The confirmatory bar
(RSA ≥ 0.50 **and** p < 0.001) is reserved for the 7B run and remains unbroken. This doc is written so a
human can **independently check the work**: every claim points at a file, a number, or a command.

> One-line result (PRELIMINARY, dev `Qwen3-1.7B-Base` + confirmatory `Qwen2.5-7B-Instruct`): **on the
> strict pre-registered bars H1 does NOT confirm — the noun-floor saturation gate FAILS at BOTH scales
> (0.46 dev / 0.466 7B), so RSA-magnitude is the wrong instrument (even unstructured nouns align ~0.46
> cross-lingually) and days RSA ≈ kinship at both scales. The defensible, RSA-INDEPENDENT result, which
> *strengthens* with scale: cross-lingual decoding shows both concepts co-located uncentered (years
> ~0.995; days 0.10→0.66 dev→7B), and days carries order-specific ring topology (order-aware p≈0.003
> both languages, kinship control fails) at p<0.05. The shared language-offset axis is RETIRED (dev-only;
> per-concept centering at 7B). Behavior↔geometry dissociate. `met=false`.**

---

## 1. The question and the central commitments

**H1:** does a concept (primary: **days of week**; secondary: **years**) occupy the *same-shaped* manifold,
in an *aligned* part of the residual stream, in English and Chinese?

Three commitments that shape every choice below:

1. **Separate SHAPE from EMBEDDING.** A manifold can be the *same shape* in both languages yet sit
   *differently* in the residual stream (rotated / scaled / shifted). Linear-alignment metrics alone
   would then falsely report "not shared." We always report two metric families and never collapse them.
2. **Geometry ≠ behavior.** The Phase-0 day-succession *quiz* failed in English on this base model
   (~21%), but H1 measures the *internal representation*, a different (and weaker) requirement. We measure
   geometry directly rather than trust the quiz. (This dissociation is itself a finding — §6.)
3. **Controls gate credibility.** A floor control (unrelated nouns) and a structure-specificity control
   (kinship) test whether the metric tracks *concept geometry* or just *generic cross-lingual similarity*.
   The informative quantity is the **gap** between the target concepts and the controls, not absolute values.

**The one confirmatory endpoint (pre-registered, `preregistration.md` §8):** days **distance-matrix (RSA)
correlation**, EN↔ZH, Spearman, index-matched, at the **readout token**, at the **peak layer chosen on a
held-out split**, **≥ 0.50 AND beating the label-shuffled null at p < 0.001**. Everything else is exploratory.

---

## 2. Pipeline, step by step (what the code does, and where)

All orchestrated by `src/run_phase1.py` (`run()`), driven by `configs/phase1_dev.yaml`. Reuses the Phase-0
extraction/cache layer. One model load; results to `results/phase1/`.

**Step 0 — Inputs.** Four concepts, each a registry of index-matched EN/ZH values + ≥10 templates:
- `days` (7, geometry=circle, **primary**), `years` (126, line, positive control),
- `kinship` (8, relational, **structure-specificity control**), `nouns` (10, none, **floor**).
- The `index` field is the ground-truth EN↔ZH pairing (Monday↔星期一 at index 0). **All alignment matches by index.**
- Kinship 1:1 mapping is handled honestly (`concepts/kinship.yaml`): English age-modifier forms where
  Chinese lexicalizes the distinction (older brother↔哥哥, younger brother↔弟弟, …); bare brother/sister and
  other 1-to-many terms are **excluded**, not silently mis-paired.

**Step 1 — Extract activations** (`src/extract.py`, via `src/models.py` nnsight backend). For each concept ×
language × layer (all 28) × position, run the templates, read the **residual stream**, average over
templates → one fp32 vector per value. Positions: **readout** (first token *after* the concept span;
primary), plus `last_concept` and `span_mean` (for position-sensitivity). Cached fp32, keyed by
`run_id = <code_hash>_<config_hash>`. Tensor shape per slice: `(n_values, 28, 2048)`.
- *Numerics:* weights bf16, **every activation/logit cast to fp32** before any computation (handoff §1).

**Step 2 — Held-out layer selection (anti-overfitting; the honest primary number).** Templates are split
into a **selection half** and a **test half** (`_split_templates`). The peak-RSA layer is chosen on the
**selection** half; the endpoint is reported on the **test** half. This prevents "pick the best layer then
report it on the same data." (`primary_endpoint()`.)

**Step 3 — Two metric families at the report layer** (`two_family_row()`), per concept:
- *Shape-intrinsic* ("same shape"): **RSA distance-matrix correlation** [primary], **linear CKA**, **RBF
  CKA**, **intrinsic dimensionality** (participation ratio).
- *Embedding-dependent* ("same place"): **Procrustes disparity**, **principal angles**, **SVCCA**.
- **Invariance — be precise (CORRECTED, §1):** "shape-intrinsic" is NOT a blanket translation-invariance
  claim. **CKA** (feature-centered) and **Procrustes** (centers both clouds) ARE translation-invariant.
  **RSA depends on its distance:** **Euclidean** and **centered cosine** are invariant to a point-cloud
  shift (= the language-offset); **raw cosine is NOT** (it depends on the origin); and **correlation
  distance is NOT either** (it's invariant to a per-vector affine, not a cloud shift). The original
  prereg endpoint used raw cosine → it is offset-contaminated (see §3A-check); the corrected canonical
  is Euclidean / centered-cosine.
- **Interpretation rule (enforced):** high shape-intrinsic + high Procrustes disparity = "same shape,
  differently embedded" — a real result, not a null.

**Step 4 — Label-shuffled null** (`label_shuffled_null()`). Break the index matching (permute ZH rows),
recompute each metric, report real value as z / percentile / p. **Shuffle counts:** the **primary
endpoint uses 2000** shuffles; the **exploratory table/control metrics use 200** (`n_shuffles_table`).
Shuffle-estimated p has finite resolution 1/(n+1), so we write `p < resolution` (e.g. `<5e-4` at 2000,
`<5e-3` at 200), never a literal `0`. The primary endpoint is only meaningful relative to this null.

**Step 5 — Cross-lingual decoding** (`run_cross_lingual_decode()`), ordinal concepts only. Train a
CV-ridge probe on one language's activations to predict the value (circular concepts → (cos θ, sin θ)),
test on the other; both directions. Run **uncentered AND language-mean-centered**; the gap isolates a
constant **language-offset** direction.

**Step 6 — Path validation** (`path_is_simple_closed_curve()`). Trace the values in semantic order through
the top-2 PCs: days should form a **simple closed curve** (ring), years a **monotone open curve** (line).
Justifies the "circle"/"line" label beyond a shared distance matrix.

**Step 7 — Offset-direction test** (`offset_direction_analysis()`) — "one global language-ID axis" vs
"per-concept centering." Convention `offset = mean(ZH) − mean(EN)`. (a) cos(offset_days, offset_years) vs a
random-vector-pair null; (b) cross-application: does subtracting the *other* concept's offset close the
uncentered→centered decode gap? **Weighted on the powered years→days direction** (days has headroom; years
is already co-located, so days→years is underpowered and does not gate the call). Conclusion = "single
global axis" only if cosine beats null AND years→days transfers.

**Step 8 — Pivot asymmetry** (`src/pivot.py`). EN→ZH minus ZH→EN cross-lingual decode quality per layer,
+ per-language fluency (perplexity). Near-zero ⇒ "shared by symmetry"; large EN-favoring ⇒ "English pivot."

**Step 9 — Verdict + report** (`_gate_verdict()`, `_write_report()`). Verdict checks the pre-registered
thresholds (`configs/phase1_dev.yaml: analysis.thresholds`) and prints exactly which bars pass/fail.

**Efficiency note (lossless):** with n points the data lives in a ≤2n-dim subspace, so `reduce_pair()`
projects each matched pair onto their joint row-space before the metrics — an **isometry**, so every metric
is numerically identical (unit-test `test_reduce_pair_is_lossless`) but far cheaper than operating in 2048-D.

---

## 3. KEY FINDINGS (job 25247 — numbers to check)

All from `results/phase1/h1_report.md` + `h1_metrics.csv`. Layer 18 = held-out-selected primary layer.

**(A) Primary endpoint — days RSA, held-out, readout, layer 18:**
- **r = 0.657, p = 0.024** (null μ=−0.010±0.298, z=2.24, 2000 shuffles).
- Clears the effect-size bar (≥0.50) ✅; does **NOT** clear p<0.001 ❌. **Acceptable** — dev run is
  exploratory; the confirmatory bar stays reserved for 7B. *(This is the honest headline number.)*

**(B) Two families @ layer 18** (these are best-layer-on-full-data = secondary/exploratory, ≥ the held-out 0.657):

| concept | RSA | linCKA | rbfCKA | idim EN/ZH | Procrustes disp. | princ-angle cos | SVCCA |
|---|---|---|---|---|---|---|---|
| days | 0.777 | 0.858 | 0.915 | 2.43 / 3.36 | 0.088 (null 0.379) | 0.238 | 1.000 (degenerate, n<dim) |
| years | 0.978 | 0.989 | 0.983 | 2.84 / 2.85 | 0.057 (null 0.936) | 0.743 | 0.887 |

Shape-intrinsic high, Procrustes disparity **low** (well below its null) → shapes align well *and* sit
similarly; for days the decode gap (below) says there's still a language offset.

**(C) Controls — the result that tempered the headline:**

| concept | RSA | vs null | linCKA |
|---|---|---|---|
| years (positive) | 0.978 | z=30 | 0.989 |
| days | 0.777 | z=3.2 | 0.858 |
| **kinship** (structure-specificity) | **0.785** | z=4.6 | 0.857 |
| **nouns** (floor) | **0.460** | z=2.2, p=.035 | 0.670 |

- **Noun floor = 0.46, NOT near-null** (pre-registered gate was <0.30) → absolute RSA sits on a generic
  cross-lingual-similarity pedestal; raw magnitudes are inflated.
- **days (0.777) ≈ kinship (0.785), gap = −0.009** → RSA does **not** distinguish days from a generic
  relational concept. Per the pre-committed grid (`preregistration.md` §9): *the metric partly tracks
  generic shared semantics → the days-specific geometry claim is WEAKER.* **years (0.98) is the clean win**
  (far above floor); days is not separated by RSA magnitude alone.

**(D) Cross-lingual decoding (uncentered → centered):**

| concept | EN→ZH | ZH→EN |
|---|---|---|
| days | 0.102 → 0.787 | 0.154 → 0.939 |
| years | 0.997 → 0.997 | 0.996 → 0.996 |

Days: large jump on centering ⇒ a **language-offset** sits between the two day-rings. Years: already
co-located (no gap).

**(E) Shared language-offset direction (across the two concepts tested) — RSA-independent:**
cos(offset_days, offset_years) = **0.642**, bootstrap (value-resampling, 1000×) **95% CI [0.631, 0.648]**,
vs random-pair null (z≈29, p<5e-4). years→days cross-transfer = **0.50 — exactly at the decision threshold
→ threshold-fragile**. → **conclusion: evidence for a shared language-offset direction across the two
concepts tested** (ceiling: "shared across days+years", NOT "global" — two concepts can't support global;
the cosine is stable, but the same-axis *transfer* reading is fragile).

**(F) §1b RSA translation-invariance check** (the primary cosine RSA is offset-contaminated):

| days RSA distance | cloud-translation-invariant? | r |
|---|---|---|
| cosine (uncentered) — *prereg original* | **NO** | 0.777 |
| **euclidean (canonical TI)** | **YES** | **0.681** |
| cosine, language-mean-centered (TI) | YES | 0.878 |
| correlation distance | NO (per-vector, not cloud-shift) | 0.777 |

Centering moves the cosine RSA by **Δ=0.10** (0.78→0.88; euclidean 0.68) — **material**, so the RSA and the
offset finding **overlap / are not cleanly separable**, exactly the §1 concern. Canonical RSA going forward
= **Euclidean / centered-cosine**; cosine retained for prereg continuity.

**(G) §3 order-aware ring test — the days-specific topological discriminator (RSA-independent):**
Does the *semantic* order trace a special-short closed tour vs random orderings? (lower-tail permutation p
over 5000 orders; low p ⇒ correct order is special ⇒ ring structure in that order.)

| concept | order-aware p (EN / ZH) | passes (<0.05)? |
|---|---|---|
| **days** | **0.0028 / 0.0028** | **✅ both** |
| years | 0.0002 / 0.0002 | ✅ both (short tour = line) |
| kinship | 0.0612 / 0.1596 | ✗ |
| nouns | 0.4519 / 0.9678 | ✗ |

**days passes in BOTH languages while kinship does not** → a defensible **days-specific** topological claim
that does NOT use the saturated RSA magnitude and is NOT order-privileged (it asks whether the *correct*
order is special among all orders). Intrinsic dim (days≈2.9, kinship≈2.9, nouns floor≈4.9) separates the
structured concepts from the floor but not days from kinship — so the **order-aware p is the discriminator**,
not idim or RSA. *(Bare ring-closure still shows days as the only EN/ZH closer, but that test is
order-privileged, so the order-aware p is the one to cite.)*
*(years "not a clean monotone line" stands: shared+co-located by decode, but not a straight 2-D line.)*

**(G) Pivot:** peak |asymmetry| = 0.901 at layer 4, **EN-favoring** (English-pivot signature); EN ppl 39.1
vs ZH ppl 28.2.

**(H) Position sensitivity (days RSA):** readout 0.777, last_concept 0.929, span_mean 0.961 — alignment is
*higher* at the span positions; readout (the pre-registered primary) is the conservative choice.

**(I) Behavior–geometry dissociation:** the base model fails EN day-succession behaviorally at ≈21%
**across raw, alt-phrasing, AND chat elicitations** (the phrasing/chat fix worked on the *instruct* model,
not base) — a genuine **behavioral failure**, not merely an elicitation artifact — yet it carries the day-ring
geometry. So this is **behavioral failure despite representational structure** (RSA-independent), reproduced
on the instruct model (`results/phase1_instruct/`). Why H1 is measured on geometry, not the behavioral quiz.

**(J) Layer profile (honest, dev):** days RSA peaks 0.831 at layer 23 and is high (≥80% of peak) across
layers 0–27 — a **broad band, not a sharp mid-layer peak**. Layer 18 is the held-out-*selected* layer.

**(K) Dev (Qwen3-1.7B-Base) vs confirmatory 7B (Qwen2.5-7B-Instruct), side by side — the cross-scale
robustness of the floor saturation is what makes the negative credible:**

| metric | dev 1.7B-Base | 7B-Instruct | read |
|---|---|---|---|
| noun-floor RSA (gate <0.30) | **0.46** ❌ | **0.466** ❌ | **flat across ~4× scale → saturation is robust, not a small-model artifact** |
| days RSA (report layer) | 0.78 | 0.85 | exploratory (under failed gate) |
| days − kinship RSA gap | −0.01 | −0.003 | days ≈ kinship at both scales → RSA not days-specific |
| canonical euclidean RSA (held-out) | 0.68, p=0.006 | 0.68, p=0.006 | clears ≥0.50, misses p<0.001 |
| centered-cosine RSA (held-out) | 0.88, p<5e-4 | 0.87, p=5e-4 | clears both (RSA endpoint is distance-dependent) |
| years decode (uncentered) | ~0.997 | ~0.995 | co-located, RSA-independent ✓ |
| days decode (uncentered, min–max) | 0.10–0.15 | **0.66–0.85** | **days co-location STRENGTHENS with scale** |
| days order-aware ring p (EN/ZH) | 0.003 / 0.003 | 0.003 / 0.003 | replicates; passes p<0.05 (not strict p<0.001) |
| kinship order-aware p (control) | 0.06 / 0.16 | 0.056 / 0.055 | control correctly fails at both scales |
| offset cos(days,years) / transfer | 0.64 / 0.50 | **0.45 / 0.32** | **NOT replicated → retired (per-concept centering at 7B)** |

---

## 4. Bottom line — REFRAME (strict bars NOT met; the defensible result is RSA-independent)

On the strict pre-registered bars, **H1 does NOT confirm at either scale** (canonical euclidean RSA misses
p<0.001; the saturation gate fails). The honest, stronger result separates a robust *methodological negative*
from the surviving *RSA-independent positives*:

- **Primary positive (RSA-independent, strongest, IMPROVES with scale):** cross-lingual decoding shows both
  concepts genuinely co-located — a probe trained in one language reads the other **uncentered** (years
  ~0.995; **days 0.66–0.85 at 7B, up from ~0.1 at dev**, both directions). Does not depend on the saturated
  metric. The dev→7B strengthening is a small **Platonic-convergence** signal (decode-vs-scale, NOT RSA-vs-scale).
- **Days-specific topology (RSA-independent):** the order-aware ring test replicates at 7B (p≈0.003 both
  languages; kinship control correctly fails ≈0.056) → days carries order-specific cyclic structure RSA
  saturation cannot fake — **at p<0.05, not the strict p<0.001**.
- **The instructive negative:** the noun-floor saturation gate **FAILS at BOTH scales (~0.46)** → cross-lingual
  RSA similarity is pervasive even for unstructured nouns → **RSA-magnitude is the wrong instrument** for
  shared-manifold claims; days RSA ≈ kinship at both scales. No RSA-magnitude claim stands (prereg §9).
- **RETIRED:** the shared language-offset axis — dev-scale-specific (cos 0.64→0.45, transfer 0.50→0.32,
  conclusion flips to **per-concept centering** at 7B). Likely because days is *more co-located* at 7B
  (smaller offset to share). Do not carry it forward.
- **HOLDS:** behavior↔geometry dissociation — the base model fails EN-day succession behaviorally across
  raw/alt/chat elicitations (≈21%) yet carries the day-ring geometry (**behavioral failure despite
  representational structure**, not an "elicitation artifact"); reproduced on the instruct model.

**Net:** decode-confirmed cross-lingual concept *sharing* (both concepts, strengthening with scale) + days
order-specific topology, with an explicit methodological negative that **RSA-magnitude saturates
cross-lingually**. `met=false`; the strict endpoint is not met and is not ratified.

**Scale note (per direction):** no run larger than 7B — the floor is flat across ~4× scale, so a third dot
won't un-saturate it. The honest scale signal is **decode-vs-scale** (1.7B→7B got *stronger*), not RSA-floor.

---

## 5. How to check my work

- **Reproduce:** `sbatch scripts/run_phase1.sbatch` (GPU) → regenerates `results/phase1/h1_report.md`,
  `h1_metrics.csv`, `figures/*`, `manifest_phase1_*.json`. Same `run_id` ⇒ same numbers.
- **The honest number is the held-out RSA (0.657, §3A)**, not the best-layer 0.777 — the report labels which
  is which. If you see "0.78" quoted as the headline, that's the secondary/exploratory value.
- **Check the controls did their job:** `h1_report.md` → "Controls" grid. The floor (nouns) and the
  days−kinship gap drive the tempering. If nouns were near-null and kinship ≪ days, the headline would be
  stronger; they aren't, so it's tempered. This is the single most important honesty check.
- **Check the null logic:** `src/align.py: label_shuffled_null` — it permutes ZH rows (breaks index match)
  and scores the real value as a percentile/z against the shuffle distribution (**2000** shuffles for the
  primary endpoint, **200** for the exploratory table/control metrics; p reported as `<resolution`).
- **Check the metrics are sane:** `tests/test_align.py` (run via `sbatch scripts/run_tests.sbatch`) —
  self-similarity = 1, orthogonal/scale-invariance of shape-intrinsic metrics, a known circle passes the
  path test / a line fails the ring test, the null centers near chance, and `reduce_pair` is lossless.
- **Check held-out selection is real:** `src/run_phase1.py: primary_endpoint` — peak layer chosen on the
  selection split, reported on the test split (not the same data).
- **Figures:** `results/phase1/figures/days_circle_en_zh.png` (the two rings + path overlay),
  `alignment_vs_layer.png` (shape vs embedding + null band), `pivot_asymmetry_vs_layer.png`.
- **Reproducibility:** `results/phase1/manifest_phase1_*.json` records git/source hash, config hash, model
  name+revision, dtype. `preregistration.md` records the thresholds, the kinship mapping, and the explicit
  "H1 may be confirmatory despite the behavioral gate" position — all fixed *before* the confirmatory run.

## 6. Known limitations / threats to validity (stated, not hidden)

- **Small n** (days 7, kinship 8, nouns 10): RSA over 21–28 distance pairs is noisy; nouns clears its null
  only marginally (p=.035). Treat control magnitudes as indicative, not precise.
- **Elevated floor / days≈kinship:** RSA magnitude is not days-specific at this scale (see §3C, §4).
- **Dev model is small + base + behaviorally weak on EN days.** Confirmatory claims wait for 7B.
- **`preconditions.met = false`** by design → every output is PRELIMINARY until the controls outcome is
  accepted and the confirmatory model is run.
- **ZH templates** were human-reviewed (native speaker, 2026-05-30); the fluency corpus shares that loop.
- **Instruct comparison** (base-vs-instruct) is parked (analysis-phase timeout); base is load-bearing here.
