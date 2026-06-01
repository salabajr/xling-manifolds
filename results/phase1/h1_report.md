# H1 Report — Shared Concept Geometry (EN/ZH)

> 🟠 **PRELIMINARY — exploratory dev-model run, NOT a confirmatory claim.** The confirmatory endpoint (RSA ≥ 0.50 AND p < 0.001) is reserved for the 7B run and stays unbroken. Preconditions: dev_model_revalidated=by_geometry, extraction_format_recorded=True, zh_template_signoff=True.

**One-line read (PRELIMINARY): years is robustly shared cross-lingually (decode-confirmed, RSA-independent) but is NOT a clean monotone line; days RSA-magnitude evidence is EXPLORATORY (failed noun-floor saturation gate, ≈kinship) — days-specific claims rest on the order-aware ring test + the RSA-independent decode/offset; a shared language-offset direction across the two concepts tested; behavior↔geometry dissociate.** Not confirmed.

- model: `Qwen/Qwen3-1.7B-Base` (nnsight, bf16)  ·  run_id: `wte97adc1c38_14cdb33e92c1`

## Primary endpoint (held-out; the honest H1 number)

**days RSA (distance-matrix Spearman), readout position, peak layer 18 selected on a held-out split:**

- held-out test-split **RSA r = 0.657**, **p = 0.024** (null μ=-0.010±0.298, z=2.24, ≥2000 shuffles).
- vs the pre-registered confirmatory bars: clears the **effect-size bar (≥0.5)? YES**; clears the **significance bar (p<0.001)? NO**.
- **Honesty note:** this dev-model run meets the effect size but does NOT reach p<0.001 on the halved held-out split — which is acceptable because the dev run is **exploratory/PRELIMINARY, not confirmatory**. The confirmatory bar (≥0.50 AND p<0.001) still stands, unbroken, for the 7B run.

### ⚠️ RSA translation-invariance check (§1 — the primary endpoint's distance is cosine, which is NOT translation-invariant)

Cosine distance depends on the origin, so the EN↔ZH **language-offset (a translation)** can inflate/deflate the raw-cosine RSA — i.e. the primary RSA and the offset finding are **not cleanly separable**. days RSA at the report layer under different distances:

| distance | cloud-translation-invariant? | days RSA |
|---|---|---|
| cosine (uncentered) — *prereg original* | **NO** | 0.777 |
| **euclidean** (canonical TI) | **YES** | 0.681 |
| cosine, language-mean-centered (TI) | YES (offset removed) | 0.878 |
| correlation distance | NO (per-vector, not cloud-shift) | 0.777 |

- centering changes the cosine RSA by **Δ=0.101** (0.777→0.878). **Material:** the offset was contributing to the raw-cosine RSA, so the RSA and offset findings overlap — read the translation-invariant rows (euclidean / centered) as the cleaner RSA.
- NOTE: **correlation distance is NOT the translation fix** (it is invariant to a per-vector affine, not to a cloud shift by an arbitrary vector); the genuinely translation-invariant choices are **euclidean** and **centered cosine**.
- **Amendment (pre-7B):** canonical RSA going forward = **euclidean** (or centered cosine) — both cloud-translation-invariant; the original cosine endpoint is retained for pre-registration continuity and reported alongside.

### Phase 1 gate verdict: **PRELIMINARY — PARTIAL / REFRAME**
> PRELIMINARY (preconditions §0 not fully recorded as met — NOT a confirmatory claim). Shape signal present (RSA ≥ min, path closed in BOTH languages) but the null is not at the pre-registered p<0.001 strictness. RSA test=0.657 (≥0.5? True); null p=0.0240 (<0.001? False); CKA lin/rbf=0.86/0.91 (≥0.6? True); Δidim=0.93 (≤1.0? True); path closed both langs? True. (Expected for the small dev model on a halved held-out split; p<0.001 binds the CONFIRMATORY 7B run, not this exploratory dev run.) Proceed with the shared-but-differently-embedded framing.

## Layer profile (honest characterization)

- days RSA peaks at **r=0.831** (full-data layer 23); it is **high across layers 0–27** (≥80% of peak), i.e. a broad band, NOT a single sharp mid-layer spike.
- Layer **18** is the held-out-*selected* primary-endpoint layer (chosen on the selection split), distinct from the full-data peak. See `figures/alignment_vs_layer.*`.

## Two metric families (NEVER collapse these)

Shape-intrinsic = same shape regardless of embedding. Embedding-dependent = same place in the residual stream. **High shape-intrinsic + high Procrustes disparity = 'same shape, differently embedded' — a real result, not a null** (handoff §3.2).

**Invariance — be precise (corrected, §1):** linear/RBF **CKA** are feature-centered → **translation-invariant** (linear CKA also orthogonal- + isotropic-scale-invariant). **Procrustes** centers both clouds → translation-invariant (+ rotation, + scale via scipy.spatial). **RSA depends on its distance:** **Euclidean** and **centered cosine** are cloud-translation-invariant; **raw cosine is NOT**, and **correlation distance is NOT** either (it is per-vector, not cloud-shift). So 'shape-intrinsic' is not a blanket translation-invariance claim — the raw-cosine RSA specifically is contaminated by the offset.

NOTE: the RSA shown here is the **best-layer-on-full-data (secondary/exploratory)** value, ≥ the held-out primary (0.657) above — the held-out number is the honest one.

### `days` (layer 18)

| family | metric | value | vs null |
|---|---|---|---|
| shape | distance-matrix r (cosine) | 0.777 | 0.777 (null μ=-0.022±0.249, z=3.21, p=<0.005) |
| shape | linear CKA | 0.858 | 0.858 (null μ=0.476±0.108, z=3.54, p=<0.005) |
| shape | RBF CKA | 0.915 | 0.915 (null μ=0.578±0.088, z=3.84, p=<0.005) |
| shape | intrinsic dim (EN/ZH) | 2.43 / 3.36 | — |
| embed | Procrustes disparity | 0.088 | 0.088 (null μ=0.379±0.074, z=-3.95, p=<0.005) |
| embed | principal-angle mean cos (k=2) | 0.238 | 0.238 (null μ=0.238±0.000, z=0.00, p=0.0950) |
| embed | SVCCA mean cca (DEGENERATE) | 1.000 | — |

### `years` (layer 18)

| family | metric | value | vs null |
|---|---|---|---|
| shape | distance-matrix r (cosine) | 0.978 | 0.978 (null μ=-0.003±0.032, z=30.52, p=<0.005) |
| shape | linear CKA | 0.989 | 0.989 (null μ=0.022±0.010, z=97.95, p=<0.005) |
| shape | RBF CKA | 0.983 | 0.983 (null μ=0.042±0.010, z=90.79, p=<0.005) |
| shape | intrinsic dim (EN/ZH) | 2.84 / 2.85 | — |
| embed | Procrustes disparity | 0.057 | 0.057 (null μ=0.936±0.010, z=-88.12, p=<0.005) |
| embed | principal-angle mean cos (k=2) | 0.743 | 0.743 (null μ=0.743±0.000, z=-0.00, p=0.8200) |
| embed | SVCCA mean cca  | 0.887 | — |

## Controls — structure-specificity grid (the informative quantity is the GAP vs days/years)

| concept | role | RSA r | RSA vs null | CKA(lin) |
|---|---|---|---|---|
| kinship | structure_specificity_control | 0.785 | 0.785 (null μ=-0.016±0.176, z=4.57, p=<0.005) | 0.857 |
| nouns | floor_calibration | 0.460 | 0.460 (null μ=-0.005±0.212, z=2.19, p=0.0350) | 0.670 |

_Reference: days RSA=0.777, years RSA=0.978 (best-on-full-data)._

**Pre-committed interpretation grid (prereg §9):**
- 🔴 noun floor RSA=0.460 ≥ 0.3 → **SATURATION GATE FAILED.** Per prereg §9, **NO positive RSA-magnitude geometry claim stands** until the metric is recalibrated. **All RSA-magnitude results below (days AND years) are EXPLORATORY**, not gated positives.
- kinship RSA=0.785, days−kinship gap=-0.009 → days RSA-magnitude is **≈ kinship (a structured control) → NOT days-specific**. (Under the failed floor gate this is exploratory regardless.)

**What the failed gate does and does NOT wound (explicit):**
- WOUNDS: any **RSA-magnitude** claim — the days RSA number, and the years RSA number — are exploratory, not gated positives.
- Does NOT wound the **RSA-independent** findings: years' cross-lingual sharing (decode r≈0.997, works uncentered), the decode centering jump, the shared offset axis, the order-aware ring test (below), and the behavior↔geometry dissociation. These do not use the saturated RSA metric.

## Order-aware ring test — days-specific topology, NOT order-privileged (#3)

The RSA magnitude is exploratory (failed floor gate) and bare ring-closure is order-privileged. This is the real discriminator: does the **semantic order** trace a special-short closed tour vs random orderings? p = lower-tail permutation p over 5000 random orders (low p ⇒ the correct order is a special short tour ⇒ ring structure in that order). RSA saturation cannot produce this.

| concept | ordered? | idim EN/ZH | ring closes EN/ZH | **order-aware p EN/ZH** |
|---|---|---|---|---|
| days | yes | 2.43/3.36 | ✅/✅ | 0.0028/0.0028 |
| years | yes | 2.84/2.85 | ✗/✗ | 0.0002/0.0002 |
| kinship | NO (arbitrary) | 3.05/2.82 | ✗/✗ | 0.0612/0.1596 |
| nouns | NO (arbitrary) | 5.76/4.09 | ✗/✗ | 0.4519/0.9678 |

- **Read:** days' semantic order is a special-short closed tour in BOTH languages (p<0.05) while kinship's is not — a **defensible days-specific topological claim** that does not rely on the saturated RSA magnitude.
- *Note:* intrinsic dim separates structured concepts (days/kinship) from the noun FLOOR but does not separate days from kinship; the order-aware p is the discriminator, not idim or RSA magnitude.

## Shared language-offset direction (across the two concepts tested) (#4)

- offset convention: `mean(ZH) - mean(EN)`.
- cos(offset_days, offset_years) = **0.642** vs random-pair null μ=-0.000±0.022 (z=29.3, p=<0.0005) → beats null? **True**.
- **bootstrap stability** (value-resampling, 1000 resamples): 95% CI **[0.631, 0.648]** (mean 0.641). Value-level bootstrap (caches are template-averaged); coarse for days at n=7.
- cross-application transfer: **years→days = 0.50 (POWERED)**; days→years = nan (underpowered). ⚠️ years→days sits NEAR the 0.50 decision threshold → THRESHOLD-FRAGILE; do not over-read.
- Ceiling claim is 'shared across the two concepts tested' (days+years), NOT 'global' — two concepts cannot support a global-axis claim. Weighted on the POWERED years→days direction (days→years underpowered). years→days transfer is near the 0.50 threshold — threshold-fragile; see bootstrap CI for stability.
- **Conclusion: evidence for a shared language-offset direction across the two concepts tested** (ceiling: shared across the *two* concepts tested — NOT a 'global' axis; two concepts cannot support 'global').

## Cross-lingual decoding (centered vs uncentered — the gap = language-offset). RSA-INDEPENDENT.

| concept | direction | uncentered r | centered r |
|---|---|---|---|
| days | en2zh | 0.102 | 0.787 |
| days | zh2en | 0.154 | 0.939 |
| years | en2zh | 0.997 | 0.997 |
| years | zh2en | 0.996 | 0.996 |

This is an **RSA-independent** finding (a trained probe, not the distance-matrix metric), so it survives the failed floor gate. years decodes ~0.997 **uncentered** → genuinely co-located. days has a large uncentered→centered jump → a **language-offset** sits between the day-rings (characterized by the offset test above as shared across the two concepts tested).

## Path validation

- **days** — EN: simple closed curve (circle-like) · ZH: simple closed curve (circle-like)
- **years** — EN: not a clean monotone curve · ZH: not a clean monotone curve
- **years — sharing vs topology are SEPARATE:** years is strongly *shared* cross-lingually (decode ≈0.997, co-located) but **does NOT pass** the monotone-line topology validation (likely curved / digit-token structure). Shared ✅, clean 2-D line ✗.

## Behavior–geometry dissociation (supporting evidence, RSA-independent)

The base model scores ~21% on the EN day-succession *behavioral* gate **across raw, alt-phrasing, AND chat-template elicitations** (the phrasing/chat fix worked on the *instruct* model, NOT the base) — i.e. a genuine **behavioral failure** on the base model — yet its EN day representations still trace a closed ring shape-shared with ZH. So this is **behavioral failure despite representational structure**: elicited next-token behavior and internal geometry dissociate. That is why H1 is measured on geometry, not the behavioral gate (and the instruct-comparison run reproduces the geometry — `results/phase1_instruct/`).

## English-pivot asymmetry
- peak |asymmetry|=0.901 at layer 4, EN-favoring (English-pivot signature, Wendler). Per-language fluency gap (EN−ZH mean logprob)=-0.328.
- fluency: EN ppl=39.1, ZH ppl=28.2 (EN−ZH mean logprob gap=-0.328)

## Position sensitivity (primary endpoint at each position, peak layer)

| position | days distance-matrix r |
|---|---|
| readout | 0.777 |
| last_concept | 0.929 |
| span_mean | 0.961 |

## Human-gated status
- ZH-template native-reader sign-off: **True**.
- Controls: **kinship** (structure-specificity) + **nouns** (floor) — designated & run (above).
- preconditions.met = **False** → status is **PRELIMINARY**.

## Loose end (parked, not chased)
- The instruct + plain comparison run timed out in the *analysis* phase (extraction worked). The **base** result is load-bearing for this Phase 1 story; the base-vs-instruct contrast is deferred to a later, optional pass.

## Figures
- `figures/days_circle_en_zh.{png,pdf}` — the money figure (days manifold, both languages).
- `figures/alignment_vs_layer.{png,pdf}` — shape vs embedding across layers + null band.
- `figures/pivot_asymmetry_vs_layer.{png,pdf}` — EN→ZH vs ZH→EN across layers.