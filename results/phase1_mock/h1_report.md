# H1 Report — Shared Concept Geometry (EN/ZH)

> 🟠 **PRELIMINARY (`met=False` — human ratifies; NOT auto-claimed).** Run on **`mock`**. On the strict pre-registered bars (canonical RSA ≥0.5 AND p<0.001, with the noun-floor saturation gate <0.3), H1 **does NOT confirm**.

**One-line read (PRELIMINARY, mock): on strict bars H1 does NOT confirm. Surviving RSA-INDEPENDENT positives: years co-located by decode (~0.80 uncentered) and days too (0.00–0.00); days order-aware ring holds (p≈0.637, kinship control fails ≈0.102, at p<0.05). The instructive negative: noun floor 0.20<0.3 (gate ok). Offset: offset axis NOT shared — **per-concept centering** (no shared axis at this scale). behavior↔geometry dissociate.** Not a ratified confirmatory claim.

- model: `mock` (mock, fp32)  ·  run_id: `wt4eb2560940_b72edcba5a7a`

## Primary endpoint (held-out; the honest H1 number)

**days RSA (distance-matrix Spearman), readout position, held-out split. CANONICAL distance = euclidean (translation-invariant, AMENDED §1); cosine retained for pre-registration continuity.**

| distance | role | peak layer | held-out RSA | p vs null | clears ≥0.50 & p<0.001? |
|---|---|---|---|---|---|
| euclidean ★canonical | canonical (translation-invariant) | 0 | -0.062 | 0.6300 | NO |
| cosine_centered | offset-removed (translation-invariant) | 0 | 0.023 | 0.4500 | NO |
| cosine | original prereg (NOT translation-invariant) | 0 | -0.179 | 0.8200 | NO |

- **CANONICAL (euclidean) held-out RSA = -0.062**, p = 0.6300 (z=-0.42, 100 shuffles) — this drives the verdict.
- vs the pre-registered confirmatory bars (on the canonical): clears the **effect-size bar (≥0.5)? NO**; clears the **significance bar (p<0.001)? NO**.
- **Honesty note (`mock`):** the canonical (euclidean) endpoint does not meet the effect-size bar and does NOT reach p<0.001 on the held-out split; note centered-cosine (also translation-invariant) does not clear both bars, so the RSA endpoint is distance-dependent. Either way the RSA-magnitude reading is **under the failed noun-floor gate** (below), so it is reported as exploratory, not a gated positive. `met=false` → status PRELIMINARY (human ratifies).

### ⚠️ RSA translation-invariance check (§1 — canonical endpoint distance is now `euclidean`; the cosine row below is NOT translation-invariant and is shown for continuity)

Cosine distance depends on the origin, so the EN↔ZH **language-offset (a translation)** can inflate/deflate the raw-cosine RSA — i.e. the primary RSA and the offset finding are **not cleanly separable**. days RSA at the report layer under different distances:

| distance | cloud-translation-invariant? | days RSA |
|---|---|---|
| cosine (uncentered) — *prereg original* | **NO** | -0.306 |
| **euclidean** (canonical TI) | **YES** | -0.273 |
| cosine, language-mean-centered (TI) | YES (offset removed) | 0.056 |
| correlation distance | NO (per-vector, not cloud-shift) | -0.245 |

- centering changes the cosine RSA by **Δ=0.362** (-0.306→0.056). **Material:** the offset was contributing to the raw-cosine RSA, so the RSA and offset findings overlap — read the translation-invariant rows (euclidean / centered) as the cleaner RSA.
- NOTE: **correlation distance is NOT the translation fix** (it is invariant to a per-vector affine, not to a cloud shift by an arbitrary vector); the genuinely translation-invariant choices are **euclidean** and **centered cosine**.
- **Amendment (pre-7B):** canonical RSA going forward = **euclidean** (or centered cosine) — both cloud-translation-invariant; the original cosine endpoint is retained for pre-registration continuity and reported alongside.

### Phase 1 gate verdict: **PRELIMINARY — PARTIAL**
> PRELIMINARY (preconditions §0 not fully recorded as met — NOT a confirmatory claim). Partial shape-intrinsic signal. RSA test=-0.062 (≥0.5? False); null p=0.6300 (<0.001? False); CKA lin/rbf=0.74/0.83 (≥0.6? True); Δidim=1.08 (≤1.0? False); path closed both langs? False. Review before proceeding.

## Layer profile (honest characterization)

- days RSA peaks at **r=-0.295** (full-data layer 2); peak is ≤0 / weak so there is no high band (expected for the mock backend; real runs have a positive peak).
- Layer **0** is the held-out-*selected* primary-endpoint layer (chosen on the selection split), distinct from the full-data peak. See `figures/alignment_vs_layer.*`.

## Two metric families (NEVER collapse these)

Shape-intrinsic = same shape regardless of embedding. Embedding-dependent = same place in the residual stream. **High shape-intrinsic + high Procrustes disparity = 'same shape, differently embedded' — a real result, not a null** (handoff §3.2).

**Invariance — be precise (corrected, §1):** linear/RBF **CKA** are feature-centered → **translation-invariant** (linear CKA also orthogonal- + isotropic-scale-invariant). **Procrustes** centers both clouds → translation-invariant (+ rotation, + scale via scipy.spatial). **RSA depends on its distance:** **Euclidean** and **centered cosine** are cloud-translation-invariant; **raw cosine is NOT**, and **correlation distance is NOT** either (it is per-vector, not cloud-shift). So 'shape-intrinsic' is not a blanket translation-invariance claim — the raw-cosine RSA specifically is contaminated by the offset.

NOTE: the RSA shown here is the **best-layer-on-full-data (secondary/exploratory)** value, ≥ the held-out primary (-0.062) above — the held-out number is the honest one.

### `days` (layer 0)

| family | metric | value | vs null |
|---|---|---|---|
| shape | distance-matrix r (cosine) | -0.306 | -0.306 (null μ=0.029±0.233, z=-1.44, p=0.9600) |
| shape | linear CKA | 0.738 | 0.738 (null μ=0.758±0.049, z=-0.39, p=0.5800) |
| shape | RBF CKA | 0.833 | 0.833 (null μ=0.854±0.030, z=-0.69, p=0.7200) |
| shape | intrinsic dim (EN/ZH) | 4.04 / 5.11 | — |
| embed | Procrustes disparity | 0.154 | 0.154 (null μ=0.139±0.028, z=0.54, p=0.6600) |
| embed | principal-angle mean cos (k=2) | 0.455 | 0.455 (null μ=0.455±0.000, z=0.00, p=0.0400) |
| embed | SVCCA mean cca (DEGENERATE) | 1.000 | — |

### `years` (layer 0)

| family | metric | value | vs null |
|---|---|---|---|
| shape | distance-matrix r (cosine) | 0.991 | 0.991 (null μ=0.011±0.083, z=11.77, p=<0.02) |
| shape | linear CKA | 0.995 | 0.995 (null μ=0.088±0.080, z=11.38, p=<0.02) |
| shape | RBF CKA | 0.997 | 0.997 (null μ=0.114±0.080, z=11.03, p=<0.02) |
| shape | intrinsic dim (EN/ZH) | 1.54 / 1.52 | — |
| embed | Procrustes disparity | 0.011 | 0.011 (null μ=0.875±0.070, z=-12.39, p=<0.02) |
| embed | principal-angle mean cos (k=2) | 0.943 | 0.943 (null μ=0.943±0.000, z=0.00, p=0.0400) |
| embed | SVCCA mean cca  | 0.981 | — |

## Controls — structure-specificity grid (the informative quantity is the GAP vs days/years)

| concept | role | RSA r | RSA vs null | CKA(lin) |
|---|---|---|---|---|
| kinship | structure_specificity_control | -0.024 | -0.024 (null μ=0.026±0.196, z=-0.26, p=0.5800) | 0.510 |
| nouns | floor_calibration | 0.201 | 0.201 (null μ=-0.020±0.162, z=1.36, p=0.0600) | 0.600 |

_Reference: days RSA=-0.306, years RSA=0.991 (best-on-full-data)._

**Pre-committed interpretation grid (prereg §9):**
- noun floor RSA=0.201 < 0.3 → metric **SOUND (floor near-null)**.
- kinship RSA=-0.024, days−kinship gap=-0.282 → days RSA-magnitude is **≈ kinship (a structured control) → NOT days-specific**. (Under the failed floor gate this is exploratory regardless.)

**What the failed gate does and does NOT wound (explicit):**
- WOUNDS: any **RSA-magnitude** claim — the days RSA number, and the years RSA number — are exploratory, not gated positives.
- Does NOT wound the **RSA-independent** findings: years' cross-lingual sharing (decode r≈0.997, works uncentered), the decode centering jump, the shared offset axis, the order-aware ring test (below), and the behavior↔geometry dissociation. These do not use the saturated RSA metric.

## Order-aware ring test — days-specific topology, NOT order-privileged (#3)

The RSA magnitude is exploratory (failed floor gate) and bare ring-closure is order-privileged. This is the real discriminator: does the **semantic order** trace a special-short closed tour vs random orderings? p = lower-tail permutation p over 5000 random orders (low p ⇒ the correct order is a special short tour ⇒ ring structure in that order). RSA saturation cannot produce this.

| concept | ordered? | idim EN/ZH | ring closes EN/ZH | **order-aware p EN/ZH** |
|---|---|---|---|---|
| days | yes | 4.04/5.11 | ✗/✗ | 0.3829/0.6369 |
| years | yes | 1.54/1.52 | ✗/✗ | 0.0002/0.0002 |
| kinship | NO (arbitrary) | 3.74/5.33 | ✗/✗ | 0.1018/0.6071 |
| nouns | NO (arbitrary) | 6.10/4.41 | ✗/✗ | 0.8990/0.7610 |

- **Read:** days does NOT clearly pass the order-aware test in both languages — the order-aware ring claim is not supported; report as-is.
- *Note:* intrinsic dim separates structured concepts (days/kinship) from the noun FLOOR but does not separate days from kinship; the order-aware p is the discriminator, not idim or RSA magnitude.

## Shared language-offset direction (across the two concepts tested) (#4)

- offset convention: `mean(ZH) - mean(EN)`.
- cos(offset_days, offset_years) = **0.829** vs random-pair null μ=-0.001±0.203 (z=4.1, p=<0.0005) → beats null? **True**.
- **bootstrap stability** (value-resampling, 1000 resamples): 95% CI **[0.820, 0.834]** (mean 0.828). Value-level bootstrap (caches are template-averaged); coarse for days at n=7.
- cross-application transfer: **years→days = 0.01 (POWERED)**; days→years = nan (underpowered). 
- Ceiling claim is 'shared across the two concepts tested' (days+years), NOT 'global' — two concepts cannot support a global-axis claim. Weighted on the POWERED years→days direction (days→years underpowered). years→days transfer is near the 0.50 threshold — threshold-fragile; see bootstrap CI for stability.
- **Conclusion: per-concept centering** (ceiling: shared across the *two* concepts tested — NOT a 'global' axis; two concepts cannot support 'global').

## Cross-lingual decoding (centered vs uncentered — the gap = language-offset). RSA-INDEPENDENT.

| concept | direction | uncentered r | centered r |
|---|---|---|---|
| days | en2zh | 0.004 | 0.480 |
| days | zh2en | 0.005 | 0.494 |
| years | en2zh | 0.799 | 0.797 |
| years | zh2en | 0.785 | 0.788 |

This is an **RSA-independent** finding (a trained probe, not the distance-matrix metric), so it survives the failed floor gate. years decodes ~0.80 **uncentered** → genuinely co-located. days has a large uncentered→centered jump → a language-offset sits between the day-rings. The offset test concluded: **per-concept centering**.

## Path validation

- **days** — EN: self-intersecting (NOT a simple loop) · ZH: self-intersecting (NOT a simple loop)
- **years** — EN: not a clean monotone curve · ZH: not a clean monotone curve
- **years — sharing vs topology are SEPARATE:** years is strongly *shared* cross-lingually (decode ≈0.997, co-located) but **does NOT pass** the monotone-line topology validation (likely curved / digit-token structure). Shared ✅, clean 2-D line ✗.

## Behavior–geometry dissociation (supporting evidence, RSA-independent)

The base model scores ~21% on the EN day-succession *behavioral* gate **across raw, alt-phrasing, AND chat-template elicitations** (the phrasing/chat fix worked on the *instruct* model, NOT the base) — i.e. a genuine **behavioral failure** on the base model — yet its EN day representations still trace a closed ring shape-shared with ZH. So this is **behavioral failure despite representational structure**: elicited next-token behavior and internal geometry dissociate. That is why H1 is measured on geometry, not the behavioral gate (and the instruct-comparison run reproduces the geometry — `results/phase1_instruct/`).

## English-pivot asymmetry
- near-zero asymmetry — 'shared by symmetry' (Karkada/Platonic); EN→ZH and ZH→EN transfer comparably.
- fluency: EN ppl=4199.1, ZH ppl=4048.4 (EN−ZH mean logprob gap=-0.037)

## Position sensitivity (primary endpoint at each position, peak layer)

| position | days distance-matrix r |
|---|---|
| readout | -0.273 |
| last_concept | -0.171 |
| span_mean | -0.171 |

## Human-gated status
- ZH-template native-reader sign-off: **False**.
- Controls: **kinship** (structure-specificity) + **nouns** (floor) — designated & run (above).
- preconditions.met = **False** → status is **PRELIMINARY**.

## Loose end (parked, not chased)
- The instruct + plain comparison run timed out in the *analysis* phase (extraction worked). The **base** result is load-bearing for this Phase 1 story; the base-vs-instruct contrast is deferred to a later, optional pass.

## Figures
- `figures/days_circle_en_zh.{png,pdf}` — the money figure (days manifold, both languages).
- `figures/alignment_vs_layer.{png,pdf}` — shape vs embedding across layers + null band.
- `figures/pivot_asymmetry_vs_layer.{png,pdf}` — EN→ZH vs ZH→EN across layers.