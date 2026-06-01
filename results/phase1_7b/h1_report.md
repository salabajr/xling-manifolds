# H1 Report — Shared Concept Geometry (EN/ZH)

> 🟠 **PRELIMINARY (`met=False` — human ratifies; NOT auto-claimed).** Run on **`Qwen/Qwen2.5-7B-Instruct`**. On the strict pre-registered bars (canonical RSA ≥0.5 AND p<0.001, with the noun-floor saturation gate <0.3), H1 **does NOT confirm**.

**One-line read (PRELIMINARY, Qwen/Qwen2.5-7B-Instruct): on strict bars H1 does NOT confirm. Surviving RSA-INDEPENDENT positives: years co-located by decode (~1.00 uncentered) and days too (0.66–0.85); days order-aware ring holds (p≈0.003, kinship control fails ≈0.055, at p<0.05). The instructive negative: noun-floor saturation gate **FAILED** (0.47≥0.3) → RSA-magnitude UNSUPPORTED, days RSA≈kinship. Offset: offset axis NOT shared — **per-concept centering** (no shared axis at this scale). behavior↔geometry dissociate.** Not a ratified confirmatory claim.

- model: `Qwen/Qwen2.5-7B-Instruct` (transformer_lens, bf16)  ·  run_id: `wt7d5ac380bf_e44f69450d09`

## Primary endpoint (held-out; the honest H1 number)

**days RSA (distance-matrix Spearman), readout position, held-out split. CANONICAL distance = euclidean (translation-invariant, AMENDED §1); cosine retained for pre-registration continuity.**

| distance | role | peak layer | held-out RSA | p vs null | clears ≥0.50 & p<0.001? |
|---|---|---|---|---|---|
| euclidean ★canonical | canonical (translation-invariant) | 15 | 0.684 | 0.0055 | NO |
| cosine_centered | offset-removed (translation-invariant) | 18 | 0.865 | 0.0005 | YES |
| cosine | original prereg (NOT translation-invariant) | 14 | 0.696 | 0.0050 | NO |

- **CANONICAL (euclidean) held-out RSA = 0.684**, p = 0.0055 (z=2.30, 2000 shuffles) — this drives the verdict.
- vs the pre-registered confirmatory bars (on the canonical): clears the **effect-size bar (≥0.5)? YES**; clears the **significance bar (p<0.001)? NO**.
- **Honesty note (`Qwen/Qwen2.5-7B-Instruct`):** the canonical (euclidean) endpoint meets the effect-size bar but does NOT reach p<0.001 on the held-out split; note centered-cosine (also translation-invariant) DOES clear both bars, so the RSA endpoint is distance-dependent. Either way the RSA-magnitude reading is **under the failed noun-floor gate** (below), so it is reported as exploratory, not a gated positive. `met=false` → status PRELIMINARY (human ratifies).

### ⚠️ RSA translation-invariance check (§1 — canonical endpoint distance is now `euclidean`; the cosine row below is NOT translation-invariant and is shown for continuity)

Cosine distance depends on the origin, so the EN↔ZH **language-offset (a translation)** can inflate/deflate the raw-cosine RSA — i.e. the primary RSA and the offset finding are **not cleanly separable**. days RSA at the report layer under different distances:

| distance | cloud-translation-invariant? | days RSA |
|---|---|---|
| cosine (uncentered) — *prereg original* | **NO** | 0.853 |
| **euclidean** (canonical TI) | **YES** | 0.840 |
| cosine, language-mean-centered (TI) | YES (offset removed) | 0.935 |
| correlation distance | NO (per-vector, not cloud-shift) | 0.853 |

- centering changes the cosine RSA by **Δ=0.082** (0.853→0.935). **Material:** the offset was contributing to the raw-cosine RSA, so the RSA and offset findings overlap — read the translation-invariant rows (euclidean / centered) as the cleaner RSA.
- NOTE: **correlation distance is NOT the translation fix** (it is invariant to a per-vector affine, not to a cloud shift by an arbitrary vector); the genuinely translation-invariant choices are **euclidean** and **centered cosine**.
- **Amendment (pre-7B):** canonical RSA going forward = **euclidean** (or centered cosine) — both cloud-translation-invariant; the original cosine endpoint is retained for pre-registration continuity and reported alongside.

### Phase 1 gate verdict: **PRELIMINARY — PARTIAL / REFRAME**
> PRELIMINARY (preconditions §0 not fully recorded as met — NOT a confirmatory claim). Canonical RSA clears the effect-size bar with the path closed in BOTH languages, but the null does not reach the pre-registered p<0.001 on the held-out split. RSA test=0.684 (≥0.5? True); null p=0.0055 (<0.001? False); CKA lin/rbf=0.95/0.96 (≥0.6? True); Δidim=0.64 (≤1.0? True); path closed both langs? True. So the strict endpoint is NOT met on the canonical distance; the RSA-magnitude reading is exploratory (and, if the noun-floor gate failed, formally unsupported per prereg §9). The defensible result is the RSA-INDEPENDENT evidence (cross-lingual decode + the order-aware ring topology); carry the shared-but-differently-embedded / REFRAME framing forward.

## Layer profile (honest characterization)

- days RSA peaks at **r=0.853** (full-data layer 10); it is **high across layers 0–26** (≥80% of peak), i.e. a broad band, NOT a single sharp mid-layer spike.
- Layer **15** is the held-out-*selected* primary-endpoint layer (chosen on the selection split), distinct from the full-data peak. See `figures/alignment_vs_layer.*`.

## Two metric families (NEVER collapse these)

Shape-intrinsic = same shape regardless of embedding. Embedding-dependent = same place in the residual stream. **High shape-intrinsic + high Procrustes disparity = 'same shape, differently embedded' — a real result, not a null** (handoff §3.2).

**Invariance — be precise (corrected, §1):** linear/RBF **CKA** are feature-centered → **translation-invariant** (linear CKA also orthogonal- + isotropic-scale-invariant). **Procrustes** centers both clouds → translation-invariant (+ rotation, + scale via scipy.spatial). **RSA depends on its distance:** **Euclidean** and **centered cosine** are cloud-translation-invariant; **raw cosine is NOT**, and **correlation distance is NOT** either (it is per-vector, not cloud-shift). So 'shape-intrinsic' is not a blanket translation-invariance claim — the raw-cosine RSA specifically is contaminated by the offset.

NOTE: the RSA shown here is the **best-layer-on-full-data (secondary/exploratory)** value, ≥ the held-out primary (0.684) above — the held-out number is the honest one.

### `days` (layer 15)

| family | metric | value | vs null |
|---|---|---|---|
| shape | distance-matrix r (cosine) | 0.853 | 0.853 (null μ=-0.026±0.242, z=3.63, p=<0.005) |
| shape | linear CKA | 0.948 | 0.948 (null μ=0.600±0.081, z=4.30, p=<0.005) |
| shape | RBF CKA | 0.963 | 0.963 (null μ=0.689±0.064, z=4.32, p=<0.005) |
| shape | intrinsic dim (EN/ZH) | 3.97 / 3.32 | — |
| embed | Procrustes disparity | 0.042 | 0.042 (null μ=0.290±0.056, z=-4.41, p=<0.005) |
| embed | principal-angle mean cos (k=2) | 0.397 | 0.397 (null μ=0.397±0.000, z=-0.00, p=0.9250) |
| embed | SVCCA mean cca (DEGENERATE) | 1.000 | — |

### `years` (layer 15)

| family | metric | value | vs null |
|---|---|---|---|
| shape | distance-matrix r (cosine) | 0.978 | 0.978 (null μ=-0.002±0.034, z=28.73, p=<0.005) |
| shape | linear CKA | 0.987 | 0.987 (null μ=0.028±0.010, z=97.41, p=<0.005) |
| shape | RBF CKA | 0.988 | 0.988 (null μ=0.050±0.010, z=91.42, p=<0.005) |
| shape | intrinsic dim (EN/ZH) | 3.16 / 4.26 | — |
| embed | Procrustes disparity | 0.033 | 0.033 (null μ=0.897±0.010, z=-84.30, p=<0.005) |
| embed | principal-angle mean cos (k=2) | 0.714 | 0.714 (null μ=0.714±0.000, z=-0.00, p=0.7900) |
| embed | SVCCA mean cca  | 0.957 | — |

## Controls — structure-specificity grid (the informative quantity is the GAP vs days/years)

| concept | role | RSA r | RSA vs null | CKA(lin) |
|---|---|---|---|---|
| kinship | structure_specificity_control | 0.856 | 0.856 (null μ=-0.009±0.176, z=4.91, p=<0.005) | 0.931 |
| nouns | floor_calibration | 0.466 | 0.466 (null μ=-0.012±0.245, z=1.95, p=0.0350) | 0.826 |

_Reference: days RSA=0.853, years RSA=0.978 (best-on-full-data)._

**Pre-committed interpretation grid (prereg §9):**
- 🔴 noun floor RSA=0.466 ≥ 0.3 → **SATURATION GATE FAILED.** Per prereg §9, **NO positive RSA-magnitude geometry claim stands** until the metric is recalibrated. **All RSA-magnitude results below (days AND years) are EXPLORATORY**, not gated positives.
- kinship RSA=0.856, days−kinship gap=-0.003 → days RSA-magnitude is **≈ kinship (a structured control) → NOT days-specific**. (Under the failed floor gate this is exploratory regardless.)

**What the failed gate does and does NOT wound (explicit):**
- WOUNDS: any **RSA-magnitude** claim — the days RSA number, and the years RSA number — are exploratory, not gated positives.
- Does NOT wound the **RSA-independent** findings: years' cross-lingual sharing (decode r≈0.997, works uncentered), the decode centering jump, the shared offset axis, the order-aware ring test (below), and the behavior↔geometry dissociation. These do not use the saturated RSA metric.

## Order-aware ring test — days-specific topology, NOT order-privileged (#3)

The RSA magnitude is exploratory (failed floor gate) and bare ring-closure is order-privileged. This is the real discriminator: does the **semantic order** trace a special-short closed tour vs random orderings? p = lower-tail permutation p over 5000 random orders (low p ⇒ the correct order is a special short tour ⇒ ring structure in that order). RSA saturation cannot produce this.

| concept | ordered? | idim EN/ZH | ring closes EN/ZH | **order-aware p EN/ZH** |
|---|---|---|---|---|
| days | yes | 3.97/3.32 | ✅/✅ | 0.0028/0.0028 |
| years | yes | 3.16/4.26 | ✗/✗ | 0.0002/0.0002 |
| kinship | NO (arbitrary) | 3.25/3.20 | ✅/✗ | 0.0564/0.0554 |
| nouns | NO (arbitrary) | 7.19/5.40 | ✗/✗ | 0.4649/0.9432 |

- **Read:** days' semantic order is a special-short closed tour in BOTH languages (p<0.05) while kinship's is not — a **defensible days-specific topological claim** that does not rely on the saturated RSA magnitude.
- *Note:* intrinsic dim separates structured concepts (days/kinship) from the noun FLOOR but does not separate days from kinship; the order-aware p is the discriminator, not idim or RSA magnitude.

## Shared language-offset direction (across the two concepts tested) (#4)

- offset convention: `mean(ZH) - mean(EN)`.
- cos(offset_days, offset_years) = **0.452** vs random-pair null μ=0.000±0.016 (z=27.4, p=<0.0005) → beats null? **True**.
- **bootstrap stability** (value-resampling, 1000 resamples): 95% CI **[0.440, 0.456]** (mean 0.449). Value-level bootstrap (caches are template-averaged); coarse for days at n=7.
- cross-application transfer: **years→days = 0.32 (POWERED)**; days→years = nan (underpowered). 
- Ceiling claim is 'shared across the two concepts tested' (days+years), NOT 'global' — two concepts cannot support a global-axis claim. Weighted on the POWERED years→days direction (days→years underpowered). years→days transfer is near the 0.50 threshold — threshold-fragile; see bootstrap CI for stability.
- **Conclusion: per-concept centering** (ceiling: shared across the *two* concepts tested — NOT a 'global' axis; two concepts cannot support 'global').

## Cross-lingual decoding (centered vs uncentered — the gap = language-offset). RSA-INDEPENDENT.

| concept | direction | uncentered r | centered r |
|---|---|---|---|
| days | en2zh | 0.657 | 0.965 |
| days | zh2en | 0.852 | 0.940 |
| years | en2zh | 0.995 | 0.995 |
| years | zh2en | 0.995 | 0.995 |

This is an **RSA-independent** finding (a trained probe, not the distance-matrix metric), so it survives the failed floor gate. years decodes ~1.00 **uncentered** → genuinely co-located. days also decodes well **uncentered** (0.66–0.85) → fairly co-located, little offset. The offset test concluded: **per-concept centering**.

## Path validation

- **days** — EN: simple closed curve (circle-like) · ZH: simple closed curve (circle-like)
- **years** — EN: not a clean monotone curve · ZH: not a clean monotone curve
- **years — sharing vs topology are SEPARATE:** years is strongly *shared* cross-lingually (decode ≈0.997, co-located) but **does NOT pass** the monotone-line topology validation (likely curved / digit-token structure). Shared ✅, clean 2-D line ✗.

## Behavior–geometry dissociation (supporting evidence, RSA-independent)

The base model scores ~21% on the EN day-succession *behavioral* gate **across raw, alt-phrasing, AND chat-template elicitations** (the phrasing/chat fix worked on the *instruct* model, NOT the base) — i.e. a genuine **behavioral failure** on the base model — yet its EN day representations still trace a closed ring shape-shared with ZH. So this is **behavioral failure despite representational structure**: elicited next-token behavior and internal geometry dissociate. That is why H1 is measured on geometry, not the behavioral gate (and the instruct-comparison run reproduces the geometry — `results/phase1_instruct/`).

## English-pivot asymmetry
- peak |asymmetry|=0.758 at layer 2, EN-favoring (English-pivot signature, Wendler). Per-language fluency gap (EN−ZH mean logprob)=-0.567.
- fluency: EN ppl=47.7, ZH ppl=27.1 (EN−ZH mean logprob gap=-0.567)

## Position sensitivity (primary endpoint at each position, peak layer)

| position | days distance-matrix r |
|---|---|
| readout | 0.840 |
| last_concept | 0.397 |
| span_mean | 0.397 |

> ⚠️ Position sensitivity is NOT stable — this localizes where the language-agnostic representation forms and should be discussed (handoff §10).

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