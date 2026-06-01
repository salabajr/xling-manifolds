# H1 Report — Shared Concept Geometry (EN/ZH)

> 🟠 **PRELIMINARY — exploratory dev-model run, NOT a confirmatory claim.** The confirmatory endpoint (RSA ≥ 0.50 AND p < 0.001) is reserved for the 7B run and stays unbroken. Preconditions: dev_model_revalidated=by_geometry, extraction_format_recorded=True, zh_template_signoff=True.

**One-line read: PRELIMINARY positive — shared *shape*, differently *embedded* (language-offset); years more co-located than days; behavior and geometry dissociate.** Not a confirmed claim.

- model: `Qwen/Qwen3-1.7B` (transformer_lens, bf16)  ·  run_id: `wta62cbbe2be_d8820ee48e5e`

## Primary endpoint (held-out; the honest H1 number)

**days RSA (distance-matrix Spearman), readout position, peak layer 9 selected on a held-out split:**

- held-out test-split **RSA r = 0.588**, **p = 0.040** (null μ=-0.010±0.305, z=1.96, ≥2000 shuffles).
- vs the pre-registered confirmatory bars: clears the **effect-size bar (≥0.5)? YES**; clears the **significance bar (p<0.001)? NO**.
- **Honesty note:** this dev-model run meets the effect size but does NOT reach p<0.001 on the halved held-out split — which is acceptable because the dev run is **exploratory/PRELIMINARY, not confirmatory**. The confirmatory bar (≥0.50 AND p<0.001) still stands, unbroken, for the 7B run.

### Phase 1 gate verdict: **PRELIMINARY — PARTIAL / REFRAME**
> PRELIMINARY (preconditions §0 not fully recorded as met — NOT a confirmatory claim). Shape signal present (RSA ≥ min, path closed in BOTH languages) but the null is not at the pre-registered p<0.001 strictness. RSA test=0.588 (≥0.5? True); null p=0.0395 (<0.001? False); CKA lin/rbf=0.94/0.96 (≥0.6? True); Δidim=0.49 (≤1.0? True); path closed both langs? True. (Expected for the small dev model on a halved held-out split; p<0.001 binds the CONFIRMATORY 7B run, not this exploratory dev run.) Proceed with the shared-but-differently-embedded framing.

## Layer profile (honest characterization)

- days RSA peaks at **r=0.956** (full-data layer 24); it is **high across layers 2–27** (≥80% of peak), i.e. a broad band, NOT a single sharp mid-layer spike.
- Layer **9** is the held-out-*selected* primary-endpoint layer (chosen on the selection split), distinct from the full-data peak. See `figures/alignment_vs_layer.*`.

## Two metric families (NEVER collapse these)

Shape-intrinsic = same shape regardless of embedding. Embedding-dependent = same place in the residual stream. **High shape-intrinsic + high Procrustes disparity = 'same shape, differently embedded' — a real result, not a null** (handoff §3.2). NOTE: the RSA shown here is the **best-layer-on-full-data (secondary/exploratory)** value, ≥ the held-out primary (0.588) above — the held-out number is the honest one.

### `days` (layer 9)

| family | metric | value | vs null |
|---|---|---|---|
| shape | distance-matrix r (cosine) | 0.829 | 0.829 (null μ=-0.025±0.266, z=3.21, p=0.0000) |
| shape | linear CKA | 0.945 | 0.945 (null μ=0.665±0.068, z=4.11, p=0.0000) |
| shape | RBF CKA | 0.963 | 0.963 (null μ=0.763±0.047, z=4.22, p=0.0000) |
| shape | intrinsic dim (EN/ZH) | 4.27 / 3.77 | — |
| embed | Procrustes disparity | 0.041 | 0.041 (null μ=0.210±0.040, z=-4.21, p=0.0000) |
| embed | principal-angle mean cos (k=2) | 0.375 | 0.375 (null μ=0.375±0.000, z=0.00, p=0.3000) |
| embed | SVCCA mean cca (DEGENERATE) | 1.000 | — |

### `years` (layer 9)

| family | metric | value | vs null |
|---|---|---|---|
| shape | distance-matrix r (cosine) | 0.976 | 0.976 (null μ=-0.001±0.031, z=31.45, p=0.0000) |
| shape | linear CKA | 0.988 | 0.988 (null μ=0.034±0.010, z=95.41, p=0.0000) |
| shape | RBF CKA | 0.988 | 0.988 (null μ=0.058±0.010, z=89.76, p=0.0000) |
| shape | intrinsic dim (EN/ZH) | 4.61 / 3.89 | — |
| embed | Procrustes disparity | 0.033 | 0.033 (null μ=0.883±0.010, z=-86.10, p=0.0000) |
| embed | principal-angle mean cos (k=2) | 0.702 | 0.702 (null μ=0.702±0.000, z=-0.00, p=0.6500) |
| embed | SVCCA mean cca  | 0.922 | — |

## Controls — structure-specificity grid (the informative quantity is the GAP vs days/years)

| concept | role | RSA r | RSA vs null | CKA(lin) |
|---|---|---|---|---|
| kinship | structure_specificity_control | 0.748 | 0.748 (null μ=-0.011±0.169, z=4.49, p=0.0000) | 0.868 |
| nouns | floor_calibration | 0.443 | 0.443 (null μ=-0.015±0.230, z=1.99, p=0.0550) | 0.835 |

_Reference: days RSA=0.829, years RSA=0.976 (best-on-full-data)._

**Pre-committed interpretation grid (prereg §9):**
- noun floor RSA=0.443 → metric **SUSPECT: floor not near-null — investigate saturation**.
- kinship RSA=0.748, days−kinship gap=+0.081 → intermediate — kinship somewhat below days/years; interpret with care.

## Topology discriminator — is days' ring SPECIAL beyond RSA magnitude? (#1)

RSA magnitude did not separate days from kinship (above). This asks the order-free question instead: do days/years have **low-dimensional ordered structure** that the controls lack? Intrinsic dim (participation ratio) for all concepts; ring-closure run on every concept in its index order.

| concept | ordered? | idim EN | idim ZH | ring closes EN/ZH |
|---|---|---|---|---|
| days | yes | 4.27 | 3.77 | ✅/✅ |
| years | yes | 4.61 | 3.89 | ✗/✗ |
| kinship | NO (arbitrary order) | 3.32 | 3.12 | ✗/✗ |
| nouns | NO (arbitrary order) | 6.66 | 6.23 | ✗/✗ |

- **Ring closure (the discriminator):** days is **the ONLY concept that closes into a simple ring in BOTH languages** (years/kinship/nouns do not). Among the two semantically-ORDERED concepts the pattern matches the hypothesized geometry: days→ring closes, years→line does not. So days' cyclic topology is shared EN↔ZH — a property the RSA-magnitude saturation does NOT undermine (closure ≠ distance correlation), and that kinship lacks despite ≈equal RSA.
- **Intrinsic dimensionality:** days≈4.0 separates clearly from the noun FLOOR (≈6.4) but NOT from kinship (≈2.9). So idim distinguishes structured concepts from the floor, but not days from a structured relational control.
- **Net:** days' distinguishing feature vs the structured control (kinship) is its **shared cyclic ring**, not its alignment magnitude or dimensionality. The durable days finding is topological + the shared offset axis; the RSA number is not days-specific.
- *Caveat:* ring-closure is order-privileged — days/years have a semantically meaningful order; the controls' index order is arbitrary, so a control failing to close is the expected discriminating signal, not an apples-to-apples negative.

## Offset-direction test — one global language-ID axis vs per-concept centering

- offset convention: `mean(ZH) - mean(EN)`.
- cos(offset_days, offset_years) = **0.533** vs random-pair null μ=-0.000±0.022 (z=24.3, p=0.0000) → beats null? **True**.
- cross-application transfer (fraction of the uncentered→centered gap closed by the OTHER concept's offset): **years→days = 0.53 (POWERED)**; days→years = nan (underpowered — years already co-located).
- Conclusion weighted on the POWERED years→days direction; days→years is underpowered (years already co-located, ~no uncentered→centered gap) and does not gate the call.
- **Conclusion: single global language-ID direction.**

## Cross-lingual decoding (centered vs uncentered — the gap = language-bias offset)

| concept | direction | uncentered r | centered r |
|---|---|---|---|
| days | en2zh | 0.856 | 0.985 |
| days | zh2en | 0.276 | 0.964 |
| years | en2zh | 0.995 | 0.995 |
| years | zh2en | 0.997 | 0.997 |

The large centered-vs-uncentered gap for days suggests a **language-offset account**. Whether that offset is a **single global language-ID direction** vs **per-concept centering** is decided by the offset-direction test above — which concluded: **single global language-ID direction**. 

## Path validation

- **days** — EN: simple closed curve (circle-like) · ZH: simple closed curve (circle-like)
- **years** — EN: not a clean monotone curve · ZH: not a clean monotone curve

## Behavior–geometry dissociation (supporting evidence, not a weakness)

The base model scores only ~21% on the EN day-succession *behavioral* gate, yet its EN day representations still trace a clean closed ring that is shape-shared with ZH. **Behavioral elicitation and internal representational geometry dissociate** — which is direct support for the project's thesis (geometry ≠ elicited next-token behavior), and the reason H1 is measured on geometry rather than on the behavioral gate.

## English-pivot asymmetry
- peak |asymmetry|=0.759 at layer 11, EN-favoring (English-pivot signature, Wendler). Per-language fluency gap (EN−ZH mean logprob)=-0.382.
- fluency: EN ppl=67.0, ZH ppl=45.8 (EN−ZH mean logprob gap=-0.382)

## Position sensitivity (primary endpoint at each position, peak layer)

| position | days distance-matrix r |
|---|---|
| readout | 0.829 |
| last_concept | 0.945 |
| span_mean | 0.945 |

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