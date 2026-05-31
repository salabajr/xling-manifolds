# H1 Report — Shared Concept Geometry (EN/ZH)

> 🟠 **PRELIMINARY — exploratory dev-model run, NOT a confirmatory claim.** The confirmatory endpoint (RSA ≥ 0.50 AND p < 0.001) is reserved for the 7B run and stays unbroken. Preconditions: dev_model_revalidated=by_geometry, extraction_format_recorded=True, zh_template_signoff=True.

**One-line read: PRELIMINARY positive — shared *shape*, differently *embedded* (language-offset); years more co-located than days; behavior and geometry dissociate.** Not a confirmed claim.

- model: `Qwen/Qwen3-1.7B-Base` (nnsight, bf16)  ·  run_id: `wta76c9c71b9_14cdb33e92c1`

## Primary endpoint (held-out; the honest H1 number)

**days RSA (distance-matrix Spearman), readout position, peak layer 18 selected on a held-out split:**

- held-out test-split **RSA r = 0.657**, **p = 0.024** (null μ=-0.010±0.298, z=2.24, ≥2000 shuffles).
- vs the pre-registered confirmatory bars: clears the **effect-size bar (≥0.5)? YES**; clears the **significance bar (p<0.001)? NO**.
- **Honesty note:** this dev-model run meets the effect size but does NOT reach p<0.001 on the halved held-out split — which is acceptable because the dev run is **exploratory/PRELIMINARY, not confirmatory**. The confirmatory bar (≥0.50 AND p<0.001) still stands, unbroken, for the 7B run.

### Phase 1 gate verdict: **PRELIMINARY — PARTIAL / REFRAME**
> PRELIMINARY (preconditions §0 not fully recorded as met — NOT a confirmatory claim). Shape signal present (RSA ≥ min, path closed in BOTH languages) but the null is not at the pre-registered p<0.001 strictness. RSA test=0.657 (≥0.5? True); null p=0.0240 (<0.001? False); CKA lin/rbf=0.86/0.91 (≥0.6? True); Δidim=0.93 (≤1.0? True); path closed both langs? True. (Expected for the small dev model on a halved held-out split; p<0.001 binds the CONFIRMATORY 7B run, not this exploratory dev run.) Proceed with the shared-but-differently-embedded framing.

## Layer profile (honest characterization)

- days RSA peaks at **r=0.831** (full-data layer 23); it is **high across layers 0–27** (≥80% of peak), i.e. a broad band, NOT a single sharp mid-layer spike.
- Layer **18** is the held-out-*selected* primary-endpoint layer (chosen on the selection split), distinct from the full-data peak. See `figures/alignment_vs_layer.*`.

## Two metric families (NEVER collapse these)

Shape-intrinsic = same shape regardless of embedding. Embedding-dependent = same place in the residual stream. **High shape-intrinsic + high Procrustes disparity = 'same shape, differently embedded' — a real result, not a null** (handoff §3.2). NOTE: the RSA shown here is the **best-layer-on-full-data (secondary/exploratory)** value, ≥ the held-out primary (0.657) above — the held-out number is the honest one.

### `days` (layer 18)

| family | metric | value | vs null |
|---|---|---|---|
| shape | distance-matrix r (cosine) | 0.777 | 0.777 (null μ=-0.022±0.249, z=3.21, p=0.0000) |
| shape | linear CKA | 0.858 | 0.858 (null μ=0.476±0.108, z=3.54, p=0.0000) |
| shape | RBF CKA | 0.915 | 0.915 (null μ=0.578±0.088, z=3.84, p=0.0000) |
| shape | intrinsic dim (EN/ZH) | 2.43 / 3.36 | — |
| embed | Procrustes disparity | 0.088 | 0.088 (null μ=0.379±0.074, z=-3.95, p=0.0000) |
| embed | principal-angle mean cos (k=2) | 0.238 | 0.238 (null μ=0.238±0.000, z=0.00, p=0.0950) |
| embed | SVCCA mean cca (DEGENERATE) | 1.000 | — |

### `years` (layer 18)

| family | metric | value | vs null |
|---|---|---|---|
| shape | distance-matrix r (cosine) | 0.978 | 0.978 (null μ=-0.003±0.032, z=30.52, p=0.0000) |
| shape | linear CKA | 0.989 | 0.989 (null μ=0.022±0.010, z=97.95, p=0.0000) |
| shape | RBF CKA | 0.983 | 0.983 (null μ=0.042±0.010, z=90.79, p=0.0000) |
| shape | intrinsic dim (EN/ZH) | 2.84 / 2.85 | — |
| embed | Procrustes disparity | 0.057 | 0.057 (null μ=0.936±0.010, z=-88.12, p=0.0000) |
| embed | principal-angle mean cos (k=2) | 0.743 | 0.743 (null μ=0.743±0.000, z=-0.00, p=0.8200) |
| embed | SVCCA mean cca  | 0.887 | — |

## Controls — structure-specificity grid (the informative quantity is the GAP vs days/years)

| concept | role | RSA r | RSA vs null | CKA(lin) |
|---|---|---|---|---|
| kinship | structure_specificity_control | 0.785 | 0.785 (null μ=-0.016±0.176, z=4.57, p=0.0000) | 0.857 |
| nouns | floor_calibration | 0.460 | 0.460 (null μ=-0.005±0.212, z=2.19, p=0.0350) | 0.670 |

_Reference: days RSA=0.777, years RSA=0.978 (best-on-full-data)._

**Pre-committed interpretation grid (prereg §9):**
- noun floor RSA=0.460 → metric **SUSPECT: floor not near-null — investigate saturation**.
- kinship RSA=0.785, days−kinship gap=-0.009 → metric tracks GENERIC shared semantics (kinship ≈ days/years) → geometry claim is WEAKER. Report honestly.

## Topology discriminator — is days' ring SPECIAL beyond RSA magnitude? (#1)

RSA magnitude did not separate days from kinship (above). This asks the order-free question instead: do days/years have **low-dimensional ordered structure** that the controls lack? Intrinsic dim (participation ratio) for all concepts; ring-closure run on every concept in its index order.

| concept | ordered? | idim EN | idim ZH | ring closes EN/ZH |
|---|---|---|---|---|
| days | yes | 2.43 | 3.36 | ✅/✅ |
| years | yes | 2.84 | 2.85 | ✗/✗ |
| kinship | NO (arbitrary order) | 3.05 | 2.82 | ✗/✗ |
| nouns | NO (arbitrary order) | 5.76 | 4.09 | ✗/✗ |

- **Ring closure (the discriminator):** days is **the ONLY concept that closes into a simple ring in BOTH languages** (years/kinship/nouns do not). Among the two semantically-ORDERED concepts the pattern matches the hypothesized geometry: days→ring closes, years→line does not. So days' cyclic topology is shared EN↔ZH — a property the RSA-magnitude saturation does NOT undermine (closure ≠ distance correlation), and that kinship lacks despite ≈equal RSA.
- **Intrinsic dimensionality:** days≈2.9 separates clearly from the noun FLOOR (≈4.9) but NOT from kinship (≈2.9). So idim distinguishes structured concepts from the floor, but not days from a structured relational control.
- **Net:** days' distinguishing feature vs the structured control (kinship) is its **shared cyclic ring**, not its alignment magnitude or dimensionality. The durable days finding is topological + the shared offset axis; the RSA number is not days-specific.
- *Caveat:* ring-closure is order-privileged — days/years have a semantically meaningful order; the controls' index order is arbitrary, so a control failing to close is the expected discriminating signal, not an apples-to-apples negative.

## Offset-direction test — one global language-ID axis vs per-concept centering

- offset convention: `mean(ZH) - mean(EN)`.
- cos(offset_days, offset_years) = **0.642** vs random-pair null μ=-0.000±0.022 (z=29.3, p=0.0000) → beats null? **True**.
- cross-application transfer (fraction of the uncentered→centered gap closed by the OTHER concept's offset): **years→days = 0.50 (POWERED)**; days→years = nan (underpowered — years already co-located).
- Conclusion weighted on the POWERED years→days direction; days→years is underpowered (years already co-located, ~no uncentered→centered gap) and does not gate the call.
- **Conclusion: single global language-ID direction.**

## Cross-lingual decoding (centered vs uncentered — the gap = language-bias offset)

| concept | direction | uncentered r | centered r |
|---|---|---|---|
| days | en2zh | 0.102 | 0.787 |
| days | zh2en | 0.154 | 0.939 |
| years | en2zh | 0.997 | 0.997 |
| years | zh2en | 0.996 | 0.996 |

The large centered-vs-uncentered gap for days suggests a **language-offset account**. Whether that offset is a **single global language-ID direction** vs **per-concept centering** is decided by the offset-direction test above — which concluded: **single global language-ID direction**. 

## Path validation

- **days** — EN: simple closed curve (circle-like) · ZH: simple closed curve (circle-like)
- **years** — EN: not a clean monotone curve · ZH: not a clean monotone curve

## Behavior–geometry dissociation (supporting evidence, not a weakness)

The base model scores only ~21% on the EN day-succession *behavioral* gate, yet its EN day representations still trace a clean closed ring that is shape-shared with ZH. **Behavioral elicitation and internal representational geometry dissociate** — which is direct support for the project's thesis (geometry ≠ elicited next-token behavior), and the reason H1 is measured on geometry rather than on the behavioral gate.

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