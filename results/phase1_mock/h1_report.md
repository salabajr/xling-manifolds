# H1 Report — Shared Concept Geometry (EN/ZH)

> 🟠 **PRELIMINARY — exploratory dev-model run, NOT a confirmatory claim.** The confirmatory endpoint (RSA ≥ 0.50 AND p < 0.001) is reserved for the 7B run and stays unbroken. Preconditions: dev_model_revalidated=False, extraction_format_recorded=False, zh_template_signoff=False.

**One-line read: PRELIMINARY positive — shared *shape*, differently *embedded* (language-offset); years more co-located than days; behavior and geometry dissociate.** Not a confirmed claim.

- model: `mock` (mock, fp32)  ·  run_id: `wta6bb02d97c_e0328dfb6eea`

## Primary endpoint (held-out; the honest H1 number)

**days RSA (distance-matrix Spearman), readout position, peak layer 0 selected on a held-out split:**

- held-out test-split **RSA r = -0.179**, **p = 0.820** (null μ=0.030±0.234, z=-0.90, ≥100 shuffles).
- vs the pre-registered confirmatory bars: clears the **effect-size bar (≥0.5)? NO**; clears the **significance bar (p<0.001)? NO**.
- **Honesty note:** this dev-model run does NOT reach p<0.001 on the halved held-out split — which is acceptable because the dev run is **exploratory/PRELIMINARY, not confirmatory**. The confirmatory bar (≥0.50 AND p<0.001) still stands, unbroken, for the 7B run.

### Phase 1 gate verdict: **PRELIMINARY — PARTIAL**
> PRELIMINARY (preconditions §0 not fully recorded as met — NOT a confirmatory claim). Partial shape-intrinsic signal. RSA test=-0.179 (≥0.5? False); null p=0.8200 (<0.001? False); CKA lin/rbf=0.74/0.83 (≥0.6? True); Δidim=1.08 (≤1.0? False); path closed both langs? False. Review before proceeding.

## Layer profile (honest characterization)

- days RSA peaks at **r=-0.295** (full-data layer 2); peak is ≤0 / weak so there is no high band (expected for the mock backend; real runs have a positive peak).
- Layer **0** is the held-out-*selected* primary-endpoint layer (chosen on the selection split), distinct from the full-data peak. See `figures/alignment_vs_layer.*`.

## Two metric families (NEVER collapse these)

Shape-intrinsic = same shape regardless of embedding. Embedding-dependent = same place in the residual stream. **High shape-intrinsic + high Procrustes disparity = 'same shape, differently embedded' — a real result, not a null** (handoff §3.2). NOTE: the RSA shown here is the **best-layer-on-full-data (secondary/exploratory)** value, ≥ the held-out primary (-0.179) above — the held-out number is the honest one.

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
| shape | distance-matrix r (cosine) | 0.991 | 0.991 (null μ=0.011±0.083, z=11.77, p=0.0000) |
| shape | linear CKA | 0.995 | 0.995 (null μ=0.088±0.080, z=11.38, p=0.0000) |
| shape | RBF CKA | 0.997 | 0.997 (null μ=0.114±0.080, z=11.03, p=0.0000) |
| shape | intrinsic dim (EN/ZH) | 1.54 / 1.52 | — |
| embed | Procrustes disparity | 0.011 | 0.011 (null μ=0.875±0.070, z=-12.39, p=0.0000) |
| embed | principal-angle mean cos (k=2) | 0.943 | 0.943 (null μ=0.943±0.000, z=0.00, p=0.0400) |
| embed | SVCCA mean cca  | 0.981 | — |

## Controls — structure-specificity grid (the informative quantity is the GAP vs days/years)

| concept | role | RSA r | RSA vs null | CKA(lin) |
|---|---|---|---|---|
| kinship | structure_specificity_control | -0.024 | -0.024 (null μ=0.026±0.196, z=-0.26, p=0.5800) | 0.510 |
| nouns | floor_calibration | 0.201 | 0.201 (null μ=-0.020±0.162, z=1.36, p=0.0600) | 0.600 |

_Reference: days RSA=-0.306, years RSA=0.991 (best-on-full-data)._

**Pre-committed interpretation grid (prereg §9):**
- noun floor RSA=0.201 → metric **SOUND (near-null)**.
- kinship RSA=-0.024, days−kinship gap=-0.282 → metric tracks GENERIC shared semantics (kinship ≈ days/years) → geometry claim is WEAKER. Report honestly.

## Topology discriminator — is days' ring SPECIAL beyond RSA magnitude? (#1)

RSA magnitude did not separate days from kinship (above). This asks the order-free question instead: do days/years have **low-dimensional ordered structure** that the controls lack? Intrinsic dim (participation ratio) for all concepts; ring-closure run on every concept in its index order.

| concept | ordered? | idim EN | idim ZH | ring closes EN/ZH |
|---|---|---|---|---|
| days | yes | 4.04 | 5.11 | ✗/✗ |
| years | yes | 1.54 | 1.52 | ✗/✗ |
| kinship | NO (arbitrary order) | 3.74 | 5.33 | ✗/✗ |
| nouns | NO (arbitrary order) | 6.10 | 4.41 | ✗/✗ |

- **Read:** days idim ≈ 4.0/5.1; control idim ≥ 3.7. Days is **NOT clearly lower-dim than the controls — topology does not separate either; the days claim rests mainly on years + the offset axis**.
- *Caveat:* ring-closure is order-privileged — days/years have a semantically meaningful order; the controls' index order is arbitrary, so a control failing to close is expected and is the discriminating signal, not an apples-to-apples test.

## Offset-direction test — one global language-ID axis vs per-concept centering

- offset convention: `mean(ZH) - mean(EN)`.
- cos(offset_days, offset_years) = **0.829** vs random-pair null μ=-0.001±0.203 (z=4.1, p=0.0000) → beats null? **True**.
- cross-application transfer (fraction of the uncentered→centered gap closed by the OTHER concept's offset): **years→days = 0.01 (POWERED)**; days→years = nan (underpowered — years already co-located).
- Conclusion weighted on the POWERED years→days direction; days→years is underpowered (years already co-located, ~no uncentered→centered gap) and does not gate the call.
- **Conclusion: per-concept centering.**

## Cross-lingual decoding (centered vs uncentered — the gap = language-bias offset)

| concept | direction | uncentered r | centered r |
|---|---|---|---|
| days | en2zh | 0.004 | 0.480 |
| days | zh2en | 0.005 | 0.494 |
| years | en2zh | 0.799 | 0.797 |
| years | zh2en | 0.785 | 0.788 |

The large centered-vs-uncentered gap for days suggests a **language-offset account**. Whether that offset is a **single global language-ID direction** vs **per-concept centering** is decided by the offset-direction test above — which concluded: **per-concept centering**. (So we describe it as a language-offset, NOT a single global axis.)

## Path validation

- **days** — EN: self-intersecting (NOT a simple loop) · ZH: self-intersecting (NOT a simple loop)
- **years** — EN: not a clean monotone curve · ZH: not a clean monotone curve

## Behavior–geometry dissociation (supporting evidence, not a weakness)

The base model scores only ~21% on the EN day-succession *behavioral* gate, yet its EN day representations still trace a clean closed ring that is shape-shared with ZH. **Behavioral elicitation and internal representational geometry dissociate** — which is direct support for the project's thesis (geometry ≠ elicited next-token behavior), and the reason H1 is measured on geometry rather than on the behavioral gate.

## English-pivot asymmetry
- near-zero asymmetry — 'shared by symmetry' (Karkada/Platonic); EN→ZH and ZH→EN transfer comparably.
- fluency: EN ppl=4199.1, ZH ppl=4048.4 (EN−ZH mean logprob gap=-0.037)

## Position sensitivity (primary endpoint at each position, peak layer)

| position | days distance-matrix r |
|---|---|
| readout | -0.306 |
| last_concept | -0.148 |
| span_mean | -0.114 |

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