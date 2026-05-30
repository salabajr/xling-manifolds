# Phase 0 — Bilingual-Competence Sanity Gate

**VERDICT: FAIL — REVIEW**

> Competence is weak in BOTH languages for at least one concept (not a clean language asymmetry). Before escalating, a human should check the elicitation prompts / base-vs-instruct choice; the model may also simply be too small. HUMAN decision required.

> ⚠️ The PASS/FAIL bar here is **provisional**. A human sets the final threshold (handoff §9/§13). This report surfaces the numbers and recommends a verdict.

- model: `mock`  ·  revision: `mock-v1`  ·  backend: `mock`  ·  dtype: `fp32`  ·  device: `cpu`
- run_id: `wt7947b78e25_f710c0760419`
- scoring convention: **sum_logprob** (sum of log-probs over the target's tokens; first-token scoring would fail for Chinese `星期X` days that share their first token).

## Gate criterion

- days bar: ≥ 80% closed-set top-1 (chance = 1/7 ≈ 14%).
- years bar: ≥ 80% closed-set top-1 on the successor task.
- **PASS** iff both concepts clear the bar in BOTH languages; **FAIL/ESCALATE** on a one-language-only competence gap.

## Results — per (concept × language)

| concept | lang | accuracy | chance | mean margin | mean norm. margin | n | clears bar? |
|---|---|---|---|---|---|---|---|
| days | en | 14.3% | 14.3% | -0.1768 | -1.6812 | 14 | ❌ |
| days | zh | 14.3% | 14.3% | -0.2017 | -1.6173 | 14 | ❌ |
| years | en | 0.0% | 11.1% | -0.4671 | -2.5462 | 3 | ❌ |
| years | zh | 0.0% | 11.1% | -0.5046 | -2.1857 | 3 | ❌ |

## Results — per (concept × language × task)

| concept | lang | task | accuracy | mean margin | n |
|---|---|---|---|---|---|
| days | en | tomorrow | 14.3% | -0.1862 | 7 |
| days | en | yesterday | 14.3% | -0.1674 | 7 |
| days | zh | tomorrow | 14.3% | -0.2017 | 7 |
| days | zh | yesterday | 14.3% | -0.2017 | 7 |
| years | en | successor | 0.0% | -0.4671 | 3 |
| years | zh | successor | 0.0% | -0.5046 | 3 |

## Per-language token-count summary (from the tokenization report)

| concept | lang | values | n_min | n_max | n_mean | n_median |
|---|---|---|---|---|---|---|
| days | en | 7 | 1 | 1 | 1 | 1 |
| days | zh | 7 | 3 | 3 | 3 | 3 |
| days | zh_variant | 7 | 2 | 2 | 2 | 2 |
| years | en | 126 | 4 | 4 | 4 | 4.0 |
| years | zh | 126 | 5 | 5 | 5 | 5.0 |

_See `tokenization_report.md` for per-value detail and resolved positions._

## Human-gated checkpoints

- Final PASS/FAIL bar (provisional above).
- Any one-language-only competence gap → escalate decision.
- If escalating: target model = `Qwen2.5-7B-Instruct`.
- Chinese template naturalness review (`templates/*_zh.txt` back-translations).
