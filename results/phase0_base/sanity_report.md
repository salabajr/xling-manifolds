# Phase 0 — Bilingual-Competence Sanity Gate

**VERDICT: FAIL — INVESTIGATE ELICITATION**

> Per-cell weakness (days/en (but en passes ['years'])). The 'poor' language is competent on ANOTHER concept, so this is most likely an ELICITATION/FORMAT artifact, NOT a capacity limit — escalating to Qwen2.5-7B-Instruct probably will NOT help. Investigate the elicitation for the weak cell first (apply the instruct chat template, try alternate phrasings, or use the base model) BEFORE escalating model size. HUMAN decision required.

> ⚠️ The PASS/FAIL bar here is **provisional**. A human sets the final threshold (handoff §9/§13). This report surfaces the numbers and recommends a verdict.

- model: `Qwen/Qwen3-1.7B-Base`  ·  revision: `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`  ·  backend: `nnsight`  ·  dtype: `bf16`  ·  device: `cuda`
- run_id: `wt8c54fcc19a_c3375e747c11`
- scoring convention: **sum_logprob** (sum of log-probs over the target's tokens; first-token scoring would fail for Chinese `星期X` days that share their first token).

## Gate criterion

- days bar: ≥ 80% closed-set top-1 (chance = 1/7 ≈ 14%).
- years bar: ≥ 80% closed-set top-1 on the successor task.
- **PASS** iff both concepts clear the bar in BOTH languages; **FAIL/ESCALATE** on a one-language-only competence gap.

## Results — per (concept × language)

| concept | lang | accuracy | chance | mean margin | mean norm. margin | n | clears bar? |
|---|---|---|---|---|---|---|---|
| days | en | 21.4% | 14.3% | -0.2054 | -0.4162 | 14 | ❌ |
| days | zh | 100.0% | 14.3% | 1.4286 | 1.2635 | 14 | ✅ |
| years | en | 100.0% | 11.1% | 5.2532 | 1.911 | 12 | ✅ |
| years | zh | 100.0% | 11.1% | 4.6241 | 1.8478 | 12 | ✅ |

## Results — per (concept × language × task)

| concept | lang | task | accuracy | mean margin | n |
|---|---|---|---|---|---|
| days | en | tomorrow | 28.6% | -0.2679 | 7 |
| days | en | yesterday | 14.3% | -0.1429 | 7 |
| days | zh | tomorrow | 100.0% | 1.4464 | 7 |
| days | zh | yesterday | 100.0% | 1.4107 | 7 |
| years | en | successor | 100.0% | 5.2532 | 12 |
| years | zh | successor | 100.0% | 4.6241 | 12 |

## Per-language token-count summary (from the tokenization report)

| concept | lang | values | n_min | n_max | n_mean | n_median |
|---|---|---|---|---|---|---|
| days | en | 7 | 1 | 1 | 1 | 1 |
| days | zh | 7 | 2 | 2 | 2 | 2 |
| days | zh_variant | 7 | 1 | 2 | 1.143 | 1 |
| years | en | 126 | 4 | 4 | 4 | 4.0 |
| years | zh | 126 | 5 | 5 | 5 | 5.0 |

_See `tokenization_report.md` for per-value detail and resolved positions._

## ⚠️ Language asymmetries (human decision)

- **days**: competent in ['zh'], poor in ['en'].

## Human-gated checkpoints

- Final PASS/FAIL bar (provisional above).
- Any one-language-only competence gap → escalate decision.
- If escalating: target model = `Qwen2.5-7B-Instruct`.
- Chinese template naturalness review (`templates/*_zh.txt` back-translations).
