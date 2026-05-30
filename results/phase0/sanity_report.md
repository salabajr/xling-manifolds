# Phase 0 — Bilingual-Competence Sanity Gate

**VERDICT: FAIL — ESCALATE**

> Language asymmetry detected (days: competent in ['zh'], poor in ['en']). The cross-lingual premise is ill-posed at this model size. Recommend ESCALATING to Qwen2.5-7B-Instruct before Phase 1 (handoff §9). HUMAN decision required.

> ⚠️ The PASS/FAIL bar here is **provisional**. A human sets the final threshold (handoff §9/§13). This report surfaces the numbers and recommends a verdict.

- model: `Qwen/Qwen3-1.7B`  ·  revision: `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`  ·  backend: `transformer_lens`  ·  dtype: `bf16`  ·  device: `cuda`
- run_id: `wt695e7614a4_734ebf7275d7`
- scoring convention: **sum_logprob** (sum of log-probs over the target's tokens; first-token scoring would fail for Chinese `星期X` days that share their first token).

## Gate criterion

- days bar: ≥ 80% closed-set top-1 (chance = 1/7 ≈ 14%).
- years bar: ≥ 80% closed-set top-1 on the successor task.
- **PASS** iff both concepts clear the bar in BOTH languages; **FAIL/ESCALATE** on a one-language-only competence gap.

## Results — per (concept × language)

| concept | lang | accuracy | chance | mean margin | mean norm. margin | n | clears bar? |
|---|---|---|---|---|---|---|---|
| days | en | 35.7% | 14.3% | -0.3304 | -0.3741 | 14 | ❌ |
| days | zh | 100.0% | 14.3% | 2.5536 | 1.1358 | 14 | ✅ |
| years | en | 100.0% | 11.1% | 4.9873 | 1.3011 | 12 | ✅ |
| years | zh | 83.3% | 11.1% | 0.8302 | 0.3366 | 12 | ✅ |

## Results — per (concept × language × task)

| concept | lang | task | accuracy | mean margin | n |
|---|---|---|---|---|---|
| days | en | tomorrow | 28.6% | -0.8571 | 7 |
| days | en | yesterday | 42.9% | 0.1964 | 7 |
| days | zh | tomorrow | 100.0% | 1.5893 | 7 |
| days | zh | yesterday | 100.0% | 3.5179 | 7 |
| years | en | successor | 100.0% | 4.9873 | 12 |
| years | zh | successor | 83.3% | 0.8302 | 12 |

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

## Interpretation (post-run analysis — READ THIS before acting on the verdict)

The auto-verdict above follows the literal handoff §9 rule (any one-language-only gap → ESCALATE),
but the evidence contradicts the "escalate to 7B" reading:

- **days ZH = 100%**, **years EN = 100%**, **years ZH = 83%** — only **days EN = 36%** is weak.
- A model that scores 100% on English-year succession (`1984→1985`) and 100% on Chinese-day
  succession (`星期一→星期二`) demonstrably knows *both* English *and* day-of-week succession.
- The EN-day failures collapse onto a near-**constant "Wednesday" prediction** (Monday→Wednesday,
  Friday→Wednesday, Sunday→Wednesday) with near-zero margins — the signature of a weak
  raw-completion prior in an **instruct** model, not missing knowledge.

**Conclusion:** this is almost certainly an **English-elicitation/format artifact**, NOT a capacity
limit. Escalating model size will likely not fix it. The improved verdict logic in `src/sanity.py`
now classifies exactly this case (a "poor" language that passes another concept) as
**`FAIL — INVESTIGATE ELICITATION`** (this report file was written before that logic change).

**Recommended next step (human):** before escalating, fix the English day elicitation — apply the
Qwen instruct **chat template**, try a more deterministic phrasing (e.g. *"The day after Monday
is"*), and/or use **`Qwen/Qwen3-1.7B-Base`** (raw-completion-friendly + the Qwen-Scope SAE target).
Re-run the gate; EN-days should then match the other three cells. Only escalate if it does not.

_Note: the `span-end straddle` warnings during this run are expected for ZH templates where the
value's last char BPE-merges with the following char (e.g. `星期一是…`). They affect only the
`last_concept`/`span_mean` **comparison** positions, never the **primary** readout position._

## Elicitation diagnostic — RESOLVED (job 25107, `src/diagnose.py`)

The hypothesis above is now **demonstrated**, not assumed. Re-testing EN-day succession on the
**same instruct model** under three elicitation modes (`results/phase0/elicitation_diagnostic.md`):

| mode | tomorrow | yesterday |
|---|---|---|
| raw_baseline (the gate prompt) | 28.6% | 42.9% |
| alt_phrasing (`"The day after X is"`) | 42.9% | 71.4% |
| **chat_template** (native instruct format) | **100.0%** | **100.0%** |

Open-vocabulary (not even closed-set), `chat_template` predicts the exact correct successor for **all
7 days**; `raw_baseline` collapses to "Wednesday"/"which" and `alt_phrasing` to "what". **Verdict:
ELICITATION CONFIRMED** — the EN-days weakness was a raw-completion-of-an-instruct-model artifact.
The model knows English day-of-week succession. **Do NOT escalate to 7B.** The base-vs-instruct /
extraction-format decision for Phase 1 is recorded as `TODO(human)` in `preregistration.md` §1.
