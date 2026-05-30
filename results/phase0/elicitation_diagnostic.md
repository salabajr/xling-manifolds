# EN-days Elicitation Diagnostic

- model: `Qwen/Qwen3-1.7B`  ·  dtype: `bf16`  ·  backend: `transformer_lens`
- run_id: `wt1b0fcc982c_734ebf7275d7`

**ELICITATION CONFIRMED — raw-completion 36% vs best-elicitation 100% (Δ≥40pp). The EN-days weakness is a prompt-format artifact; do NOT escalate to 7B.**

Closed-set top-1 accuracy over the 7 EN day names (chance 1/7 ≈ 14%):

| mode | tomorrow | yesterday |
|---|---|---|
| raw_baseline | 28.6% | 42.9% |
| alt_phrasing | 42.9% | 71.4% |
| chat_template | 100.0% | 100.0% |

### Open-vocabulary top-1 prediction per day (tomorrow task)
The evidence: raw-completion collapses onto a constant default; better elicitation tracks the true successor.

**raw_baseline**  
| today | correct (tomorrow) | model top-1 | hit |
|---|---|---|---|
| Monday | Tuesday | Wednesday | ❌ |
| Tuesday | Wednesday | which | ✅ |
| Wednesday | Thursday | Thursday | ✅ |
| Thursday | Friday | which | ❌ |
| Friday | Saturday | Wednesday | ❌ |
| Saturday | Sunday | Wednesday | ❌ |
| Sunday | Monday | Wednesday | ❌ |

**alt_phrasing**  
| today | correct (tomorrow) | model top-1 | hit |
|---|---|---|---|
| Monday | Tuesday | what | ✅ |
| Tuesday | Wednesday | what | ✅ |
| Wednesday | Thursday | what | ❌ |
| Thursday | Friday | what | ❌ |
| Friday | Saturday | what | ❌ |
| Saturday | Sunday | what | ❌ |
| Sunday | Monday | Monday | ✅ |

**chat_template**  
| today | correct (tomorrow) | model top-1 | hit |
|---|---|---|---|
| Monday | Tuesday | Tuesday | ✅ |
| Tuesday | Wednesday | Wednesday | ✅ |
| Wednesday | Thursday | Thursday | ✅ |
| Thursday | Friday | Friday | ✅ |
| Friday | Saturday | Saturday | ✅ |
| Saturday | Sunday | Sunday | ✅ |
| Sunday | Monday | Monday | ✅ |

_Record the outcome in `preregistration.md` §1 (extraction format / base-vs-instruct) and reference it in `results/phase0/sanity_report.md` before Phase 1._