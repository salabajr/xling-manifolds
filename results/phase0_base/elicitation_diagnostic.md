# EN-days Elicitation Diagnostic

- model: `Qwen/Qwen3-1.7B-Base`  ·  dtype: `bf16`  ·  backend: `nnsight`
- run_id: `wt8c54fcc19a_c3375e747c11`

**NOT EXPLAINED BY ELICITATION — raw 0.21428571428571427 vs best 0.21428571428571427; the gap persists across formats. A genuine competence gap is more likely; reconsider escalation.**

Closed-set top-1 accuracy over the 7 EN day names (chance 1/7 ≈ 14%):

| mode | tomorrow | yesterday |
|---|---|---|
| raw_baseline | 28.6% | 14.3% |
| alt_phrasing | 14.3% | 14.3% |
| chat_template | 28.6% | 14.3% |

### Open-vocabulary top-1 prediction per day (tomorrow task)
The evidence: raw-completion collapses onto a constant default; better elicitation tracks the true successor.

**raw_baseline**  
| today | correct (tomorrow) | model top-1 | hit |
|---|---|---|---|
| Monday | Tuesday | ______ | ❌ |
| Tuesday | Wednesday | ______ | ✅ |
| Wednesday | Thursday | ____ | ❌ |
| Thursday | Friday | ______ | ❌ |
| Friday | Saturday | Wednesday | ❌ |
| Saturday | Sunday | ______ | ❌ |
| Sunday | Monday | ______ | ✅ |

**alt_phrasing**  
| today | correct (tomorrow) | model top-1 | hit |
|---|---|---|---|
| Monday | Tuesday | Wednesday | ❌ |
| Tuesday | Wednesday | Thursday | ❌ |
| Wednesday | Thursday | Friday | ❌ |
| Thursday | Friday | Saturday | ❌ |
| Friday | Saturday | Tuesday | ❌ |
| Saturday | Sunday | a | ❌ |
| Sunday | Monday | Monday | ✅ |

**chat_template**  
| today | correct (tomorrow) | model top-1 | hit |
|---|---|---|---|
| Monday | Tuesday | תשוב | ❌ |
| Tuesday | Wednesday | תשוב | ❌ |
| Wednesday | Thursday | תשוב | ✅ |
| Thursday | Friday | תשוב | ❌ |
| Friday | Saturday | תשוב | ❌ |
| Saturday | Sunday | תשוב | ❌ |
| Sunday | Monday | תשוב | ✅ |

_Record the outcome in `preregistration.md` §1 (extraction format / base-vs-instruct) and reference it in `results/phase0/sanity_report.md` before Phase 1._