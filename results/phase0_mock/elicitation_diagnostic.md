# EN-days Elicitation Diagnostic

- model: `mock`  ·  dtype: `fp32`  ·  backend: `mock`
- run_id: `wt1b0fcc982c_f710c0760419`

**NOT EXPLAINED BY ELICITATION — raw 0.14285714285714285 vs best 0.14285714285714285; the gap persists across formats. A genuine competence gap is more likely; reconsider escalation.**

Closed-set top-1 accuracy over the 7 EN day names (chance 1/7 ≈ 14%):

| mode | tomorrow | yesterday |
|---|---|---|
| raw_baseline | 14.3% | 14.3% |
| alt_phrasing | 14.3% | 14.3% |

### Open-vocabulary top-1 prediction per day (tomorrow task)
The evidence: raw-completion collapses onto a constant default; better elicitation tracks the true successor.

**raw_baseline**  
| today | correct (tomorrow) | model top-1 | hit |
|---|---|---|---|
| Monday | Tuesday | <mock:1 toks> | ❌ |
| Tuesday | Wednesday | <mock:1 toks> | ❌ |
| Wednesday | Thursday | <mock:1 toks> | ❌ |
| Thursday | Friday | <mock:1 toks> | ✅ |
| Friday | Saturday | <mock:1 toks> | ❌ |
| Saturday | Sunday | <mock:1 toks> | ❌ |
| Sunday | Monday | <mock:1 toks> | ❌ |

**alt_phrasing**  
| today | correct (tomorrow) | model top-1 | hit |
|---|---|---|---|
| Monday | Tuesday | <mock:1 toks> | ❌ |
| Tuesday | Wednesday | <mock:1 toks> | ❌ |
| Wednesday | Thursday | <mock:1 toks> | ❌ |
| Thursday | Friday | <mock:1 toks> | ✅ |
| Friday | Saturday | <mock:1 toks> | ❌ |
| Saturday | Sunday | <mock:1 toks> | ❌ |
| Sunday | Monday | <mock:1 toks> | ❌ |

_Record the outcome in `preregistration.md` §1 (extraction format / base-vs-instruct) and reference it in `results/phase0/sanity_report.md` before Phase 1._