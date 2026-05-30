# Tokenization Report (Phase 0)

Per-value EN vs ZH token counts and resolved token positions (`readout` = first token AFTER the concept span = PRIMARY; `last` = last concept token; `span` = `[start,end)`). Positions use the first template per language.

## `days`  (geometry: circle)

**Per-language token-count summary**

| lang | values | n_min | n_max | n_mean | n_median |
|---|---|---|---|---|---|
| en | 7 | 1 | 1 | 1 | 1 |
| zh | 7 | 3 | 3 | 3 | 3 |
| zh_variant | 7 | 2 | 2 | 2 | 2 |

_EN template:_ `Today is {value}.`  ·  _ZH template:_ `今天是{value}。`

| id | idx | EN | EN n | ZH | ZH n | ZH variant | var n | readout(EN/ZH) | last(EN/ZH) | span(EN/ZH) |
|---|---|---|---|---|---|---|---|---|---|---|
| mon | 0 | Monday | 1 | 星期一 | 3 | 周一 | 2 | 3/6 | 2/5 | [2,3)/[3,6) |
| tue | 1 | Tuesday | 1 | 星期二 | 3 | 周二 | 2 | 3/6 | 2/5 | [2,3)/[3,6) |
| wed | 2 | Wednesday | 1 | 星期三 | 3 | 周三 | 2 | 3/6 | 2/5 | [2,3)/[3,6) |
| thu | 3 | Thursday | 1 | 星期四 | 3 | 周四 | 2 | 3/6 | 2/5 | [2,3)/[3,6) |
| fri | 4 | Friday | 1 | 星期五 | 3 | 周五 | 2 | 3/6 | 2/5 | [2,3)/[3,6) |
| sat | 5 | Saturday | 1 | 星期六 | 3 | 周六 | 2 | 3/6 | 2/5 | [2,3)/[3,6) |
| sun | 6 | Sunday | 1 | 星期日 | 3 | 周日 | 2 | 3/6 | 2/5 | [2,3)/[3,6) |

## `years`  (geometry: line)

**Per-language token-count summary**

| lang | values | n_min | n_max | n_mean | n_median |
|---|---|---|---|---|---|
| en | 126 | 4 | 4 | 4 | 4.0 |
| zh | 126 | 5 | 5 | 5 | 5.0 |

_EN template:_ `The year is {value}.`  ·  _ZH template:_ `现在是{value}。`

| id | idx | EN | EN n | ZH | ZH n | ZH variant | var n | readout(EN/ZH) | last(EN/ZH) | span(EN/ZH) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1900 | 0 | 1900 | 4 | 1900年 | 5 |  |  | 7/8 | 6/7 | [3,7)/[3,8) |
| 1985 | 85 | 1985 | 4 | 1985年 | 5 |  |  | 7/8 | 6/7 | [3,7)/[3,8) |
| 2000 | 100 | 2000 | 4 | 2000年 | 5 |  |  | 7/8 | 6/7 | [3,7)/[3,8) |
| 2012 | 112 | 2012 | 4 | 2012年 | 5 |  |  | 7/8 | 6/7 | [3,7)/[3,8) |
| 2025 | 125 | 2025 | 4 | 2025年 | 5 |  |  | 7/8 | 6/7 | [3,7)/[3,8) |

_(MD shows a sample of 5 of 126 `years` values; full table in `tokenization_report.csv`.)_
