# Tokenization Report (Phase 0)

Per-value EN vs ZH token counts and resolved token positions (`readout` = first token AFTER the concept span = PRIMARY; `last` = last concept token; `span` = `[start,end)`). Positions use the first template per language.

## `days`  (geometry: circle)

**Per-language token-count summary**

| lang | values | n_min | n_max | n_mean | n_median |
|---|---|---|---|---|---|
| en | 7 | 1 | 1 | 1 | 1 |
| zh | 7 | 2 | 2 | 2 | 2 |
| zh_variant | 7 | 1 | 2 | 1.143 | 1 |

_EN template:_ `Today is {value}.`  ·  _ZH template:_ `今天是{value}。`

| id | idx | EN | EN n | ZH | ZH n | ZH variant | var n | readout(EN/ZH) | last(EN/ZH) | span(EN/ZH) |
|---|---|---|---|---|---|---|---|---|---|---|
| mon | 0 | Monday | 1 | 星期一 | 2 | 周一 | 1 | 3/4 | 2/3 | [2,3)/[2,4) |
| tue | 1 | Tuesday | 1 | 星期二 | 2 | 周二 | 1 | 3/4 | 2/3 | [2,3)/[2,4) |
| wed | 2 | Wednesday | 1 | 星期三 | 2 | 周三 | 1 | 3/4 | 2/3 | [2,3)/[2,4) |
| thu | 3 | Thursday | 1 | 星期四 | 2 | 周四 | 1 | 3/4 | 2/3 | [2,3)/[2,4) |
| fri | 4 | Friday | 1 | 星期五 | 2 | 周五 | 1 | 3/4 | 2/3 | [2,3)/[2,4) |
| sat | 5 | Saturday | 1 | 星期六 | 2 | 周六 | 1 | 3/4 | 2/3 | [2,3)/[2,4) |
| sun | 6 | Sunday | 1 | 星期日 | 2 | 周日 | 2 | 3/4 | 2/3 | [2,3)/[2,4) |

## `years`  (geometry: line)

**Per-language token-count summary**

| lang | values | n_min | n_max | n_mean | n_median |
|---|---|---|---|---|---|
| en | 126 | 4 | 4 | 4 | 4.0 |
| zh | 126 | 5 | 5 | 5 | 5.0 |

_EN template:_ `The year is {value}.`  ·  _ZH template:_ `现在是{value}。`

| id | idx | EN | EN n | ZH | ZH n | ZH variant | var n | readout(EN/ZH) | last(EN/ZH) | span(EN/ZH) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1900 | 0 | 1900 | 4 | 1900年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 1901 | 1 | 1901 | 4 | 1901年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 1925 | 25 | 1925 | 4 | 1925年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 1950 | 50 | 1950 | 4 | 1950年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 1969 | 69 | 1969 | 4 | 1969年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 1980 | 80 | 1980 | 4 | 1980年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 1985 | 85 | 1985 | 4 | 1985年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 1999 | 99 | 1999 | 4 | 1999年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 2000 | 100 | 2000 | 4 | 2000年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 2008 | 108 | 2008 | 4 | 2008年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 2012 | 112 | 2012 | 4 | 2012年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 2019 | 119 | 2019 | 4 | 2019年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 2024 | 124 | 2024 | 4 | 2024年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |
| 2025 | 125 | 2025 | 4 | 2025年 | 5 |  |  | 8/7 | 7/6 | [4,8)/[2,7) |

_(MD shows a sample of 14 of 126 `years` values; full table in `tokenization_report.csv`.)_
