# Error analysis — 2026-08-19

30 stores · 2,293 store-days · 2015-04-30 → 2015-07-31 · 31-day horizon

## Headline

| Metric | Value |
|---|---|
| Store-level WMAPE | **9.51%** |
| Chain-level WMAPE | **6.18%** |
| Median store | 9.48% |
| p95 store | 11.78% |
| Worst store | 13.56% (#57) |
| Median daily bias | -0.19% |
| Store-weeks >25% | 3 of 390 (0.8%) |

Chain-level is lower than store-level because per-store errors partly cancel when summed. Use store-level for staffing, chain-level for purchasing.

## Where the error lives

Ranked by **share of total error** — this is where effort pays off.

| Segment | Share of error | WMAPE | Bias |
|---|---|---|---|
| promo | 53.2% | 9.34% | -3.97% |
| Mon | 24.3% | 12.53% | -2.39% |
| school holiday | 23.7% | 10.79% | -1.48% |
| short break | 23.7% | 10.79% | -1.48% |
| summer break | 19.2% | 11.22% | -1.83% |

## Hardest segments

Ranked by WMAPE. Note these are often *small* — a bad rate on few rows moves nothing overall.

| Segment | WMAPE | Share of error | n |
|---|---|---|---|
| state holiday | 13.09% | 0.2% | 3 |
| Mon | 12.53% | 24.3% | 360 |
| summer break | 11.22% | 19.2% | 360 |
| school holiday | 10.79% | 23.7% | 455 |
| short break | 10.79% | 23.7% | 455 |

## Files

- `error_overview.png` — distribution across stores/days
- `error_segments.png` — segment and per-store comparison
- `per_store.csv`, `per_store_week.csv`, `per_week.csv`, `by_segment.csv`
