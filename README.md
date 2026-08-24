# 42-Day Sales Forecasting — Complete Technical Record

Forecasts daily sales **31 days ahead** per store (`HORIZON` in `config.py`), with calibrated prediction intervals for staffing and purchasing.

> **Reading the numbers below.** The headline table was produced at `HORIZON = 42` with promotions **included**. The shipped default is now `HORIZON = 31` with `EXCLUDE_PROMO = True`, which scores **9.49%** — see §1.1. The horizon change is worth ±0.001pp (§7.4); the promo change costs +2.21pp (§11). Both are configuration, not regression.

This document is written to be **self-sufficient**: every design decision, the evidence behind it, and every idea that was tried and rejected. Reading it should be enough to rebuild the model from scratch and arrive at the same place.

---

## 1. Headline results

All **1,115 stores**, 3 rolling origins plus 2 separate seasonal origins (back-to-school and Christmas). Figures below are the **42-day, promo-included** configuration. The shipped default is now 31-day and promo-excluded (§1.1); the horizon difference is 0.001pp (§7.4).

| Model | MAE | RMSE | **WMAPE** | sMAPE |
|---|---|---|---|---|
| **LightGBM** | **564** | **836** | **7.71%** | 7.84% |
| Store weekday mean | ~1,350 | ~1,800 | 17.58% | 17.73% |
| Seasonal naive (364d) | ~1,400 | ~2,180 | 19.08% | 21.05% |

**57.2% lower WMAPE than seasonal naive.**

Held-out 42-day forecast window (2015-06-20 → 2015-07-31):

| Metric | Value |
|---|---|
| Store-level WMAPE | 7.76% |
| Chain daily-total WMAPE | **3.55%** |
| Store-day correlation | r = 0.966 |
| P10–P90 interval coverage | 83.4% (target 80%) |

> **Store-level vs chain-level.** 7.71% and 4.03% are both correct — they answer different questions. Individual store errors partly cancel when summed over 1,115 stores. Use **store-level for staffing** (what one site experiences) and **chain-level for purchasing**.

### 1.1 What a default run produces today

`config.py` currently ships `HORIZON = 31`, `EXCLUDE_PROMO = True`, `SHOW_BASELINES = False`. That configuration is what `output/` holds:

| | Value | Source |
|---|---|---|
| Backtest WMAPE (folds 0–2) | **9.49%** | `output/metrics.json` |
| autumn0 / autumn1 | 13.22% / 13.34% | `output/backtest_folds.csv` |
| P10–P90 coverage | 55.3% (raw quantile models, pre-conformal) | `output/metrics.json` |
| Baselines | **not computed** | `SHOW_BASELINES = False` |

The gap to the 7.71% headline is accounted for: **+2.21pp from `EXCLUDE_PROMO`** (§11), plus different fold windows. It is not a regression.

**The uplift claims are currently not reproducible from a default run.** With `SHOW_BASELINES = False`, `SeasonalNaive364` and `StoreDOWMean` are never scored, so `metrics.json` omits the `uplift_vs_seasonal_naive_*` keys entirely. Set `SHOW_BASELINES = True` to regenerate the +57.2% figure. The baseline code is dormant, not deleted (`train.py:123-126`, `164-166`, `219-221`).

---

## 2. The governing constraint

> **A feature is admissible only if its value is knowable HORIZON days in advance.**

`HORIZON` is set in `config.py` (currently **31**; the results below were mostly produced at 42). Changing it is a one-line edit, but it is not purely mechanical — see §7.4.

At `HORIZON = 31` the realised lag set is `MIN_LAG = 31`, `LAG_FLOOR = 35`, `LAGS = [35, 42, 49, 56, 63, 91, 182, 364]`, `DOW_LAGS = [35, 42, 49]` — read from `features`, not from this table.

This single rule determines the entire design. Violating it produces a backtest that looks excellent and a model that fails in production. Two consequences:

**No lag shorter than the horizon.** `lag_7` is unknowable for a day six weeks out. Lags start at `LAG_FLOOR` (§7.4) and rolling windows are computed on an already-shifted series, so the newest observation any window touches is exactly `HORIZON` days old.

**Store profiles are fit per fold, on training rows only.** `store_dow_mean` is the strongest feature (31.2% of gain); computing it over the full frame would leak test sales into a training feature — severe and invisible.

`src/audit_leakage.py` enforces all of this mechanically and **exits non-zero** on violation. It re-derives lag/rolling features from raw sales and compares, verifies calendar reindexing, and checks that no same-day outcome column (`Sales`, `Customers`, `Open`) has leaked into the feature list. Run it before every training run.

**Independently re-verified** at `HORIZON = 31` on the full 1,115-store frame (844,392 trainable rows). The audit itself spot-checks a single store for lag correctness and does not test the profile features at all, so both were re-derived from scratch:

| Check | Method | Result |
|---|---|---|
| `lag_35` correct | `groupby(Store).Sales.shift(35)` vs feature, **all stores** | 978,184 rows, **0 mismatches** |
| `lag_364` correct | same, all stores | 638,709 rows, **0 mismatches** |
| `store_dow_mean` is train-only | recompute from `train_mask` rows | matches on **all 6,723** store-dow cells |
| `store_dow_mean` is *not* full-frame | compare against full-frame mean | matches on **0.1%** of cells |

That last pair is the one that matters: it confirms the strongest feature (31.2% of gain) carries no test-window information. A leaked version would match the full-frame mean on ~100% of cells.

---

## 3. Data

**Panel structure**: one row per `(Store, Date)`. 1,115 stores × 942 days, 2013-01-01 → 2015-07-31 (2.58 years).

Rossmann Store Sales (drugstores) — used as a proxy for restaurant data. The drivers are the same (weekday profile, promotions, holidays, seasonality) and the original competition forecast at exactly this 6-week horizon. Source: `http://files.fast.ai/part2/lesson14/rossmann.tgz`

| Column | Meaning |
|---|---|
| `Store` | store id (1–1115) |
| `Date` | trading date |
| `Sales` | **target** — daily revenue |
| `Customers` | footfall — **unusable**, unknown 42 days ahead |
| `Open` | 1 = trading |
| `Promo` | promo running that day |
| `StateHoliday` | `0` none, `a` public, `b` Easter, `c` Christmas |
| `SchoolHoliday` | schools closed |

`store.csv` adds static attributes: `StoreType`, `Assortment`, `CompetitionDistance`, competition open date, `Promo2` fields.

### 3.1 Missing data — four distinct kinds

**There are zero NULLs in the sales table.** The gaps are structural.

**(1) Missing calendar rows — 180 stores × 184 consecutive days.** These stores have no rows at all for 2014-07-01 → 2014-12-31 (refurbishment closures). 934 of 1,115 stores have all 942 dates; 180 have 758.

This was the most dangerous defect found. Every lag uses `.shift(k)`, which counts **rows, not calendar days**. Across a hole, `shift(42)` silently reaches back 226 days and still calls it "42 days ago":

| Feature | Rows referencing wrong date | Worst realised gap |
|---|---|---|
| `lag_42` | 0.78% | 226 days |
| `lag_364` | 6.24% | 548 days |

Fixed in `reindex_calendar()`: every store is reindexed onto the complete daily span so a row shift *is* a calendar-day shift. Verified: `shift(42)` spans exactly 42 days for every row (min = max = 42, zero violations).

**This was not a leakage bug** — jumping a hole always reaches *further* back, never closer than the horizon. Values were wrong, not optimistic. (Consequently v4 scored slightly *worse* than v3; that is the honest number.)

Inserted rows carry `Sales = NaN` (**not** 0), `Open = 0`, `is_gap = 1`. NaN is deliberate: a closed store has no demand signal, and zeros would drag rolling means down for months. All entry points filter `(Open == 1) & Sales.notna()`.

**(2) Closed days — 172,817 rows** with `Open == 0`, `Sales == 0`. Deterministic and calendar-known, not missing. Excluded from training and metrics, where they would inflate accuracy with free zeros. In production: forecast open days, multiply by the known opening calendar.

**(3) Warm-up NaNs in lags.** `lag_364` is undefined for a store's first year (~40% of open rows). **Not imputed** — LightGBM learns a default split direction for NaN, which beats fabricating history that does not exist.

**(4) `store.csv` NULLs** — `CompetitionDistance` (3), competition open date (354), `Promo2` fields (544). Filled explicitly: median distance, competition age clipped to 0 when unknown/implausible, `Promo2` treated as "not participating".

Also: 54 rows (0.005%) with `Open == 1` but `Sales == 0`. Left as-is — too rare to matter.

---

## 4. The model

**LightGBM (gradient-boosted decision trees).** Not a neural net, not ARIMA, not a foundation model.

```python
objective        = "regression_l1"   # minimises absolute error == WMAPE
metric           = "None"            # replaced by custom wmape_eval
learning_rate    = 0.05
num_leaves       = 128
min_data_in_leaf = 50
feature_fraction = 0.8
bagging_fraction = 0.8
bagging_freq     = 1
lambda_l2        = 1.0
num_boost_round  = 1,145–2,550       # chosen per fold by early stopping
MAX_ROUNDS       = 6000              # cap; see §7.3
```

### 4.1 Why this algorithm

| Alternative | Why not |
|---|---|
| ARIMA / Prophet | One model per store = 1,115 models; cannot share structure; weak with many exogenous variables |
| Chronos / TimeGPT (zero-shot) | Sees only the sales curve — cannot know next Tuesday is Easter or a promo day, which is where most error lives. Measured: **+2.278pp worse** using history-only features (§9.2) |
| LSTM / Transformer | Needs far more data; loses to GBDT on tabular forecasting at this scale |

With 2.5 years of history and strong exogenous drivers, gradient boosting is the right regime.

### 4.2 One global model, not one per store

`Store` is a **categorical with 1,115 levels**. This was tested directly:

| | WMAPE | Setup |
|---|---|---|
| **Global model** | **10.18%** | 1 model, 28,667 rows |
| Per-store models | 11.82% | 40 models, ~716 rows each |

**Per-store is 16.1% worse.** (Both elevated because the test used 40 stores — which is itself the point.)

The reason is event scarcity:

| Event | Per-store observations | Global model sees |
|---|---|---|
| **State holidays** | **3 days** | 910 days |
| Christmas run-up | 22 days | 22,638 days |
| Back-to-school | 39 days | 42,745 days |
| Easter window | 48 days | 53,848 days |

You cannot learn a holiday effect from 3 examples. Each store has ~779 usable rows against 76–80 features; the global model trains on 844,392 rows — **1,084× more**.

The usual objection ("my stores differ") is already handled *inside* the global model via `Store` as categorical plus per-store profiles. It is not one-size-fits-all — it learns store-specific behaviour **and** borrows shared structure.

*Per-store would only make sense with very few locations (2–5), genuinely unrelated businesses, or 5+ years of history each.*

### 4.3 Framing: regression, not sequence modelling

Each row is an independent prediction:

```
(store, date) + 80 features → sales that day
```

Time-series structure lives **entirely in the features**. Predicting day 42 does not require predicting days 1–41, so **errors never compound across the horizon**. This is why error is flat across all 42 days (§8.1).

### 4.4 The model stack

Four models are trained per forecast:

1. **Point model** — L1 objective, headline forecast
2. **Quantile q0.10** — lower bound
3. **Quantile q0.50** — median
4. **Quantile q0.90** — upper bound

Quantile models use `objective="quantile"` (pinball loss), then a conformal correction scales the band (§8).

---

## 5. Features (89 defined, 85 active)

| Group | Features |
|---|---|
| Calendar | dow, is_weekend, day, month, year, week/day-of-year, month start/end, `yr_sin`/`yr_cos` |
| Promotions | `Promo`, `promo_streak`, `promo2_active`, `promo2_month` |
| Holidays | `state_holiday_cat`, `SchoolHoliday`, ±7-day holiday proximity |
| **Easter** | `days_to_easter`, `is_easter_window`, `easter_runup` |
| **Christmas** | `days_to_xmas`, `xmas_runup`, `xmas_eve`, `xmas_runup_depth` |
| School regime | spell length/index/progress, long vs short break, summer break + depth, days since/until break, back-to-school + ramp, school×month, school×dow |
| Store static | StoreType, Assortment, `log_comp_dist`, `comp_open_months` |
| History | lags 42/49/56/63/70/91/182/364, rolling mean+std 7/28/91 (shifted 42d), dow-lags 42/49/56, `trend_ratio` |
| Store tendency | `store_mean_recent`, `store_dow_mean_recent`, `store_drift`, `store_dow_drift`, `level_182/364`, `ewm_28/91`, `dow_level_8`, `level_vs_year`, `level_ratio_182_364` |
| Store profile | `store_dow_mean`, `store_mean`, `store_median`, `dow_index` |
| **Opening pattern** | closure run-length before/after, reopening + pre-closure flags, open-run index, trading density ±7d, closure load, reopen×weekday |

### 5.1 Top drivers (measured)

| Rank | Feature | Gain |
|---|---|---|
| 1 | `store_dow_mean` | **31.2%** |
| 2 | `Store` | 18.2% |
| 3 | `Promo` | 8.0% |
| 4 | `store_dow_mean_recent` | 6.6% |
| 5 | `day` | 3.2% |
| 10 | `lag_364` | 1.3% |

**Weekday features total 41.6% of all gain.** The model is fundamentally learning "what does *this* store do on *this* weekday", then adjusting.

### 5.2 `store_dow_mean` — the dominant feature

```python
store_dow_mean = mean(Sales) grouped by (Store, dow)   # training rows only
```

A lookup table: one value per store × weekday. It fuses the two largest sources of variation:

- **Which store**: Store 1 averages ~4,700; Store 262 ~19,800 (**4×**)
- **Which weekday**: Store 3 does 8,338 Mon vs 4,468 Sat (**1.9×**)

Per-store × per-weekday is essential, not weekday alone: Store 2 falls to 47% of its Monday on Saturday while Store 3 falls to 54%. Across stores, Saturday ranges **0.32–1.39**. A global weekday factor would misprice most stores.

### 5.3 Why weekday needs six layers

| Feature | Question it answers | Rank |
|---|---|---|
| `store_dow_mean` | What is Monday worth here? | 1 |
| `store_dow_mean_recent` | Has that changed lately (90d)? | 4 |
| `dow_level_8` | What were the last 8 Mondays? | 7 |
| `dow_index` | Is Monday unusual for this store? | 20 |
| `store_dow_drift` | Is this weekday trending? | 28 |
| `dow_lag_42/49/56` | Same weekday, 6/7/8 weeks back | 52–60 |

**All lags are multiples of 7** (42, 49, 56, 364) to preserve weekday alignment. A 30-day lag would compare Monday to Wednesday and destroy the strongest signal.

### 5.4 Easter — moving feasts break `lag_364`

State-holiday rows ran **19.05% WMAPE** vs ~8% average; Easter week was the worst calendar week (16.2%). The cause is *alignment*, not magnitude:

| Days to Easter | Relative sales |
|---|---|
| −6 | **1.50** |
| −3 | 1.44 |
| 0 (Sunday) | **0.68** |

A 2.2× swing in six days — and Easter **moves**: 21 days between 2013→2014, 14 days 2014→2015. So `lag_364` lands on the wrong side of the peak *every year*, and `day_of_year`/`month` cannot express "three days before Easter".

Computed via the **computus algorithm** (`_computus()`), verified against 2013-03-31 / 2014-04-20 / 2015-04-05. Deterministic and knowable years ahead → admissible.

Measured (3-fold, 250-store A/B):

| | Without | With | Δ |
|---|---|---|---|
| Overall | 8.126% | **7.701%** | **−0.426pp** |
| Fold containing Easter | 9.243% | 8.158% | −1.085pp |
| Easter-window rows | 11.865% | **9.514%** | **−2.35pp** |

**The same pattern applies to Ramadan and Eid** — any moving feast breaks a 364-day lag identically. This is the most transferable finding for restaurant deployment.

### 5.5 Christmas — a fixed feast that still needs features

Christmas needs features for the *opposite* reason. Dec 25 never moves, so `lag_364` aligns it fine. What is missing is the **run-up shape**:

| Days to Dec 25 | Relative sales |
|---|---|
| −10 | **1.86** (peak) |
| −2 | 1.77 |
| −1 (Christmas Eve) | **0.70** (collapse) |

A 2.6× swing in two weeks. The profile also shifts because Dec 25 lands on a different weekday each year (Wed/Thu/Fri):

| Year-to-year variation | |
|---|---|
| Raw | 0.172 |
| After weekday adjustment | **0.110** |

~36% is weekday alignment, which fixed `day_of_year` cannot represent. (The Christmas profile is *less* stable than Easter's 0.096, despite the fixed date.)

| Origin | Without | With | Δ |
|---|---|---|---|
| **December 2014** | 11.043% | **10.254%** | **−0.789pp** |
| ↳ run-up rows | 10.981% | **9.529%** | **−1.45pp** |
| fold0 / fold1 / fold2 | — | — | −0.102 / +0.073 / +0.112pp |

Inert outside December (±0.1pp both directions = noise).

**Caveat:** only 2 Christmases exist in this data, and **none fall in the standard folds** — a December origin had to be added purely to measure them. Treat −0.789pp as provisional. December is the hardest period regardless (11.0% → 10.25% vs ~7.7% for spring/summer).

### 5.6 School regime — beyond a binary flag

A single `SchoolHoliday` flag forces one averaged coefficient across situations that behave oppositely:

| Month | Effect on relative sales |
|---|---|
| March | **+0.307** |
| June | +0.123 |
| December | **−0.140** |

The effect flips sign. And summer→term is a large regime shift:

| Day-of-year | School-holiday share | Relative sales |
|---|---|---|
| 210–230 (deep summer) | 83–97% | **1.24–1.41** |
| 250–260 (back to school) | 0% | **0.74–0.87** |

~40% swing a binary flag must average away. 13 features separate three regimes (long break / back-to-school / short break) and supply the school×month interaction directly.

**German school holidays are staggered by state**, so spell structure is computed **per store** — national spells cap at 6 days and hide the real pattern.

### 5.7 Opening pattern — the general fix for "hard Mondays"

The error breakdown showed **Monday at 11.09% WMAPE against Friday's 7.66%** — 44% worse, on the highest-volume day. Since weekday features are already 41.6% of gain, adding more of them was not the answer.

Two diagnostics located the real cause:

**It is not intrinsic noise.** Correlation between a weekday's coefficient of variation and its WMAPE is **−0.110**. Saturday is noisier (CV 47.3) yet easier (8.68%).

**It is closures.** Error rises with the length of the preceding closure — for *every* weekday:

| Consecutive closed days before | WMAPE | Excluding Mondays |
|---|---|---|
| 0 | 8.40% | 8.39% |
| 1 | **10.70%** | 8.74% |
| 2 | **11.74%** | **11.74%** |

96.9% of Mondays follow a closed day. Monday is not special — **it is simply the weekday that is always a reopening day**. Tuesday jumps from 8.98% to 11.73% when *it* follows a closure.

The general statement: **demand accumulates while a store is closed and releases when it reopens, scaling with how long it was shut.**

Nine features in `features/opening_pattern.py` describe that structure with no weekday hardcoding: `closed_before`, `closed_after`, `is_reopening`, `is_last_before_closure`, `open_run_index`, `open_days_prev_7`, `open_days_next_7`, `closure_load`, `reopen_x_dow`. All derive from the **opening calendar**, so they are admissible.

| | Without | With | Δ |
|---|---|---|---|
| Overall | 8.996% | **8.697%** | **−0.299pp** |
| Monday | 11.41% | 11.03% | −0.377pp |
| **Reopening days** | — | — | **−0.743pp** |
| Normal days | — | — | −0.169pp |

The gain concentrates on reopening days — 4× the normal-day effect — confirming the mechanism rather than fitting noise.

**Always-open stores are unaffected.** Six of the nine features are constant for such a store, which is harmless: a tree never splits on a feature with no variance in the rows it separates. Verified on the 7 of 250 stores with <5% closed days — 7.834% → 7.682%, i.e. no harm. This only holds because the model is **global**: the meaning of `closed_before = 2` is learned from stores that do close, and an always-open store never presents that value.

Because it is structural, this transfers directly: a Spanish restaurant closing Sundays and Mondays gets `closed_before = 2` on Tuesday automatically, and a two-week vacaciones closure gets `closed_before = 14` on reopening.

### 5.8 Store tendency — level, not slope

Stores diverge: 2013→2015 growth spans **−38% to +115%** (std 13.5pp). A static `store_mean` treats a booming and a dying store identically.

The intuitive fix — extrapolate the trend — is **wrong**:

| Predictor of future direction | Correlation |
|---|---|
| Past 90-day slope | 0.23 |
| Year-over-year slope | 0.06 |

Momentum extrapolation fits noise. What persists is recent **level**:

| Predictor of future 42-day level | Correlation |
|---|---|
| Last 90d mean | **0.987** |
| All-time mean (original) | 0.968 |
| Recent/all-time *ratio* (slope) | 0.090 |

So tendency is encoded as **recency-weighted levels + drift**, never an extrapolated slope. Contribution: 10.2% of gain, concentrated in features combining level *with weekday* (`store_dow_mean_recent` rank 4, `dow_level_8` rank 7). Plain levels (`ewm_28`, `level_182/364`) rank 41–54 — largely redundant with lags. Net: MAE −0.44%.

---

## 6. Backtesting

### 6.1 Rolling origin, never shuffled

k-fold CV is **wrong** here — it would train on June and test on April. Instead the cutoff walks backward:

```
                                              ← time →
fold 2:  [────── train ──────][val 42d][TEST 42d]   Mar 28 – May 08
fold 1:  [──────── train ────────][val 42d][TEST 42d]   May 09 – Jun 19
fold 0:  [────────── train ──────────][val 42d][TEST 42d]   Jun 20 – Jul 31
```

| Fold | Window | Purpose |
|---|---|---|
| 0 | Jun 20 – Jul 31 | most recent |
| 1 | May 09 – Jun 19 | |
| 2 | Mar 28 – May 08 | contains Easter |
| autumn0 | Oct 15 – Nov 25 | **back-to-school** |
| autumn1 | Dec 01 – Jan 11 | **Christmas** |

The seasonal origins exist because the standard folds contain **zero** back-to-school and **zero** Christmas days — the data ends mid-summer, so those features would have shipped unmeasured. They are reported **separately** so they cannot shift the headline number.

**Why 3 folds not 1:** fold 2 scores 8.27% vs fold 1's 7.20% — a full point worse, because of Easter. A single split would have hidden this.

### 6.2 The validation window (subtle, essential)

Early stopping needs a validation set that is **not the test fold** — stopping on test data tunes the model to the data used to score it. So the **last 42 days of training** are held out for early stopping; the model is then refit on the full training window for the chosen number of rounds.

Tuning adds a third layer: `[fit | tune-val 42d | reserved 42d | test 42d]` — the reserved block keeps hyperparameter search clear of everything scored downstream.

### 6.3 Scale

| | |
|---|---|
| Stores | 1,115 (all) |
| Predictions scored | 180,115 store-days |
| Training rows per fold | ~750k–850k |

---

## 7. Metrics and training targets

### 7.1 WMAPE — and what "training on it" actually means

```
WMAPE = Σ|y − ŷ| / Σ|y|
                   ^^^^^ constant w.r.t. predictions
```

The denominator does not depend on predictions, so **minimising WMAPE is exactly minimising total absolute error** — which `regression_l1` already does. A custom "WMAPE objective" would give identical gradients and change nothing.

What *does* change model selection is making WMAPE the **eval metric** driving early stopping. That mattered: early stopping selects **1,145–2,550 rounds**, well above the original hardcoded 900 — the model was **undertrained** and a fixed round count hid it.

WMAPE is the right headline because it weights by revenue (a miss on a busy Saturday costs more than the same relative miss on a quiet Monday) and is not distorted by low-volume days like MAPE/sMAPE.

*If you instead want every store weighted equally (mean of per-store WMAPEs), that IS a different objective: set `weight = 1/store_mean`. It improves small-store accuracy and worsens global WMAPE.*

### 7.2 Why L1 and not RMSE

L1 optimises MAE, which is what staffing and prep quantities care about. RMSE would chase outlier days at the expense of typical-day accuracy.

Side effect: **L1 predicts the median**, and sales are right-skewed (median 10.3% below mean), producing a **−2.46% systematic under-forecast**. See §9 for why post-hoc correction did not fix this.

### 7.3 The round cap

A full-scale fold once stopped at **2,978 rounds against a 3,000 cap** — it hit the ceiling rather than converging. `MAX_ROUNDS` raised to 6,000 so early stopping actually decides. Fold 1 subsequently used 3,452 rounds.

---

### 7.4 Choosing the horizon — and why lags must stay weekday-aligned

`HORIZON` is a config value, but changing it is not purely mechanical. **All lags are multiples of 7** so they land on the same weekday as the target day; a raw 31-day lag would compare a Monday to a Wednesday and destroy the strongest signal in the model (weekday features are 41.6% of total gain).

So the lag floor is the first multiple of 7 at or above the horizon:

```python
MIN_LAG   = HORIZON               # 31
LAG_FLOOR = ((MIN_LAG + 6)//7)*7  # 35
```

| | 42-day horizon | 31-day horizon |
|---|---|---|
| `LAGS` | 42, 49, 56, 63, 70, 91, 182, 364 | **35**, 42, 49, 56, 63, 91, 182, 364 |
| `DOW_LAGS` | 42, 49, 56 | **35**, 42, 49 |
| `dow_level_8` shift | 6 weeks | 5 weeks |

Giving up 4 days of recency costs far less than breaking weekday alignment. `audit_leakage.py` enforces both conditions — every lag must be ≥ `MIN_LAG` **and** a whole number of weeks.

**The horizon barely affects accuracy.** Measured on identical 31-day test windows, changing only the lag floor:

| Horizon | Lags used | WMAPE |
|---|---|---|
| 31 days | lag_35, lag_42, lag_49 | **8.955%** |
| 42 days | lag_42, lag_49, lag_56 | **8.956%** |

A 0.001pp difference. This follows from the flat-error finding in §8.1: every prediction draws on information of the same age, so 7 days of extra freshness changes nothing.

> **Choose the horizon on operational need, not accuracy.** If your purchasing cycle is 31 days, use 31. Note that a naive comparison of two full runs will mislead — changing `HORIZON` also changes the fold *windows*, so the two runs test different calendar periods with different difficulty.

## 8. Prediction intervals

Raw q0.1–q0.9 covered only **~62%** against a nominal 80% — badly narrow, which for staffing means systematic under-preparation.

Conformal scaling beat brute-force quantile widening (same coverage, ~20% narrower band). But a factor fitted at exactly 80% on the calibration window **under-covers on future data**:

| Window | Factor needed for 80% |
|---|---|
| Calibration window | 1.339 |
| **Forecast window** | **1.475** |

The calibration window hits 80% *by construction* and understates required width by **~10%**. Empirical coverage drifted 79.9% → 78.0% → 75.6% across runs as the model improved.

**A failed fix worth recording:** fitting the factor on three windows and taking the median did **nothing** — all three landed close together (1.339, 1.323, 1.583), so the median returned 1.339 and coverage was unchanged.

**The working fix** is a finite-sample quantile correction:

```python
adj_q  = min(0.995, TARGET_COVERAGE * (1 + 1/n_cal) + CAL_SAFETY)  # ≈ 0.85
factor = np.quantile(|y_cal − mid_cal| / half_cal, adj_q)          # ≈ 1.52
```

Result: coverage **75.6% → 83.4%**. Deliberately above target — over-covering means over-preparing, the safe direction for staffing. Lower `CAL_SAFETY` to ~0.03 for tighter bounds.

### 8.1 Period breakdowns — and a trap

`backtest_periods.py` reports two different things both called "weekly WMAPE":

- **Horizon week** — how far ahead (week 1 = 1–7 days out, week 6 = 36–42)
- **Calendar week/month** — how did the model do in a given ISO week

The horizon breakdown initially showed error *decreasing* with lead time (week 1 = 9.90%, week 4 = 6.95%, slope −0.51pp/week). That reads as "distant forecasts are more accurate", which is not real.

It was a **binning artifact**. Horizon weeks are 7-day blocks from each fold's origin, so they contain different calendars — promo rate swings **0.235 → 0.830** across bins — and fold 2's week 1 landed on Easter (13.02% vs 6.25% for the same lead time in fold 0).

Excluding holiday weeks settles it:

| | Raw | Holidays excluded |
|---|---|---|
| Horizon week 1 | 9.90% | **6.85%** |
| Slope | −0.514 pp/week | **−0.037 pp/week** |

**Error is flat across the 42-day horizon** — a 6-week-out forecast is as accurate as a 1-week-out one, because no feature uses a lag shorter than 42 days, so every prediction draws on information of the same age.

---

## 8.2 Hyperparameter search (Optuna) — an unfinished result

`tune_optuna.py` runs a TPE search scored on WMAPE. Round count is never searched: early stopping picks it per trial, so a slow learning rate is not penalised for needing more trees. Trial 0 is always the incumbent, so the search reports whether it actually beat the current defaults — and `load_tuned()` refuses to adopt a set that did not.

The validation layout is the part that matters:

```
[ ------- fit ------- | tune-val | reserved | test ]
                         HORIZON    HORIZON   HORIZON
```

The `reserved` block sits between the tuning window and the test window, so a tuned model is never fitted — even indirectly — to anything scored downstream.

A 26-trial full-scale run found **7.483% against the incumbent's 7.922%**, a 5.5% relative gain, favouring slow learning rates (0.013–0.014) with many more trees.

**That result is NOT adopted and should not be trusted as stated.** Four of the top six trials finished at 3,946–3,997 rounds against a 4,000-round cap — they did not converge, they ran out of budget. The search was therefore comparing configurations on unequal footing: fast-learning trials stop naturally, slow ones get truncated, and TPE steered toward slow rates precisely *because* they were still improving when cut off. Same failure as §7.3, one level up.

Before re-running: raise `MAX_ROUNDS` to ~10,000 and lift the learning-rate floor to ~0.02. Note the trade-off — a config at lr 0.014 needing 4,000+ trees trains ~2.5× slower than the incumbent for ~5% accuracy.

**Every result in this document uses the hand-set defaults.** No `best_params.json` exists.

## 9. Ideas tested and REJECTED

Each was implemented, A/B'd on 3 folds, and removed. Recorded so they are not retried blindly.

| Idea | Result | Why it failed |
|---|---|---|
| **Store clustering** (k-means on demand shape) | **+0.001pp — zero** | `Store` is already a 1,115-level categorical with per-store profiles. A cluster label can only compress information the model holds at full resolution. |
| **Location / neighbour sales for new stores** | **R² −0.25 to −0.54 — worse than the global mean** | Sales have no spatial autocorrelation at any distance (§12.2). Holds on Rossmann too (best attribute R² 0.025). |
| **Vacaciones as one Jul–Aug block** | **+0.145pp — worse** | Too coarse, and the sign cancels nationally. Splitting by phase swung it to −0.775pp (§15.4b). |
| **Per-store models** | **+16.1% worse** | Event scarcity — 3 holiday observations per store vs 910 globally. |
| **Feature pruning** (any threshold) | +0.028 to **+0.754pp worse** | See below. |
| Log-target transform | 7.654% vs 7.659% — wash | L1 on raw target already handles the skew. |
| Per-store bias correction | 7.62% vs 7.58% — worse | Per-store factors fit noise. |
| Per-weekday bias correction | 7.62% — worse | Same. |
| Store×weekday bias correction | 7.98% — much worse | Finest slicing overfits hardest. |
| Global bias correction | +0.07pp — marginal | Real but tiny; not worth the moving part. |
| **Univariate framing** (history-only features) | **+2.278pp worse** | Measured, not argued — see §9.2. |

### 9.1 Why feature pruning fails — the importance ranking lies

Gain-based importance said 90% of gain sits in 27 of the 76 features present at the time. Testing says otherwise:

| Feature set | WMAPE | vs all |
|---|---|---|
| **All 76** | **7.698%** | — |
| Top 65 | 7.762% | +0.063pp |
| Top 60 | 7.727% | +0.028pp |
| Top 55 | 7.746% | +0.047pp |
| Top 50 | 7.738% | +0.040pp |
| Top 38 | 7.961% | +0.263pp |
| Top 27 | 8.452% | **+0.754pp** |

No threshold is free, and the mild results are **non-monotonic** (top-60 beats top-65) — noise, not a real ranking.

**Gain measures total contribution across all splits**, so it is dominated by features firing on every row. `is_state_holiday` fires on 0.2% of rows — near-zero gain — but on those rows it separates 19% error from 8%. **Low gain means *rarely relevant, critical when it is*, not useless.** `feature_fraction = 0.8` already decorrelates the redundant tail.

**Prune on measured out-of-sample error, never on the importance table.**

### 9.2 The univariate ceiling — what the sales curve alone can do

§4.1 dismissed zero-shot foundation models in one line, unmeasured. So it was measured: the model was retrained on **only the features derivable from a store's own sales history** — the information any univariate model receives — and compared against the full set. 200 stores, 3 folds, identical params and early stopping.

| Feature set | n features | WMAPE |
|---|---|---|
| **Full** | 85 | **8.641%** |
| History-only (lags, rolling, levels, ewm, trend) | 25 | 10.919% |
| **Gap** | | **+2.278pp** |

**About 26% of this model's accuracy comes from information that is not in the sales curve.** That is the hard ceiling on any univariate approach here, regardless of how large the pretrained model is.

Grouping the measured gain in `feature_importance.csv` by *information source* says the same thing:

| Source | Share of gain | Visible to a univariate model? |
|---|---|---|
| Own-history lags / rolling / levels | 53.7% | yes |
| Store identity + profiles | 23.2% | **no** — cross-sectional |
| Calendar / date | 15.7% | partly (implicit periodicity) |
| Events (Easter, Christmas, school, holidays) | 5.7% | **no** |
| Opening pattern | 1.8% | **no** |

And the residual error concentrates in exactly the blind spots — from `output/predictions.csv` (folds 0–2, promo-excluded run): **53.2%** of total absolute error on promo days, **24.3%** on Mondays (a *reopening* effect, §5.7), **23.7%** on school-holiday days.

---

## 10. Version history — every full 1,115-store run

| Version | Change | Backtest WMAPE | Coverage |
|---|---|---|---|
| v1 | baseline | 8.143% | 79.9% |
| v3 | + store tendency, WMAPE early stopping | 8.071% | 79.9% |
| v4 | + calendar reindex (180 stores' lags) | 8.092% | 78.0% |
| v5 | + Easter, round cap 6000 | 7.724% | 75.6% |
| v7 | + conformal finite-sample correction | 7.724% | **81.6%** |
| **v8** | **+ Christmas run-up** | **7.711%** | 83.4% |
| v9 | ablation: promo features removed | 9.92% | 81.2% |

Work after v8, measured by A/B rather than a full-run row:

| Change | Effect | Section |
|---|---|---|
| Opening-pattern features | **−0.299pp** overall, −0.743pp on reopening days | §5.7 |
| Horizon 42 → 31 | ±0.001pp (equivalent) | §7.4 |
| Optuna search | −0.44pp claimed, **not adopted** (round-capped) | §8.2 |

v4 scoring *worse* than v3 is correct, not a regression: v3's lags referenced wrong dates for 180 stores and some of those wrong values flattered the score.

Archived under `output/v1_no_tendency/`, `v3_wmape_es/`, `v4_reindexed/`, `v5_easter/`, `v7_calfix/`, `v8_final/`.

---

## 11. Ablation: removing promotions

`EXCLUDE_PROMO = True` in `config.py` drops `Promo`, `promo_streak`, `promo2_active`, `promo2_month` (**89 → 85 features** — verified via `len(features.FEATURES)`; the older "85 → 81" predated the nine opening-pattern features of §5.7). **It is currently ON**, so a default run trains without promotions.

| | With promo (v8) | Without promo (v9) | Cost |
|---|---|---|---|
| Backtest WMAPE | **7.71%** | **9.92%** | +2.21pp (+29%) |
| Forecast WMAPE | 7.76% | 9.62% | +1.86pp |
| Chain-daily WMAPE | 4.03% | 7.05% | +3.02pp |
| Store-day r | 0.966 | 0.948 | −0.018 |
| Autumn origin | 8.64% | 13.39% | +4.75pp |

**Promo features are worth ~2.2pp of WMAPE** — a 29% relative degradation, and far worse on the autumn origin (+4.75pp).

Use this if your promo calendar is **not fixed 42 days ahead**. In that case `Promo` is inadmissible under §2 and 9.92% is the honest baseline, not a degraded one.

---

## 12. New stores (cold start)

A brand-new store loses **45% of the feature set** (34 of 76), including `store_dow_mean` — 31.2% of gain — and `Store` is an unseen categorical level.

The critical split:

| | Cross-store variation | Borrowable from peers? |
|---|---|---|
| **Level** (how much it sells) | 34% CV | ❌ No |
| **Shape** (weekday/season pattern) | **8% CV** | ✅ Yes |

Static attributes barely predict level: `StoreType × Assortment` gives **R² = 0.072**, rising only to **0.118** with competition distance. **You cannot forecast a new store's volume from its attributes.**

**Three-phase strategy:**

1. **Day 0** — forecast = *borrowed peer shape × assumed level*. The level must come from outside the model (comparable store, site survey, business plan). State it as an assumption; use wide intervals. This is where `add_store_cluster()` (kept in `features.py`, currently unused) would earn its place.
2. **Days 1–28** — after just **7 trading days**, a store's own mean correlates **0.935** with its future level. Blend fast: `w = min(1, n_days/28); level = w*own + (1-w)*peer`.
3. **Day 42+** — `lag_42` becomes available; the store enters the normal pipeline. By day 91, correlation is 0.968 — indistinguishable from a mature store.

Ramp-up correlations: 7d → 0.935, 14d → 0.943, 28d → 0.957, 42d → 0.962, 91d → 0.968.

### 12.1 Measured on simulated openings

`test_coldstart.py` truncates 60 restaurants' history to N visible days and forecasts the same window as if they had just opened. This is the backtest the strategy previously lacked.

| Visible history | WMAPE (new) | WMAPE (mature) | Penalty |
|---|---|---|---|
| **0 days** | **65.29%** | 36.32% | **+28.97pp** |
| **7 days** | 44.51% | 36.26% | +8.25pp |
| 14 days | 41.37% | 36.23% | +5.14pp |
| **28 days** | 38.90% | 36.09% | **+2.81pp** |
| 91 days | 38.41% | 36.12% | +2.30pp |

**The first week does most of the work** — 65.3% → 44.5%, a 20.8pp drop from 7 days of data. By 28 days the penalty is +2.81pp and then flattens.

Operational rules that follow: days 0–7 treat the forecast as a planning assumption with wide intervals; days 7–28 usable with buffers; day 28+ treat as a normal store.

### 12.2 Clustering and location do NOT solve day 0

The obvious fixes were tested out-of-fold (predicting a restaurant never seen in training). **Every one loses to the global mean:**

| Predictor | R² | Level WMAPE |
|---|---|---|
| **Global mean** | 0.000 | **42.5%** ← the bar |
| genre | +0.029 | 41.7% |
| ward | −0.333 | 47.6% |
| area | −0.498 | 49.8% |
| genre + area | −0.417 | 47.0% |
| GBM (genre + lat/lon + peer density) | −0.273 | 46.4% |
| **Mean of 5 nearest neighbours' actual sales** | **−0.253** | 46.8% |
| Distance-weighted 5-NN | −0.541 | 50.6% |

Negative R² means *worse than guessing the mean*. In-sample figures looked strong (genre+area gave R² 0.571) purely because 176 groups across 308 restaurants is memorisation.

**The root cause is that sales have no spatial autocorrelation:**

| Distance band | Correlation between neighbours' levels |
|---|---|
| 0–100 m | +0.041 |
| 100–300 m | −0.032 |
| 0.3–1 km | −0.077 |
| 3+ km | +0.012 |

Two restaurants on the same street have uncorrelated sales. Averaging *more* neighbours improves the result (3-NN −0.334 → 20-NN −0.090) only because it converges toward the global mean — the signature of no location signal at all.

**And it generalises.** On Rossmann (1,115 German drugstores, different country and sector) the best attribute predictor is `StoreType + Assortment` at **R² = 0.025**.

Within a city, location is already priced in via rent. What varies is the operator, the concept and the food — none of which are in the data. So `coldstart.py` requires `assumed_level` as an argument and states plainly that it is a planning figure, not a prediction.

*Where location data would help: across genuinely different location types (city / coastal / motorway / airport), and for the August and puente sign-flips (§15.2) — but that is about SHAPE, not level.*

Implementation notes: the calendar reindex already handles pre-opening dates (`Sales = NaN`, `is_gap = 1`); add `store_age_days` and an `is_ramping` flag so the model knows opening weeks are atypical; ensure `Store` is not an unseen level.

*Caveat: Rossmann has no store openings, so the ingredients are measured but the full strategy is not backtested here.*

---

## 13. Usage

```bash
cd src
python3 fetch_data.py          # download all datasets (none are stored in the repo)
python3 audit_leakage.py       # leakage gate — ALWAYS run first, exits non-zero on violation
python3 tune.py 16             # optional: random search scored on WMAPE
python3 train.py               # rolling-origin backtest vs baselines
python3 forecast.py            # calibrated HORIZON-day forecast (writes forecast_42d.csv)
python3 backtest_periods.py    # weekly/monthly + horizon WMAPE breakdowns
python3 plot.py                # summary chart
python3 plot_backtest.py       # actual vs backtested sales
python3 error_analysis.py      # (runs automatically after train.py)
python3 tune_optuna.py 40 120  # Optuna TPE search, 40 trials / 120 min cap
python3 calibrate.py           # (diagnostic) interval-calibration comparison
```

### Automatic error analysis

`train.py` calls `error_analysis.py` on completion, so **every training run leaves a dated, self-contained record** in `output/<YYYY-MM-DD>/`:

| File | Contents |
|---|---|
| `report.md` | the findings in prose — read this first |
| `summary.json` | headline metrics, machine-readable |
| `error_overview.png` | six-panel distribution (per-store, daily, size, bias, store-week, weekday) |
| `error_segments.png` | where error lives, hardest segments, worst stores, weekly trend |
| `per_store.csv` / `per_store_week.csv` / `per_week.csv` / `by_segment.csv` | the underlying tables |

Segments are reported with **share of total error** alongside WMAPE, because the two rank differently and only one of them tells you where to spend effort:

| Segment | WMAPE | Share of error |
|---|---|---|
| state holiday | **14.78%** | 0.1% |
| promo | 8.76% | **52.4%** |

State holidays have nearly double the error rate but are operationally irrelevant; promo days are mediocre per-row and dominate the error budget. Complement segments (`no promo`, `term time`, `normal day`) are excluded from the ranking — they are definitionally huge and say nothing actionable.

The hook is wrapped in a try/except: a plotting failure must never lose a completed training run.

**Data is not stored in the repo.** `fetch_data.py` downloads all three datasets from their public sources — Rossmann (fast.ai mirror), Spanish hostelería (Agencia Tributaria SII), and Recruit Restaurant (HuggingFace). Each fetcher is idempotent and skips files already present.

Requires `pandas`, `numpy`, `lightgbm`, `scikit-learn`, `matplotlib`.

**Key config** (`src/config.py`), as actually shipped: `HORIZON = 31`, `N_STORES = None` (all 1,115), `RECENT_WINDOW = 90`, `EXCLUDE_PROMO = True`, `SHOW_BASELINES = False`, `SEED = 42`.

Tuning is **optional** — without `output/best_params.json` the pipeline uses hand-set defaults, which is how all reported results were produced. `load_tuned()` refuses to adopt a tuned set that did not beat the baseline. A full-scale search is slow (~845k rows/trial); running on ~200 stores and applying the result transfers well.

### 13.1 File map

The code is organised into small single-concern modules; no file exceeds ~230 lines.

```
src/
  config.py                  horizon, store subset, admissibility rule as docs
  features/                  feature engineering package
    loading.py               raw load + calendar reindexing        (§3.1)
    calendar_feats.py        date features, Easter, Christmas      (§5.4, §5.5)
    promo_holiday.py         promotions, holidays, school regime   (§5.6)
    opening_pattern.py       closure structure / reopening days     (§5.7)
    store_feats.py           store attributes, lags, tendency      (§5.7)
    profiles.py              fold-scoped store profiles            (§2, §5.2)
  calendars/                 Spanish calendar package
    movable.py               Easter / Semana Santa via computus
    tables.py                national + regional tables, province map
    resolve.py               which holidays apply to a region/year
    spain_features.py        holiday, víspera, puente, Christmas
    vacaciones_pagos.py      vacation phases + payment cycle       (§15.4b)
    selftest.py              run: python3 -m calendars.selftest
  evaluation/                metrics and fitting
    metrics.py               WMAPE, MAE, RMSE, sMAPE, pinball, feval
    fitting.py               PARAMS, load_tuned(), fit_model()
  audit_leakage.py           8-section leakage gate; exits non-zero
  train.py                   rolling-origin backtest + baselines
  forecast.py                final forecast + conformal intervals
  calibrate.py               interval-calibration diagnostic
  backtest_periods.py        horizon / calendar-week / month WMAPE
  tune.py                    random search (superseded by tune_optuna)
  tune_optuna.py             Optuna TPE search                      (§8.2)
  error_analysis.py          auto error analysis after training     (§13)
  coldstart.py               new-store forecasting logic            (§12)
  test_coldstart.py          simulated-opening backtest             (§12.1)
  wmape_by_store_week.py     per-store / per-week WMAPE tables
  plot_error_dist.py         error distribution charts
  fetch_data.py              download all datasets
  holidays_es_source.py      holidays-es adapter + direct scraper  (§15.4)
  test_spain.py              validation on Spanish hostelería      (§15.5)
  test_restaurants.py        validation on per-store restaurants   (§15.7)
  plot.py, plot_backtest.py  charts
```

`calendar_es.py` remains a thin back-compat shim re-exporting `calendars/`, so older imports keep working. `features/` is a package whose `__init__.py` preserves the original public surface (`build`, `FEATURES`, `CATEGORICAL`).

### 13.2 Outputs

| File | Contents |
|---|---|
| `forecast_42d.csv` | per-store/day forecast with 80% bounds. **Filename is hardcoded** (`forecast.py:114`) and does not track `HORIZON` — at the default it holds a 31-day forecast |
| `forecast_daily_total.csv` | chain-level daily totals (operator view) |
| `predictions.csv` | all backtest predictions (180,115 rows) |
| `backtest_summary.csv` / `backtest_folds.csv` | model comparison |
| `feature_importance.csv` | gain-ranked drivers |
| `wmape_by_horizon_week.csv` / `_calendar_week.csv` / `_calendar_month.csv` | period breakdowns |
| `metrics.json` / `forecast_meta.json` / `calibration.json` | headline metrics |
| `forecast_report.png` / `backtest_actual_vs_pred.png` | charts |

---

## 14. Adapting to restaurant data

Required columns: date, sales, location id. Then:

1. Point `load_raw()` at your file; rename to `Date` / `Sales` / `Store`.
2. Replace `StateHoliday` / `SchoolHoliday` with your local calendar. **Add Ramadan and Eid using the same pattern as `_computus()`** — they move, so they break `lag_364` exactly as Easter does (§5.4). This is the highest-value transfer.
3. Keep promo fields only if your promo calendar is fixed 42 days ahead (§11).
4. Expect the weekday profile to **invert** — restaurants peak on weekends, drugstores on Mondays. The features handle this automatically since they are per-store, but sanity-check `store_dow_mean`.
5. **Re-run `audit_leakage.py` before trusting any number.**

For hourly or per-item forecasts, add hour-of-day and item id as categoricals and lag at the same granularity — still respecting the 42-day floor.

**Multiple sales channels** (delivery / drive-through / dine-in): use long format — one row per `(store, date, channel)` — with `channel` as a categorical, and key every profile and lag by `(Store, channel)`. Per §4.2 the same logic applies: one model with a channel feature beats three separate models. Note channels are *substitutes* (rain shifts volume from dine-in to delivery), so add cross-channel lagged share features. Also re-key `reindex_calendar()` to `(Store × channel × Date)` — a channel launched mid-history is a genuine gap, and a row-shift across it repeats the §3.1 bug.

---

## 15. Spanish calendar package (`src/calendars/`)

Built for adapting this model to Spanish restaurants. Everything is computed **from the date alone** — no lookup table that expires, no external dependency — so every feature is knowable years ahead and satisfies §2. Spanish public holidays are published in the BOE a year in advance, so this is legitimate.

Run `python3 -m calendars.selftest` to execute the self-test (verifies Easter against published dates 2023–2027 and checks every derived feature).

### 15.1 Why Spain needs its own module

Spain has a **three-tier** holiday system, and the tiers do not overlap:

| Tier | Count/yr | Scope |
|---|---|---|
| National | ~9 | every autonomous community |
| **Regional** | ~4 | per community — Sant Jordi (CT), San Isidro (MD), Diada (CT) |
| **Local** | 2 | per municipality (fiestas patronales) |

Measured for 2026: **national 11, Madrid 13, Catalonia 15**. Encoding only national days mislabels roughly a third of holidays, and a Barcelona restaurant sees a different calendar from a Sevilla one. This is structurally the same problem as German school holidays being staggered by Bundesland (§5.6) — and the same solution: resolve the calendar **per location**.

### 15.2 The three restaurant-specific effects

Restaurant demand does not simply "go up on holidays":

1. **Víspera (holiday eve)** — usually the strongest service of all. People go out the *night before* a day off; this frequently exceeds the holiday itself. A naive "holiday flag" misses this entirely.
2. **Puente (bridge)** — a holiday on Tue/Thu makes the adjacent Mon/Fri a de-facto day off, creating a 4-day weekend. Verified: the module correctly identifies 2026-01-05 (before Reyes, a Tuesday) and 2026-12-07 (before Inmaculada, a Tuesday). **The sign flips by location** — city restaurants empty as people travel, coastal ones fill.
3. **August exodus** — Spanish cities empty while the coast fills. Again the sign flips with location, so `es_august` must be combined with a location-type attribute or the model averages two opposite effects to nothing.

### 15.3 Features (44)

| Group | Features |
|---|---|
| Holiday tiers | `es_holiday`, `es_local_fiesta`, `es_any_holiday` |
| Adjacency | `es_vispera`, `es_day_after` |
| Bridges | `es_puente`, `es_puente_block` |
| **Semana Santa** | `days_to_easter`, `es_semana_santa`, `es_ss_peak` |
| Festive block | `es_nochebuena`, `es_navidad`, `es_nochevieja`, `es_anonuevo`, `es_reyes`, `days_to_xmas`, `es_xmas_season` |
| August | `es_august`, `es_august_peak` |
| Cultural nights | `es_san_valentin`, `es_dia_madre`, `es_dia_padre` |
| Weekend shape | `es_finde`, `es_thursday_night`, `es_sunday_lunch` |
| Density | `es_holiday_density_15d` |

**Semana Santa is the critical one.** It moves with Easter (up to ~35 days between years), so it breaks `lag_364` exactly as Easter did in the German data — where fixing it was worth **−2.35pp on affected rows** (§5.4). Jueves and Viernes Santo are national holidays; Lunes de Pascua is regional (CT, PV, NC, IB, VC).

`days_to_xmas` measures to the **nearest** Christmas, not the one in the same calendar year — otherwise 2 January reads as "−357 days" and is indistinguishable from November, when it is really 8 days *after* Christmas and still inside the festive block.

### 15.4 Holiday data source — `holidays-es` adapter

`src/holidays_es_source.py` wraps [rsolanodev/holidays-es](https://github.com/rsolanodev/holidays-es), which scrapes calendarioslaborales.com — the authoritative Spanish labour calendar — and returns all three tiers at **province granularity (63 provinces)**. That is better than any hand-maintained table, and it is **the only practical source for local fiestas patronales**, which are municipal decisions with no derivable rule.

Four issues make it unusable directly in a forecasting pipeline. All are handled in the adapter, not by patching upstream:

| # | Issue | Impact | Fix |
|---|---|---|---|
| 1 | **Future years blocked** — `max_year` defaults to `datetime.now().year` | A 42-day horizon crosses into next year from ~20 Nov, and the library raises `YearError`. Spanish calendars are published in the BOE months ahead, so the limit is unnecessary. | Pass `max_year` explicitly on every call |
| 2 | **Live network scraper** — HTTP GET + HTML parse per instantiation | Dozens of requests per training run; fails offline or if upstream markup changes | Cache to JSON on first fetch (`data/holiday_cache/`) |
| 3 | **No data before 2006** (`min_year = 2006`) | Silently limits historical backfill | Documented; fallback covers it |
| 4 | **Silent empty result** — `_parse_holidays` returns `()` rather than raising if the page structure changes | Training proceeds with **every holiday flag zero** and nobody notices until accuracy drops | Validate count (< 8/yr is implausible) and fall back |

Issue 4 is the dangerous one — it is the same class of failure as the row-shift bug in §3.1: wrong data, no error, invisible in the metrics.

**Graceful degradation.** The adapter tries cache → scraper → computed fallback. `calendars/` computes national + regional holidays from first principles with no network dependency, so the pipeline always has a calendar. It cannot know local fiestas — only the scraper supplies those.

```python
from holidays_es_source import attach_holidays
df = attach_holidays(df, province_col="province")
# adds: es_holiday_national, es_holiday_regional, es_holiday_local,
#       es_any_holiday, es_holiday_name
```

Tiers are kept **separate** rather than merged into one flag: a local fiesta closes one town while a national holiday moves the whole country, so the model should be free to weight them differently.

Verified: Madrid gets Dos de Mayo and San Isidro, Barcelona gets Lunes de Pascua and Sant Jordi, both share the national days. That per-location difference is the point (§15.1).

Pre-fetch before a training run so it needs no network:

```bash
python3 holidays_es_source.py madrid,barcelona,valencia 2024,2025,2026
```

### 15.4b Vacaciones and pagos — the biggest gain measured

Two feature families added on request, both purely calendrical and therefore admissible at 42 days.

**VACACIONES** — Spain concentrates its holidays into fixed windows: `vac_navidad` (22 Dec–7 Jan), `vac_semana_santa` (moves with Easter), `vac_puente_diciembre` (5–9 Dec), `vac_agosto_peak`, plus summer.

Measured effect on real data (batching artifact removed):

| Flag | rel | Verdict |
|---|---|---|
| `vac_semana_santa` | 1.190 | strong |
| `vac_navidad` | 1.187 | strong |
| `vac_puente_diciembre` | 0.773 | strong (negative) |
| **`vac_verano`** | **1.006** | **useless — same as normal (0.990)** |

**A single Jul–Aug block does not work, for two separate reasons:**

1. **The sign cancels at national level.** Spanish cities empty in August while the coast fills; nationally August runs 1.009 against 0.998 for the rest of the year. §15.2 predicted exactly this. The block flag can only work combined with a **location-type attribute**.
2. **The block is too coarse.** Jul–Aug spans the pre-holiday run-up, the shutdown, and the return — three different regimes averaged into one flag.

Fix: split by **phase** rather than by month. `vac_verano_rampup` (20–30 Jun), `vac_verano_core` (15 Jul–25 Aug), `vac_verano_return` (26 Aug–10 Sep). These encode *timing* rather than direction, so unlike the block flag they carry signal without a location column.

| Vacaciones variant | WMAPE | Δ vs pagos-only |
|---|---|---|
| pagos only, no vacaciones | 8.743% | — |
| + vacaciones (block flags) | 8.888% | **+0.145pp — WORSE** |
| **+ vacaciones (split phases)** | **7.968%** | **−0.775pp** |

The original block-flag version actively **hurt** the model. Splitting the summer into phases produced a **0.920pp swing** from harmful to helpful — a reminder that a flag covering 19% of the year with no internal structure is more likely to add noise than signal.

**PAGOS** — the Spanish payment calendar, all fixed by rule:

| Feature | Rule |
|---|---|
| `pay_nomina` | private salary — last working day / 1st |
| `pay_pension` | state pensions credited 24th–26th |
| `pay_paro` | SEPE unemployment benefit, ~10th |
| `pay_midmonth` | firms paying 14th–16th |
| `pay_extra_month` | July and December extra payrolls |
| `days_since_payday` | wallets empty as the month runs on |

The payday cycle is clearly visible in the real SII hostelería series:

| Day of month | Relative sales |
|---|---|
| 1 | **1.064** |
| 15–16 | 1.016 / 0.995 |
| mid-month (3–14) | ~0.83 |

**One trap caught here.** The same series shows a *huge* spike at day 30–31 (2.31× / 4.79×), which looks like the strongest payday signal of all. It is not demand — it is **VAT invoice batching at period close**. Proof: the **last day of month** runs 4.80 while **day 30 when it is not the last day** runs exactly 1.000, and its weekday-variation std is 0.280 versus 0.080 for day 1. Real demand follows the weekday; accounting batches do not.

So the artifact is encoded separately as `is_month_last_day` rather than folded into `pay_nomina`. A model trained on invoice-level data can absorb it; one trained on restaurant tickets will find it inert.

**Measured on the real Spanish hostelería series (3 folds):**

| Feature set | WMAPE | Δ |
|---|---|---|
| Calendar without vac/pay | 11.549% | — |
| + vacaciones (block flags) | 10.952% | −0.597pp |
| **+ pagos** | **8.743%** | **−2.806pp** |
| **+ both, split-phase summer** | **7.968%** | **−3.581pp** |

**`pagos` is the single largest feature gain measured anywhere in this project** — larger than Semana Santa (−3.00pp on its own window, but −2.81pp here across all folds), Christmas (−0.789pp) or Easter (−0.426pp) on German data. Unlike holiday features, which fire on ~50 days a year, the payment cycle fires *every month*, so the gain shows up in the aggregate rather than being diluted.

Combined effect takes the Spanish series from **11.549% → 7.968% WMAPE**, a **31.0% relative improvement**.

### 15.5 VALIDATED on real Spanish data

`src/test_spain.py` runs the method on **Agencia Tributaria SII "Ventas diarias", sector I. Hostelería** — real daily domestic sales for Spanish restaurants, bars and hotels, 2017-07 → 2026-08 (3,322 days). Free, official, directly downloadable.

**COVID is excluded.** Hospitality fell to **21% of normal** in Mar–Jun 2020 and 2021 was still depressed; training across that break teaches a regime that no longer exists. Using 2022-07 onward leaves **1,496 days (4.1 years)** — more history than the Rossmann data had.

| | WMAPE | vs seasonal naive |
|---|---|---|
| Without Spanish calendar | 11.686% | +57.0% |
| **With Spanish calendar** | **11.549%** | **+57.5%** |
| Seasonal naive (364d) | 27.160% | — |

**The method transfers: +57.5% on Spanish hospitality vs +57.2% on German drugstores.** Nearly identical uplift on completely different data.

**The calendar effects are confirmed on real Spanish data**, and they validate the module's design:

| Feature | Measured effect | n |
|---|---|---|
| **Nochevieja** | **5.94×** | 4 |
| **Víspera** | **1.89×** | 52 |
| Puente | 1.26× | 17 |
| Semana Santa peak | 1.09× | 16 |
| **The holiday itself** | **0.835×** | 52 |

Víspera at **1.89×** while the holiday itself runs at **0.835×** is exactly the pattern §15.2 predicted: the night *before* a day off is the strongest service, and the holiday itself is below normal. A single "is_holiday" flag would capture the weaker effect and miss the stronger one entirely.

**Where the calendar pays**, tested on windows that actually contain the events:

| Window | Without | With | Δ |
|---|---|---|---|
| **Semana Santa 2026** | 22.60% | **19.60%** | **−3.00pp** |
| December 2025 | 14.41% | 13.98% | −0.43pp |
| August 2025 | 8.90% | 8.86% | −0.04pp |

The Semana Santa gain is the **largest single improvement measured anywhere in this project** — larger than Easter (−0.426pp) or Christmas (−0.789pp) on the German data. It confirms the §5.4 mechanism directly: Semana Santa 2026 (Easter 5 April) sits ~3 weeks later than 2027 (28 March), so `lag_364` lands on the wrong side of it every year.

The aggregate gain is modest (−0.14pp) only because holidays are rare — 52 holiday days and 52 víspera days out of 1,496. Per-day the effects are enormous; the annual average dilutes them. Same lesson as §9.1: judge a feature where it fires, not on the aggregate.

**What this does NOT validate.** The SII series is a **national aggregate**, not per-store, so it cannot test `store_dow_mean`, store tendency, or any per-store feature — collectively 45%+ of the Rossmann model's gain. It validates the horizon, the leakage rule, the Spanish calendar, WMAPE evaluation, and the overall approach. Expect *better* accuracy on real per-store data, since the strongest feature family is currently absent.

The 11.5% WMAPE is also not comparable to the 7.7% headline: this series is B2B VAT invoice data with a muted weekday profile (1.27× spread vs 1.40× in Rossmann), and one national series has no cross-sectional structure to exploit.

### 15.6 Usage

```python
from calendar_es import add_spanish_calendar, ES_FEATURES

df = add_spanish_calendar(
    df,
    region_col="region",          # "MD", "CT", "AN", ... -- supply this
    city_col="city",              # optional
    local_holidays={"madrid": [(5, 15), (11, 9)]},   # fiestas patronales
)
FEATURES += ES_FEATURES
```

Then replace `add_promo_holiday()`'s German holiday logic with this, drop the `SchoolHoliday` block (or substitute the Spanish school calendar), and **re-run `audit_leakage.py`**.

**Not yet measured.** These features are verified *correct* (dates, logic, no NaNs) but their predictive value is unmeasured — there is no Spanish sales data here to A/B them against. Expect the same pattern as §5.4/§5.5: víspera and Semana Santa should carry most of the gain, and several binary flags will likely rank low but stay worth keeping (§9.1).

---

### 15.7 Per-store restaurant validation

`src/test_restaurants.py` runs the pipeline on **Recruit Restaurant** visitor counts (via `autogluon/fev_datasets` — free, no login): **817 Japanese restaurants**, daily, 2016-01-01 → 2017-04-22, 294,568 store-days. 308 restaurants have ≥400 days, enough for the 42-day horizon plus lags.

**The weekday profile inverts exactly as predicted for restaurants:**

| Day | Index |
|---|---|
| **Saturday** | **1.248** |
| Friday | 1.101 |
| Sunday | 1.099 |
| **Tuesday** | **0.862** |

Weekend peak — the mirror of Rossmann's Monday peak. Handled automatically, no code change, because every weekday feature is per-store.

| | WMAPE |
|---|---|
| **LightGBM** | **36.54%** |
| Store weekday mean | 39.39% |
| Seasonal naive (182d) | 50.96% |

**+27.3% vs seasonal naive, +5.9% vs weekday mean** — well below Rossmann's +57%. Three honest reasons:

1. **Only 16 months of history**, so `lag_364` is unusable and had to be dropped. The annual-seasonality features that carry much of the Rossmann model do not exist here.
2. **The target is visitor counts, not revenue** (mean 20.7/day). Small counts are intrinsically noisier in relative terms.
3. **Store profiles did not help** (36.54% → 37.06%, slightly worse) — with ~400 days per store, `store_dow_mean` rests on ~57 observations per weekday and the `dow_lag_42/49/56` features already capture the same signal more directly.

**Uplift across all three datasets:**

| Data | History | Target | Uplift vs seasonal naive |
|---|---|---|---|
| Rossmann | 2.5 yr, per-store | revenue | **+57.2%** |
| Spanish hostelería | 4.1 yr, national | revenue | **+57.5%** |
| Japanese restaurants | 1.3 yr, per-store | counts | +27.3% |

The two with 2.5+ years of revenue land at +57%. The one with 16 months of counts lands at +27%. **That is a data-length and target-type story, not a method failure** — and it sets the expectation for deployment: with 2+ years of euro-denominated per-store sales, expect the +57% band.

## 16. Method — the meta-lesson

Every accepted change was A/B'd on 3+ folds before adoption; every rejected one is recorded in §9. Four times in this project the intuitive answer was wrong and only measurement caught it:

1. **Importance ranking said prune** → pruning cost up to 0.754pp (§9.1)
2. **Momentum seemed the way to model store trend** → slope correlates 0.23, level 0.987 (§5.7)
3. **Horizon error appeared to shrink with lead time** → a calendar artifact; error is flat (§8.1)
4. **Clustering seemed obviously useful** → exactly zero effect (§9)
5. **A Jul–Aug "summer holiday" flag seemed obvious** → it made the model *worse* (+0.145pp); splitting by phase swung it to −0.775pp (§15.4b)
6. **The day 30–31 spike looked like the strongest payday** → VAT invoice batching, not demand (§15.4b)
7. **Monday looked like a weekday problem** → it is a *reopening* problem; the fix generalises to every weekday (§5.7)
8. **A shorter horizon should be more accurate** → identical within 0.001pp; the apparent gap was different fold windows (§7.4)
9. **Location should predict a new restaurant's sales** → every location-based predictor scores worse than the global mean (§12.2)
10. **A univariate model should be able to learn this series** → 26% of the accuracy comes from information that is not in the sales curve at all (§9.2)

Two documentation defects were caught the same way, by running the code rather than reading it: the feature count had drifted (**89, not 85** — the nine opening-pattern features were never added to the total, §11), and the headline uplift claim had become **unreproducible from a default run** once `SHOW_BASELINES` was switched off (§1.1). Neither changes a model result; both would mislead a reader rebuilding from this document.

And three bugs were invisible in the metrics until specifically hunted: **row-shifts jumping calendar gaps** (§3.1), **conformal factors fitted on one window** (§8), and a **silently-failing holiday scraper** that would have trained with every holiday flag set to zero (§15.4).

The recurring shape: a feature or statistic looks right in aggregate, and only checking the *mechanism* — does this fire where it should, for the reason I think — exposes the problem. Every measurement in this document was produced by that loop.

The general rule this project kept re-learning: *aggregate statistics point one way, mechanisms point another — trust the mechanism, then measure it.*
