"""Shared configuration for the 42-day sales forecasting pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
OUTPUT.mkdir(exist_ok=True)

# Forecast horizon. The model is trained to predict this many days ahead.
HORIZON = 31

# Any lag shorter than the horizon is unavailable at prediction time and would
# leak the future into training. Every lag/rolling feature must be >= HORIZON.
#
# LAG_FLOOR is the smallest lag actually used. It is the first multiple of 7
# at or above MIN_LAG, because weekday alignment matters more than squeezing
# out the last few days: a 31-day lag would compare a Monday to a Wednesday
# and destroy the strongest signal in the model (weekday features are 41.6%
# of total gain). With HORIZON=31 the floor is 35 (5 weeks).
MIN_LAG = HORIZON
LAG_FLOOR = ((MIN_LAG + 6) // 7) * 7

# THE RULE: a feature is only admissible if its value is knowable 42 days in
# advance. A feature that fails this inflates the backtest and then degrades
# in production, because the information simply is not there on the forecast
# date. What survives the rule:
#   - Promo / StateHoliday / SchoolHoliday : scheduled ahead of time
#   - calendar fields                      : deterministic
#   - store attributes                     : static
#   - lags and rolling windows >= MIN_LAG  : available by construction
# Do not add a feature here without checking it against this rule.

# Subset of stores used for the experiment. The full dataset is 1,115 stores /
# ~1M rows; a stratified subset keeps iteration fast without changing the shape
# of the problem. Set to None to train on everything.
N_STORES = None
SEED = 42

# Exclude every promotion-derived feature (Promo, promo_streak, promo2_active,
# promo2_month). Set True to measure how much the promo calendar contributes,
# or when deploying somewhere the promo schedule is not known 42 days ahead.
#
# Note promotions are a strong signal in this data -- promo days carry 52% of
# total absolute error and Promo ranks 3rd by gain -- so expect accuracy to
# drop measurably when this is on.
EXCLUDE_PROMO = True

# Window (days, ending at each fold's train cutoff) for the "recent" store
# profile. 90 days tracked the future store level best in this data
# (corr 0.987 vs 0.968 for the all-time mean) -- see README section 5.7.
RECENT_WINDOW = 90

# Score the seasonal-naive and store-weekday-mean baselines alongside the
# model. They established the headline "+57% vs seasonal naive" claim and are
# kept re-runnable, but they add noise to routine logs once the model is
# settled, so they are off by default. Turn on to re-verify the uplift.
SHOW_BASELINES = False
