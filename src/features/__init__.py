"""Feature engineering package.

Every feature here must satisfy the admissibility rule in config.py: its value
has to be knowable 42 days before the date being predicted. See README §2.

Module layout -- each file owns one concern:

    loading.py         raw load + calendar reindexing (README §3.1)
    calendar_feats.py  date features, Easter, Christmas   (§5.4, §5.5)
    promo_holiday.py   promotions, holidays, school regime (§5.6)
    store_feats.py     store attributes, lags, tendency    (§5.7)
    profiles.py        fold-scoped store profiles          (§2, §5.2)

The public surface is unchanged from the original single-file version, so
callers keep importing `build`, `FEATURES`, `CATEGORICAL`, etc. from
`features`.
"""

from config import EXCLUDE_PROMO, RECENT_WINDOW

from .calendar_feats import _computus, _easter_map, add_calendar
from .loading import load_raw, reindex_calendar
from .opening_pattern import OPENING_FEATURES, add_opening_pattern
from .profiles import add_store_cluster, add_store_dow_profile
from .promo_holiday import add_promo_holiday, add_school_regime
from .store_feats import (
    DOW_LAGS,
    LAGS,
    ROLL_WINDOWS,
    add_lags,
    add_store_attrs,
)

__all__ = [
    "build", "FEATURES", "CATEGORICAL", "PROMO_FEATURES",
    "LAGS", "DOW_LAGS", "ROLL_WINDOWS", "RECENT_WINDOW",
    "load_raw", "reindex_calendar", "add_calendar", "add_promo_holiday",
    "add_school_regime", "add_store_attrs", "add_lags",
    "add_opening_pattern", "OPENING_FEATURES",
    "add_store_dow_profile", "add_store_cluster",
    "_computus", "_easter_map",
]


def build(verbose=True):
    """Run the full feature pipeline and return the modelling frame.

    Order matters: calendar features come first because the school-regime and
    lag stages read `dow`, `month` and `day_of_year`.
    """
    df = load_raw()
    if verbose:
        print(f"  loaded {len(df):,} rows / {df.Store.nunique()} stores")

    df = add_calendar(df)
    df = add_opening_pattern(df)
    df = add_promo_holiday(df)
    df = add_store_attrs(df)
    df = add_lags(df)
    return df


# ---------------------------------------------------------------------------
# The feature list. Grouped to mirror the module layout above.
# ---------------------------------------------------------------------------

CALENDAR_FEATURES = [
    "dow", "is_weekend", "day", "month", "year",
    "week_of_year", "day_of_year", "is_month_start", "is_month_end",
    "yr_sin", "yr_cos",
    "days_to_easter", "is_easter_window", "easter_runup",
    "days_to_xmas", "xmas_runup", "xmas_eve", "xmas_runup_depth",
]

PROMO_FEATURES = ["Promo", "promo_streak", "promo2_active", "promo2_month"]

HOLIDAY_FEATURES = [
    "state_holiday_cat", "is_state_holiday", "SchoolHoliday",
    "hol_next_7", "hol_prev_7", "school_next_7", "school_prev_7",
]

SCHOOL_FEATURES = [
    "school_spell_len", "school_day_idx", "school_spell_frac",
    "is_long_break", "is_short_break",
    "is_summer_break", "summer_break_depth",
    "days_since_school_break", "days_to_school_break",
    "is_back_to_school", "back_to_school_ramp",
    "school_x_month", "school_x_dow",
]

STORE_STATIC_FEATURES = [
    "Store", "StoreType", "Assortment", "log_comp_dist", "comp_open_months",
]

PROFILE_FEATURES = [
    "store_dow_mean", "store_mean", "store_median", "dow_index",
    "store_mean_recent", "store_dow_mean_recent",
    "store_drift", "store_dow_drift",
]

HISTORY_FEATURES = (
    [f"lag_{l}" for l in LAGS]
    + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
    + [f"roll_std_{w}" for w in ROLL_WINDOWS]
    + [f"dow_lag_{k}" for k in DOW_LAGS]
    + ["trend_ratio", "level_182", "level_364", "ewm_28", "ewm_91",
       "dow_level_8", "level_vs_year", "level_ratio_182_364"]
)

FEATURES = (
    STORE_STATIC_FEATURES
    + CALENDAR_FEATURES
    + PROMO_FEATURES
    + HOLIDAY_FEATURES
    + SCHOOL_FEATURES
    + PROFILE_FEATURES
    + HISTORY_FEATURES
    + OPENING_FEATURES
)

if EXCLUDE_PROMO:
    FEATURES = [f for f in FEATURES if f not in PROMO_FEATURES]

CATEGORICAL = ["Store", "dow", "month", "StoreType", "Assortment",
               "state_holiday_cat"]
