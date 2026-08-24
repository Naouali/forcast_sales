"""Store attributes, lags, rolling windows and store tendency.

Every lag is >= MIN_LAG so nothing reaches inside the 42-day horizon.
Store tendency is encoded as recency-weighted LEVEL, never an extrapolated
slope: level predicts the future at corr 0.987, slope only 0.23."""

import numpy as np
import pandas as pd

from config import LAG_FLOOR, MIN_LAG

# Lags start at LAG_FLOOR (first multiple of 7 >= the horizon) and step in
# whole weeks so every lag lands on the SAME WEEKDAY as the target day.
# 364 = 52 weeks is kept as the year-ago anchor.
LAGS = sorted({LAG_FLOOR, LAG_FLOOR + 7, LAG_FLOOR + 14, LAG_FLOOR + 21,
               LAG_FLOOR + 28, 91, 182, 364})
ROLL_WINDOWS = [7, 28, 91]

# Same-weekday lags, also whole weeks from the floor.
DOW_LAGS = [LAG_FLOOR, LAG_FLOOR + 7, LAG_FLOOR + 14]


def add_store_attrs(df):
    """Static store attributes plus competition age."""
    df["StoreType"] = df.StoreType.astype("category").cat.codes
    df["Assortment"] = df.Assortment.astype("category").cat.codes
    df["CompetitionDistance"] = df.CompetitionDistance.fillna(
        df.CompetitionDistance.median()
    )
    df["log_comp_dist"] = np.log1p(df.CompetitionDistance)

    comp_open = pd.to_datetime(
        dict(
            year=df.CompetitionOpenSinceYear.fillna(1900).astype(int),
            month=df.CompetitionOpenSinceMonth.fillna(1).astype(int),
            day=1,
        ),
        errors="coerce",
    )
    months = (df.Date - comp_open).dt.days / 30.44
    df["comp_open_months"] = months.where(months.between(0, 240), 0).fillna(0)
    return df


def add_lags(df):
    """Lagged and rolling sales aggregates, all at or beyond the horizon.

    Rolling windows are computed on an already-shifted series, so a window of
    w ending at lag 42 only ever touches data >= 42 days old.
    """
    grp = df.groupby("Store", sort=False).Sales

    for lag in LAGS:
        df[f"lag_{lag}"] = grp.shift(lag)

    base = grp.shift(MIN_LAG)
    for w in ROLL_WINDOWS:
        r = base.groupby(df.Store, sort=False).rolling(w, min_periods=max(2, w // 3))
        df[f"roll_mean_{w}"] = r.mean().reset_index(level=0, drop=True)
        df[f"roll_std_{w}"] = r.std().reset_index(level=0, drop=True)

    # Same weekday, lagged -- captures the strong day-of-week profile.
    for k in DOW_LAGS:
        df[f"dow_lag_{k}"] = grp.shift(k)

    # Trend: recent level vs. older level, both safely behind the horizon.
    df["trend_ratio"] = df.roll_mean_28 / df.roll_mean_91.replace(0, np.nan)

    # --- Store tendency, expressed as level rather than slope ---------------
    # Measured on this data, a store's recent *level* predicts its future level
    # far better than its recent *trend* does (corr 0.98 vs 0.23 for a 90-day
    # slope, 0.06 for year-over-year). So the store's tendency is encoded as
    # recency-weighted levels and a same-weekday level, not an extrapolation.
    # Naive momentum extrapolation would mostly fit noise here.
    base = grp.shift(MIN_LAG)
    by_store = base.groupby(df.Store, sort=False)

    # Long rolling windows: a slow-moving picture of "where this store sits
    # now", still strictly behind the horizon.
    for w in (182, 364):
        df[f"level_{w}"] = (
            by_store.rolling(w, min_periods=30).mean().reset_index(level=0, drop=True)
        )

    # Exponentially weighted level -- recency-weighted without a hard cutoff.
    for hl in (28, 91):
        df[f"ewm_{hl}"] = (
            by_store.apply(lambda s: s.ewm(halflife=hl, min_periods=10).mean())
            .reset_index(level=0, drop=True)
        )

    # Same-weekday recency: level of this weekday specifically, since the
    # weekday profile is the dominant driver.
    dow_grp = df.groupby(["Store", "dow"], sort=False).Sales
    # N same-weekday steps back = 7N calendar days; use the smallest N
    # whose span reaches the horizon floor.
    dow_base = dow_grp.shift(LAG_FLOOR // 7)
    df["dow_level_8"] = (
        dow_base.groupby([df.Store, df.dow], sort=False)
        .rolling(8, min_periods=3).mean().reset_index(level=[0, 1], drop=True)
    )

    # Where the store sits now relative to its own longer history. This is a
    # *level* comparison, which carries signal; the short-window slope above
    # (trend_ratio) is kept but is much weaker.
    df["level_vs_year"] = df.ewm_28 / df.level_364.replace(0, np.nan)
    df["level_ratio_182_364"] = df.level_182 / df.level_364.replace(0, np.nan)
    return df
