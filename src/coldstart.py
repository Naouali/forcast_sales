"""Cold-start logic for restaurants with little or no history.

WHAT WAS TESTED, AND WHAT ACTUALLY WORKS
----------------------------------------
The obvious ideas -- cluster the restaurants, or model the level from
attributes -- were measured out-of-fold on 308 restaurants (predicting a
restaurant never seen in training). All of them LOSE to the global mean:

    predictor          R2      level WMAPE
    global mean       0.000        42.5%      <- the bar
    genre            +0.029        41.7%      <- only real signal, tiny
    prefecture       -0.056        43.4%
    ward             -0.333        47.6%
    area             -0.498        49.8%
    genre + area     -0.417        47.0%
    GBM on genre + lat/lon + peer density
                     -0.273        46.4%

Negative R2 means actively worse than guessing the mean. The in-sample
figures looked good (genre+area gave R2 0.571) purely because 176 groups
across 308 restaurants is memorisation, not prediction. Local peer density
correlates -0.012 with level: essentially zero.

The same holds for SHAPE, though less severely: the global weekday profile
scores 15.9% error and the best grouping (genre) only 15.5%.

CONCLUSION: clustering does not help. A restaurant's LEVEL is not a function
of its observable attributes -- it is a function of the specific site, the
operator, and the food, none of which are in the data. This matches the
Rossmann result (R2 0.118 from StoreType x Assortment x competition) and the
finding that store clustering added exactly +0.001pp on mature stores.

WHAT THE STRATEGY IS INSTEAD
----------------------------
1. Do not pretend to predict the level at day 0. Take it from OUTSIDE the
   model -- a comparable site, a survey, the business plan -- and mark it as
   an assumption with wide intervals.
2. Use the global (or genre) weekday SHAPE, which is borrowable.
3. Switch to the restaurant's own level as fast as possible. Measured on
   simulated openings, 7 days of own history cuts WMAPE from 65.3% to 44.5%,
   and by 28 days the penalty is only +2.8pp over a mature store.

That switching schedule is the actual product of this module.
"""

import numpy as np
import pandas as pd

# Measured on simulated openings (test_coldstart.py): the penalty for being
# new collapses over the first four weeks and is near-flat afterwards.
#   0d +28.97pp | 7d +8.25pp | 14d +5.14pp | 28d +2.81pp | 42d +2.57pp
BLEND_FULL_WEIGHT_DAYS = 28
RAMP_DAYS = 28


def peer_shape(hist, by=None):
    """Weekday shape (index around 1.0) from mature restaurants.

    `by` may be a column such as "genre". Grouping barely beats the global
    shape (15.5% vs 15.9% error out-of-fold), so the default is global --
    fewer moving parts for no measurable loss.
    """
    h = hist[hist.Sales.notna()]
    if by and by in h.columns:
        lvl = h.groupby(by).Sales.transform("mean")
        shp = (h.assign(rel=h.Sales / lvl)
                 .groupby([by, "dow"]).rel.mean().rename("shape"))
        return shp.reset_index()
    lvl = h.Sales.mean()
    shp = (h.assign(rel=h.Sales / lvl).groupby("dow").rel.mean()
             .rename("shape").reset_index())
    return shp


def blend_weight(n_days):
    """How much to trust the restaurant's own history.

    Linear to full weight at 28 days. Chosen from the measured curve: the
    own-level correlation with the future is already 0.935 at 7 days and
    0.957 at 28, so waiting longer buys almost nothing.
    """
    return float(np.clip(n_days / BLEND_FULL_WEIGHT_DAYS, 0.0, 1.0))


def estimate_level(own_hist, assumed_level, peer_level=None):
    """Blend the restaurant's own observed level with the day-0 assumption.

    `assumed_level` is REQUIRED and is not a prediction -- it is the planning
    figure supplied from outside the model (comparable site, survey, business
    plan). Attribute-based estimates were measured to be worse than a global
    mean, so the model does not pretend to supply this.
    """
    obs = own_hist.Sales.dropna() if own_hist is not None else pd.Series(dtype=float)
    n = len(obs)
    if n == 0:
        return float(assumed_level), 0.0, n
    w = blend_weight(n)
    fallback = assumed_level if peer_level is None else peer_level
    return float(w * obs.mean() + (1 - w) * fallback), w, n


def forecast_new_store(dates, own_hist, assumed_level, hist_all=None,
                       genre=None, interval=True):
    """Forecast a new restaurant: blended level x borrowed weekday shape.

    Returns a frame with `forecast` and, when `interval`, `lo_80`/`hi_80`.
    Intervals widen as own history shrinks, because a day-0 forecast rests
    entirely on the supplied assumption.
    """
    out = pd.DataFrame({"Date": pd.to_datetime(pd.Series(dates))})
    out["dow"] = out.Date.dt.dayofweek

    if hist_all is not None and len(hist_all):
        shp = peer_shape(hist_all, by="genre" if genre else None)
        if genre and "genre" in shp.columns:
            shp = shp[shp.genre == genre][["dow", "shape"]]
        out = out.merge(shp[["dow", "shape"]], on="dow", how="left")
    else:
        out["shape"] = 1.0
    out["shape"] = out["shape"].fillna(1.0)

    level, w, n_obs = estimate_level(own_hist, assumed_level)
    out["forecast"] = (level * out["shape"]).round(2)
    out["n_days_history"] = n_obs
    out["own_weight"] = round(w, 3)

    if interval:
        # Measured WMAPE by history length; used as the interval half-width
        # so the stated uncertainty matches observed accuracy.
        err = np.interp(n_obs, [0, 7, 14, 28, 42, 182],
                        [0.65, 0.45, 0.41, 0.39, 0.39, 0.38])
        out["lo_80"] = (out.forecast * (1 - err)).clip(lower=0).round(2)
        out["hi_80"] = (out.forecast * (1 + err)).round(2)
    return out


def store_age_features(df, store_col="store", date_col="Date"):
    """`store_age_days` and `is_ramping`, so the model knows a store is new.

    Opening weeks are atypical -- launch interest, then settling -- and
    without these the model reads the ramp as the steady state.
    """
    first = df.groupby(store_col)[date_col].transform("min")
    df["store_age_days"] = (df[date_col] - first).dt.days
    df["is_ramping"] = (df.store_age_days < RAMP_DAYS).astype(int)
    return df
