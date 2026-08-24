"""Simulated store openings: chop history and measure the real cost.

The cold-start strategy in README section 12 was designed from measured
ingredients (level vs shape predictability, ramp-up correlations) but never
backtested end to end, because Rossmann has zero store openings and the
restaurant panel has no explicit opening dates.

This closes that gap. Take restaurants with full history, TRUNCATE each one
to N days of visible history, and forecast the same 42-day window as if the
restaurant had just opened N days ago. Everything before the cutoff is hidden
from both training and profile fitting, so the model sees exactly what it
would see for a genuinely new store.

Sweeping N shows the actual accuracy curve of a new restaurant over its first
months, and lets the phased blend (peer shape -> own history) be measured
rather than assumed.

Run:  python3 test_coldstart.py
"""

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from config import HORIZON
from evaluation import EARLY_STOP, PARAMS, wmape, wmape_eval

DATA = "../data_rest/restaurant_daily.csv"
MIN_DAYS = 400            # restaurants long enough to chop and still test
N_NEW = 60                # how many to treat as "new"
AGES = [0, 7, 14, 28, 42, 91, 182]   # visible history at forecast time
SEED = 42
LAGS = [42, 49, 56, 63, 70, 91, 182]


def load():
    df = pd.read_csv(DATA, parse_dates=["Date"])
    keep = df.groupby("store").size()
    df = df[df.store.isin(keep[keep >= MIN_DAYS].index)]
    return df.sort_values(["store", "Date"]).reset_index(drop=True)


def add_feats(df):
    """Calendar + lag features. Lags are per store, all >= HORIZON."""
    d = df.Date
    df["dow"] = d.dt.dayofweek
    df["is_weekend"] = (df.dow >= 5).astype(int)
    df["day"] = d.dt.day
    df["month"] = d.dt.month
    df["day_of_year"] = d.dt.dayofyear
    ang = 2 * np.pi * df.day_of_year / 365.25
    df["yr_sin"], df["yr_cos"] = np.sin(ang), np.cos(ang)

    g = df.groupby("store", sort=False).Sales
    for l in LAGS:
        df[f"lag_{l}"] = g.shift(l)
    base = g.shift(HORIZON)
    bs = base.groupby(df.store, sort=False)
    for w in (7, 28, 91):
        df[f"roll_mean_{w}"] = (bs.rolling(w, min_periods=2).mean()
                                .reset_index(level=0, drop=True))
    for k in (42, 49, 56):
        df[f"dow_lag_{k}"] = g.shift(k)
    return df


BASE_FEATS = (["dow", "is_weekend", "day", "month", "day_of_year",
               "yr_sin", "yr_cos", "genre_c", "area_c"]
              + [f"lag_{l}" for l in LAGS]
              + [f"roll_mean_{w}" for w in (7, 28, 91)]
              + [f"dow_lag_{k}" for k in (42, 49, 56)])
PROFILE = ["own_dow_mean", "own_mean", "peer_dow_index", "peer_mean",
           "blend_level", "store_age", "is_ramping"]


def build_profiles(df, mature_hist, new_hist, age):
    """Own-history profiles where available, peer shape otherwise.

    This is README section 12 made concrete:
      * LEVEL cannot be borrowed (34% CV across stores, R^2 0.118 from
        attributes), so it comes from the store's own history as soon as any
        exists -- 7 days already correlates 0.935 with the future level.
      * SHAPE can be borrowed (8% CV), so the weekday profile comes from the
        peer group until the store has enough of its own.
    """
    hist = pd.concat([mature_hist, new_hist], ignore_index=True)

    # Peer shape: weekday index computed on MATURE stores only, so a new
    # store's own thin history cannot distort the peer baseline.
    peer_dow = mature_hist.groupby("dow").Sales.mean()
    peer_mean = mature_hist.Sales.mean()
    peer_idx = (peer_dow / peer_mean).rename("peer_dow_index")

    own_dow = hist.groupby(["store", "dow"]).Sales.mean().rename("own_dow_mean")
    own_mean = hist.groupby("store").Sales.mean().rename("own_mean")
    n_obs = hist.groupby("store").size().rename("n_obs")

    df = (df.merge(own_dow, on=["store", "dow"], how="left")
            .merge(own_mean, on="store", how="left")
            .merge(n_obs, on="store", how="left")
            .merge(peer_idx, on="dow", how="left"))
    df["peer_mean"] = peer_mean
    df["n_obs"] = df.n_obs.fillna(0)

    # Phased blend: own level takes over as history accumulates, reaching
    # full weight at 28 days (README section 12, phase 2).
    w = (df.n_obs / 28).clip(0, 1)
    df["blend_level"] = (w * df.own_mean.fillna(peer_mean)
                         + (1 - w) * peer_mean)
    # With no own weekday profile yet, synthesise one from the peer shape.
    df["own_dow_mean"] = df.own_dow_mean.fillna(
        df.blend_level * df.peer_dow_index)
    df["own_mean"] = df.own_mean.fillna(df.blend_level)

    df["store_age"] = df.n_obs
    df["is_ramping"] = (df.n_obs < 28).astype(int)
    return df


def main():
    rng = np.random.RandomState(SEED)
    df = add_feats(load())
    stores = sorted(df.store.unique())
    new_stores = set(rng.choice(stores, size=N_NEW, replace=False))
    mature = [s for s in stores if s not in new_stores]

    max_date = df.Date.max()
    test_end = max_date
    test_start = test_end - pd.Timedelta(days=HORIZON - 1)
    print(f"{len(stores)} restaurants | {len(new_stores)} treated as NEW")
    print(f"forecast window {test_start.date()} .. {test_end.date()}\n")
    print(f"{'visible history':>16} {'WMAPE new':>10} {'WMAPE mature':>13} "
          f"{'peer-shape baseline':>20} {'n':>7}")
    print("-" * 72)

    rows = []
    for age in AGES:
        # A new store's visible history is the `age` days immediately before
        # the forecast window. Everything earlier is hidden entirely.
        cutoff = test_start - pd.Timedelta(days=age)
        visible_new = df[(df.store.isin(new_stores)) &
                         (df.Date >= cutoff) & (df.Date < test_start)]
        mature_hist = df[(df.store.isin(mature)) & (df.Date < test_start)]

        train = pd.concat([mature_hist, visible_new], ignore_index=True)
        train = train[train.Sales.notna()]
        test = df[(df.Date >= test_start) & (df.Date <= test_end) &
                  df.Sales.notna()]

        tr = build_profiles(train.copy(), mature_hist, visible_new, age)
        te = build_profiles(test.copy(), mature_hist, visible_new, age)

        # A new store has no usable lags; drop them so the model must lean on
        # profiles, which is the realistic cold-start situation.
        feats = [f for f in BASE_FEATS if not f.startswith(("lag_", "roll_",
                                                            "dow_lag_"))]
        feats = feats + PROFILE
        for c in ("genre_c", "area_c"):
            if c not in tr:
                src = "genre" if "genre" in c else "area"
                cats = pd.Categorical(df[src]).categories
                tr[c] = pd.Categorical(tr[src], categories=cats).codes
                te[c] = pd.Categorical(te[src], categories=cats).codes

        vs = test_start - pd.Timedelta(days=HORIZON)
        inner, val = tr[tr.Date < vs], tr[tr.Date >= vs]
        if len(val) < 50:
            inner, val = tr, tr
        p = dict(PARAMS, num_leaves=31, min_data_in_leaf=20)
        d = lgb.Dataset(inner[feats], inner.Sales.values, free_raw_data=False)
        v = lgb.Dataset(val[feats], val.Sales.values, reference=d,
                        free_raw_data=False)
        m = lgb.train(p, d, num_boost_round=1500, valid_sets=[v],
                      feval=wmape_eval,
                      callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        d2 = lgb.Dataset(tr[feats], tr.Sales.values, free_raw_data=False)
        m2 = lgb.train(p, d2, num_boost_round=max(m.best_iteration, 50))

        te = te.assign(pred=np.clip(m2.predict(te[feats]), 0, None))
        new_te = te[te.store.isin(new_stores)]
        mat_te = te[~te.store.isin(new_stores)]

        # Baseline: pure peer shape x blended level, no model at all.
        peer_only = (new_te.blend_level * new_te.peer_dow_index).values

        w_new = wmape(new_te.Sales.values, new_te.pred.values)
        w_mat = wmape(mat_te.Sales.values, mat_te.pred.values)
        w_peer = wmape(new_te.Sales.values, peer_only)
        rows.append(dict(age=age, new=w_new, mature=w_mat, peer=w_peer,
                         n=len(new_te)))
        print(f"{age:>13}d {w_new:>9.2f}% {w_mat:>12.2f}% "
              f"{w_peer:>19.2f}% {len(new_te):>7,}")

    r = pd.DataFrame(rows)
    print("\nCost of being new (vs a mature store forecast):")
    for _, x in r.iterrows():
        print(f"  {int(x.age):>3}d history: {x.new - x.mature:+6.2f}pp"
              f"   |  model beats peer-shape by {x.peer - x.new:+6.2f}pp")


if __name__ == "__main__":
    main()
