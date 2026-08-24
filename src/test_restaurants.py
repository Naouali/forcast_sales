"""Validate the pipeline on REAL per-store, per-day RESTAURANT data.

Data: Recruit Restaurant visitor counts (via autogluon/fev_datasets), 817
Japanese restaurants, daily, 2016-01-01 to 2017-04-22. Free, no login.

This is the test the Rossmann work could not do: a genuine restaurant panel
with per-store history, so the per-store feature family -- store_dow_mean and
friends, 45%+ of the Rossmann model's gain -- is finally exercised on the
target domain.

Two constraints shape the setup:

  * 478 days total. With a 42-day horizon and lag_364, a store needs ~400+
    days to be usable at all, which leaves 308 of 817 restaurants.
  * lag_364 exists for only a thin slice of the data, so the long-lag
    features are much weaker here than in Rossmann (2.5 years). Expect worse
    absolute numbers; what matters is the UPLIFT over the baselines.

The target is visitor COUNT, not revenue. Counts are small (mean ~21/day),
so relative errors are structurally larger than on euro-denominated sales --
another reason to read uplift rather than the absolute WMAPE.
"""

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from config import HORIZON
from train import PARAMS, EARLY_STOP, mae, wmape, wmape_eval

DATA = "../data_rest/restaurant_daily.csv"
MIN_DAYS = 400
MIN_LAG = HORIZON
LAGS = [42, 49, 56, 63, 70, 91, 182]     # 364 dropped: too little history
N_FOLDS = 3


def build():
    df = pd.read_csv(DATA, parse_dates=["Date"])
    keep = df.groupby("store").size()
    df = df[df.store.isin(keep[keep >= MIN_DAYS].index)]
    df = df.sort_values(["store", "Date"]).reset_index(drop=True)

    # Complete the calendar per store so a row-shift is a calendar-day shift.
    # Same fix as README §3.1 -- restaurants close on arbitrary days, which
    # would otherwise make lag_42 reach back further than 42 days.
    span = pd.date_range(df.Date.min(), df.Date.max(), freq="D")
    idx = pd.MultiIndex.from_product([df.store.unique(), span],
                                     names=["store", "Date"])
    meta = df.groupby("store")[["genre", "area"]].first()
    df = (df.set_index(["store", "Date"])[["Sales"]]
            .reindex(idx).reset_index()
            .merge(meta, on="store", how="left"))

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
    base = g.shift(MIN_LAG)
    bs = base.groupby(df.store, sort=False)
    for w in (7, 28, 91):
        df[f"roll_mean_{w}"] = (bs.rolling(w, min_periods=max(2, w // 3))
                                .mean().reset_index(level=0, drop=True))
        df[f"roll_std_{w}"] = (bs.rolling(w, min_periods=max(2, w // 3))
                               .std().reset_index(level=0, drop=True))
    df["ewm_28"] = (bs.apply(lambda s: s.ewm(halflife=28, min_periods=10).mean())
                    .reset_index(level=0, drop=True))
    for k in (42, 49, 56):
        df[f"dow_lag_{k}"] = g.shift(k)
    df["trend"] = df.roll_mean_28 / df.roll_mean_91.replace(0, np.nan)

    df["genre"] = df.genre.astype("category").cat.codes
    df["area"] = df.area.astype("category").cat.codes
    df["store_id"] = df.store.astype("category").cat.codes
    return df


def add_profiles(df, train_mask):
    """Per-store weekday profiles, fit on TRAINING rows only (README §2)."""
    tr = df.loc[train_mask & df.Sales.notna()]
    df = df.merge(tr.groupby(["store", "dow"]).Sales.mean()
                  .rename("store_dow_mean"), on=["store", "dow"], how="left")
    df = df.merge(tr.groupby("store").Sales.mean().rename("store_mean"),
                  on="store", how="left")
    df = df.merge(tr.groupby("store").Sales.median().rename("store_median"),
                  on="store", how="left")
    cut = tr.Date.max() - pd.Timedelta(days=90)
    rec = tr[tr.Date > cut]
    if len(rec):
        df = df.merge(rec.groupby(["store", "dow"]).Sales.mean()
                      .rename("store_dow_recent"), on=["store", "dow"],
                      how="left")
    else:
        df["store_dow_recent"] = df.store_dow_mean
    df["store_dow_recent"] = df.store_dow_recent.fillna(df.store_dow_mean)
    df["dow_index"] = df.store_dow_mean / df.store_mean.replace(0, np.nan)
    return df


BASE_FEATS = (
    ["store_id", "dow", "is_weekend", "day", "month", "day_of_year",
     "yr_sin", "yr_cos", "genre", "area", "trend", "ewm_28"]
    + [f"lag_{l}" for l in LAGS]
    + [f"roll_mean_{w}" for w in (7, 28, 91)]
    + [f"roll_std_{w}" for w in (7, 28, 91)]
    + [f"dow_lag_{k}" for k in (42, 49, 56)]
)
PROFILE_FEATS = ["store_dow_mean", "store_mean", "store_median",
                 "store_dow_recent", "dow_index"]
CATS = ["store_id", "dow", "month", "genre", "area"]


def main():
    df = build()
    open_rows = df[df.Sales.notna()]
    print(f"Restaurants: {df.store.nunique()} stores | {len(open_rows):,} "
          f"store-days | {df.Date.min().date()} .. {df.Date.max().date()}")
    print(f"  mean {open_rows.Sales.mean():.1f} visitors/day\n")

    max_date = df.Date.max()
    for label, feats in [("base (no store profiles)", BASE_FEATS),
                         ("WITH store profiles", BASE_FEATS + PROFILE_FEATS)]:
        res = []
        for f in range(N_FOLDS):
            te_end = max_date - pd.Timedelta(days=HORIZON * f)
            te_st = te_end - pd.Timedelta(days=HORIZON - 1)
            trm = (df.Date < te_st) & df.Sales.notna()
            tem = (df.Date >= te_st) & (df.Date <= te_end) & df.Sales.notna()
            fold = add_profiles(df.copy(), trm)
            tr, te = fold.loc[trm.values], fold.loc[tem.values]
            if len(te) == 0:
                continue

            vs = te_st - pd.Timedelta(days=HORIZON)
            inner, val = tr[tr.Date < vs], tr[tr.Date >= vs]
            cats = [c for c in CATS if c in feats]
            p = dict(PARAMS, num_leaves=64, min_data_in_leaf=20)
            d = lgb.Dataset(inner[feats], inner.Sales.values,
                            categorical_feature=cats, free_raw_data=False)
            v = lgb.Dataset(val[feats], val.Sales.values,
                            categorical_feature=cats, reference=d,
                            free_raw_data=False)
            m = lgb.train(p, d, num_boost_round=2000, valid_sets=[v],
                          feval=wmape_eval,
                          callbacks=[lgb.early_stopping(EARLY_STOP,
                                                        verbose=False)])
            d2 = lgb.Dataset(tr[feats], tr.Sales.values,
                             categorical_feature=cats, free_raw_data=False)
            m2 = lgb.train(p, d2, num_boost_round=max(m.best_iteration, 50))
            pred = np.clip(m2.predict(te[feats]), 0, None)

            sn = te.lag_182.fillna(tr.Sales.mean()).values
            prof = (te.store_dow_mean.fillna(tr.Sales.mean()).values
                    if "store_dow_mean" in te else np.repeat(tr.Sales.mean(),
                                                             len(te)))
            res.append((wmape(te.Sales.values, pred),
                        wmape(te.Sales.values, sn),
                        wmape(te.Sales.values, prof),
                        mae(te.Sales.values, pred), len(te)))

        if not res:
            continue
        w, sn, pr, ma, n = (np.mean([r[i] for r in res]) for i in range(5))
        print(f"{label:<26} WMAPE {w:6.2f}%  MAE {ma:5.2f}  "
              f"(folds {[round(r[0], 2) for r in res]})")
        if "WITH" in label:
            print(f"{'':26} seasonal-naive(182d) {sn:6.2f}%  "
                  f"store-weekday-mean {pr:6.2f}%")
            print(f"{'':26} -> {(1 - w / sn) * 100:+.1f}% vs seasonal naive, "
                  f"{(1 - w / pr) * 100:+.1f}% vs weekday mean")


if __name__ == "__main__":
    main()
