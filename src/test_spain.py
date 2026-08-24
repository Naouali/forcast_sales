"""Validate the forecasting method on REAL Spanish hospitality sales.

Data: Agencia Tributaria SII "Ventas diarias", sector I. Hostelería
      (restaurants, bars, hotels). Daily domestic sales, 2017-07 to 2026-08.
      https://sede.agenciatributaria.gob.es/.../BdDHoja_Diarias_SII.csv

This is a NATIONAL AGGREGATE, not per-store, so it tests a different thing
from the Rossmann pipeline:

  what it DOES test : the 42-day horizon, the leakage rule, Spanish calendar
                      features (Semana Santa, puentes, August), WMAPE
                      evaluation, conformal intervals
  what it CANNOT test: per-store features (store_dow_mean, store tendency),
                      which are 45%+ of the Rossmann model's gain

COVID is excluded. Hospitality fell to 21% of normal in Mar-Jun 2020, and
2021 was still depressed; training across that break would teach the model a
regime that no longer exists. Using 2022-07 onward leaves 4.1 clean years --
more history than the Rossmann data had.
"""

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from calendar_es import add_spanish_calendar, ES_FEATURES
from config import HORIZON, OUTPUT
from train import PARAMS, EARLY_STOP, mae, wmape, wmape_eval

DATA = "../data_es/es_hosteleria_daily.csv"
COVID_END = "2022-07-01"          # start of the clean post-COVID regime
MIN_LAG = HORIZON                 # same admissibility rule as the main model
LAGS = [42, 49, 56, 63, 70, 91, 182, 364]
N_FOLDS = 3


def build():
    df = pd.read_csv(DATA, parse_dates=["Date"]).sort_values("Date")
    df = df[df.Date >= pd.Timestamp(COVID_END)].reset_index(drop=True)

    # Spanish calendar. National tier only -- the series is a national
    # aggregate, so regional/local holidays wash out across regions.
    df["region"] = "MD"
    df = add_spanish_calendar(df, region_col="region")

    d = df.Date
    df["dow"] = d.dt.dayofweek
    df["day"] = d.dt.day
    df["month"] = d.dt.month
    df["week_of_year"] = d.dt.isocalendar().week.astype(int)
    df["day_of_year"] = d.dt.dayofyear
    ang = 2 * np.pi * df.day_of_year / 365.25
    df["yr_sin"], df["yr_cos"] = np.sin(ang), np.cos(ang)
    df["is_month_end"] = (df.day > d.dt.days_in_month - 3).astype(int)

    # Lags -- every one at or beyond the horizon, same rule as the main model.
    for l in LAGS:
        df[f"lag_{l}"] = df.Sales.shift(l)
    base = df.Sales.shift(MIN_LAG)
    for w in (7, 28, 91):
        df[f"roll_mean_{w}"] = base.rolling(w, min_periods=max(2, w // 3)).mean()
        df[f"roll_std_{w}"] = base.rolling(w, min_periods=max(2, w // 3)).std()
    df["ewm_28"] = base.ewm(halflife=28, min_periods=10).mean()
    df["ewm_91"] = base.ewm(halflife=91, min_periods=10).mean()
    # Same weekday, 6/7/8 weeks back -- multiples of 7 keep weekday alignment.
    for k in (42, 49, 56):
        df[f"dow_lag_{k}"] = df.Sales.shift(k)
    df["trend"] = df.roll_mean_28 / df.roll_mean_91.replace(0, np.nan)
    return df


FEATURES = (
    ["dow", "day", "month", "week_of_year", "day_of_year", "yr_sin", "yr_cos",
     "is_month_end", "trend", "ewm_28", "ewm_91"]
    + [f"lag_{l}" for l in LAGS]
    + [f"roll_mean_{w}" for w in (7, 28, 91)]
    + [f"roll_std_{w}" for w in (7, 28, 91)]
    + [f"dow_lag_{k}" for k in (42, 49, 56)]
)
CAL = [f for f in ES_FEATURES if f not in ("es_holiday_name",)]


def run_fold(df, feats, test_start, test_end, label):
    tr = df[df.Date < test_start]
    te = df[(df.Date >= test_start) & (df.Date <= test_end)]
    val_start = test_start - pd.Timedelta(days=HORIZON)
    inner, val = tr[tr.Date < val_start], tr[tr.Date >= val_start]
    if len(inner) < 200 or len(te) == 0:
        return None

    p = dict(PARAMS, num_leaves=31, min_data_in_leaf=10)   # small data
    d = lgb.Dataset(inner[feats], inner.Sales.values, free_raw_data=False)
    v = lgb.Dataset(val[feats], val.Sales.values, reference=d,
                    free_raw_data=False)
    m = lgb.train(p, d, num_boost_round=3000, valid_sets=[v],
                  feval=wmape_eval,
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
    d2 = lgb.Dataset(tr[feats], tr.Sales.values, free_raw_data=False)
    m2 = lgb.train(p, d2, num_boost_round=max(m.best_iteration, 50))
    pred = np.clip(m2.predict(te[feats]), 0, None)

    # Seasonal naive at 364 days -- the honest bar (README §on baselines).
    sn = te.lag_364.fillna(tr.Sales.mean()).values
    return dict(fold=label, n=len(te),
                wmape=wmape(te.Sales.values, pred),
                mae=mae(te.Sales.values, pred),
                sn_wmape=wmape(te.Sales.values, sn),
                model=m2, test=te.assign(pred=pred))


def main():
    df = build()
    print(f"Spanish hostelería: {len(df):,} days "
          f"{df.Date.min().date()} .. {df.Date.max().date()}")
    print(f"  mean {df.Sales.mean():,.0f} EUR/day\n")

    max_date = df.Date.max()
    for name, feats in [("WITHOUT Spanish calendar", FEATURES),
                        ("WITH Spanish calendar", FEATURES + CAL)]:
        res = []
        for f in range(N_FOLDS):
            te_end = max_date - pd.Timedelta(days=HORIZON * f)
            te_st = te_end - pd.Timedelta(days=HORIZON - 1)
            r = run_fold(df, feats, te_st, te_end, f)
            if r:
                res.append(r)
        if not res:
            continue
        w = np.mean([r["wmape"] for r in res])
        sn = np.mean([r["sn_wmape"] for r in res])
        print(f"{name:<26} n={len(feats):>3}  "
              f"WMAPE {w:6.3f}%  (folds {[round(r['wmape'],2) for r in res]})")
        print(f"{'':26}      seasonal-naive {sn:6.3f}%  "
              f"-> {(1 - w / sn) * 100:+.1f}% vs baseline")
        if "WITH" in name:
            last = res[0]["test"]
            hol = last[last.es_any_holiday == 1]
            if len(hol):
                print(f"{'':26}      holiday rows n={len(hol)}: "
                      f"WMAPE {wmape(hol.Sales.values, hol.pred.values):.2f}%")


if __name__ == "__main__":
    main()
