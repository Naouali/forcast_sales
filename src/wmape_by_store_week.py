"""Per-store, per-week WMAPE from the backtest predictions.

This is the operational view: which stores are hard, which weeks were hard,
and which store-weeks need attention. Aggregate WMAPE hides all of that.

Two grouping levels are produced, because they answer different questions:

  per store        who is chronically hard to forecast?
  per store-week   where did a specific store go wrong, and when?

A caution on reading per-store-week cells: at ~26 open days per store-month,
one store-week is only ~6 observations. Single cells are noisy -- judge a
store on its overall figure and use the weekly view to locate WHEN a problem
happened, not to rank stores.

Writes:
  output/wmape_per_store.csv        one row per store
  output/wmape_per_store_week.csv   one row per store x ISO week
  output/wmape_per_week.csv         chain-level weekly summary
"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from config import OUTPUT


def _agg(df, keys):
    """WMAPE and supporting stats per group, vectorised."""
    d = df.copy()
    d["abs_err"] = (d.Sales - d.pred).abs()
    g = d.groupby(keys)
    out = pd.DataFrame({
        "wmape": g.abs_err.sum() / g.Sales.sum() * 100,
        "mae": g.abs_err.mean(),
        "bias_pct": (g.pred.sum() - g.Sales.sum()) / g.Sales.sum() * 100,
        "actual": g.Sales.sum(),
        "forecast": g.pred.sum(),
        "n_days": g.size(),
    })
    return out.round(2)


def main():
    path = OUTPUT / "predictions.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found -- run train.py first")

    p = pd.read_csv(path, parse_dates=["Date"], dtype={"fold": str})
    # Consecutive folds only: the autumn/December origins sit in a different
    # season and would blur a per-week comparison.
    p = p[p.fold.str.isdigit()].copy()

    iso = p.Date.dt.isocalendar()
    p["year_week"] = (iso.year.astype(str) + "-W"
                      + iso.week.astype(str).str.zfill(2))
    p["week_start"] = p.Date - pd.to_timedelta(p.Date.dt.dayofweek, unit="D")

    # ---- per store ---------------------------------------------------------
    per_store = _agg(p, "Store").sort_values("wmape", ascending=False)
    per_store.to_csv(OUTPUT / "wmape_per_store.csv")

    # ---- per store x week --------------------------------------------------
    sw = _agg(p, ["Store", "year_week"]).reset_index()
    sw = sw.sort_values(["Store", "year_week"])
    sw.to_csv(OUTPUT / "wmape_per_store_week.csv", index=False)

    # ---- chain-level per week ---------------------------------------------
    per_week = _agg(p, "year_week")
    # Chain-level weekly: sum stores first, so per-store errors can cancel --
    # this is the purchasing view rather than the staffing view.
    daily = p.groupby(["year_week", "Date"]).agg(
        Sales=("Sales", "sum"), pred=("pred", "sum")).reset_index()
    ch = _agg(daily, "year_week")[["wmape", "bias_pct"]]
    ch.columns = ["chain_wmape", "chain_bias_pct"]
    per_week = per_week.join(ch)
    per_week.to_csv(OUTPUT / "wmape_per_week.csv")

    # ---- report -----------------------------------------------------------
    overall = (p.Sales - p.pred).abs().sum() / p.Sales.sum() * 100
    print(f"{len(p):,} predictions | {p.Store.nunique()} stores | "
          f"{p.year_week.nunique()} weeks | overall WMAPE {overall:.2f}%\n")

    print("=" * 68)
    print("PER WEEK (chain)")
    print("=" * 68)
    print(per_week[["wmape", "chain_wmape", "bias_pct", "n_days"]]
          .to_string())

    print("\n" + "=" * 68)
    print("PER STORE -- worst 15")
    print("=" * 68)
    print(per_store.head(15)[["wmape", "mae", "bias_pct", "n_days"]]
          .to_string())

    print("\nPER STORE -- best 10")
    print(per_store.tail(10)[["wmape", "mae", "bias_pct", "n_days"]]
          .to_string())

    print("\n" + "=" * 68)
    print("DISTRIBUTION of per-store WMAPE")
    print("=" * 68)
    q = per_store.wmape.quantile([.05, .25, .5, .75, .95]).round(2)
    for k, v in q.items():
        print(f"  p{int(k * 100):>2}: {v:>6.2f}%")
    print(f"  worst store: {per_store.wmape.max():.2f}% "
          f"(Store {per_store.wmape.idxmax()})")
    print(f"  best  store: {per_store.wmape.min():.2f}% "
          f"(Store {per_store.wmape.idxmin()})")

    # Which store-weeks are genuinely bad, with enough days to trust?
    bad = sw[(sw.n_days >= 5) & (sw.wmape > 25)]
    print(f"\nstore-weeks over 25% WMAPE (>=5 open days): {len(bad):,} "
          f"of {len(sw):,} ({len(bad) / len(sw) * 100:.1f}%)")
    if len(bad):
        print("\nworst 10 store-weeks:")
        print(bad.nlargest(10, "wmape")[
            ["Store", "year_week", "wmape", "actual", "forecast", "n_days"]
        ].to_string(index=False))

    print(f"\nWritten: wmape_per_store.csv, wmape_per_store_week.csv, "
          f"wmape_per_week.csv")


if __name__ == "__main__":
    main()
