"""Weekly and monthly WMAPE breakdowns of the backtest.

A single aggregate WMAPE hides *when* the model degrades. Two distinct
questions get confused under the label "weekly/monthly WMAPE", so both are
reported:

  1. CALENDAR period  -- how did the model do in a given ISO week / month?
     Answers "was July bad?". Groups predictions by their own date.

  2. HORIZON period   -- how does error grow with lead time? Week 1 of the
     42-day horizon is 1-7 days out, week 6 is 36-42 days out.
     Answers "how far ahead can we trust this?", which is the operationally
     important one for a 42-day forecast.

Both are computed at store level and at chain-daily-total level, because a
staffing decision is made per store while a purchasing decision is made on the
chain total, and the two error profiles differ.

Reads output/predictions.csv written by train.py.
"""

import json

import numpy as np
import pandas as pd

from config import HORIZON, OUTPUT
from train import wmape


def _wmape_frame(df, keys, label):
    """WMAPE plus supporting stats for each group in `keys`.

    Built from vectorised aggregations rather than a groupby-apply so it
    behaves identically across pandas versions.
    """
    d = df[[keys, "Sales", "pred"]].copy()
    d["abs_err"] = (d.Sales - d.pred).abs()
    g = d.groupby(keys)
    out = pd.DataFrame({
        "wmape": g.abs_err.sum() / g.Sales.sum() * 100,
        "mae": g.abs_err.mean(),
        "bias_pct": (g.pred.sum() - g.Sales.sum()) / g.Sales.sum() * 100,
        "n": g.size(),
        "volume": g.Sales.sum(),
    }).round(3)
    out.index.name = label
    return out


def main():
    path = OUTPUT / "predictions.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found -- run train.py first")

    # fold holds ints plus the string autumn origin, hence dtype=str.
    p = pd.read_csv(path, parse_dates=["Date"], dtype={"fold": str})
    # Keep the consecutive folds only; the autumn diagnostic origin sits in a
    # different season and would blur a calendar-period breakdown.
    p = p[p.fold.astype(str).str.isdigit()].copy()
    print(f"{len(p):,} predictions | {p.Date.min().date()} .. {p.Date.max().date()}")

    # Lead time: days from each fold's forecast origin. Fold f covers
    # [start_f, start_f + 41], so day 1 is the first day of that window.
    p["fold"] = p.fold.astype(int)
    origin = p.groupby("fold").Date.transform("min")
    p["lead_day"] = (p.Date - origin).dt.days + 1
    p["lead_week"] = np.ceil(p.lead_day / 7).astype(int)

    p["iso_year"] = p.Date.dt.isocalendar().year.astype(int)
    p["iso_week"] = p.Date.dt.isocalendar().week.astype(int)
    p["cal_week"] = (p.iso_year.astype(str) + "-W"
                     + p.iso_week.astype(str).str.zfill(2))
    p["cal_month"] = p.Date.dt.to_period("M").astype(str)

    # Chain-level daily totals: the operator's view.
    daily = (p.groupby("Date")
             .agg(Sales=("Sales", "sum"), pred=("pred", "sum"))
             .reset_index())
    daily["cal_week"] = (daily.Date.dt.isocalendar().year.astype(str) + "-W"
                         + daily.Date.dt.isocalendar().week.astype(str).str.zfill(2))
    daily["cal_month"] = daily.Date.dt.to_period("M").astype(str)

    report = {}

    # ---- Horizon breakdown: does error grow with lead time? ---------------
    print("\n" + "=" * 70)
    print(f"HORIZON WEEK  (how far ahead -- the {HORIZON}-day lead time profile)")
    print("=" * 70)
    hw = _wmape_frame(p, "lead_week", "horizon_week")
    hw["days_ahead"] = [f"{(w - 1) * 7 + 1}-{min(w * 7, HORIZON)}"
                        for w in hw.index]
    print(hw[["days_ahead", "wmape", "mae", "bias_pct", "n"]].to_string())

    slope = np.polyfit(hw.index.values, hw.wmape.values, 1)[0]
    print(f"\n  raw trend: {slope:+.3f} pp WMAPE per week of lead time")
    report["horizon_week"] = hw.reset_index().to_dict("records")
    report["horizon_slope_pp_per_week"] = round(float(slope), 4)

    # The raw slope is confounded: horizon weeks are 7-day blocks measured
    # from each fold's origin, so they do NOT contain comparable calendars.
    # Promo runs on its own cycle and holidays land where they land, which
    # makes one horizon week structurally harder than another for reasons
    # that have nothing to do with lead time. Show the confound, then control
    # for it by comparing the SAME horizon week across folds.
    comp = p.groupby("lead_week").agg(
        promo_rate=("Promo", "mean"),
        school_rate=("SchoolHoliday", "mean"),
    ).round(3)
    print("\n  composition per horizon week (the confound):")
    print(comp.to_string())

    per_fold = (p.assign(ae=(p.Sales - p.pred).abs())
                .groupby(["lead_week", "fold"])
                .apply(lambda x: x.ae.sum() / x.Sales.sum() * 100)
                .unstack().round(2))
    print("\n  WMAPE by horizon week x fold (same lead time, different calendar):")
    print(per_fold.to_string())

    # Isolate the calendar effect. State holidays are the single biggest
    # distortion: a holiday landing in one fold's week 1 makes that lead time
    # look structurally bad. Recompute the slope with holiday weeks removed.
    if "is_state_holiday" in p.columns:
        hol_dates = p.loc[p.is_state_holiday == 1, "Date"].unique()
        # Drop the whole surrounding week -- holiday distortion spills into
        # the days either side (pull-forward and pay-back).
        bad = set()
        for d in pd.to_datetime(hol_dates):
            bad.update(pd.date_range(d - pd.Timedelta(days=3),
                                     d + pd.Timedelta(days=3)))
        clean = p[~p.Date.isin(bad)]
    else:
        clean = p

    if len(clean) and clean.lead_week.nunique() >= 4:
        cw = (clean.assign(ae=(clean.Sales - clean.pred).abs())
              .groupby("lead_week")
              .apply(lambda x: x.ae.sum() / x.Sales.sum() * 100).round(3))
        cslope = float(np.polyfit(cw.index.values, cw.values, 1)[0])
        print("\n  WMAPE per horizon week, holiday weeks removed:")
        print(cw.to_string())
        print(f"  slope excluding holiday weeks: {cslope:+.3f} pp per week "
              f"(raw was {slope:+.3f})")
        if abs(cslope) < 0.15:
            print("  -> error is essentially FLAT across the 42-day horizon.")
            print("     The raw downward slope is a CALENDAR ARTIFACT: horizon")
            print("     weeks contain different promo/holiday mixes (see above),")
            print("     not evidence that distant forecasts are more accurate.")
        report["horizon_slope_excl_holidays"] = round(cslope, 4)
        report["horizon_wmape_excl_holidays"] = {
            int(k): float(v) for k, v in cw.items()
        }

    # ---- Calendar breakdowns ---------------------------------------------
    for key, title in [("cal_week", "CALENDAR WEEK"), ("cal_month", "CALENDAR MONTH")]:
        print("\n" + "=" * 70)
        print(f"{title}  (store level)")
        print("=" * 70)
        st = _wmape_frame(p, key, key)
        dl = _wmape_frame(daily, key, key)[["wmape", "bias_pct"]]
        dl.columns = ["chain_wmape", "chain_bias_pct"]
        joined = st.join(dl)
        # Mark periods containing a state holiday -- these dominate the worst
        # weeks and explain most of the spread.
        if "is_state_holiday" in p.columns:  # absent in older predictions.csv
            joined["hol_rate"] = p.groupby(key).is_state_holiday.mean().round(3)
        joined["promo_rate"] = p.groupby(key).Promo.mean().round(3)
        print(joined.to_string())

        worst = joined.wmape.idxmax()
        best = joined.wmape.idxmin()
        print(f"\n  worst {key}: {worst} ({joined.wmape.max():.2f}%)"
              f"  |  best: {best} ({joined.wmape.min():.2f}%)"
              f"  |  spread {joined.wmape.max() - joined.wmape.min():.2f}pp")
        report[key] = joined.reset_index().to_dict("records")

    # ---- Headline reconciliation -----------------------------------------
    overall_store = wmape(p.Sales.values, p.pred.values)
    overall_chain = wmape(daily.Sales.values, daily.pred.values)
    print("\n" + "=" * 70)
    print(f"overall store-level WMAPE : {overall_store:.3f}%")
    print(f"overall chain-daily WMAPE : {overall_chain:.3f}%")
    print("  (chain is lower because per-store errors partly cancel when summed)")
    report["overall_store_wmape"] = round(overall_store, 4)
    report["overall_chain_wmape"] = round(overall_chain, 4)

    hw.to_csv(OUTPUT / "wmape_by_horizon_week.csv")
    pd.DataFrame(report["cal_week"]).to_csv(
        OUTPUT / "wmape_by_calendar_week.csv", index=False)
    pd.DataFrame(report["cal_month"]).to_csv(
        OUTPUT / "wmape_by_calendar_month.csv", index=False)
    (OUTPUT / "wmape_periods.json").write_text(json.dumps(report, indent=2))
    print(f"\nWritten: wmape_by_horizon_week.csv, wmape_by_calendar_week.csv,")
    print(f"         wmape_by_calendar_month.csv, wmape_periods.json")


if __name__ == "__main__":
    main()
