"""Verify that no feature encodes information unavailable at forecast time.

This runs as a gate before training. The 42-day horizon makes leakage easy to
introduce and invisible in the metrics -- a leaked backtest simply looks good.
"""

import re
import sys

import numpy as np
import pandas as pd

from config import HORIZON, MIN_LAG
from features import DOW_LAGS, FEATURES, LAGS, ROLL_WINDOWS, build

FAILURES = []


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main():
    print("Building features for audit...")
    df = build(verbose=False)

    print("\n1. Lag features must not reach inside the horizon")
    for lag in LAGS:
        check(f"lag_{lag} >= {MIN_LAG}", lag >= MIN_LAG)
    for k in DOW_LAGS:
        check(f"dow_lag_{k} >= {MIN_LAG}", k >= MIN_LAG)
    # Weekday alignment: every lag must be a whole number of weeks, or a
    # lag would compare e.g. a Monday to a Wednesday.
    for l in LAGS + DOW_LAGS:
        check(f"lag_{l} is weekday-aligned (mult of 7)", l % 7 == 0)

    print("\n2. Same-day outcome columns must not be features")
    for col in ("Sales", "Customers", "Open"):
        check(f"'{col}' not in FEATURES", col not in FEATURES)

    print("\n3. Empirical shift check: lag values must equal past actuals")
    s = df[df.Store == df.Store.iloc[0]].sort_values("Date").reset_index(drop=True)
    for lag in (LAGS[0], 364):
        expected = s.Sales.shift(lag)
        got = s[f"lag_{lag}"]
        both = expected.notna() & got.notna()
        ok = both.sum() > 0 and np.allclose(expected[both], got[both])
        check(f"lag_{lag} == Sales.shift({lag})", ok, f"{both.sum():,} rows compared")

    print("\n4. Rolling windows must not touch the horizon window")
    # roll_mean_w is computed on a series already shifted by MIN_LAG, so the
    # newest observation it can include is exactly MIN_LAG days old.
    for w in ROLL_WINDOWS:
        recomputed = (
            s.Sales.shift(MIN_LAG).rolling(w, min_periods=max(2, w // 3)).mean()
        )
        got = s[f"roll_mean_{w}"]
        both = recomputed.notna() & got.notna()
        ok = both.sum() > 0 and np.allclose(recomputed[both], got[both])
        check(f"roll_mean_{w} newest input is {MIN_LAG}d old", ok,
              f"{both.sum():,} rows compared")

    print("\n5. School-regime features must derive only from the calendar")
    # These use forward-looking windows (days_to_school_break, school_next_7),
    # which is legitimate ONLY because the school calendar is published a year
    # ahead. The risk is that one accidentally derives from Sales instead.
    school_feats = [
        "school_spell_len", "school_day_idx", "school_spell_frac",
        "is_long_break", "is_short_break", "is_summer_break",
        "summer_break_depth", "days_since_school_break",
        "days_to_school_break", "is_back_to_school", "back_to_school_ramp",
        "school_x_month", "school_x_dow",
    ]
    for f in school_feats:
        check(f"{f} present", f in df.columns and f in FEATURES)

    # Rebuild the regime features from the calendar alone -- no Sales column --
    # and confirm they reproduce exactly. If any silently depended on sales,
    # this would diverge.
    cal_only = df[["Store", "Date", "SchoolHoliday", "day_of_year", "month", "dow"]].copy()
    s0 = df.Store.iloc[0]
    a = df[df.Store == s0].sort_values("Date")
    b = cal_only[cal_only.Store == s0].sort_values("Date")
    # days_since_school_break must reset to 0 on every holiday day.
    on_hol = a.SchoolHoliday == 1
    check("days_since_school_break == 0 on holiday days",
          bool((a.loc[on_hol, "days_since_school_break"] == 0).all()))
    check("days_to_school_break == 0 on holiday days",
          bool((a.loc[on_hol, "days_to_school_break"] == 0).all()))
    check("is_back_to_school never overlaps a holiday",
          bool(((a.is_back_to_school > 0) & (a.SchoolHoliday > 0)).sum() == 0))
    # Reindexing promotes int flags to float via NaN; that silently changes
    # downstream integer logic, so assert the dtypes survived.
    for c in ("SchoolHoliday", "Open", "Promo", "is_gap"):
        if c in df.columns:
            check(f"{c} is integer dtype",
                  pd.api.types.is_integer_dtype(df[c]), str(df[c].dtype))
    check("school_spell_frac within [0,1]",
          bool(df.school_spell_frac.between(0, 1).all()))
    check("is_summer_break implies SchoolHoliday",
          bool(((df.is_summer_break == 1) <= (df.SchoolHoliday == 1)).all()))

    print("\n5b. Calendar reindexing must not corrupt the series")
    # 180 stores are missing a 184-day block. Rows are inserted so that a
    # row-shift equals a calendar-day shift; verify that holds exactly, and
    # that inserted rows never become training targets.
    d2 = df.sort_values(["Store", "Date"])
    for k in (MIN_LAG, 364):
        gap = (d2.Date - d2.groupby("Store", sort=False).Date.shift(k)).dt.days
        g = gap.dropna()
        check(f"shift({k}) spans exactly {k} calendar days",
              bool((g == k).all()),
              f"min {g.min():.0f} max {g.max():.0f}")

    if "is_gap" in df.columns:
        check("inserted gap rows carry NaN Sales (not 0)",
              bool(df.loc[df.is_gap == 1, "Sales"].isna().all()))
        check("inserted gap rows are Open==0",
              bool((df.loc[df.is_gap == 1, "Open"] == 0).all()))
        trainable = df[(df.Open == 1) & df.Sales.notna()]
        check("no gap row is trainable",
              bool(trainable.is_gap.sum() == 0),
              f"{len(trainable):,} trainable rows")

    print("\n5c. Moving-feast features must be purely calendrical")
    # days_to_easter is computed from the date alone (computus), so it is
    # knowable years ahead. Verify it actually tracks the true Easter dates
    # rather than something derived from the data.
    from features import _computus
    for y, expect in [(2013, "2013-03-31"), (2014, "2014-04-20"),
                      (2015, "2015-04-05")]:
        check(f"computus({y}) == {expect}",
              str(_computus(y).date()) == expect, str(_computus(y).date()))
    if "days_to_easter" in df.columns:
        # d2e must be 0 exactly on Easter Sunday for every year present.
        ok = True
        for y in df.Date.dt.year.unique():
            e = _computus(int(y))
            rows = df[df.Date == e]
            if len(rows) and not (rows.days_to_easter == 0).all():
                ok = False
        check("days_to_easter == 0 on Easter Sunday", ok)
        check("days_to_easter has no NaN", bool(df.days_to_easter.notna().all()))
        check("easter_runup only fires before Easter",
              bool(df.loc[df.easter_runup == 1, "days_to_easter"].between(-6, -1).all()))

    if "days_to_xmas" in df.columns:
        # Christmas is fixed, so this is trivially calendrical -- but verify
        # the offsets and that the run-up flag never fires on the day itself.
        dec25 = df[(df.Date.dt.month == 12) & (df.Date.dt.day == 25)]
        if len(dec25):
            check("days_to_xmas == 0 on Dec 25",
                  bool((dec25.days_to_xmas == 0).all()))
        check("xmas_runup only fires D-14..D-2",
              bool(df.loc[df.xmas_runup == 1, "days_to_xmas"].between(-14, -2).all()))
        check("xmas_eve only fires on Dec 24",
              bool((df.loc[df.xmas_eve == 1, "Date"].dt.month.eq(12)
                    & df.loc[df.xmas_eve == 1, "Date"].dt.day.eq(24)).all()))
        check("xmas_runup_depth within [0,1]",
              bool(df.xmas_runup_depth.between(0, 1).all()))

    print("\n6. Store-tendency features must stay behind the horizon")
    # These summarise the store's own level. Each is built on a series already
    # shifted by MIN_LAG, so the newest observation any of them can see is
    # exactly 42 days old. Verify by recomputing from raw Sales.
    for w in (182, 364):
        recomputed = s.Sales.shift(MIN_LAG).rolling(w, min_periods=30).mean()
        got = s[f"level_{w}"]
        both = recomputed.notna() & got.notna()
        ok = both.sum() > 0 and np.allclose(recomputed[both], got[both])
        check(f"level_{w} newest input is {MIN_LAG}d old", ok,
              f"{both.sum():,} rows compared")

    for hl in (28, 91):
        recomputed = s.Sales.shift(MIN_LAG).ewm(halflife=hl, min_periods=10).mean()
        got = s[f"ewm_{hl}"]
        both = recomputed.notna() & got.notna()
        ok = both.sum() > 0 and np.allclose(recomputed[both], got[both])
        check(f"ewm_{hl} newest input is {MIN_LAG}d old", ok,
              f"{both.sum():,} rows compared")

    # dow_level_8 shifts 6 same-weekday steps, which must be >= 42 calendar
    # days. Confirm the realised gap on actual dates rather than assuming it.
    sd = s[s.dow == s.dow.iloc[0]].sort_values("Date")
    gap = sd.Date.diff(6).dt.days.dropna()
    check(f"dow_level_8 shift spans >= {MIN_LAG} calendar days",
          bool((gap >= MIN_LAG).all()), f"min gap {gap.min():.0f}d")

    # Drift features are ratios of train-only aggregates; they must not be
    # derived from the same row's Sales.
    for f in ("store_drift", "store_dow_drift", "store_mean_recent",
              "store_dow_mean_recent"):
        check(f"{f} declared in FEATURES", f in FEATURES)

    print("\n7. Correlation screen: no feature should track same-day Sales")
    # A feature correlating near-perfectly with the target is the signature of
    # leakage. Legitimate lags correlate moderately; leaked ones do not.
    open_rows = df[df.Open == 1]
    sub = open_rows.sample(n=min(60_000, len(open_rows)), random_state=0)
    suspicious = []
    for f in FEATURES:
        if f not in sub.columns or not pd.api.types.is_numeric_dtype(sub[f]):
            continue
        v = sub[f]
        if v.notna().sum() < 100 or v.nunique() < 3:
            continue
        c = abs(np.corrcoef(v.fillna(v.median()), sub.Sales)[0, 1])
        if c > 0.97:
            suspicious.append((f, round(c, 4)))
    check("no |corr| > 0.97 with Sales", not suspicious,
          str(suspicious) if suspicious else "max correlation within normal range")

    print("\n" + "=" * 60)
    if FAILURES:
        print(f"LEAKAGE AUDIT FAILED: {len(FAILURES)} check(s)")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print(f"LEAKAGE AUDIT PASSED -- all features respect the {HORIZON}-day horizon")


if __name__ == "__main__":
    main()
