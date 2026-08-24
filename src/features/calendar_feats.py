"""Deterministic date features, including moving feasts.

Easter moves 14-21 days a year, so lag_364 lands on the wrong side of it
every year; days_to_easter fixes that (README section 5.4). Christmas is
fixed but its run-up shape is not captured by day_of_year (section 5.5)."""

import numpy as np
import pandas as pd

def add_calendar(df):
    """Deterministic date features -- always knowable in advance."""
    d = df.Date
    df["dow"] = d.dt.dayofweek
    df["is_weekend"] = (df.dow >= 5).astype(int)
    df["day"] = d.dt.day
    df["month"] = d.dt.month
    df["year"] = d.dt.year
    df["week_of_year"] = d.dt.isocalendar().week.astype(int)
    df["day_of_year"] = d.dt.dayofyear

    # Position within the month: payday cycles drive footfall.
    df["days_in_month"] = d.dt.days_in_month
    df["is_month_start"] = (df.day <= 3).astype(int)
    df["is_month_end"] = (df.day > df.days_in_month - 3).astype(int)

    # Smooth annual seasonality. Trees can't extrapolate a raw day-of-year
    # counter across the year boundary, but they split cleanly on these.
    ang = 2 * np.pi * df.day_of_year / 365.25
    df["yr_sin"], df["yr_cos"] = np.sin(ang), np.cos(ang)

    # --- Moving feasts -----------------------------------------------------
    # Easter is the biggest single source of error in this model: state
    # holidays run ~19% WMAPE against an ~8% average, and Easter week was the
    # worst calendar week in the backtest (16.2%).
    #
    # The reason is alignment, not magnitude. Easter swings relative sales
    # from 1.50 (six days before) to 0.68 (Easter Sunday) -- a 2.2x range in
    # under a week -- and it MOVES: 21 days between 2013 and 2014, 14 days
    # between 2014 and 2015. So lag_364, one of the strongest features, lands
    # on the wrong side of the peak every single year, and the fixed calendar
    # features (day_of_year, month) cannot express "three days before Easter".
    #
    # days_to_easter is deterministic and computable years ahead, so it is
    # admissible at a 42-day horizon.
    easter = df.Date.dt.year.map(_easter_map(df.Date.dt.year.unique()))
    d2e = (df.Date - easter).dt.days
    df["days_to_easter"] = d2e.clip(-21, 21).fillna(99).astype(int)
    df["is_easter_window"] = (d2e.abs() <= 10).fillna(False).astype(int)
    # Pre-Easter run-up is the high-volume part; the day itself collapses.
    df["easter_runup"] = ((d2e >= -6) & (d2e <= -1)).fillna(False).astype(int)

    # --- Christmas ---------------------------------------------------------
    # Christmas is FIXED (Dec 25), so unlike Easter it is already aligned by
    # day_of_year and lag_364. What those do NOT capture is the shape of the
    # run-up, which is large and not a simple annual-seasonality bump:
    # relative sales climb to ~1.86 around D-10, hold 1.4-1.8 through D-2,
    # then collapse to 0.70 on Christmas Eve -- a 2.6x swing inside two weeks.
    #
    # The run-up also shifts year to year because Dec 25 falls on a different
    # weekday (Wed 2013, Thu 2014, Fri 2015), moving which shopping days land
    # where. Year-to-year variation in the profile is 0.172, dropping to 0.110
    # once weekday is accounted for -- so ~36% of it is weekday alignment,
    # which day_of_year alone cannot express.
    #
    # CAVEAT: only two Christmases are present in this dataset (2013, 2014),
    # so these features are supported by far less evidence than the Easter
    # ones. See EXTRA_ORIGINS in train.py for the December backtest origin
    # added to measure them.
    d2x = (df.Date - pd.to_datetime(
        df.Date.dt.year.astype(str) + "-12-25")).dt.days
    df["days_to_xmas"] = d2x.clip(-30, 10).astype(int)
    df["xmas_runup"] = ((d2x >= -14) & (d2x <= -2)).astype(int)
    # The final 48h invert: Christmas Eve collapses to ~0.70.
    df["xmas_eve"] = (d2x == -1).astype(int)
    # Depth into the run-up, 0 at D-14 rising to 1 at D-2.
    df["xmas_runup_depth"] = (
        df.xmas_runup * (1 - (d2x.clip(-14, -2) + 2) / -12.0)
    ).fillna(0).round(4)
    return df


def _computus(year):
    """Gregorian Easter Sunday (Meeus/Jones/Butcher algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f, g = (b + 8) // 25, 0
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year=year, month=month, day=day)


def _easter_map(years):
    """{year: Easter Sunday} for the years present in the data."""
    return {int(y): _computus(int(y)) for y in years}
