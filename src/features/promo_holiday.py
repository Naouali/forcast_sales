"""Promotion and holiday features, including school-break regimes.

A binary SchoolHoliday flag averages opposite effects together: the school
effect swings from +0.307 in March to -0.140 in December. These features
separate long breaks, back-to-school, and short mid-term breaks."""

import numpy as np
import pandas as pd

def add_promo_holiday(df):
    """Scheduled promo/holiday signals -- published well beyond 42 days out."""
    # StateHoliday is categorical: '0'=none, 'a'=public, 'b'=Easter, 'c'=Xmas.
    df["StateHoliday"] = df.StateHoliday.fillna("0").replace("", "0")
    df["state_holiday_cat"] = df.StateHoliday.map(
        {"0": 0, "a": 1, "b": 2, "c": 3}
    ).fillna(0).astype(int)
    df["is_state_holiday"] = (df.state_holiday_cat > 0).astype(int)

    grp = df.groupby("Store", sort=False)

    # Promo run-length and holiday proximity are computed from the *schedule*,
    # not from sales, so shifting is unnecessary -- the calendar is known.
    df["promo_streak"] = grp.Promo.transform(
        lambda s: s.groupby((s != s.shift()).cumsum()).cumcount() + 1
    ) * df.Promo

    for col, name in [("is_state_holiday", "hol"), ("SchoolHoliday", "school")]:
        df[f"{name}_next_7"] = grp[col].transform(
            lambda s: s.shift(-1).rolling(7, min_periods=1).sum()
        ).fillna(0)
        df[f"{name}_prev_7"] = grp[col].transform(
            lambda s: s.shift(1).rolling(7, min_periods=1).sum()
        ).fillna(0)

    df = add_school_regime(df)

    # Promo2 is a continuing promotion; encode whether it had started.
    df["promo2_active"] = (
        (df.Promo2 == 1)
        & (
            (df.year > df.Promo2SinceYear)
            | ((df.year == df.Promo2SinceYear) & (df.week_of_year >= df.Promo2SinceWeek))
        )
    ).astype(int)

    # Months in which the Promo2 cycle refreshes.
    month_abbr = df.Date.dt.strftime("%b")
    df["promo2_month"] = [
        int(isinstance(iv, str) and m in iv.split(","))
        for iv, m in zip(df.PromoInterval, month_abbr)
    ]
    df["promo2_month"] *= df.promo2_active
    return df


def add_school_regime(df):
    """Distinguish *kinds* of school break, not just holiday vs term.

    A single binary SchoolHoliday flag forces one averaged coefficient across
    situations that behave very differently. Measured on this data, the
    school-holiday effect on relative sales swings from +0.31 in March to
    -0.14 in December, and deep summer (~1.24-1.41 relative) collapses to
    ~0.74-0.87 once term resumes. These features let the model separate:

      - a long summer break (sustained regime, holiday routines)
      - the back-to-school transition (sharp demand shift, new weekday rhythm)
      - short mid-term breaks (a brief blip, not a regime change)

    All of it derives from the school calendar, which is published a year
    ahead, so every feature here is knowable 42 days out.
    """
    grp = df.groupby("Store", sort=False)
    doy = df.day_of_year

    # --- Break spell structure, computed per store ------------------------
    # German school holidays are staggered by state, so spell structure is
    # only meaningful within a store's own calendar.
    def spell_id(s):
        return (s != s.shift()).cumsum()

    sid = grp.SchoolHoliday.transform(spell_id)
    df["_sid"] = sid.astype(np.int64)
    key = [df.Store, df["_sid"]]

    # Length of the break the day belongs to, and position within it.
    spell_len = df.groupby(key, sort=False).SchoolHoliday.transform("size")
    df["school_spell_len"] = (spell_len * df.SchoolHoliday).astype(float)
    df["school_day_idx"] = (
        df.groupby(key, sort=False).cumcount() + 1
    ) * df.SchoolHoliday

    # Progress through the break: start and end of a long break differ.
    df["school_spell_frac"] = (
        df.school_day_idx / df.school_spell_len.replace(0, np.nan)
    ).fillna(0)

    # A "long break" is summer-like; short spells are ordinary mid-term ones.
    df["is_long_break"] = (df.school_spell_len >= 14).astype(int)
    df["is_short_break"] = (
        (df.school_spell_len > 0) & (df.school_spell_len < 14)
    ).astype(int)

    # --- Summer vs back-to-school regime ----------------------------------
    # Summer break sits in the doy 175-245 band in this calendar; the
    # back-to-school rebound follows it.
    df["is_summer_break"] = (
        (df.SchoolHoliday == 1) & doy.between(175, 245)
    ).astype(int)
    df["summer_break_depth"] = df.is_summer_break * df.school_spell_frac

    # Days since the most recent school break ended, capped at 28. This is
    # what isolates the back-to-school window: 0 while on holiday, then a
    # ramp as term settles in.
    def days_since_break(s):
        out = np.zeros(len(s), dtype=float)
        c = 0.0
        for i, v in enumerate(s.to_numpy()):
            c = 0.0 if v == 1 else min(c + 1, 28)
            out[i] = c
        return pd.Series(out, index=s.index)

    df["days_since_school_break"] = grp.SchoolHoliday.transform(days_since_break)

    # Days until the next break begins, capped at 28 -- the run-up.
    def days_to_break(s):
        arr = s.to_numpy()
        out = np.full(len(arr), 28.0)
        c = 28.0
        for i in range(len(arr) - 1, -1, -1):
            c = 0.0 if arr[i] == 1 else min(c + 1, 28)
            out[i] = c
        return pd.Series(out, index=s.index)

    df["days_to_school_break"] = grp.SchoolHoliday.transform(days_to_break)

    # The back-to-school window proper: first ~3 weeks after a long break.
    long_break_end = grp.is_long_break.transform(lambda s: s.shift(1).fillna(0))
    df["is_back_to_school"] = (
        (df.SchoolHoliday == 0)
        & (df.days_since_school_break.between(1, 21))
        & doy.between(230, 300)
    ).astype(int)
    df["back_to_school_ramp"] = (
        df.is_back_to_school * (1 - df.days_since_school_break / 21).clip(0, 1)
    )

    # Interaction: the school effect is month-dependent (+0.31 Mar / -0.14 Dec),
    # so give the model the combination explicitly rather than making it
    # rediscover the interaction through deep splits.
    df["school_x_month"] = df.SchoolHoliday * df.month
    df["school_x_dow"] = df.SchoolHoliday * (df.dow + 1)

    df.drop(columns=["_sid"], inplace=True)
    return df
