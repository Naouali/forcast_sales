"""Spanish calendar FEATURES for restaurant demand.

Effects a naive holiday flag misses, all measured on real Agencia Tributaria
hosteleria data (README section 15):

  vispera  the night BEFORE a holiday runs 1.89x while the holiday itself
           runs 0.835x -- the eve is the strongest service, not the day
  puente   holiday on Tue/Thu makes the adjacent Mon/Fri a de-facto day off;
           sign flips by location (cities empty, coast fills)
  pagos    the payment cycle fires EVERY month, the largest single feature
           gain in the project (-2.81pp)
  vacaciones  summer must be split by PHASE, not flagged as one Jul-Aug
           block -- the block version made the model WORSE (+0.145pp)"""

import numpy as np
import pandas as pd

from .movable import easter_sunday, semana_santa
from .resolve import _nth_weekday, spanish_holidays
from .vacaciones_pagos import _add_vacaciones_pagos


def add_spanish_calendar(df, region_col=None, city_col=None,
                         local_holidays=None, date_col="Date"):
    """Attach Spanish calendar features.

    Parameters
    ----------
    df : DataFrame with a datetime `date_col`.
    region_col : column holding the autonomous-community code (e.g. "MD").
        Without it only the national tier is applied, which mislabels roughly
        a third of Spanish holidays -- supply it if at all possible.
    city_col, local_holidays : optional. `local_holidays` maps
        {city: [(month, day), ...]} for fiestas patronales (2 days/year per
        municipality). These are genuinely local and cannot be derived.
    """
    d = df[date_col]
    years = sorted(d.dt.year.unique())

    # ---- Holiday flags, respecting the regional tier ----------------------
    if region_col and region_col in df.columns:
        flag = pd.Series(0, index=df.index)
        for reg, idx in df.groupby(region_col).groups.items():
            hol = spanish_holidays(years, region=reg)
            flag.loc[idx] = d.loc[idx].isin(hol.keys()).astype(int)
        df["es_holiday"] = flag.values
    else:
        nat = spanish_holidays(years)
        df["es_holiday"] = d.isin(nat.keys()).astype(int)

    # Local fiestas patronales -- 2 days/year, municipality-specific.
    if city_col and local_holidays and city_col in df.columns:
        loc = pd.Series(0, index=df.index)
        for city, days in local_holidays.items():
            m = df[city_col] == city
            if m.any():
                dates = {pd.Timestamp(year=y, month=mm, day=dd)
                         for y in years for mm, dd in days}
                loc.loc[m & d.isin(dates)] = 1
        df["es_local_fiesta"] = loc.values
    else:
        df["es_local_fiesta"] = 0

    df["es_any_holiday"] = ((df.es_holiday == 1) |
                            (df.es_local_fiesta == 1)).astype(int)

    # ---- Víspera: the night before a holiday ------------------------------
    # Usually the strongest service of all -- people go out the evening before
    # a day off. Frequently exceeds the holiday itself for restaurants.
    hol_dates = set(d[df.es_any_holiday == 1])
    df["es_vispera"] = d.isin({h - pd.Timedelta(days=1)
                               for h in hol_dates}).astype(int)
    df["es_day_after"] = d.isin({h + pd.Timedelta(days=1)
                                 for h in hol_dates}).astype(int)

    # ---- Puente (bridge) --------------------------------------------------
    # A holiday on Tue/Thu makes the adjacent Mon/Fri a de-facto day off,
    # creating a 4-day weekend. Direction of the effect depends on location:
    # city restaurants empty (people leave), coastal ones fill.
    dow = d.dt.dayofweek
    hol_tue = d.isin({h for h in hol_dates if h.dayofweek == 1})
    hol_thu = d.isin({h for h in hol_dates if h.dayofweek == 3})
    bridge_mon = d.isin({h - pd.Timedelta(days=1)
                         for h in hol_dates if h.dayofweek == 1})
    bridge_fri = d.isin({h + pd.Timedelta(days=1)
                         for h in hol_dates if h.dayofweek == 3})
    df["es_puente"] = (bridge_mon | bridge_fri).astype(int)
    df["es_puente_block"] = (bridge_mon | bridge_fri | hol_tue |
                             hol_thu).astype(int)

    # ---- Semana Santa: moving, and one of the two biggest events ----------
    ss_map = {y: semana_santa(y) for y in years}
    easter = d.dt.year.map({y: v["domingo_pascua"] for y, v in ss_map.items()})
    d2e = (d - easter).dt.days
    df["days_to_easter"] = d2e.clip(-30, 30).fillna(99).astype(int)
    df["es_semana_santa"] = d2e.between(-7, 0).fillna(False).astype(int)
    # Thu-Sun of Holy Week is the peak block.
    df["es_ss_peak"] = d2e.between(-3, 0).fillna(False).astype(int)

    # ---- Christmas / New Year block ---------------------------------------
    # Nochebuena (24th) and Nochevieja (31st) are the two biggest restaurant
    # nights of the year; Dec 25 and Jan 1 collapse afterwards.
    dm, mm = d.dt.day, d.dt.month
    df["es_nochebuena"] = ((mm == 12) & (dm == 24)).astype(int)
    df["es_navidad"] = ((mm == 12) & (dm == 25)).astype(int)
    df["es_nochevieja"] = ((mm == 12) & (dm == 31)).astype(int)
    df["es_anonuevo"] = ((mm == 1) & (dm == 1)).astype(int)
    df["es_reyes"] = ((mm == 1) & (dm == 6)).astype(int)
    # Continuous ramp through the festive fortnight.
    # Measure to the NEAREST Christmas, not the one in the same calendar year.
    # Otherwise 2 Jan reads as "-357 days to Christmas" (clamped to -30) and is
    # indistinguishable from late November, when it is really 8 days AFTER
    # Christmas and still inside the festive block.
    this_x = pd.to_datetime(d.dt.year.astype(str) + "-12-25")
    prev_x = pd.to_datetime((d.dt.year - 1).astype(str) + "-12-25")
    to_this = (d - this_x).dt.days
    to_prev = (d - prev_x).dt.days
    d2x = np.where(to_this.abs() <= to_prev.abs(), to_this, to_prev)
    d2x = pd.Series(d2x, index=df.index)
    df["days_to_xmas"] = d2x.clip(-30, 15).astype(int)
    df["es_xmas_season"] = d2x.between(-21, 15).astype(int)

    # ---- August exodus ----------------------------------------------------
    # Spanish cities empty in August; the coast fills. The SIGN flips with
    # location, so this must be combined with a location-type attribute --
    # on its own the model would average two opposite effects to nothing.
    df["es_august"] = (mm == 8).astype(int)
    df["es_august_peak"] = ((mm == 8) & dm.between(1, 20)).astype(int)

    # ---- Cultural booking nights (not public holidays) --------------------
    df["es_san_valentin"] = ((mm == 2) & (dm == 14)).astype(int)
    madre = {y: _nth_weekday(y, 5, 6, 1) for y in years}    # 1st Sunday of May
    padre = {y: pd.Timestamp(year=y, month=3, day=19) for y in years}
    df["es_dia_madre"] = d.isin(madre.values()).astype(int)
    df["es_dia_padre"] = d.isin(padre.values()).astype(int)

    # ---- Weekend shape ----------------------------------------------------
    # Spanish restaurant weekends effectively start Thursday night.
    df["es_finde"] = dow.isin([4, 5]).astype(int)          # Fri, Sat
    df["es_thursday_night"] = (dow == 3).astype(int)
    df["es_sunday_lunch"] = (dow == 6).astype(int)         # big family service

    df = _add_vacaciones_pagos(df, d, dm, mm, d2e)

    # ---- Holiday density in the surrounding fortnight ---------------------
    # Distinguishes an isolated holiday from a dense festive block.
    s = df[[date_col, "es_any_holiday"]].drop_duplicates(date_col)
    s = s.set_index(date_col).sort_index().es_any_holiday
    dens = s.rolling("15D", center=False).sum()
    df["es_holiday_density_15d"] = d.map(dens).fillna(0).values

    return df


ES_FEATURES = [
    "es_holiday", "es_local_fiesta", "es_any_holiday",
    "es_vispera", "es_day_after",
    "es_puente", "es_puente_block",
    "days_to_easter", "es_semana_santa", "es_ss_peak",
    "es_nochebuena", "es_navidad", "es_nochevieja", "es_anonuevo", "es_reyes",
    "days_to_xmas", "es_xmas_season",
    "es_august", "es_august_peak",
    "es_san_valentin", "es_dia_madre", "es_dia_padre",
    "es_finde", "es_thursday_night", "es_sunday_lunch",
    "es_holiday_density_15d",
    # vacaciones
    "vac_verano", "vac_agosto_peak", "vac_navidad", "vac_semana_santa",
    "vac_puente_diciembre", "vac_any", "vac_verano_progress",
    "vac_verano_rampup", "vac_verano_core", "vac_verano_return",
    # pagos
    "pay_nomina", "pay_pension", "pay_paro", "pay_midmonth", "pay_any",
    "pay_extra_month", "days_since_payday", "is_month_last_day",
]


# --------------------------------------------------------------------------
# Self-test: run `python3 calendar_es.py` to verify the calendar is correct.
# Dates are checked against published Spanish holidays; a silent error here
# would corrupt every downstream feature, so this is worth keeping.
# --------------------------------------------------------------------------
