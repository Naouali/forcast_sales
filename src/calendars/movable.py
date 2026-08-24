"""Movable feasts computed from the date alone (computus).

Easter moves up to ~35 days between years, which is why a 364-day lag lands
on the wrong side of it every year. Semana Santa is one of the two biggest
demand events of the Spanish year and it moves with Easter."""

import numpy as np
import pandas as pd

def easter_sunday(year):
    """Gregorian Easter Sunday (Meeus/Jones/Butcher computus).

    Easter moves up to ~35 days between years, which is exactly why a 364-day
    lag lands on the wrong side of it every year. See README §5.4.
    """
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year=year, month=month, day=day)


def semana_santa(year):
    """Holy Week key days. Jueves/Viernes Santo are national holidays.

    Semana Santa is one of the two biggest demand events of the Spanish year,
    and it MOVES with Easter -- the single most important thing this module
    exists to handle.
    """
    e = easter_sunday(year)
    return {
        "domingo_ramos": e - pd.Timedelta(days=7),   # Palm Sunday
        "jueves_santo": e - pd.Timedelta(days=3),    # Maundy Thursday (national)
        "viernes_santo": e - pd.Timedelta(days=2),   # Good Friday (national)
        "domingo_pascua": e,
        "lunes_pascua": e + pd.Timedelta(days=1),    # regional (CT, PV, NC, IB, VC)
    }


# --------------------------------------------------------------------------
# Fixed national holidays
# --------------------------------------------------------------------------
# (month, day, name). Observed nationwide in every autonomous community.
