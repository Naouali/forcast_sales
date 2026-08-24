"""Resolve which holidays apply to a given region and year."""

import numpy as np
import pandas as pd

from .movable import semana_santa
from .tables import NATIONAL_FIXED, REGIONAL_FIXED


def _nth_weekday(year, month, weekday, n):
    """The n-th `weekday` of a month (weekday: Mon=0). n is 1-based."""
    d = pd.Timestamp(year=year, month=month, day=1)
    offset = (weekday - d.dayofweek) % 7
    return d + pd.Timedelta(days=offset + 7 * (n - 1))


def spanish_holidays(years, region=None, with_scope=False):
    """{date: name} for the given years, national + optional regional tier.

    with_scope=True returns {date: (name, scope)} so callers can keep the
    national/regional distinction -- the tiers differ in reach and the model
    should be free to weight them differently.
    """
    if with_scope:
        return _spanish_holidays_scoped(years, region)
    out = {}
    for y in years:
        y = int(y)
        for m, d, name in NATIONAL_FIXED:
            out[pd.Timestamp(year=y, month=m, day=d)] = name

        ss = semana_santa(y)
        out[ss["jueves_santo"]] = "jueves_santo"
        out[ss["viernes_santo"]] = "viernes_santo"

        if region and region in REGIONAL_FIXED:
            for m, d, name in REGIONAL_FIXED[region]:
                out[pd.Timestamp(year=y, month=m, day=d)] = name
            if region in ("CT", "PV", "NC", "IB", "VC"):
                out[ss["lunes_pascua"]] = "lunes_pascua"
    return out


def _spanish_holidays_scoped(years, region=None):
    """{date: (name, scope)} -- same calendar, tier preserved."""
    out = {}
    for y in years:
        y = int(y)
        for m, d, name in NATIONAL_FIXED:
            out[pd.Timestamp(year=y, month=m, day=d)] = (name, "national")
        ss = semana_santa(y)
        out[ss["jueves_santo"]] = ("jueves_santo", "national")
        out[ss["viernes_santo"]] = ("viernes_santo", "national")
        if region and region in REGIONAL_FIXED:
            for m, d, name in REGIONAL_FIXED[region]:
                out[pd.Timestamp(year=y, month=m, day=d)] = (name, "regional")
            if region in ("CT", "PV", "NC", "IB", "VC"):
                out[ss["lunes_pascua"]] = ("lunes_pascua", "regional")
    return out


# --------------------------------------------------------------------------
# Feature construction
# --------------------------------------------------------------------------
