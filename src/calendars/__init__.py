"""Spanish calendar package.

Everything is computed from the date alone -- no lookup table that expires,
no network dependency -- so every feature is knowable years ahead and
satisfies the 42-day admissibility rule (README section 2). Spanish public
holidays are published in the BOE a year in advance.

    movable.py           Easter / Semana Santa via computus
    tables.py            national + regional holiday tables, province map
    resolve.py           which holidays apply to a region and year
    spain_features.py    holiday, vispera, puente, Christmas features
    vacaciones_pagos.py  vacation periods and the payment cycle
    selftest.py          verification -- run: python3 -m calendars.selftest
"""

from .movable import easter_sunday, semana_santa
from .resolve import spanish_holidays
from .spain_features import ES_FEATURES, add_spanish_calendar
from .tables import NATIONAL_FIXED, PROVINCE_TO_REGION, REGIONAL_FIXED

__all__ = [
    "easter_sunday", "semana_santa", "spanish_holidays",
    "add_spanish_calendar", "ES_FEATURES",
    "NATIONAL_FIXED", "REGIONAL_FIXED", "PROVINCE_TO_REGION",
]
