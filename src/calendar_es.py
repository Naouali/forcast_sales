"""Back-compatibility shim -- the Spanish calendar now lives in `calendars/`.

Kept so existing imports (`from calendar_es import add_spanish_calendar`)
continue to work. New code should import from `calendars` directly.
"""

from calendars import (  # noqa: F401
    ES_FEATURES,
    NATIONAL_FIXED,
    PROVINCE_TO_REGION,
    REGIONAL_FIXED,
    add_spanish_calendar,
    easter_sunday,
    semana_santa,
    spanish_holidays,
)
from calendars.movable import easter_sunday as _computus_es  # noqa: F401
