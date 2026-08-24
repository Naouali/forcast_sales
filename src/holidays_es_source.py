"""Back-compatibility shim -- moved to `calendars/holiday_source.py` and
`calendars/holiday_attach.py`. New code should import from `calendars`.

CLI: python3 holidays_es_source.py madrid,barcelona 2026,2027
"""

import datetime
import sys

from calendars.holiday_attach import (  # noqa: F401
    attach_holidays, holiday_frame, warm_cache,
)
from calendars.holiday_source import (  # noqa: F401
    CACHE_DIR, MIN_PLAUSIBLE_HOLIDAYS, fetch_year,
)

if __name__ == "__main__":
    provs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["madrid"]
    yrs = ([int(y) for y in sys.argv[2].split(",")] if len(sys.argv) > 2
           else [datetime.date.today().year])
    print(f"Warming cache for {provs} {yrs}")
    warm_cache(provs, yrs)
    f = holiday_frame(provs, yrs)
    print(f"\n{len(f)} holidays")
    if len(f):
        print(f.groupby("scope").size().to_string())
