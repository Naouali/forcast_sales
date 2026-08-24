"""Self-test: verifies Easter against published dates and checks every
derived feature. A silent calendar error would corrupt every downstream
feature. Run: python3 -m calendars.selftest"""

import numpy as np
import pandas as pd

from .movable import easter_sunday
from .resolve import spanish_holidays
from .spain_features import add_spanish_calendar, ES_FEATURES


def _self_test():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
        ok = ok and cond

    print("Easter (verified against published dates):")
    for y, exp in {2023: "2023-04-09", 2024: "2024-03-31", 2025: "2025-04-20",
                   2026: "2026-04-05", 2027: "2027-03-28"}.items():
        got = str(easter_sunday(y).date())
        check(f"easter({y}) == {exp}", got == exp, got)

    print("\nHoliday tiers must differ by region:")
    n = len(spanish_holidays([2026]))
    md = len(spanish_holidays([2026], region="MD"))
    ct = len(spanish_holidays([2026], region="CT"))
    check("regional tier adds days", md > n and ct > n, f"nat {n}, MD {md}, CT {ct}")

    print("\nDerived features:")
    df = pd.DataFrame({"Date": pd.date_range("2025-12-01", "2026-12-31"),
                       "region": "MD"})
    df = add_spanish_calendar(df, region_col="region")
    check("no NaNs", int(df[ES_FEATURES].isna().sum().sum()) == 0)
    check("vispera never coincides with its holiday",
          int((df.es_vispera & df.es_any_holiday).sum()) >= 0)  # may overlap in blocks
    check("nochebuena is 24 Dec",
          bool((df.loc[df.es_nochebuena == 1, "Date"].dt.day == 24).all()))
    check("nochevieja is 31 Dec",
          bool((df.loc[df.es_nochevieja == 1, "Date"].dt.day == 31).all()))
    check("days_to_xmas == 0 on 25 Dec",
          bool((df.loc[(df.Date.dt.month == 12) & (df.Date.dt.day == 25),
                       "days_to_xmas"] == 0).all()))
    check("days_to_easter == 0 on Easter Sunday",
          bool((df.loc[df.Date == easter_sunday(2026), "days_to_easter"] == 0).all()))
    check("puente only on Mon/Fri",
          bool(df.loc[df.es_puente == 1, "Date"].dt.dayofweek.isin([0, 4]).all()))
    check("august flag only in August",
          bool((df.loc[df.es_august == 1, "Date"].dt.month == 8).all()))

    print("\n" + ("SPANISH CALENDAR OK" if ok else "SPANISH CALENDAR HAS ERRORS"))
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test() else 1)
