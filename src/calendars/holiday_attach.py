"""Attach scraped holidays to a sales frame, tier by tier.

Tiers are kept SEPARATE rather than merged into one flag: a local fiesta
closes one town while a national holiday moves the whole country, so the
model should be free to weight them differently.
"""

import pandas as pd

from .holiday_source import MIN_PLAUSIBLE_HOLIDAYS, CACHE_DIR, fetch_year


def holiday_frame(provinces, years, use_cache=True):
    """Tidy frame of holidays for the given provinces and years.

    Columns: province, date, scope, description.
    """
    out = []
    for p in provinces:
        for y in years:
            for r in fetch_year(p, int(y), use_cache=use_cache):
                out.append({"province": p, **r})
    if not out:
        return pd.DataFrame(columns=["province", "date", "scope", "description"])
    df = pd.DataFrame(out)
    df["date"] = pd.to_datetime(df.date)
    return df


def attach_holidays(df, province_col="province", date_col="Date",
                    use_cache=True):
    """Attach tier-resolved holiday flags to a sales frame.

    Adds: es_holiday_national, es_holiday_regional, es_holiday_local,
    es_any_holiday, es_holiday_name.

    Tiers are kept separate because they differ in reach -- a local fiesta
    closes one town while a national holiday moves the whole country -- and
    the model should be free to weight them differently.
    """
    provinces = df[province_col].dropna().unique()
    years = sorted(df[date_col].dt.year.unique())
    hol = holiday_frame(provinces, years, use_cache=use_cache)

    if hol.empty:
        for c in ("es_holiday_national", "es_holiday_regional",
                  "es_holiday_local", "es_any_holiday"):
            df[c] = 0
        df["es_holiday_name"] = ""
        return df

    key = df[[province_col, date_col]].copy()
    key.columns = ["province", "date"]
    for scope in ("national", "regional", "local"):
        sub = hol[hol.scope == scope][["province", "date"]].drop_duplicates()
        sub["_hit"] = 1
        m = key.merge(sub, on=["province", "date"], how="left")
        df[f"es_holiday_{scope}"] = m["_hit"].fillna(0).astype(int).values

    df["es_any_holiday"] = (
        df[["es_holiday_national", "es_holiday_regional", "es_holiday_local"]]
        .max(axis=1).astype(int))

    names = hol.drop_duplicates(["province", "date"])[
        ["province", "date", "description"]]
    m = key.merge(names, on=["province", "date"], how="left")
    df["es_holiday_name"] = m["description"].fillna("").values
    return df


def warm_cache(provinces, years):
    """Pre-fetch every province-year so later runs need no network."""
    n_ok = n_fail = 0
    for p in provinces:
        for y in years:
            rows = fetch_year(p, int(y))
            if len(rows) >= MIN_PLAUSIBLE_HOLIDAYS:
                n_ok += 1
            else:
                n_fail += 1
    print(f"  cached {n_ok} province-years OK, {n_fail} thin/failed "
          f"-> {CACHE_DIR}")
    return n_ok, n_fail
