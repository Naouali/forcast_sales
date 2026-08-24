"""Data loading and calendar reindexing.

reindex_calendar() is the fix for the most dangerous defect in this project:
180 stores are missing a contiguous 184-day block, and .shift(k) counts ROWS
not calendar days, so a 42-row shift silently reached back 226 days. See
README section 3.1."""

import numpy as np
import pandas as pd

from config import DATA, N_STORES, SEED


def load_raw():
    """Load sales and store metadata, restricted to a store subset."""
    df = pd.read_csv(
        DATA / "train.csv",
        parse_dates=["Date"],
        dtype={"StateHoliday": str},
        low_memory=False,
    )
    store = pd.read_csv(DATA / "store.csv")

    if N_STORES is not None:
        rng = np.random.RandomState(SEED)
        keep = rng.choice(sorted(df.Store.unique()), size=N_STORES, replace=False)
        df = df[df.Store.isin(keep)]

    df = df.merge(store, on="Store", how="left")
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)
    return reindex_calendar(df)


def reindex_calendar(df):
    """Give every store a complete daily row index over the global date span.

    Why this is necessary: 180 stores are missing a contiguous 184-day block
    (2014-07-01..2014-12-31, refurbishment closures). All lag features use
    .shift(k), which counts ROWS, not calendar days. Across a hole a 42-row
    shift silently reaches back 226 days instead of 42 -- so lag_42 would be
    reading a value from before the closure and calling it "42 days ago".

    Measured on the raw frame: 0.78% of lag_42 and 6.24% of lag_364 values
    referenced the wrong date, with realised gaps up to 226 and 548 days.

    Note this was never a *leakage* bug -- a jumped gap always reaches further
    back, never closer than the horizon -- but the values were wrong.

    Inserted rows are marked is_gap=1 and carry Sales=NaN (unknown, not zero)
    and Open=0. NaN is deliberate: a closed store has no demand signal, and
    filling zeros would drag every rolling mean toward zero for months.
    """
    span = pd.date_range(df.Date.min(), df.Date.max(), freq="D")
    stores = df.Store.unique()
    full = pd.MultiIndex.from_product([stores, span], names=["Store", "Date"])

    out = (df.set_index(["Store", "Date"])
             .reindex(full)
             .reset_index())

    out["is_gap"] = out.Sales.isna().astype(int)
    n_ins = int(out.is_gap.sum())
    if n_ins:
        # Static store attributes are constant per store -- carry them across
        # inserted rows so joins and categoricals stay valid.
        static = ["StoreType", "Assortment", "CompetitionDistance",
                  "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear",
                  "Promo2", "Promo2SinceWeek", "Promo2SinceYear",
                  "PromoInterval"]
        for c in (c for c in static if c in out.columns):
            out[c] = out.groupby("Store", sort=False)[c].ffill().bfill()

        # Calendar-driven flags are known for every date; recover them from
        # whichever stores did report that day rather than inventing values.
        for c in ("StateHoliday", "SchoolHoliday"):
            if c in out.columns:
                by_date = (df.groupby("Date")[c]
                             .agg(lambda s: s.mode().iat[0] if len(s.mode()) else np.nan))
                out[c] = out[c].fillna(out.Date.map(by_date))

        # A store with no row for a date was not trading that day.
        out["Open"] = out.Open.fillna(0).astype(int)
        out["Promo"] = out.Promo.fillna(0).astype(int)
        # Restore integer dtypes: reindexing promotes these to float via NaN,
        # which silently breaks downstream integer/bitwise logic.
        out["SchoolHoliday"] = out.SchoolHoliday.fillna(0).astype(int)
        out["StateHoliday"] = out.StateHoliday.fillna("0").astype(str)
        # Sales/Customers stay NaN -- unknown, and excluded from training.

    return out.sort_values(["Store", "Date"]).reset_index(drop=True)
