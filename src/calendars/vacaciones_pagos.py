"""Vacaciones and pagos features -- the two largest calendar gains.

VACACIONES. A single Jul-Aug block does NOT work: measured on the national
hosteleria series it scores rel 1.006 against 0.990 for normal days, i.e.
nothing. Two reasons (README section 15.4b):
  1. the sign cancels nationally -- cities empty while the coast fills, so
     August runs 1.009 vs 0.998 for the rest of the year;
  2. the block spans three regimes (run-up, shutdown, return) averaged flat.
Splitting by PHASE turned this from harmful (+0.145pp) to helpful
(-0.775pp) -- a 0.920pp swing.

PAGOS. The Spanish payment calendar, and the largest single feature gain in
the project (-2.81pp). Unlike holidays, which fire ~50 days a year, the
payment cycle fires EVERY month, so the gain survives aggregation.

One trap: the SII series shows a huge day 30-31 spike (up to 4.79x) that
looks like the strongest payday of all. It is VAT invoice BATCHING, not
demand -- the last day of month runs 4.80 while day 30 when NOT last runs
exactly 1.000. It is flagged separately as is_month_last_day so a model on
invoice data can absorb it and one on POS data will find it inert.
"""

import numpy as np
import pandas as pd


def _add_vacaciones_pagos(df, d, dm, mm, d2e):
    """Attach vacation-period and payment-cycle features (in place)."""
    # ---- VACACIONES: common Spanish holiday periods -----------------------
    # Spain concentrates its holidays into a few well-defined windows. These
    # are school-calendar and custom driven, essentially identical every year,
    # and therefore knowable far beyond 42 days.
    #
    # Direction of the effect depends on location type (§15.2): city
    # restaurants empty while coastal/resort ones fill. Combine these with a
    # location attribute rather than using them alone.
    doy = d.dt.dayofyear

    # Verano. NOTE a measured caveat: on a NATIONAL aggregate this flag is
    # near-useless (rel 1.006 vs 0.990 for normal days) because Spanish cities
    # empty while the coast fills and the two cancel out -- August runs 1.009
    # nationally against 0.998 for the rest of the year. It only carries
    # signal once combined with a location-type attribute, exactly as the
    # puente features do. Kept because per-location data is the target use.
    df["vac_verano"] = ((mm == 7) | (mm == 8)).astype(int)
    # The peak fortnight -- the classic Spanish shutdown.
    df["vac_agosto_peak"] = ((mm == 8) & dm.between(1, 20)).astype(int)

    # A single Jul+Aug block is too coarse: it spans the pre-holiday run-up,
    # the shutdown itself and the return, which behave differently. These
    # split it, and unlike the block flag they work without a location column
    # because the TIMING (not the sign) is what they encode.
    df["vac_verano_rampup"] = ((mm == 6) & dm.between(20, 30)).astype(int)
    df["vac_verano_core"] = (((mm == 7) & (dm >= 15)) |
                             ((mm == 8) & (dm <= 25))).astype(int)
    df["vac_verano_return"] = (((mm == 8) & (dm >= 26)) |
                               ((mm == 9) & (dm <= 10))).astype(int)

    # Navidad: schools break ~22 Dec and return ~8 Jan (after Reyes).
    df["vac_navidad"] = (((mm == 12) & (dm >= 22)) |
                         ((mm == 1) & (dm <= 7))).astype(int)

    # Semana Santa: the whole week, which MOVES with Easter -- this is the one
    # a fixed day-of-year feature cannot express.
    df["vac_semana_santa"] = d2e.between(-9, 1).fillna(False).astype(int)

    # Puente-driven mini-breaks that behave like short holidays:
    # early December (Constitución 6th + Inmaculada 8th) is a de-facto week.
    df["vac_puente_diciembre"] = ((mm == 12) & dm.between(5, 9)).astype(int)

    df["vac_any"] = df[["vac_verano", "vac_navidad", "vac_semana_santa",
                        "vac_puente_diciembre"]].max(axis=1)

    # Position inside the summer break: start, middle and end differ (people
    # leave, stay away, return).
    summer_len = 62.0                                   # July + August
    day_in_summer = np.where(mm == 7, dm, np.where(mm == 8, dm + 31, 0))
    df["vac_verano_progress"] = np.where(
        df.vac_verano == 1, day_in_summer / summer_len, 0.0).round(4)

    # ---- PAGOS: salary / pension / benefit payment windows ----------------
    # Spanish payment calendar, all fixed by rule and therefore admissible:
    #   * NOMINA (private salary): most commonly paid on the last working day
    #     of the month; a large minority pay on the 1st. Some firms pay on the
    #     10th-15th.
    #   * PENSIONES: banks credit state pensions on the 25th of the month (by
    #     agreement they advance it, so 24th-25th).
    #   * PARO (unemployment benefit): SEPE pays on the 10th of each month.
    #   * EXTRAS: two extra payrolls a year, in JULY and DECEMBER -- these are
    #     large and drive discretionary spending, restaurants included.
    #
    # Measured on the SII hostelería series: day 1 runs 1.064 relative and
    # days 15-16 run 1.016/0.995, against a ~0.83 baseline mid-month. The
    # much larger day 30-31 spike there is VAT invoice BATCHING, not demand
    # (the last day of month is 4.80 while day 30 when not last is 1.000),
    # so it is flagged separately rather than treated as a payday.
    last_dom = d.dt.days_in_month

    df["pay_nomina"] = ((dm == 1) | (dm >= last_dom - 1)).astype(int)
    df["pay_pension"] = dm.between(24, 26).astype(int)
    df["pay_paro"] = dm.between(9, 11).astype(int)
    df["pay_midmonth"] = dm.between(14, 16).astype(int)
    df["pay_any"] = df[["pay_nomina", "pay_pension", "pay_paro",
                        "pay_midmonth"]].max(axis=1)

    # Extra payrolls: two per year, and they land in the two months that
    # already carry the most discretionary spending.
    df["pay_extra_month"] = mm.isin([7, 12]).astype(int)

    # Days since the most recent payday -- wallets empty as the month runs on,
    # which is the real mechanism behind the mid-month trough.
    pay_days = (df.pay_nomina | df.pay_pension | df.pay_paro).astype(int)
    df["days_since_payday"] = (
        pay_days.groupby((pay_days == 1).cumsum()).cumcount()
    ).clip(0, 20)

    # Accounting artifact, NOT demand. Kept so a model trained on invoice-
    # level data can absorb it instead of confusing it with a payday.
    df["is_month_last_day"] = (dm == last_dom).astype(int)
    return df
