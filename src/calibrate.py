"""Diagnose and fix quantile-interval miscalibration.

The initial P10-P90 band covered only ~62% of actuals against a nominal 80%.
Narrow intervals are the dangerous direction for staffing: they under-state
demand risk. This script tests whether the gap comes from the quantile levels
themselves or from conformal-style residual spread, and picks the better fix.
"""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import HORIZON, OUTPUT, SEED
from features import CATEGORICAL, FEATURES, build, add_store_dow_profile
from train import PARAMS, load_tuned, prep_fold, pinball

# Wider nominal levels to test, plus the original for comparison.
LEVEL_GRID = [(0.10, 0.90), (0.05, 0.95), (0.025, 0.975)]


def coverage(y, lo, hi):
    return float(np.mean((y >= lo) & (y <= hi)) * 100)


def fit_q(Xtr, ytr, Xte, q, rounds=700):
    p = dict(load_tuned()[0], objective="quantile", alpha=q, metric="quantile")
    m = lgb.train(p, lgb.Dataset(Xtr, ytr, categorical_feature=CATEGORICAL),
                  num_boost_round=rounds)
    return np.clip(m.predict(Xte), 0, None)


def main():
    df = build(verbose=False)
    df = df[(df.Open == 1) & df.Sales.notna()].reset_index(drop=True)
    # Sales.notna() drops reindexed gap rows (closed-for-refurbishment
    # blocks). They exist only to keep lag shifts calendar-aligned.
    max_date = df.Date.max()

    # Calibration split: fit quantiles on data before the calibration window,
    # measure coverage on a held-out 42-day window that the model never saw,
    # then evaluate the chosen setting on the final (test) window.
    test_start = max_date - pd.Timedelta(days=HORIZON - 1)
    cal_start = test_start - pd.Timedelta(days=HORIZON)

    fit_mask = df.Date < cal_start
    cal_mask = (df.Date >= cal_start) & (df.Date < test_start)
    test_mask = df.Date >= test_start

    print(f"fit    < {cal_start.date()}")
    print(f"calib  {cal_start.date()} .. {(test_start - pd.Timedelta(days=1)).date()}")
    print(f"test   {test_start.date()} .. {max_date.date()}\n")

    fold = add_store_dow_profile(df.copy(), fit_mask)
    tr, cal, te = fold.loc[fit_mask], fold.loc[cal_mask], fold.loc[test_mask]
    Xtr, ytr = tr[FEATURES], tr.Sales.values
    Xcal, ycal = cal[FEATURES], cal.Sales.values
    Xte, yte = te[FEATURES], te.Sales.values

    # --- Option A: simply widen the nominal quantile levels ----------------
    print("Option A -- widen nominal quantile levels (measured on calib window)")
    results = []
    for lo_q, hi_q in LEVEL_GRID:
        lo = fit_q(Xtr, ytr, Xcal, lo_q)
        hi = fit_q(Xtr, ytr, Xcal, hi_q)
        cov = coverage(ycal, lo, hi)
        width = float(np.mean(hi - lo))
        results.append(dict(lo_q=lo_q, hi_q=hi_q, coverage=cov, width=width))
        print(f"  q{lo_q:.3f}-q{hi_q:.3f}: coverage {cov:5.1f}%  mean width {width:7.1f}")

    # --- Option B: conformal adjustment of the P10-P90 band -----------------
    # Scale the band by the factor that would have achieved 80% on the
    # calibration window, then apply that factor unchanged to the test window.
    print("\nOption B -- conformal scaling of the q0.1-q0.9 band")
    lo_c = fit_q(Xtr, ytr, Xcal, 0.10)
    hi_c = fit_q(Xtr, ytr, Xcal, 0.90)
    mid_c = fit_q(Xtr, ytr, Xcal, 0.50)

    # Nonconformity: how many half-band widths away each actual falls.
    half = np.maximum((hi_c - lo_c) / 2, 1e-6)
    score = np.abs(ycal - mid_c) / half
    factor = float(np.quantile(score, 0.80))
    print(f"  conformal scale factor from calib window: {factor:.3f}")

    # --- Evaluate both options on the untouched test window ----------------
    print("\nEvaluating on the held-out test window")
    best_a = max(results, key=lambda r: -abs(r["coverage"] - 80))
    lo_a = fit_q(Xtr, ytr, Xte, best_a["lo_q"])
    hi_a = fit_q(Xtr, ytr, Xte, best_a["hi_q"])
    cov_a = coverage(yte, lo_a, hi_a)
    print(f"  A: q{best_a['lo_q']:.3f}-q{best_a['hi_q']:.3f} -> coverage {cov_a:.1f}%  "
          f"width {np.mean(hi_a - lo_a):.1f}")

    lo_t = fit_q(Xtr, ytr, Xte, 0.10)
    hi_t = fit_q(Xtr, ytr, Xte, 0.90)
    mid_t = fit_q(Xtr, ytr, Xte, 0.50)
    half_t = np.maximum((hi_t - lo_t) / 2, 1e-6)
    lo_b = np.clip(mid_t - factor * half_t, 0, None)
    hi_b = mid_t + factor * half_t
    cov_b = coverage(yte, lo_b, hi_b)
    print(f"  B: conformal x{factor:.3f}      -> coverage {cov_b:.1f}%  "
          f"width {np.mean(hi_b - lo_b):.1f}")

    print(f"\n  baseline q0.1-q0.9 (uncalibrated) -> coverage "
          f"{coverage(yte, lo_t, hi_t):.1f}%  width {np.mean(hi_t - lo_t):.1f}")

    winner = "conformal" if abs(cov_b - 80) < abs(cov_a - 80) else "wider_levels"
    print(f"\nChosen: {winner}")

    out = dict(
        nominal_coverage=80,
        uncalibrated_coverage=round(coverage(yte, lo_t, hi_t), 2),
        option_a_levels=best_a,
        option_a_test_coverage=round(cov_a, 2),
        conformal_factor=round(factor, 4),
        option_b_test_coverage=round(cov_b, 2),
        chosen=winner,
        pinball_q50=round(pinball(yte, mid_t, 0.5), 3),
    )
    (OUTPUT / "calibration.json").write_text(json.dumps(out, indent=2))
    print(f"\nWritten to {OUTPUT / 'calibration.json'}")


if __name__ == "__main__":
    main()
