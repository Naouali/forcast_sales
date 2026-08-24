"""Rolling-origin backtest: LightGBM vs seasonal-naive and weekday-mean.

Metrics and fitting helpers now live in the `evaluation` package; they are
re-exported here so existing imports keep working.

Fold layout (README section 6.1): the cutoff walks backward 42 days at a
time. Two extra seasonal origins exist because the consecutive folds contain
ZERO back-to-school and ZERO Christmas days -- the data ends mid-summer, so
those features would otherwise ship unmeasured. They are reported separately
so they cannot shift the headline number.
"""

import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import HORIZON, OUTPUT, SEED, SHOW_BASELINES
from features import CATEGORICAL, FEATURES, add_store_dow_profile, build
from evaluation import (
    EARLY_STOP, MAX_ROUNDS, PARAMS,
    fit_model, load_tuned, mae, pinball, rmse, smape, wmape, wmape_eval,
)

warnings.filterwarnings("ignore", category=UserWarning)

# Three consecutive 42-day origins. A single split would make the estimate
# hostage to whatever happened in one particular six-week window.
N_FOLDS = 3

# The data ends 2015-07-31, mid-summer, so the consecutive folds above contain
# summer break but no back-to-school period at all. This extra origin lands on
# autumn 2014 so the back-to-school regime is actually measured rather than
# assumed. Set to None to skip.
EXTRA_ORIGINS = ["2014-10-15", "2014-12-01"]
# 2014-12-01 origin covers 2014-12-01..2015-01-11, i.e. the Christmas run-up
# and the days after. Without it NO fold contains a Christmas at all (the
# consecutive folds run Mar-Jul 2015), so the xmas_* features would ship
# entirely unmeasured. Note only two Christmases exist in this data, so this
# is one observation -- weaker evidence than the Easter features have.
QUANTILES = [0.1, 0.5, 0.9]

# Rounds to train when no validation set is available, and the early-stopping
# budget when one is. Early stopping is driven by WMAPE.
# Raised from 3000: a full-scale fold stopped at 2978, i.e. it hit the cap
# rather than converging, so the cap was truncating training rather than

def prep_fold(df, train_mask, test_mask):
    """Attach train-only store profiles, then split. Order matters: the
    profile statistics must never see the test window."""
    fold = add_store_dow_profile(df.copy(), train_mask)
    return fold.loc[train_mask], fold.loc[test_mask]


def main():
    _, tuned = load_tuned()
    if tuned:
        print(f"Using tuned params from best_params.json "
              f"(val WMAPE {tuned['best_wmape']:.3f}%, "
              f"{tuned['relative_gain_pct']:+.2f}% vs baseline)")
    else:
        print("Using default params (run tune.py to search)")

    print("Building features...")
    df = build()

    # Closed days are deterministic (Sales == 0) and would otherwise dominate
    # the error metrics. Forecast open days; multiply by the known calendar.
    df = df[(df.Open == 1) & df.Sales.notna()].reset_index(drop=True)
    # Sales.notna() drops reindexed gap rows (closed-for-refurbishment
    # blocks). They exist only to keep lag shifts calendar-aligned.
    print(f"  {len(df):,} open-day rows, {df.Date.min().date()} -> {df.Date.max().date()}")

    max_date = df.Date.max()
    rows, importances, fold_frames, chosen_rounds = [], [], [], {}

    # Fold 0 is the most recent window; each earlier fold steps back 42 days.
    origins = [
        (f, max_date - pd.Timedelta(days=HORIZON * f)) for f in range(N_FOLDS)
    ]
    for i, d in enumerate(EXTRA_ORIGINS or []):
        origins.append((f"autumn{i}", pd.Timestamp(d) + pd.Timedelta(days=HORIZON - 1)))

    for fold, test_end in origins:
        test_start = test_end - pd.Timedelta(days=HORIZON - 1)
        train_mask = df.Date < test_start
        test_mask = (df.Date >= test_start) & (df.Date <= test_end)

        tr, te = prep_fold(df, train_mask, test_mask)
        print(f"\nFold {fold}: train<{test_start.date()} ({len(tr):,}) | "
              f"test {test_start.date()}..{test_end.date()} ({len(te):,})")

        # Early stopping needs a validation set that is NOT the test fold --
        # stopping on the test window would tune the model to the very data
        # used to score it. Hold out the last HORIZON days of training instead,
        # which also matches the 42-day-ahead task the model will face.
        val_start = test_start - pd.Timedelta(days=HORIZON)
        inner = tr[tr.Date < val_start]
        val = tr[tr.Date >= val_start]

        Xte, yte = te[FEATURES], te.Sales.values
        model, best_it = fit_model(
            inner[FEATURES], inner.Sales.values,
            val[FEATURES], val.Sales.values,
        )
        val_wmape = model.best_score["val"]["wmape"]
        chosen_rounds[str(fold)] = int(best_it)
        print(f"    early stop @ {best_it} rounds (val WMAPE {val_wmape:.2f}%)")

        # Refit on the full training window (inner + val) for the same number
        # of rounds, so the final model uses all data up to the test start.
        Xtr, ytr = tr[FEATURES], tr.Sales.values
        model, _ = fit_model(Xtr, ytr, rounds=max(best_it, 50))
        pred = np.clip(model.predict(Xte), 0, None)

        # Baselines are optional (config.SHOW_BASELINES). Seasonal-naive at
        # 364 days is the honest bar -- it preserves both weekday alignment
        # and annual seasonality -- but once the model is settled it just
        # adds noise to the log.
        scored = [("LightGBM", pred)]
        if SHOW_BASELINES:
            sn = te.lag_364.fillna(te.store_dow_mean).fillna(ytr.mean()).values
            prof = te.store_dow_mean.fillna(ytr.mean()).values
            scored += [("SeasonalNaive364", sn), ("StoreDOWMean", prof)]

        for name, p in scored:
            rows.append(dict(fold=fold, model=name, mae=mae(yte, p),
                             rmse=rmse(yte, p), wmape=wmape(yte, p),
                             smape=smape(yte, p)))
            print(f"    {name:<18} MAE {mae(yte, p):>8.1f}  "
                  f"RMSE {rmse(yte, p):>8.1f}  WMAPE {wmape(yte, p):>6.2f}%  "
                  f"sMAPE {smape(yte, p):>6.2f}%")

        importances.append(pd.Series(
            model.feature_importance("gain"), index=FEATURES))
        fold_frames.append(te.assign(pred=pred)[
            ["Store", "Date", "Sales", "pred", "dow", "Promo", "SchoolHoliday",
             "is_state_holiday", "is_summer_break", "is_back_to_school",
             "is_short_break"]
        ].assign(fold=fold))

    res = pd.DataFrame(rows)
    print(f"\nEarly-stopping rounds per fold (WMAPE-driven): {chosen_rounds}")
    # Headline summary uses the consecutive recent folds only; the autumn
    # origin is a regime diagnostic and is reported separately so it cannot
    # quietly shift the headline number.
    main = res[res.fold.apply(lambda f: isinstance(f, int))]
    summary = (main.groupby("model")[["mae", "rmse", "wmape", "smape"]]
               .mean().sort_values("wmape"))

    print("\n" + "=" * 64)
    print(f"BACKTEST MEAN ACROSS {N_FOLDS} FOLDS ({HORIZON}-day horizon)")
    print("=" * 64)
    print(summary.round(2).to_string())

    extra = res[~res.fold.apply(lambda f: isinstance(f, int))]
    if len(extra):
        print(f"\nAutumn origin (back-to-school regime), reported separately:")
        print(extra.groupby("model")[["mae", "rmse", "wmape", "smape"]]
              .mean().sort_values("wmape").round(2).to_string())

    if SHOW_BASELINES and "SeasonalNaive364" in summary.index:
        best, base = summary.mae.iloc[0], summary.loc["SeasonalNaive364", "mae"]
        bw, basew = summary.wmape.iloc[0], summary.loc["SeasonalNaive364", "wmape"]
        print(f"\nBest model beats seasonal-naive by "
              f"{(1 - best / base) * 100:.1f}% MAE"
              f" / {(1 - bw / basew) * 100:.1f}% WMAPE")

    # Accuracy by school regime -- confirms the break features are doing work
    # where they were supposed to, rather than only improving the average.
    allp = pd.concat(fold_frames)
    print("\nWMAPE by school regime (LightGBM):")
    for label, m in [
        ("summer break", allp.is_summer_break == 1),
        ("back-to-school", allp.is_back_to_school == 1),
        ("short break", allp.is_short_break == 1),
        ("regular term", (allp.SchoolHoliday == 0) & (allp.is_back_to_school == 0)),
    ]:
        sub = allp[m]
        if len(sub):
            print(f"  {label:<16} n={len(sub):>7,}  "
                  f"WMAPE {wmape(sub.Sales.values, sub.pred.values):>6.2f}%")

    # ---- Quantile models for staffing (fit on the most recent fold) --------
    print("\nFitting quantile models for staffing bounds...")
    test_start = max_date - pd.Timedelta(days=HORIZON - 1)
    tr, te = prep_fold(df, df.Date < test_start, df.Date >= test_start)
    Xtr, ytr, Xte, yte = tr[FEATURES], tr.Sales.values, te[FEATURES], te.Sales.values

    qpred = {}
    for q in QUANTILES:
        qp = dict(PARAMS, objective="quantile", alpha=q, metric="quantile")
        m = lgb.train(qp, lgb.Dataset(Xtr, ytr, categorical_feature=CATEGORICAL),
                      num_boost_round=700)
        qpred[q] = np.clip(m.predict(Xte), 0, None)
        print(f"  q{q:.1f}  pinball loss {pinball(yte, qpred[q], q):>8.2f}")

    cover = float(np.mean((yte >= qpred[0.1]) & (yte <= qpred[0.9])) * 100)
    print(f"  P10-P90 empirical coverage: {cover:.1f}%  (nominal 80%)")

    # ---- Persist artifacts ------------------------------------------------
    imp = (pd.concat(importances, axis=1).mean(axis=1)
           .sort_values(ascending=False).rename("gain"))
    imp.to_csv(OUTPUT / "feature_importance.csv")
    res.to_csv(OUTPUT / "backtest_folds.csv", index=False)
    summary.to_csv(OUTPUT / "backtest_summary.csv")
    pd.concat(fold_frames).to_csv(OUTPUT / "predictions.csv", index=False)

    (OUTPUT / "metrics.json").write_text(json.dumps({
        "horizon_days": HORIZON,
        "n_folds": N_FOLDS,
        "summary": summary.round(3).to_dict(),
        "n_stores": int(df.Store.nunique()),
        "objective": "regression_l1 (== minimising global WMAPE)",
        "eval_metric": "wmape",
        "early_stop_rounds_per_fold": chosen_rounds,
        **({"uplift_vs_seasonal_naive_pct": round((1 - best / base) * 100, 2),
            "uplift_vs_seasonal_naive_wmape_pct": round((1 - bw / basew) * 100, 2)}
           if SHOW_BASELINES and "SeasonalNaive364" in summary.index else {}),
        "p10_p90_coverage_pct": round(cover, 2),
        "pinball": {str(q): round(pinball(yte, qpred[q], q), 3) for q in QUANTILES},
    }, indent=2))

    print("\nTop 12 features by gain:")
    print(imp.head(12).round(0).to_string())
    print(f"\nArtifacts written to {OUTPUT}")

    # Error analysis runs automatically so every training leaves a dated,
    # self-contained record in output/<YYYY-MM-DD>/. Failures here must never
    # lose a completed training run, hence the guard.
    try:
        from error_analysis import run as run_error_analysis
        run_error_analysis(pd.concat(fold_frames))
    except Exception as e:                       # noqa: BLE001
        print(f"  ! error analysis skipped ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
