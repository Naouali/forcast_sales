"""Hyperparameter search for the 42-day forecaster, scored on WMAPE.

Design notes:

* Search is scored on a *validation* window that is never the test fold, and
  never the calibration window used downstream. Tuning against the test data
  would produce a model that looks good exactly where it is measured.
* Round count is not searched -- early stopping picks it per candidate, so a
  slow learning rate is not penalised for needing more trees.
* Random search rather than grid: with 7 interacting parameters a grid wastes
  most of its budget on one dimension at a time.

Usage:
    python3 tune.py [n_trials]
"""

import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import HORIZON, OUTPUT, SEED
from features import CATEGORICAL, FEATURES, build, add_store_dow_profile
from train import EARLY_STOP, PARAMS, wmape, wmape_eval

N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
MAX_ROUNDS = 4000

# Ranges chosen around the current defaults. num_leaves and min_data_in_leaf
# trade off directly against each other, so both are sampled widely.
SPACE = {
    "learning_rate": ("logfloat", 0.015, 0.12),
    "num_leaves": ("int", 48, 512),
    "min_data_in_leaf": ("int", 10, 200),
    "feature_fraction": ("float", 0.5, 1.0),
    "bagging_fraction": ("float", 0.5, 1.0),
    "lambda_l1": ("logfloat", 1e-3, 10.0),
    "lambda_l2": ("logfloat", 1e-3, 20.0),
}


def sample(rng):
    out = {}
    for k, spec in SPACE.items():
        kind, lo, hi = spec
        if kind == "int":
            out[k] = int(rng.integers(lo, hi + 1))
        elif kind == "float":
            out[k] = float(rng.uniform(lo, hi))
        else:  # log-uniform
            out[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return out


def main():
    print(f"Building features ({N_TRIALS} trials)...")
    df = build(verbose=False)
    df = df[(df.Open == 1) & df.Sales.notna()].reset_index(drop=True)
    # Sales.notna() drops reindexed gap rows (closed-for-refurbishment
    # blocks). They exist only to keep lag shifts calendar-aligned.
    max_date = df.Date.max()

    # Layout, most recent last:
    #   [ ---- fit ---- | tune-val 42d | reserved 42d | test 42d ]
    # The reserved block keeps the tuning window clear of the calibration and
    # test windows used later, so a tuned model is not implicitly fitted to
    # anything downstream will score against.
    test_start = max_date - pd.Timedelta(days=HORIZON - 1)
    reserved_start = test_start - pd.Timedelta(days=HORIZON)
    val_start = reserved_start - pd.Timedelta(days=HORIZON)

    fit_mask = df.Date < val_start
    val_mask = (df.Date >= val_start) & (df.Date < reserved_start)

    print(f"  fit      < {val_start.date()}")
    print(f"  tune-val {val_start.date()} .. "
          f"{(reserved_start - pd.Timedelta(days=1)).date()}")
    print(f"  reserved {reserved_start.date()} .. "
          f"{(test_start - pd.Timedelta(days=1)).date()}  (untouched)")
    print(f"  test     {test_start.date()} .. {max_date.date()}  (untouched)\n")

    fold = add_store_dow_profile(df.copy(), fit_mask)
    tr, va = fold.loc[fit_mask], fold.loc[val_mask]
    Xtr, ytr = tr[FEATURES], tr.Sales.values
    Xva, yva = va[FEATURES], va.Sales.values
    print(f"  fit rows {len(tr):,} | val rows {len(va):,}")

    # A LightGBM Dataset bins features using the min_data_in_leaf it was
    # constructed with, and then refuses to have that value lowered. Since the
    # search varies min_data_in_leaf, feature_pre_filter must be off and the
    # Dataset must be rebuilt per trial (see build_sets below).
    def build_sets(p):
        dtr = lgb.Dataset(Xtr, ytr, categorical_feature=CATEGORICAL,
                          free_raw_data=False, params=p)
        dva = lgb.Dataset(Xva, yva, categorical_feature=CATEGORICAL,
                          reference=dtr, free_raw_data=False, params=p)
        return dtr, dva

    # Trial 0 is the current production config, so the search always reports
    # whether tuning actually beat the incumbent.
    baseline = {k: PARAMS[k] for k in SPACE if k in PARAMS}
    baseline.setdefault("lambda_l1", 0.0)
    trials, rng = [baseline], np.random.default_rng(SEED)
    trials += [sample(rng) for _ in range(N_TRIALS - 1)]

    results, best = [], None
    t0 = time.time()
    for i, cand in enumerate(trials):
        p = dict(PARAMS, **cand)
        p["metric"] = "None"
        p["feature_pre_filter"] = False
        dtrain, dval = build_sets(p)
        model = lgb.train(
            p, dtrain, num_boost_round=MAX_ROUNDS,
            valid_sets=[dval], valid_names=["val"], feval=wmape_eval,
            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
        )
        score = float(model.best_score["val"]["wmape"])
        rec = dict(trial=i, wmape=round(score, 4),
                   rounds=int(model.best_iteration),
                   **{k: round(v, 5) if isinstance(v, float) else v
                      for k, v in cand.items()})
        results.append(rec)

        tag = "baseline" if i == 0 else ""
        if best is None or score < best["wmape"]:
            best = rec
            tag = (tag + " *BEST*").strip()
        print(f"  [{i:>2}/{N_TRIALS}] WMAPE {score:6.3f}%  "
              f"rounds {model.best_iteration:>4}  "
              f"lr {cand['learning_rate']:.3f} leaves {cand['num_leaves']:>3} "
              f"minleaf {cand['min_data_in_leaf']:>3}  {tag}")

    res = pd.DataFrame(results).sort_values("wmape")
    res.to_csv(OUTPUT / "tuning_trials.csv", index=False)

    base_score = results[0]["wmape"]
    gain = (base_score - best["wmape"]) / base_score * 100
    print(f"\n{'=' * 64}")
    print(f"baseline WMAPE {base_score:.3f}%  ->  best {best['wmape']:.3f}%  "
          f"({gain:+.2f}% relative)")
    print(f"elapsed {time.time() - t0:.0f}s")
    print("\nBest params:")
    for k in SPACE:
        print(f"  {k:<20} {best[k]}")
    print(f"  {'num_boost_round':<20} {best['rounds']} (early-stopped)")

    print("\nTop 5 trials:")
    print(res.head(5).to_string(index=False))

    best_params = {k: best[k] for k in SPACE}
    (OUTPUT / "best_params.json").write_text(json.dumps({
        "search": "random",
        "n_trials": N_TRIALS,
        "scored_on": "wmape",
        "val_window": [str(val_start.date()),
                       str((reserved_start - pd.Timedelta(days=1)).date())],
        "baseline_wmape": base_score,
        "best_wmape": best["wmape"],
        "relative_gain_pct": round(gain, 3),
        "best_rounds": best["rounds"],
        "params": best_params,
    }, indent=2))
    print(f"\nWritten {OUTPUT / 'best_params.json'} and tuning_trials.csv")


if __name__ == "__main__":
    main()
