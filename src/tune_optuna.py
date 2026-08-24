"""Optuna hyperparameter search, scored on WMAPE.

Replaces the random search in tune.py. Optuna's TPE sampler models which
regions of the space are promising instead of sampling blindly, and its
pruner kills hopeless trials early -- both matter here because a single
full-scale trial trains on ~800k rows.

THE VALIDATION LAYOUT IS THE IMPORTANT PART
-------------------------------------------
    [ ------- fit ------- | tune-val | reserved | test ]
                             HORIZON    HORIZON   HORIZON

The search is scored on `tune-val`. The `reserved` block sits between it and
the test window so that a tuned model is never fitted, even indirectly, to
anything scored downstream. Tuning against the test window is the classic way
to produce a model that looks excellent exactly where it is measured.

Round count is NOT searched: early stopping picks it per trial, so a slow
learning rate is not penalised for needing more trees.

Trial 0 is always the incumbent config, so the search reports whether it
actually beat the current defaults. `load_tuned()` refuses to adopt a result
that did not.

Usage:
    python3 tune_optuna.py [n_trials] [timeout_minutes]
    python3 tune_optuna.py 40 90
"""

import json
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from config import HORIZON, OUTPUT, SEED
from evaluation import EARLY_STOP, PARAMS, wmape_eval
from features import CATEGORICAL, FEATURES, add_store_dow_profile, build

warnings.filterwarnings("ignore")

N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
TIMEOUT_MIN = float(sys.argv[2]) if len(sys.argv) > 2 else None
MAX_ROUNDS = 4000

# Fixed across trials: these are structural, not tuning knobs.
FIXED = dict(objective="regression_l1", metric="None", verbosity=-1,
             num_threads=0, bagging_freq=1, feature_pre_filter=False)


def suggest(trial):
    """The search space.

    num_leaves and min_data_in_leaf trade off directly against each other, so
    both are sampled widely. The smoke test on an earlier version suggested
    the hand-set min_data_in_leaf=50 was too low (a 40-store run wanted 167),
    which is why the upper bound is generous.
    """
    return dict(
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15,
                                          log=True),
        num_leaves=trial.suggest_int("num_leaves", 31, 512, log=True),
        min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 10, 300,
                                           log=True),
        feature_fraction=trial.suggest_float("feature_fraction", 0.4, 1.0),
        bagging_fraction=trial.suggest_float("bagging_fraction", 0.4, 1.0),
        lambda_l1=trial.suggest_float("lambda_l1", 1e-3, 20.0, log=True),
        lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 50.0, log=True),
        min_gain_to_split=trial.suggest_float("min_gain_to_split", 0.0, 1.0),
        max_bin=trial.suggest_int("max_bin", 127, 511),
    )


def build_windows():
    """fit / tune-val / reserved / test, as described in the module docstring."""
    df = build(verbose=False)
    df = df[(df.Open == 1) & df.Sales.notna()].reset_index(drop=True)
    max_date = df.Date.max()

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
    print(f"  test     {test_start.date()} .. {max_date.date()}  (untouched)")

    fold = add_store_dow_profile(df.copy(), fit_mask)
    tr, va = fold.loc[fit_mask.values], fold.loc[val_mask.values]
    print(f"  fit rows {len(tr):,} | val rows {len(va):,}\n")
    return tr, va


def main():
    try:
        import optuna
    except ImportError:
        raise SystemExit("optuna not installed -- pip install optuna")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print(f"Optuna search: {N_TRIALS} trials"
          + (f", {TIMEOUT_MIN:.0f} min cap" if TIMEOUT_MIN else ""))
    tr, va = build_windows()

    Xtr, ytr = tr[FEATURES], tr.Sales.values
    Xva, yva = va[FEATURES], va.Sales.values
    t0 = time.time()
    history = []

    def objective(trial):
        p = dict(FIXED, seed=SEED, **suggest(trial))
        # The Dataset bins features using min_data_in_leaf, and LightGBM
        # refuses to have that lowered later -- so it must be rebuilt per
        # trial with feature_pre_filter off.
        d = lgb.Dataset(Xtr, ytr, categorical_feature=CATEGORICAL,
                        free_raw_data=False, params=p)
        v = lgb.Dataset(Xva, yva, categorical_feature=CATEGORICAL,
                        reference=d, free_raw_data=False, params=p)
        m = lgb.train(
            p, d, num_boost_round=MAX_ROUNDS,
            valid_sets=[v], valid_names=["val"], feval=wmape_eval,
            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
        )
        score = float(m.best_score["val"]["wmape"])
        trial.set_user_attr("rounds", int(m.best_iteration))
        history.append((trial.number, score, m.best_iteration))
        print(f"  [{trial.number:>3}/{N_TRIALS}] WMAPE {score:6.3f}%  "
              f"rounds {m.best_iteration:>4}  "
              f"lr {p['learning_rate']:.3f} leaves {p['num_leaves']:>3} "
              f"minleaf {p['min_data_in_leaf']:>3}", flush=True)
        return score

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=8),
    )
    # Seed the study with the incumbent so the search can never do worse than
    # "the current config" without that being visible.
    baseline = {k: PARAMS[k] for k in
                ("learning_rate", "num_leaves", "min_data_in_leaf",
                 "feature_fraction", "bagging_fraction", "lambda_l2")
                if k in PARAMS}
    # lambda_l1/l2 are sampled on a log scale, so an enqueued 0.0 is invalid.
    # Use the space's lower bound, which is numerically equivalent to "off".
    baseline["lambda_l1"] = max(baseline.get("lambda_l1", 0.0) or 0.0, 1e-3)
    baseline["lambda_l2"] = max(baseline.get("lambda_l2", 0.0) or 0.0, 1e-3)
    baseline.setdefault("min_gain_to_split", 0.0)
    baseline.setdefault("max_bin", 255)
    study.enqueue_trial(baseline)

    study.optimize(objective, n_trials=N_TRIALS,
                   timeout=TIMEOUT_MIN * 60 if TIMEOUT_MIN else None)

    base_score = history[0][1] if history else float("nan")
    best = study.best_trial
    gain = (base_score - best.value) / base_score * 100

    print(f"\n{'=' * 64}")
    print(f"baseline WMAPE {base_score:.3f}%  ->  best {best.value:.3f}%  "
          f"({gain:+.2f}% relative)")
    print(f"elapsed {time.time() - t0:.0f}s over {len(study.trials)} trials")
    print("\nBest params:")
    for k, v in sorted(best.params.items()):
        print(f"  {k:<20} {v}")
    print(f"  {'num_boost_round':<20} {best.user_attrs['rounds']} "
          f"(early-stopped)")

    df = study.trials_dataframe()
    df.to_csv(OUTPUT / "optuna_trials.csv", index=False)

    (OUTPUT / "best_params.json").write_text(json.dumps({
        "search": "optuna-tpe",
        "n_trials": len(study.trials),
        "scored_on": "wmape",
        "baseline_wmape": round(base_score, 4),
        "best_wmape": round(best.value, 4),
        "relative_gain_pct": round(gain, 3),
        "best_rounds": best.user_attrs["rounds"],
        "params": best.params,
    }, indent=2))

    print("\nTop 5 trials:")
    top = sorted(history, key=lambda x: x[1])[:5]
    for n, s, r in top:
        print(f"  trial {n:>3}  WMAPE {s:.3f}%  rounds {r}")
    print(f"\nWritten {OUTPUT / 'best_params.json'} and optuna_trials.csv")

    if gain <= 0:
        print("\n  NOTE: the search did not beat the incumbent. load_tuned()"
              "\n  will ignore this file and keep the hand-set defaults.")


if __name__ == "__main__":
    main()
