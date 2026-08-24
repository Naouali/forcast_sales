"""LightGBM parameters and fitting with WMAPE-driven early stopping.

Early stopping validates on the last 42 days of TRAINING, never the test
fold -- stopping on test data tunes the model to the data used to score it.
The model is then refit on the full training window for the chosen number of
rounds. See README section 6.2.

MAX_ROUNDS was raised from 3000 after a full-scale fold stopped at 2978,
i.e. it hit the cap rather than converging (section 7.3).
"""

import json

import lightgbm as lgb

from config import OUTPUT, SEED
from features import CATEGORICAL
from .metrics import wmape_eval

MAX_ROUNDS = 6000
EARLY_STOP = 100

PARAMS = dict(
    # WMAPE = sum|y-yhat| / sum|y|. The denominator does not depend on the
    # predictions, so minimising WMAPE is *exactly* minimising total absolute
    # error -- which is what L1 already does. The objective therefore stays
    # regression_l1; making WMAPE the eval metric is what actually changes
    # model selection (early stopping now stops on WMAPE, not MAE).
    objective="regression_l1",
    metric="None",  # suppress built-ins; wmape_eval below is authoritative
    learning_rate=0.05,
    num_leaves=128,
    min_data_in_leaf=50,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    num_threads=0,
    verbosity=-1,
    seed=SEED,
)


def load_tuned(params=None):
    """Overlay tuned params from output/best_params.json when it exists.

    Tuning is optional: the pipeline runs with the hand-set defaults above if
    tune.py has never been run. Only keys present in the file are overridden,
    so the defaults still govern anything the search did not cover.
    """
    p = dict(params or PARAMS)
    path = OUTPUT / "best_params.json"
    if path.exists():
        try:
            blob = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            print("  ! best_params.json unreadable -- using defaults")
            return p, None
        # Only adopt the tuned set if it actually beat the baseline.
        if blob.get("relative_gain_pct", 0) > 0:
            p.update(blob.get("params", {}))
            return p, blob
        print("  tuning did not beat baseline -- using defaults")
    return p, None


def fit_model(Xtr, ytr, Xval=None, yval=None, params=None, rounds=None):
    """Train with WMAPE-driven early stopping when a validation set is given.

    Without a validation set there is nothing to early-stop on, so a fixed
    round count is used. The objective is L1 either way -- see PARAMS.
    """
    p = dict(params) if params is not None else load_tuned()[0]
    dtrain = lgb.Dataset(Xtr, ytr, categorical_feature=CATEGORICAL,
                         free_raw_data=False)
    if Xval is None:
        return lgb.train(p, dtrain, num_boost_round=rounds or 900,
                         feval=wmape_eval), None

    dval = lgb.Dataset(Xval, yval, categorical_feature=CATEGORICAL,
                       reference=dtrain, free_raw_data=False)
    model = lgb.train(
        p, dtrain,
        num_boost_round=rounds or MAX_ROUNDS,
        valid_sets=[dval], valid_names=["val"],
        feval=wmape_eval,
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
    )
    return model, model.best_iteration
