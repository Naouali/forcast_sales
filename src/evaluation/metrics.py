"""Error metrics.

WMAPE is the headline: it weights by revenue, so a miss on a busy Saturday
costs more than the same relative miss on a quiet Monday, and unlike
MAPE/sMAPE it is not distorted by low-volume days.

Note WMAPE's denominator is CONSTANT w.r.t. predictions, so minimising WMAPE
is exactly minimising total absolute error -- which regression_l1 already
does. Making WMAPE the EVAL metric (early stopping) is what changes model
selection. See README section 7.1.
"""

import numpy as np


def mae(a, p):
    return float(np.mean(np.abs(a - p)))


def rmse(a, p):
    return float(np.sqrt(np.mean((a - p) ** 2)))


def smape(a, p):
    d = (np.abs(a) + np.abs(p)) / 2
    m = d > 0
    return float(np.mean(np.abs(a[m] - p[m]) / d[m]) * 100)


def wmape(a, p):
    """Weighted MAPE: total absolute error as a share of total actual volume.

    The headline accuracy metric here. Unlike MAPE/sMAPE it is not distorted
    by low-volume days, and it weights by revenue -- a miss on a busy Saturday
    counts more than the same relative miss on a quiet Monday, which is how
    the business actually experiences forecast error.
    """
    denom = np.sum(np.abs(a))
    return float(np.sum(np.abs(a - p)) / denom * 100) if denom > 0 else np.nan


def pinball(a, p, q):
    d = a - p
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def wmape_eval(preds, dataset):
    """LightGBM custom eval: WMAPE. Lower is better.

    Returned as (name, value, is_higher_better) per the LightGBM feval API.
    """
    y = dataset.get_label()
    denom = np.sum(np.abs(y))
    v = np.sum(np.abs(y - preds)) / denom * 100 if denom > 0 else np.nan
    return "wmape", v, False
