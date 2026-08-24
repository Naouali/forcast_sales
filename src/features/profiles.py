"""Per-fold store profiles. MUST be fit on training rows only.

store_dow_mean is the single strongest feature (31.2% of gain). Computing it
over the full frame would leak test sales into a training feature -- severe
and invisible in the metrics."""

import numpy as np
import pandas as pd

from config import RECENT_WINDOW, SEED


def add_store_cluster(df, tr, k=6):
    """Cluster stores by demand shape. NOT USED -- kept for reference.

    MEASURED RESULT: no effect. 3-fold A/B on 250 stores gave 7.726% WMAPE
    without these features and 7.727% with them (+0.001pp), split across
    folds -- the signature of a feature carrying no information.

    The reason is structural: `Store` is already a categorical with 1,115
    levels, alongside per-store profiles (store_dow_mean, store_mean,
    dow_index) and recency-weighted levels. The model therefore knows each
    store at FULL resolution already; a cluster label can only compress
    information it holds exactly. Clustering pays off when store identity is
    unavailable or histories are too short to profile individually -- neither
    applies here with 2.5 years per store.

    Re-enable by adding the four features back to FEATURES and calling this
    from add_store_dow_profile. Worth retrying if stores are added with little
    or no history, which is where cross-store borrowing would actually help.

    Original docstring follows.

    Cluster stores by the SHAPE of their demand, recomputed per fold.

    The model already knows each store individually (`Store` is categorical
    with 1,115 levels, plus per-store profiles), so a cluster label only earns
    its place if it helps stores generalise to situations THEY have not seen
    but similar stores have -- e.g. a store with thin history meeting its
    first Christmas.

    Two design constraints, both learned the hard way elsewhere in this
    pipeline:

    1. Fitted on `tr` (training rows of THIS fold) only. A cluster fitted on
       the full frame would leak holdout information into training features.

    2. Recomputed every fold rather than frozen once. Store behaviour
       changes -- a store that starts opening on Sundays, or shifts its
       weekday profile, must be able to move clusters. A static label cannot
       drift; it can only become wrong. (Same reason recency-weighted store
       levels beat all-time means here: corr 0.987 vs 0.968.)

    Sunday handling is the concrete case: only 33 of 1,115 stores ever open
    on a Sunday, so that column is NaN for the rest. NaN here does not mean
    "unknown" -- it means "no Sunday trade" -- so it is filled with 0.0 and
    paired with an explicit `opens_sunday` indicator. Dropping those rows
    would have discarded 1,082 of 1,115 stores over a single column.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    prof = tr.pivot_table(index="Store", columns="dow", values="Sales",
                          aggfunc="mean")
    prof = prof.div(prof.mean(axis=1), axis=0)          # shape, not size
    prof.columns = [f"_d{c}" for c in prof.columns]
    # A store absent on some weekday does not trade then; 0 is the value, and
    # the indicator preserves "is this a store that trades that day at all".
    for c in prof.columns:
        if prof[c].isna().any():
            prof[f"{c}_open"] = prof[c].notna().astype(float)
            prof[c] = prof[c].fillna(0.0)

    lift = tr.groupby(["Store", "Promo"]).Sales.mean().unstack()
    if lift.shape[1] == 2:
        prof["_promo_lift"] = (lift[1] / lift[0].replace(0, np.nan))

    mon = tr.pivot_table(index="Store", columns=tr.Date.dt.month,
                         values="Sales", aggfunc="mean")
    mon = mon.div(mon.mean(axis=1), axis=0)
    mon.columns = [f"_m{c}" for c in mon.columns]
    prof = prof.join(mon)

    # Median fill keeps every store in the clustering; none are dropped.
    prof = prof.fillna(prof.median()).fillna(0.0)

    n_k = min(k, max(2, len(prof) // 10))
    labels = KMeans(n_clusters=n_k, n_init=10, random_state=SEED).fit_predict(
        StandardScaler().fit_transform(prof.values))
    lab = pd.Series(labels, index=prof.index, name="store_cluster")

    df = df.merge(lab, on="Store", how="left")
    df["store_cluster"] = df.store_cluster.fillna(-1).astype(int)

    # Cluster-level weekday profile: what stores LIKE this one do on this day.
    tr2 = tr.merge(lab, on="Store", how="left")
    cl_dow = (tr2.groupby(["store_cluster", "dow"]).Sales.mean()
              .rename("cluster_dow_mean"))
    df = df.merge(cl_dow, on=["store_cluster", "dow"], how="left")
    # Express it as a shape so it is comparable across store sizes.
    cl_mean = tr2.groupby("store_cluster").Sales.mean().rename("_cl_mean")
    df = df.merge(cl_mean, on="store_cluster", how="left")
    df["cluster_dow_index"] = (
        df.cluster_dow_mean / df._cl_mean.replace(0, np.nan))
    df["store_vs_cluster"] = df.store_mean / df._cl_mean.replace(0, np.nan)
    df.drop(columns=["_cl_mean"], inplace=True)
    return df


def add_store_dow_profile(df, train_mask):
    """Per-store weekday means, computed on training rows only.

    Fitting these on the full frame would leak holdout information into the
    training features, so the statistics come exclusively from train_mask.
    """
    tr = df.loc[train_mask & (df.Open == 1)]

    store_dow = tr.groupby(["Store", "dow"]).Sales.mean().rename("store_dow_mean")
    store_mean = tr.groupby("Store").Sales.mean().rename("store_mean")
    store_med = tr.groupby("Store").Sales.median().rename("store_median")

    df = df.merge(store_dow, on=["Store", "dow"], how="left")
    df = df.merge(store_mean, on="Store", how="left")
    df = df.merge(store_med, on="Store", how="left")

    # Recent-window equivalents. A store's recent level tracks its future
    # level better than its all-time mean does, so give the model both and
    # let it weigh them. Both come from train_mask only.
    cutoff = tr.Date.max() - pd.Timedelta(days=RECENT_WINDOW)
    rec = tr[tr.Date > cutoff]
    if len(rec) and rec.Store.nunique() > 1:
        df = df.merge(
            rec.groupby("Store").Sales.mean().rename("store_mean_recent"),
            on="Store", how="left")
        df = df.merge(
            rec.groupby(["Store", "dow"]).Sales.mean().rename("store_dow_mean_recent"),
            on=["Store", "dow"], how="left")
    else:  # degenerate fold -- fall back to the all-time figures
        df["store_mean_recent"] = df.store_mean
        df["store_dow_mean_recent"] = df.store_dow_mean

    # Fill stores absent from the recent window (e.g. long closures).
    df["store_mean_recent"] = df.store_mean_recent.fillna(df.store_mean)
    df["store_dow_mean_recent"] = df.store_dow_mean_recent.fillna(df.store_dow_mean)

    # Direction of travel: recent level vs all-time level, per store. A value
    # above 1 means the store has been running hotter than its own history.
    df["store_drift"] = df.store_mean_recent / df.store_mean.replace(0, np.nan)
    df["store_dow_drift"] = (
        df.store_dow_mean_recent / df.store_dow_mean.replace(0, np.nan)
    )

    # How much this weekday over/under-performs the store's own baseline.
    df["dow_index"] = df.store_dow_mean / df.store_mean.replace(0, np.nan)

    return df
