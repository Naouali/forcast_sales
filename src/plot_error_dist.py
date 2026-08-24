"""Error distribution across all stores.

Six views, because "the error distribution" means different things depending
on whether you care about a single day, a single store, or the chain:

  1. per-store WMAPE       who is hard to forecast?
  2. daily % error         the shape of a single day's error
  3. error vs store size   does the model fail on small or large stores?
  4. bias per store        systematic over/under-forecasting
  5. per-store-week        volatility within a store
  6. error by weekday      which days are hardest?
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from config import OUTPUT

INK = "#1f2933"
BLUE = "#2f6f9f"
ORANGE = "#c2410c"
GREY = "#9aa5b1"
GRID = "#e4e7eb"


def style(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)


def main():
    p = pd.read_csv(OUTPUT / "predictions.csv", parse_dates=["Date"],
                    dtype={"fold": str})
    p = p[p.fold.str.isdigit()].copy()
    p["abs_err"] = (p.Sales - p.pred).abs()
    p["err_pct"] = (p.pred - p.Sales) / p.Sales.replace(0, np.nan) * 100

    st = p.groupby("Store").apply(
        lambda x: pd.Series({
            "wmape": x.abs_err.sum() / x.Sales.sum() * 100,
            "bias": (x.pred.sum() - x.Sales.sum()) / x.Sales.sum() * 100,
            "mean_sales": x.Sales.mean(),
        })
    )
    overall = p.abs_err.sum() / p.Sales.sum() * 100

    iso = p.Date.dt.isocalendar()
    p["yw"] = iso.year.astype(str) + "-W" + iso.week.astype(str).str.zfill(2)
    sw = p.groupby(["Store", "yw"]).apply(
        lambda x: x.abs_err.sum() / x.Sales.sum() * 100).rename("wmape")
    sw = sw.reset_index()
    n_days = p.groupby(["Store", "yw"]).size().values
    sw = sw[n_days >= 5]

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.26)

    # 1. per-store WMAPE
    ax = fig.add_subplot(gs[0, 0])
    ax.hist(st.wmape, bins=45, color=BLUE, alpha=0.85)
    ax.axvline(overall, color=ORANGE, lw=1.6,
               label=f"overall {overall:.2f}%")
    ax.axvline(st.wmape.median(), color=INK, lw=1.2, ls="--",
               label=f"median {st.wmape.median():.2f}%")
    ax.set_xlabel("Store WMAPE (%)", color=INK, fontsize=9.5)
    ax.set_ylabel("Stores", color=INK, fontsize=9.5)
    ax.set_title(f"Per-store WMAPE  (n={len(st):,})", color=INK,
                 fontsize=11.5, weight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8)
    style(ax)

    # 2. daily % error
    ax = fig.add_subplot(gs[0, 1])
    e = p.err_pct.dropna()
    e = e[e.between(-60, 60)]
    ax.hist(e, bins=70, color=BLUE, alpha=0.85)
    ax.axvline(0, color=ORANGE, lw=1.5)
    ax.axvline(e.median(), color=INK, lw=1.2, ls="--",
               label=f"median {e.median():+.2f}%")
    ax.set_xlabel("Daily forecast error (%)", color=INK, fontsize=9.5)
    ax.set_ylabel("Store-days", color=INK, fontsize=9.5)
    ax.set_title("Daily error  (clipped ±60%)", color=INK, fontsize=11.5,
                 weight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8)
    style(ax)

    # 3. error vs store size -- is the model worse on small stores?
    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(st.mean_sales / 1e3, st.wmape, s=9, alpha=0.35, color=BLUE,
               edgecolors="none")
    ax.axhline(overall, color=ORANGE, lw=1.3, ls="--")
    r = np.corrcoef(st.mean_sales, st.wmape)[0, 1]
    ax.set_xlabel("Mean daily sales (thousands)", color=INK, fontsize=9.5)
    ax.set_ylabel("Store WMAPE (%)", color=INK, fontsize=9.5)
    ax.set_title(f"Error vs store size  (r = {r:+.3f})", color=INK,
                 fontsize=11.5, weight="bold", loc="left")
    style(ax)

    # 4. bias -- systematic over/under-forecasting per store
    ax = fig.add_subplot(gs[1, 0])
    ax.hist(st.bias.clip(-30, 30), bins=50, color=BLUE, alpha=0.85)
    ax.axvline(0, color=ORANGE, lw=1.5)
    ax.axvline(st.bias.median(), color=INK, lw=1.2, ls="--",
               label=f"median {st.bias.median():+.2f}%")
    ax.set_xlabel("Store bias (%)  — negative = under-forecast", color=INK,
                  fontsize=9.5)
    ax.set_ylabel("Stores", color=INK, fontsize=9.5)
    ax.set_title("Systematic bias per store", color=INK, fontsize=11.5,
                 weight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8)
    style(ax)

    # 5. per-store-week volatility
    ax = fig.add_subplot(gs[1, 1])
    ax.hist(sw.wmape.clip(0, 50), bins=60, color=BLUE, alpha=0.85)
    ax.axvline(sw.wmape.median(), color=INK, lw=1.2, ls="--",
               label=f"median {sw.wmape.median():.2f}%")
    over = (sw.wmape > 25).mean() * 100
    ax.set_xlabel("Store-week WMAPE (%)", color=INK, fontsize=9.5)
    ax.set_ylabel("Store-weeks", color=INK, fontsize=9.5)
    ax.set_title(f"Per store-week  ({over:.1f}% exceed 25%)", color=INK,
                 fontsize=11.5, weight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8)
    style(ax)

    # 6. error by weekday
    ax = fig.add_subplot(gs[1, 2])
    names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dw = p.groupby("dow").apply(
        lambda x: x.abs_err.sum() / x.Sales.sum() * 100)
    ax.bar(range(len(dw)), dw.values, color=BLUE, width=0.65)
    ax.axhline(overall, color=ORANGE, lw=1.3, ls="--",
               label=f"overall {overall:.2f}%")
    ax.set_xticks(range(len(dw)))
    ax.set_xticklabels([names[i] for i in dw.index], fontsize=9)
    ax.set_ylabel("WMAPE (%)", color=INK, fontsize=9.5)
    ax.set_title("Error by weekday", color=INK, fontsize=11.5,
                 weight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8)
    style(ax)

    fig.suptitle(
        f"Forecast error distribution — {p.Store.nunique():,} stores, "
        f"{len(p):,} store-days, overall WMAPE {overall:.2f}%",
        fontsize=13, weight="bold", color=INK, x=0.5, y=0.975)
    fig.savefig(OUTPUT / "error_distribution.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    print(f"Written {OUTPUT / 'error_distribution.png'}")
    print(f"  overall WMAPE {overall:.2f}% | store median "
          f"{st.wmape.median():.2f}% | p95 {st.wmape.quantile(.95):.2f}%")
    print(f"  daily error median {e.median():+.2f}% | "
          f"store bias median {st.bias.median():+.2f}%")
    print(f"  corr(store size, WMAPE) = {r:+.3f}")


if __name__ == "__main__":
    main()
