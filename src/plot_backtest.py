"""Actual vs backtested sales across every rolling origin.

Reads output/predictions.csv (written by train.py) and plots realised sales
against the 42-day-ahead backtest predictions the model made for those days.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from config import OUTPUT
from train import wmape

INK = "#1f2933"
ACTUAL = "#c2410c"
PRED = "#2f6f9f"
GRID = "#e4e7eb"
BAND = "#a8c8e0"

# The consecutive origins are contiguous in time; the autumn ones sit earlier
# and are shown separately so a time axis is not stitched across a gap.
MAIN = ["0", "1", "2"]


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
    main_p = p[p.fold.isin(MAIN)]
    aut_p = p[~p.fold.isin(MAIN)]

    daily = (main_p.groupby("Date")
             .agg(actual=("Sales", "sum"), pred=("pred", "sum"))
             .reset_index())

    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(3, 2, hspace=0.42, wspace=0.2,
                          height_ratios=[1.15, 1, 1])

    # ---- 1. Chain daily total across the whole backtest -------------------
    ax = fig.add_subplot(gs[0, :])
    ax.plot(daily.Date, daily.actual / 1e6, color=ACTUAL, lw=1.9, label="Actual")
    ax.plot(daily.Date, daily.pred / 1e6, color=PRED, lw=1.7, ls="--",
            label="Backtest forecast (42d ahead)")

    # Mark where each 42-day origin begins.
    for f in sorted(main_p.fold.unique()):
        d0 = main_p[main_p.fold == f].Date.min()
        ax.axvline(d0, color=GRID, lw=1.2, zorder=0)
        ax.text(d0, ax.get_ylim()[1], f" origin {f}", fontsize=7.5,
                color="#7b8794", va="top")

    w = wmape(daily.actual.values, daily.pred.values)
    ax.set_title(f"Actual vs backtested sales — chain daily total "
                 f"(WMAPE {w:.2f}%)",
                 color=INK, fontsize=12.5, weight="bold", loc="left")
    ax.set_ylabel("Sales (millions)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower left")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    style(ax)

    # ---- 2. Scatter: predicted vs actual at store-day level ---------------
    ax = fig.add_subplot(gs[1, 0])
    s = main_p.sample(n=min(12000, len(main_p)), random_state=0)
    ax.scatter(s.Sales / 1e3, s.pred / 1e3, s=4, alpha=0.18, color=PRED,
               edgecolors="none")
    lim = np.percentile(s.Sales / 1e3, 99.5)
    ax.plot([0, lim], [0, lim], color=ACTUAL, lw=1.3, ls="--", label="perfect")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Actual sales (thousands)", color=INK, fontsize=9.5)
    ax.set_ylabel("Predicted (thousands)", color=INK, fontsize=9.5)
    r = np.corrcoef(main_p.Sales, main_p.pred)[0, 1]
    ax.set_title(f"Store-day accuracy (r = {r:.3f})", color=INK,
                 fontsize=11.5, weight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)

    # ---- 3. Error distribution -------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    err = ((main_p.pred - main_p.Sales) / main_p.Sales.replace(0, np.nan) * 100)
    err = err[err.between(-60, 60)]
    ax.hist(err, bins=70, color=PRED, alpha=0.85)
    ax.axvline(0, color=ACTUAL, lw=1.4)
    ax.axvline(err.median(), color="#7b8794", lw=1.2, ls="--",
               label=f"median {err.median():+.1f}%")
    ax.set_xlabel("Forecast error (%)", color=INK, fontsize=9.5)
    ax.set_ylabel("Store-days", color=INK, fontsize=9.5)
    ax.set_title("Error distribution", color=INK, fontsize=11.5,
                 weight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    style(ax)

    # ---- 4. A single representative store ---------------------------------
    ax = fig.add_subplot(gs[2, 0])
    # Pick the store whose WMAPE is closest to the overall figure, so the
    # example is typical rather than flattering.
    per = (main_p.assign(ae=(main_p.Sales - main_p.pred).abs())
           .groupby("Store").apply(
               lambda x: x.ae.sum() / x.Sales.sum() * 100))
    store = int((per - w).abs().idxmin())
    d = main_p[main_p.Store == store].sort_values("Date")
    ax.plot(d.Date, d.Sales / 1e3, color=ACTUAL, lw=1.5, label="Actual")
    ax.plot(d.Date, d.pred / 1e3, color=PRED, lw=1.4, ls="--", label="Forecast")
    ax.set_title(f"Typical single store (#{store}, WMAPE {per[store]:.1f}%)",
                 color=INK, fontsize=11.5, weight="bold", loc="left")
    ax.set_ylabel("Sales (thousands)", color=INK, fontsize=9.5)
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    style(ax)

    # ---- 5. Autumn / December origins -------------------------------------
    ax = fig.add_subplot(gs[2, 1])
    if len(aut_p):
        ad = (aut_p.groupby("Date")
              .agg(actual=("Sales", "sum"), pred=("pred", "sum"))
              .reset_index())
        ax.plot(ad.Date, ad.actual / 1e6, color=ACTUAL, lw=1.6, label="Actual")
        ax.plot(ad.Date, ad.pred / 1e6, color=PRED, lw=1.5, ls="--",
                label="Forecast")
        aw = wmape(ad.actual.values, ad.pred.values)
        ax.set_title(f"Autumn + Christmas origins (WMAPE {aw:.2f}%)",
                     color=INK, fontsize=11.5, weight="bold", loc="left")
        ax.set_ylabel("Sales (millions)", color=INK, fontsize=9.5)
        ax.legend(frameon=False, fontsize=8.5, ncol=2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    style(ax)

    fig.savefig(OUTPUT / "backtest_actual_vs_pred.png", dpi=150,
                bbox_inches="tight", facecolor="white")
    print(f"Written {OUTPUT / 'backtest_actual_vs_pred.png'}")
    print(f"  chain-daily WMAPE {w:.2f}% | store-day r {r:.3f} | "
          f"median error {err.median():+.2f}%")


if __name__ == "__main__":
    main()
