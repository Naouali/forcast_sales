"""Charts for the 42-day forecast: fit quality, calibration, drivers."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import OUTPUT

INK = "#1f2933"
ACCENT = "#2f6f9f"
ACTUAL = "#c2410c"
BAND = "#a8c8e0"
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
    daily = pd.read_csv(OUTPUT / "forecast_daily_total.csv", parse_dates=["Date"])
    imp = pd.read_csv(OUTPUT / "feature_importance.csv", index_col=0)
    folds = pd.read_csv(OUTPUT / "backtest_folds.csv")

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.22)

    # 1. Forecast vs actual with the calibrated 80% band
    ax = fig.add_subplot(gs[0, :])
    ax.fill_between(daily.Date, daily.lo_80 / 1e6, daily.hi_80 / 1e6,
                    color=BAND, alpha=0.55, label="80% interval", lw=0)
    ax.plot(daily.Date, daily.actual / 1e6, color=ACTUAL, lw=1.9, label="Actual")
    ax.plot(daily.Date, daily.forecast / 1e6, color=ACCENT, lw=1.9, ls="--",
            label="Forecast")
    ax.set_title("42-day-ahead forecast vs actual (chain daily total)",
                 color=INK, fontsize=12, weight="bold", loc="left")
    ax.set_ylabel("Sales (millions)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9, ncol=3)
    style(ax)

    # 2. Model comparison across folds
    ax = fig.add_subplot(gs[1, 0])
    piv = folds.groupby("model").mae.mean().sort_values()
    colors = [ACCENT if m == "LightGBM" else "#b9c2cc" for m in piv.index]
    ax.barh(range(len(piv)), piv.values, color=colors, height=0.6)
    ax.set_yticks(range(len(piv)))
    ax.set_yticklabels(piv.index, fontsize=9)
    for i, v in enumerate(piv.values):
        ax.text(v + 25, i, f"{v:.0f}", va="center", fontsize=9, color=INK)
    ax.set_xlabel("MAE (lower is better)", color=INK, fontsize=10)
    ax.set_title("Backtest across 3 rolling origins", color=INK, fontsize=12,
                 weight="bold", loc="left")
    ax.set_xlim(0, piv.max() * 1.18)
    style(ax)

    # 3. Top feature drivers
    ax = fig.add_subplot(gs[1, 1])
    top = imp.gain.head(10)[::-1]
    ax.barh(range(len(top)), top.values / 1e3, color=ACCENT, height=0.6)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=8)
    ax.set_xlabel("Gain (thousands)", color=INK, fontsize=10)
    ax.set_title("Top drivers", color=INK, fontsize=12, weight="bold", loc="left")
    style(ax)

    fig.savefig(OUTPUT / "forecast_report.png", dpi=150, bbox_inches="tight",
                facecolor="white")
    print(f"Written {OUTPUT / 'forecast_report.png'}")


if __name__ == "__main__":
    main()
