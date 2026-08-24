"""Automatic error analysis, written to output/<YYYY-MM-DD>/ after training.

Called at the end of train.py so every run leaves a dated, self-contained
record: what the error was, where it concentrated, and which segments are
worth attention. Runs standalone too:

    python3 error_analysis.py                 # latest predictions.csv
    python3 error_analysis.py 2026-08-19      # write to a specific folder

WHAT IT PRODUCES
----------------
    summary.json            headline metrics, machine-readable
    report.md               the findings in prose, worth reading first
    per_store.csv           one row per store, worst first
    per_store_week.csv      store x ISO week
    per_week.csv            chain-level weekly
    by_segment.csv          weekday / promo / holiday / school-regime splits
    error_overview.png      six-panel distribution
    error_segments.png      segment comparison + worst stores

DESIGN NOTES
------------
Segments are reported with their SHARE OF TOTAL ERROR alongside WMAPE,
because the two rank differently. A segment can have a terrible WMAPE and be
operationally irrelevant (state holidays: ~19% WMAPE but 0.7% of total
error), while a mediocre one dominates the error budget (promo days: ~7.6%
WMAPE but 52% of total error). Optimising the first is a waste of effort.
"""

import json
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import HORIZON, OUTPUT

INK = "#1f2933"
BLUE = "#2f6f9f"
ORANGE = "#c2410c"
GREY = "#9aa5b1"
GRID = "#e4e7eb"
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _style(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)


def _wmape(a, p):
    d = np.abs(a).sum()
    return float(np.abs(a - p).sum() / d * 100) if d else np.nan


def _agg(df, keys):
    d = df.copy()
    d["abs_err"] = (d.Sales - d.pred).abs()
    g = d.groupby(keys)
    tot_err = d.abs_err.sum()
    out = pd.DataFrame({
        "wmape": g.abs_err.sum() / g.Sales.sum() * 100,
        "mae": g.abs_err.mean(),
        "bias_pct": (g.pred.sum() - g.Sales.sum()) / g.Sales.sum() * 100,
        "err_share_pct": g.abs_err.sum() / tot_err * 100,
        "volume_share_pct": g.Sales.sum() / d.Sales.sum() * 100,
        "n": g.size(),
    })
    return out.round(3)


def segments(p):
    """Named segments with WMAPE and share of total error."""
    tot = (p.Sales - p.pred).abs().sum()
    rows = []

    def add(group, label, mask, complement=False):
        s = p[mask]
        if not len(s):
            return
        ae = (s.Sales - s.pred).abs().sum()
        rows.append(dict(group=group, segment=label, complement=complement,
                         wmape=round(_wmape(s.Sales.values, s.pred.values), 3),
                         err_share_pct=round(ae / tot * 100, 2),
                         bias_pct=round((s.pred.sum() - s.Sales.sum())
                                        / s.Sales.sum() * 100, 2),
                         n=len(s)))

    for d in sorted(p.dow.unique()):
        add("weekday", DOW[int(d)], p.dow == d)
    if "Promo" in p:
        add("promo", "promo", p.Promo == 1)
        add("promo", "no promo", p.Promo == 0, complement=True)
    if "is_state_holiday" in p:
        add("holiday", "state holiday", p.is_state_holiday == 1)
        add("holiday", "normal day", p.is_state_holiday == 0, complement=True)
    if "SchoolHoliday" in p:
        add("school", "school holiday", p.SchoolHoliday == 1)
        add("school", "term time", p.SchoolHoliday == 0, complement=True)
    for c, lab in [("is_summer_break", "summer break"),
                   ("is_back_to_school", "back to school"),
                   ("is_short_break", "short break"),
                   ("is_reopening", "reopening day")]:
        if c in p:
            add("regime", lab, p[c] == 1)
    return pd.DataFrame(rows)


def plot_overview(p, st, sw, path):
    overall = _wmape(p.Sales.values, p.pred.values)
    err = ((p.pred - p.Sales) / p.Sales.replace(0, np.nan) * 100).dropna()
    err = err[err.between(-60, 60)]

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    ax.hist(st.wmape, bins=45, color=BLUE, alpha=0.85)
    ax.axvline(overall, color=ORANGE, lw=1.6, label=f"overall {overall:.2f}%")
    ax.axvline(st.wmape.median(), color=INK, lw=1.2, ls="--",
               label=f"median {st.wmape.median():.2f}%")
    ax.set_xlabel("Store WMAPE (%)", color=INK, fontsize=9.5)
    ax.set_ylabel("Stores", color=INK, fontsize=9.5)
    ax.set_title(f"Per-store WMAPE (n={len(st):,})", color=INK, fontsize=11.5,
                 weight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)

    ax = fig.add_subplot(gs[0, 1])
    ax.hist(err, bins=70, color=BLUE, alpha=0.85)
    ax.axvline(0, color=ORANGE, lw=1.5)
    ax.axvline(err.median(), color=INK, lw=1.2, ls="--",
               label=f"median {err.median():+.2f}%")
    ax.set_xlabel("Daily error (%)", color=INK, fontsize=9.5)
    ax.set_ylabel("Store-days", color=INK, fontsize=9.5)
    ax.set_title("Daily error (±60%)", color=INK, fontsize=11.5,
                 weight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)

    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(st.mean_sales / 1e3, st.wmape, s=9, alpha=0.35, color=BLUE,
               edgecolors="none")
    ax.axhline(overall, color=ORANGE, lw=1.3, ls="--")
    r = np.corrcoef(st.mean_sales, st.wmape)[0, 1]
    ax.set_xlabel("Mean daily sales (k)", color=INK, fontsize=9.5)
    ax.set_ylabel("Store WMAPE (%)", color=INK, fontsize=9.5)
    ax.set_title(f"Error vs size (r={r:+.3f})", color=INK, fontsize=11.5,
                 weight="bold", loc="left")
    _style(ax)

    ax = fig.add_subplot(gs[1, 0])
    ax.hist(st.bias.clip(-30, 30), bins=50, color=BLUE, alpha=0.85)
    ax.axvline(0, color=ORANGE, lw=1.5)
    ax.axvline(st.bias.median(), color=INK, lw=1.2, ls="--",
               label=f"median {st.bias.median():+.2f}%")
    ax.set_xlabel("Store bias (%)", color=INK, fontsize=9.5)
    ax.set_ylabel("Stores", color=INK, fontsize=9.5)
    ax.set_title("Systematic bias", color=INK, fontsize=11.5, weight="bold",
                 loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)

    ax = fig.add_subplot(gs[1, 1])
    ax.hist(sw.wmape.clip(0, 50), bins=60, color=BLUE, alpha=0.85)
    ax.axvline(sw.wmape.median(), color=INK, lw=1.2, ls="--",
               label=f"median {sw.wmape.median():.2f}%")
    ax.set_xlabel("Store-week WMAPE (%)", color=INK, fontsize=9.5)
    ax.set_ylabel("Store-weeks", color=INK, fontsize=9.5)
    ax.set_title(f"Per store-week ({(sw.wmape > 25).mean() * 100:.1f}% >25%)",
                 color=INK, fontsize=11.5, weight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)

    ax = fig.add_subplot(gs[1, 2])
    dw = p.groupby("dow").apply(
        lambda x: _wmape(x.Sales.values, x.pred.values))
    ax.bar(range(len(dw)), dw.values, color=BLUE, width=0.65)
    ax.axhline(overall, color=ORANGE, lw=1.3, ls="--",
               label=f"overall {overall:.2f}%")
    ax.set_xticks(range(len(dw)))
    ax.set_xticklabels([DOW[int(i)] for i in dw.index], fontsize=9)
    ax.set_ylabel("WMAPE (%)", color=INK, fontsize=9.5)
    ax.set_title("By weekday", color=INK, fontsize=11.5, weight="bold",
                 loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)

    fig.suptitle(f"Error overview — {p.Store.nunique():,} stores, "
                 f"{len(p):,} store-days, WMAPE {overall:.2f}%",
                 fontsize=13, weight="bold", color=INK, y=0.975)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_segments(seg, st, per_week, path):
    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.24)

    # WMAPE vs share of error -- the two rank differently, which is the point
    ax = fig.add_subplot(gs[0, 0])
    seg_a = seg[~seg.complement] if "complement" in seg else seg
    s = seg_a.sort_values("err_share_pct", ascending=True).tail(12)
    ypos = range(len(s))
    ax.barh(ypos, s.err_share_pct, color=BLUE, height=0.6)
    ax.set_yticks(ypos)
    ax.set_yticklabels(s.segment, fontsize=8.5)
    for i, (v, w) in enumerate(zip(s.err_share_pct, s.wmape)):
        ax.text(v + 0.4, i, f"{w:.1f}%", va="center", fontsize=8,
                color=GREY)
    ax.set_xlabel("Share of total error (%)   [label = segment WMAPE]",
                  color=INK, fontsize=9.5)
    ax.set_title("Where the error actually lives", color=INK, fontsize=11.5,
                 weight="bold", loc="left")
    _style(ax)

    ax = fig.add_subplot(gs[0, 1])
    s2 = seg_a.sort_values("wmape", ascending=True).tail(12)
    ax.barh(range(len(s2)), s2.wmape, color=ORANGE, height=0.6, alpha=0.85)
    ax.set_yticks(range(len(s2)))
    ax.set_yticklabels(s2.segment, fontsize=8.5)
    ax.set_xlabel("Segment WMAPE (%)", color=INK, fontsize=9.5)
    ax.set_title("Hardest segments (may be tiny)", color=INK, fontsize=11.5,
                 weight="bold", loc="left")
    _style(ax)

    ax = fig.add_subplot(gs[1, 0])
    worst = st.nlargest(15, "wmape")
    ax.barh(range(len(worst)), worst.wmape.values[::-1], color=BLUE,
            height=0.65)
    ax.set_yticks(range(len(worst)))
    ax.set_yticklabels([f"#{i}" for i in worst.index[::-1]], fontsize=8)
    ax.set_xlabel("Store WMAPE (%)", color=INK, fontsize=9.5)
    ax.set_title("Worst 15 stores", color=INK, fontsize=11.5, weight="bold",
                 loc="left")
    _style(ax)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(range(len(per_week)), per_week.wmape.values, marker="o", ms=4,
            color=BLUE, lw=1.5, label="store level")
    if "chain_wmape" in per_week:
        ax.plot(range(len(per_week)), per_week.chain_wmape.values, marker="s",
                ms=3.5, color=ORANGE, lw=1.4, ls="--", label="chain level")
    ax.set_xticks(range(len(per_week)))
    ax.set_xticklabels([w[-3:] for w in per_week.index], fontsize=8,
                       rotation=0)
    ax.set_ylabel("WMAPE (%)", color=INK, fontsize=9.5)
    ax.set_title("By calendar week", color=INK, fontsize=11.5, weight="bold",
                 loc="left")
    ax.legend(frameon=False, fontsize=8)
    _style(ax)

    fig.suptitle("Error segmentation", fontsize=13, weight="bold", color=INK,
                 y=0.975)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(predictions=None, out_dir=None, quiet=False):
    """Produce the full analysis. Returns the output directory."""
    if predictions is None:
        path = OUTPUT / "predictions.csv"
        if not path.exists():
            raise SystemExit(f"{path} not found -- run train.py first")
        predictions = pd.read_csv(path, parse_dates=["Date"],
                                  dtype={"fold": str})

    p = predictions.copy()
    p["fold"] = p.fold.astype(str)
    # Consecutive folds only: the seasonal origins sit elsewhere in the year
    # and would blur a calendar-week view.
    main = p[p.fold.str.isdigit()].copy()
    if not len(main):
        main = p.copy()

    out = Path(out_dir) if out_dir else OUTPUT / date.today().isoformat()
    out.mkdir(parents=True, exist_ok=True)

    iso = main.Date.dt.isocalendar()
    main["year_week"] = (iso.year.astype(str) + "-W"
                         + iso.week.astype(str).str.zfill(2))

    st = _agg(main, "Store").sort_values("wmape", ascending=False)
    st["mean_sales"] = main.groupby("Store").Sales.mean()
    st["bias"] = st.bias_pct
    sw = _agg(main, ["Store", "year_week"]).reset_index()
    sw = sw[sw.n >= 5]
    per_week = _agg(main, "year_week")
    daily = main.groupby(["year_week", "Date"]).agg(
        Sales=("Sales", "sum"), pred=("pred", "sum")).reset_index()
    ch = _agg(daily, "year_week")[["wmape", "bias_pct"]]
    ch.columns = ["chain_wmape", "chain_bias_pct"]
    per_week = per_week.join(ch)
    seg = segments(main)

    st.to_csv(out / "per_store.csv")
    sw.to_csv(out / "per_store_week.csv", index=False)
    per_week.to_csv(out / "per_week.csv")
    seg.to_csv(out / "by_segment.csv", index=False)

    plot_overview(main, st, sw, out / "error_overview.png")
    plot_segments(seg, st, per_week, out / "error_segments.png")

    overall = _wmape(main.Sales.values, main.pred.values)
    chain = _wmape(daily.Sales.values, daily.pred.values)
    err = ((main.pred - main.Sales) / main.Sales.replace(0, np.nan) * 100)
    summary = {
        "date": date.today().isoformat(),
        "horizon_days": HORIZON,
        "n_stores": int(main.Store.nunique()),
        "n_store_days": int(len(main)),
        "date_range": [str(main.Date.min().date()), str(main.Date.max().date())],
        "store_level_wmape": round(overall, 3),
        "chain_level_wmape": round(chain, 3),
        "median_store_wmape": round(float(st.wmape.median()), 3),
        "p95_store_wmape": round(float(st.wmape.quantile(.95)), 3),
        "worst_store": int(st.wmape.idxmax()),
        "worst_store_wmape": round(float(st.wmape.max()), 3),
        "median_daily_bias_pct": round(float(err.median()), 3),
        "store_weeks_over_25pct": int((sw.wmape > 25).sum()),
        "store_weeks_total": int(len(sw)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- readable report ---------------------------------------------------
    # Exclude complement segments ('normal day', 'term time') -- they are
    # definitionally huge and say nothing about where to spend effort.
    actionable = seg[~seg.complement] if "complement" in seg else seg
    top_err = actionable.nlargest(5, "err_share_pct")
    top_hard = actionable.nlargest(5, "wmape")
    lines = [
        f"# Error analysis — {summary['date']}", "",
        f"{summary['n_stores']:,} stores · {summary['n_store_days']:,} "
        f"store-days · {summary['date_range'][0]} → {summary['date_range'][1]} "
        f"· {HORIZON}-day horizon", "",
        "## Headline", "",
        f"| Metric | Value |", "|---|---|",
        f"| Store-level WMAPE | **{overall:.2f}%** |",
        f"| Chain-level WMAPE | **{chain:.2f}%** |",
        f"| Median store | {st.wmape.median():.2f}% |",
        f"| p95 store | {st.wmape.quantile(.95):.2f}% |",
        f"| Worst store | {st.wmape.max():.2f}% (#{st.wmape.idxmax()}) |",
        f"| Median daily bias | {err.median():+.2f}% |",
        f"| Store-weeks >25% | {(sw.wmape > 25).sum():,} of {len(sw):,} "
        f"({(sw.wmape > 25).mean() * 100:.1f}%) |", "",
        "Chain-level is lower than store-level because per-store errors partly "
        "cancel when summed. Use store-level for staffing, chain-level for "
        "purchasing.", "",
        "## Where the error lives", "",
        "Ranked by **share of total error** — this is where effort pays off.",
        "", "| Segment | Share of error | WMAPE | Bias |", "|---|---|---|---|",
    ]
    for _, r in top_err.iterrows():
        lines.append(f"| {r.segment} | {r.err_share_pct:.1f}% | "
                     f"{r.wmape:.2f}% | {r.bias_pct:+.2f}% |")
    lines += ["", "## Hardest segments", "",
              "Ranked by WMAPE. Note these are often *small* — a bad rate on "
              "few rows moves nothing overall.", "",
              "| Segment | WMAPE | Share of error | n |", "|---|---|---|---|"]
    for _, r in top_hard.iterrows():
        lines.append(f"| {r.segment} | {r.wmape:.2f}% | "
                     f"{r.err_share_pct:.1f}% | {r.n:,} |")
    lines += ["", "## Files", "",
              "- `error_overview.png` — distribution across stores/days",
              "- `error_segments.png` — segment and per-store comparison",
              "- `per_store.csv`, `per_store_week.csv`, `per_week.csv`, "
              "`by_segment.csv`", ""]
    (out / "report.md").write_text("\n".join(lines))

    if not quiet:
        print(f"\nError analysis -> {out}")
        print(f"  store WMAPE {overall:.2f}% | chain {chain:.2f}% | "
              f"median store {st.wmape.median():.2f}%")
        print(f"  worst store #{st.wmape.idxmax()} at {st.wmape.max():.2f}% | "
              f"{(sw.wmape > 25).sum()} store-weeks over 25%")
    return out


if __name__ == "__main__":
    run(out_dir=(OUTPUT / sys.argv[1]) if len(sys.argv) > 1 else None)
