"""
31_figures.py: RESULTS. The figures of the report, from the tables written by the strategy scripts.

Run (from the project folder):   python code/31_figures.py        (after 20, 21, 22 and 30)

  Reads   output/tables/s01_returns.csv, s02_returns.csv, s03_returns.csv, s01/s02/s03_alphas.csv,
          s03_rolling_alpha.csv, s03_placebo.csv                    and data/processed/03_factors.parquet
  Writes  output/figures/fig1_s03_cumulative.png (+ .pdf)    growth of $1: S-03 vs the market
          output/figures/fig2_s03_rolling_alpha.png          60-month rolling FF6 alpha of S-03, net
          output/figures/fig3_gross_vs_net.png               FF6 alpha gross and net, S-01 ... S-04
          output/figures/fig6_tstat_rolling.png              t-stat of the net FF6 alpha, 60-month windows
          output/figures/fig7_tstat_expanding.png            t-stat of the net FF6 alpha from 1974 to each date
          output/tables/tstat_over_time.csv                  the numbers behind fig6 and fig7
          output/figures/fig4_trading_costs.png              trading cost per year, S-01 vs S-03
          output/figures/fig5_placebo.png                    placebo alphas vs the real one
  Each figure is saved as .png (to look at) and .pdf (sharp in LaTeX: \\includegraphics{fig1_s03_cumulative.pdf}).
  Log     output/logs/31_figures.txt
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import utils_paths as up  # noqa: E402
from utils_evaluate import MODELS, load_factors, ols  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#73C9C3", "#F45757", "#96FDC9", "#8a8a85"   # fixed series colours
INK, MUTED, GRID = "#343155", "#6b6b66", "#e4e3df"
START, END, SPLIT = 197407, 202512, 200301

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 2, "savefig.dpi": 300,
    "figure.figsize": (7, 3.8)})


def dates(idx) -> pd.DatetimeIndex:
    idx = np.asarray(idx, dtype=int)
    return pd.to_datetime(dict(year=idx // 100, month=idx % 100, day=1))


def split_line(ax) -> None:
    """Hairline at the January 2003 subperiod split (not an out-of-sample date: the signals were chosen in 2026)."""
    ax.axvline(pd.Timestamp("2003-01-01"), color=MUTED, lw=1, ls="--")
    ax.text(pd.Timestamp("2003-06-01"), 0.97, "Jan 2003 split", transform=ax.get_xaxis_transform(),
            color=MUTED, va="top", fontsize=9)


def save(fig, name: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(up.FIGURES / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}.png / .pdf")


def read(name: str) -> pd.DataFrame:
    path = up.TABLES / name
    if not path.exists():
        raise SystemExit(f"MISSING: {path}\n  -> run the script that writes it first (20, 21, 22 or 30)")
    return pd.read_csv(path, index_col=0)


def main() -> None:
    up.start_log(__file__)
    up.FIGURES.mkdir(parents=True, exist_ok=True)
    fac = load_factors()
    s03 = read("s03_returns.csv").loc[START:END]

    # ---- 1. growth of $1 ------------------------------------------------------------------------------------
    mkt = (fac.mktrf + fac.rf).reindex(s03.index)
    fig, ax = plt.subplots()
    for y, label, c in [(s03.ls_net, "S-03 long/short, net", "#73C9C3"),  # ORANGE
                        (s03.long_net, "S-03 long-only, net", "#96FDC9"),  # ORANGE
                        (mkt, "US stock market", "#F45757")]:  # BLUE
        g = (1 + y.fillna(0)).cumprod()
        ax.plot(dates(g.index), g.values, color=c, label=label)
        ax.annotate(f"${g.iloc[-1]:,.0f}", (dates(g.index[-1:])[0], g.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_yscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(plt.NullLocator())  # remove minor ticks on the y-axis
    ax.axhline(1, color="#9e9e9e", linewidth=0.6, linestyle="-", zorder=1)  # $1 = break-even
    ax.set_ylabel("value of $1 invested in July 1974 (log scale)")
    split_line(ax)
    ax.legend(loc="upper left")
    save(fig, "fig1_s03_cumulative")

    # ---- 2. rolling alpha ------------------------------------------------------------------------------------
    roll = read("s03_rolling_alpha.csv")
    d = dates(roll.index)
    fig, ax = plt.subplots()
    ax.fill_between(d, roll.ls_net_alpha - 2 * roll.ls_net_se, roll.ls_net_alpha + 2 * roll.ls_net_se,
                    color=BLUE, alpha=0.35, lw=0, label="± 2 standard errors")
    ax.plot(d, roll.ls_net_alpha, color=BLUE, label="FF6 alpha, net (60-month window)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylabel("% per month")
    split_line(ax)
    ax.legend(loc="upper left")
    save(fig, "fig2_s03_rolling_alpha")

    # ---- 3. gross vs net ---------------------------------------------------------------------------------------
    rows = []
    for spec, f in [("S-03\naccounting, annual", "s03_alphas.csv"),
                    ("S-04\naccounting, annual + intangible efficiency", "s04_alphas.csv")]:
        if not (up.TABLES / f).exists():
            continue
        t = read(f).reset_index()
        t = t[(t.model == "FF6") & (t.period == "full")].set_index("series")
        rows.append((spec, t.loc["ls_gross", "alpha_pct"], t.loc["ls_net", "alpha_pct"],
                     t.loc["ls_gross", "t_ols"], t.loc["ls_net", "t_ols"]))
    x = np.arange(len(rows))
    fig, ax = plt.subplots()
    w = 0.36
    for k, (label, c) in enumerate([("gross", BLUE), ("net of trading costs", ORANGE)]):
        vals = [r[1 + k] for r in rows]
        tst = [r[3 + k] for r in rows]
        bars = ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=c, label=label)
        for b, v, t in zip(bars, vals, tst):
            ax.annotate(f"{v:.2f}\n(t {t:.1f})", (b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3 if v >= 0 else -3), textcoords="offset points",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [r[0] for r in rows])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("FF6 alpha, % per month")
    lo = min(min(r[1], r[2]) for r in rows)
    ax.set_ylim(min(lo * 1.45, -0.2), max(max(r[1], r[2]) for r in rows) * 1.45)
    ax.legend(loc="upper left")
    save(fig, "fig3_gross_vs_net")

    # ---- 4. trading costs per year -----------------------------------------------------------------------------
    s01 = read("s01_returns.csv").loc[197401:END]
    fig, ax = plt.subplots()
    for df, label, c in [(s01, "S-01 (monthly rebalancing)", BLUE), (s03, "S-03 (annual rebalancing)", ORANGE)]:
        yearly = 100 * (df.tc_L + df.tc_S).groupby(df.index // 100).sum()
        ax.plot(pd.to_datetime(yearly.index.astype(str) + "-07-01"), yearly.values, color=c, label=label)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("trading cost, % of capital per year (log scale)")
    ax.axvline(pd.Timestamp("1993-01-01"), color=MUTED, lw=1, ls=":")
    ax.text(pd.Timestamp("1992-06-01"), 0.7, "spreads observed from 1993\n(imputed before)",
            transform=ax.get_xaxis_transform(), color=MUTED, fontsize=8.5, ha="right")
    ax.legend(loc="upper right")
    save(fig, "fig4_trading_costs")

    # ---- 5. placebo ------------------------------------------------------------------------------------------------
    plac = pd.read_csv(up.TABLES / "s03_placebo.csv") if (up.TABLES / "s03_placebo.csv").exists() else None
    if plac is None:
        print("  s03_placebo.csv missing (run 30_robustness.py): fig5 skipped")
    else:
        t = read("s03_alphas.csv").reset_index()
        real = t[(t.model == "FF6") & (t.period == "full") & (t.series == "ls_gross")].alpha_pct.iloc[0]
        fig, ax = plt.subplots()
        ax.hist(plac.alpha, bins=20, color=GRAY, edgecolor="white", linewidth=1,
                label=f"{len(plac)} placebos (scores shuffled)")
        ax.axvline(real, color=BLUE, lw=2, label=f"S-03, real: {real:.2f}%")
        ax.set_xlabel("FF6 alpha, gross, % per month")
        ax.set_ylabel("number of placebo runs")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="best")
        save(fig, "fig5_placebo")

    # ---- 6 and 7. t-statistic of the net FF6 alpha through time ----------------------------------------------
    tstat_figures(fac)
    print(f"\n[figures in {up.FIGURES.relative_to(up.ROOT)}]")


# strategies drawn in fig6/fig7: (label, returns file, first month, colour, line style)
STRATS = [("S-03 accounting, annual", "s03_returns.csv", START, BLUE, "-"),
          ("S-04 + intangible efficiency", "s04_returns.csv", START, ORANGE, "-")]
WINDOW, MIN_EXPANDING = 60, 36


def tstat_figures(fac: pd.DataFrame) -> None:
    """t-statistic of the net long/short FF6 alpha (OLS), two ways:
    rolling = over the previous 60 months only (is the strategy working NOW?);
    expanding = from the start of the sample to each date (how strong is the evidence so far?)."""
    cols = MODELS["FF6"]
    out = {}
    for label, f, first, _, _ in STRATS:
        if not (up.TABLES / f).exists():
            continue
        d = read(f).loc[first:END, ["ls_net"]].join(fac[cols], how="inner").dropna()
        y, x = d.ls_net.to_numpy(), d[cols].to_numpy()
        roll = [ols(y[i - WINDOW:i], x[i - WINDOW:i])["t"][0] if i >= WINDOW else np.nan for i in range(1, len(d) + 1)]
        expd = [ols(y[:i], x[:i])["t"][0] if i >= MIN_EXPANDING else np.nan for i in range(1, len(d) + 1)]
        out[label] = pd.DataFrame({"rolling_60m_t": roll, "expanding_t": expd}, index=d.index)
    if not out:
        print("  no strategy returns found: fig6 and fig7 skipped")
        return
    pd.concat(out, axis=1).to_csv(up.TABLES / "tstat_over_time.csv")

    for col, name, title in [("rolling_60m_t", "fig6_tstat_rolling",
                              "t-stat of the net FF6 alpha over the previous 60 months"),
                             ("expanding_t", "fig7_tstat_expanding",
                              "t-stat of the net FF6 alpha, from the start of the sample to each date")]:
        fig, ax = plt.subplots(figsize=(7, 4.4))
        top, ends = 0.0, []
        for label, f, first, c, ls in STRATS:
            if label not in out:
                continue
            ser = out[label][col].dropna()
            ax.plot(dates(ser.index), ser.values, color=c, ls=ls, lw=2 if c != GRAY else 1.4, label=label)
            top = max(top, ser.max())
            ends.append((ser.iloc[-1], dates(ser.index[-1:])[0], c))
        # end-of-line values, pushed apart vertically so they never overlap
        ends.sort(key=lambda e: e[0])
        lo_, hi_ = ax.get_ylim()
        gap, last = 0.05 * (hi_ - lo_), None
        for v, x, c in ends:
            yv = v if last is None else max(v, last + gap)
            last = yv
            ax.text(x + pd.Timedelta(days=150), yv, f"{v:.1f}", va="center", fontsize=9, color=INK)
        for level, lstyle, txt in [(2.78, "--", "2.78 (Hou, Xue & Zhang 2020)"), (1.96, ":", "1.96 (5% test)")]:
            ax.axhline(level, color=INK, lw=0.9, ls=lstyle)
            ax.text(0.005, level, f" {txt}", transform=ax.get_yaxis_transform(), va="bottom", fontsize=8.5, color=MUTED)
        ax.axhline(0, color=MUTED, lw=0.8)
        split_line(ax)
        ax.set_ylim(top=max(3.6, top + 0.8))           # room above the 2.78 line for the labels
        ax.set_ylabel("t-statistic of the FF6 alpha (net)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8.5, ncol=2)
        save(fig, name)


if __name__ == "__main__":
    main()