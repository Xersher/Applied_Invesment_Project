"""
34_rolling_q5.py: RESULTS. Rolling 60-month q5 alpha of S-03 (long/short, net of trading costs), with the
rolling FF6 alpha of figure 2 drawn for reference.

Run (from the project folder):   python code/34_rolling_q5.py        (after 22 and 30)

  Reads   output/tables/s03_returns.csv        monthly returns of S-03 (22_s03_accounting.py)
          output/tables/s03_rolling_alpha.csv  rolling FF6 alpha of figure 2 (30_robustness.py), as a check
          output/tables/tstat_over_time.csv    rolling FF6 t-statistic of figure 6 (31_figures.py), as a check
          data/processed/03_factors.parquet    factors of the seven models (03_load_factors.py)
  Writes  output/tables/s03_rolling_q5.csv     per window: q5 alpha and its standard error, the q5 slope on
                                               expected growth (EG), FF6 alpha and its standard error
          output/figures/fig10_s03_rolling_q5.png (+ .pdf)         rolling alphas, q5 with +-2 standard errors
          output/figures/fig11_s03_tstat_rolling_q5.png (+ .pdf)   their t-statistics (style of figure 6)
  Log     output/logs/34_rolling_q5.txt

Same windows and the same OLS as the rolling FF6 alpha of 30_robustness.py: 60 months ending in each month,
returns of July 1974 - December 2025, alpha in % per month, OLS standard errors. The FF6 line is recomputed
here and checked against s03_rolling_alpha.csv, so it is exactly the line of figure 2. Colours, fonts and the
January 2003 line come from 31_figures.py, so the figure matches the others. Nothing is estimated that the
paper's tables do not already use: this is a picture of the q5 result over time, not a new specification.
"""
from __future__ import annotations

import importlib

import pandas as pd

import utils_paths as up
from utils_evaluate import MODELS, load_factors, ols

figs = importlib.import_module("31_figures")   # palette, rcParams, dates(), split_line(), save(), read()
plt = figs.plt
START, END = figs.START, figs.END
WINDOW = 60


def rolling(y: pd.Series, fac: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Alpha (% per month), its OLS standard error and the slopes, over each window of WINDOW months."""
    d = pd.concat([y.rename("y"), fac[cols]], axis=1, join="inner").dropna()
    rows = []
    for i in range(WINDOW, len(d) + 1):
        w = d.iloc[i - WINDOW:i]
        o = ols(w.y.to_numpy(), w[cols].to_numpy())
        rows.append({"YYYYMM": int(w.index[-1]), "alpha": 100 * o["b"][0], "se": 100 * o["b"][0] / o["t"][0],
                     **{f"b_{c}": b for c, b in zip(cols, o["b"][1:])}})
    return pd.DataFrame(rows).set_index("YYYYMM")


def share(mask: pd.Series) -> str:
    return f"{100 * mask.mean():.0f}%"


def main() -> None:
    up.start_log(__file__)
    fac = load_factors()
    ret = figs.read("s03_returns.csv").loc[START:END, "ls_net"]
    q5 = rolling(ret, fac, MODELS["q5"])
    ff6 = rolling(ret, fac, MODELS["FF6"])

    # check: the FF6 line must be exactly the one of figure 2 (30_robustness.py)
    ref = figs.read("s03_rolling_alpha.csv").ls_net_alpha
    gap = (ff6.alpha - ref.reindex(ff6.index)).abs().max()
    print(f"check against s03_rolling_alpha.csv (figure 2): largest difference {gap:.1e} -> "
          f"{'same line' if gap < 1e-8 else 'MISMATCH: figure 2 was built from other returns'}")

    out = pd.DataFrame({"q5_alpha": q5.alpha, "q5_se": q5.se, "q5_eg_slope": q5.b_q_eg,
                        "ff6_alpha": ff6.alpha, "ff6_se": ff6.se})
    t5, t6 = out.q5_alpha / out.q5_se, out.ff6_alpha / out.ff6_se
    out["q5_t"], out["ff6_t"] = t5, t6
    out.to_csv(up.TABLES / "s03_rolling_q5.csv")
    print(f"\n60-month windows ending {out.index[0]} to {out.index[-1]}: {len(out)} windows (net long/short, % per month)")
    for name, a, t in [("q5 ", out.q5_alpha, t5), ("FF6", out.ff6_alpha, t6)]:
        print(f"  {name} alpha: mean {a.mean():5.2f}, min {a.min():5.2f} ({a.idxmin()}), max {a.max():5.2f} ({a.idxmax()}); "
              f"positive in {share(a > 0)} of windows; t >= 2 in {share(t >= 2)}, t <= -2 in {share(t <= -2)}")
    print(f"  FF6 minus q5 alpha: mean {(out.ff6_alpha - out.q5_alpha).mean():.2f}, "
          f"positive in {share(out.ff6_alpha > out.q5_alpha)} of windows")
    print(f"  q5 slope on EG: mean {out.q5_eg_slope.mean():.2f}, min {out.q5_eg_slope.min():.2f}, "
          f"max {out.q5_eg_slope.max():.2f}")
    last = out.index[-1]
    print(f"  last window (ending {last}): q5 {out.q5_alpha[last]:.2f} (t {t5[last]:.2f}), "
          f"FF6 {out.ff6_alpha[last]:.2f} (t {t6[last]:.2f})")

    # ---- figure ------------------------------------------------------------------------------------------
    d = figs.dates(out.index)
    fig, ax = plt.subplots()
    band = ax.fill_between(d, out.q5_alpha - 2 * out.q5_se, out.q5_alpha + 2 * out.q5_se,
                           color=figs.ORANGE, alpha=0.18, lw=0)
    l6, = ax.plot(d, out.ff6_alpha, color=figs.BLUE, lw=1.4)
    l5, = ax.plot(d, out.q5_alpha, color=figs.ORANGE)
    ax.axhline(0, color=figs.INK, lw=0.8)
    ax.set_ylabel("% per month, 60-month window")
    figs.split_line(ax)
    # legend under the plot, as in figures 6 and 7: inside, it would sit on the FF6 peak of 1997
    ax.legend([l5, band, l6], ["q5 alpha, net", "± 2 standard errors (q5)", "FF6 alpha, net (as in Figure 2)"],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8.5, ncol=3)
    figs.save(fig, "fig10_s03_rolling_q5")

    # ---- t-statistics of the rolling alphas (style of figure 6) -------------------------------------------
    path6 = up.TABLES / "tstat_over_time.csv"
    if path6.exists():
        ref6 = pd.read_csv(path6, header=[0, 1], index_col=0)[("S-03 accounting, annual", "rolling_60m_t")]
        gap6 = (t6 - ref6.reindex(t6.index)).abs().max()
        print(f"\ncheck against tstat_over_time.csv (figure 6): largest difference {gap6:.1e} -> "
              f"{'same line' if gap6 < 1e-8 else 'MISMATCH: figure 6 was built from other returns'}")
    print(f"\nRolling 60-month t-statistics (OLS, net long/short), {len(out)} windows:")
    for name, t in [("q5 ", t5), ("FF6", t6)]:
        print(f"  {name}: t >= 2.78 in {share(t >= 2.78)} of windows, t >= 1.96 in {share(t >= 1.96)}, "
              f"t <= -1.96 in {share(t <= -1.96)}; max {t.max():.2f} ({t.idxmax()}), min {t.min():.2f} ({t.idxmin()})")
    print(f"  q5 windows with t >= 1.96 end in: {list(out.index[t5 >= 1.96])}")

    fig, ax = plt.subplots(figsize=(7, 4.4))
    l6, = ax.plot(d, t6, color=figs.BLUE, lw=1.4)
    l5, = ax.plot(d, t5, color=figs.ORANGE)
    # end-of-line values, pushed apart vertically as in figure 6
    lo_, hi_ = ax.get_ylim()
    gap, prev = 0.05 * (hi_ - lo_), None
    for v in sorted([t5.iloc[-1], t6.iloc[-1]]):
        yv = v if prev is None else max(v, prev + gap)
        prev = yv
        ax.text(d.iloc[-1] + pd.Timedelta(days=150), yv, f"{v:.1f}", va="center", fontsize=9, color=figs.INK)
    for level, lstyle, txt in [(2.78, "--", "2.78 (Hou, Xue & Zhang 2020)"), (1.96, ":", "1.96 (5% test)"),
                               (-1.96, ":", "-1.96")]:
        ax.axhline(level, color=figs.INK, lw=0.9, ls=lstyle)
        ax.text(0.005, level, f" {txt}", transform=ax.get_yaxis_transform(), va="bottom", fontsize=8.5,
                color=figs.MUTED)
    ax.axhline(0, color=figs.MUTED, lw=0.8)
    figs.split_line(ax)
    ax.set_ylim(top=max(3.6, max(t5.max(), t6.max()) + 0.8))     # room above the 2.78 line for the labels
    ax.set_ylabel("t-statistic of the alpha (net), 60-month window")
    ax.legend([l5, l6], ["q5 alpha, net", "FF6 alpha, net (as in Figure 6)"],
              loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8.5, ncol=2)
    figs.save(fig, "fig11_s03_tstat_rolling_q5")
    print("\n[wrote output/tables/s03_rolling_q5.csv and output/figures/fig10_s03_rolling_q5, "
          "fig11_s03_tstat_rolling_q5 (.png / .pdf)]")


if __name__ == "__main__":
    main()
