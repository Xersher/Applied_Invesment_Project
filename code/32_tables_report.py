"""
32_tables_report.py: RESULTS. The tables of the report, ready for LaTeX, from the tables written by the
strategy scripts (20, 21, 22) and the robustness script (30).

Run (from the project folder):   python code/32_tables_report.py

  Reads   output/tables/s01_*, s02_*, s03_* (returns, alphas, rebalancing, robustness, by_period)
          data/processed/03_factors.parquet
  Writes  output/tables/latex/tab1_s03_alphas.tex        S-03 alphas, 7 models, gross and net
          output/tables/latex/tab2_s03_performance.tex   S-03 mean, volatility, Sharpe, drawdown, turnover
          output/tables/latex/tab3_s03_subperiods.tex    S-03 FF6 alpha by period, gross and net
          output/tables/latex/tab4_s03_loadings.tex      S-03 factor loadings (FF6)
          output/tables/latex/tab5_strategies.tex        S-01 / S-02 / S-03 side by side
          output/tables/latex/tab6_s03_robustness.tex    robustness variants      (if 30 was run)
          output/tables/latex/tab7_s03_by_period.tex     decades and publication  (if 30 was run)
          output/tables/latex/tab8_s03_spanning.tex      q5: S-03 vs the expected-growth factor
          output/tables/latex/tab10_s03_price_impact.tex S-03 net of spread and price impact ($10m per leg)
          (tab9_s03_risk.tex, VaR and ES, is written by 33_risk.py)
          + the same tables as .csv in output/tables/report/ (to open in Excel)
  Log     output/logs/32_tables_report.txt  (every table is also printed)

In the report, each table is one line:   \\input{tab1_s03_alphas.tex}
(copy the .tex files next to main.tex, or put \\input{../output/tables/latex/tab1_s03_alphas.tex}).
The .tex files need \\usepackage{booktabs} and \\usepackage{threeparttable} (already in main.tex).
Numbers: alphas and returns in % per month; t-statistics are OLS; * marks t >= 2.78 (Hou, Xue & Zhang 2020).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import utils_paths as up
from utils_evaluate import MODELS, load_factors

START, END = 197407, 202512
LATEX = up.TABLES / "latex"
CSV = up.TABLES / "report"
PERIODS = [("full", "Jul 1974 -- Dec 2025"), ("pre2003", "Jul 1974 -- Dec 2002"),
           ("post2003", "Jan 2003 -- Dec 2025"), ("observed spreads", "Jan 1993 -- Dec 2025"),
           ("post-publication", "Jan 2017 -- Dec 2025")]


def read(name: str, **kw) -> pd.DataFrame | None:
    p = up.TABLES / name
    return pd.read_csv(p, **kw) if p.exists() else None


def star(t: float) -> str:
    return "$^{*}$" if t >= 2.78 else ""


def latex_table(name: str, caption: str, label: str, df: pd.DataFrame, colfmt: str, note: str,
                header: str | None = None, size: str = r"\small", colsep: str | None = None) -> None:
    """Writes a complete LaTeX table (float [H], booktabs, note below) and its csv twin."""
    # written by hand (no extra package needed): header row(s), then one row per line of df
    head = header if header is not None else " & ".join([""] + [str(c) for c in df.columns]) + r" \\"
    rows = [" & ".join([str(i)] + [str(v) for v in r]) + r" \\" for i, r in zip(df.index, df.to_numpy())]
    lines = [rf"\begin{{tabular}}{{{colfmt}}}", r"\toprule", head, r"\midrule"] + rows + [r"\bottomrule",
                                                                                         r"\end{tabular}"]
    tex = "\n".join([r"\begin{table}[H]", r"\centering", r"\begin{threeparttable}",
                     rf"\caption{{{caption}}}\label{{{label}}}", size]
                    + ([rf"\setlength{{\tabcolsep}}{{{colsep}}}"] if colsep else []) + lines +
                    [r"\begin{tablenotes}\footnotesize", rf"\item Note: {note}", r"\end{tablenotes}",
                     r"\end{threeparttable}", r"\end{table}", ""])
    (LATEX / f"{name}.tex").write_text(tex)
    df.to_csv(CSV / f"{name}.csv")
    print(f"\n=== {name}: {caption} ===")
    print(df.to_string())


def alpha_cell(t: pd.DataFrame, series: str, period: str, model: str = "FF6") -> tuple[float, float]:
    r = t[(t.series == series) & (t.period == period) & (t.model == model)].iloc[0]
    return float(r.alpha_pct), float(r.t_ols)


def perf(y: pd.Series, rf: pd.Series | None) -> dict:
    """Mean, volatility, Sharpe ratio and maximum drawdown of monthly returns (decimals)."""
    ex = y - rf.reindex(y.index) if rf is not None else y          # long-only: excess over T-bills
    wealth = (1 + y).cumprod()
    dd = (wealth / wealth.cummax() - 1).min()
    return {"Mean return (\\% per month)": 100 * y.mean(),
            "Volatility (\\% per year)": 100 * y.std() * np.sqrt(12),
            "Sharpe ratio (annualised)": ex.mean() / ex.std() * np.sqrt(12),
            "Maximum drawdown (\\%)": 100 * dd,
            "Best month (\\%)": 100 * y.max(), "Worst month (\\%)": 100 * y.min()}


def main() -> None:
    up.start_log(__file__)
    LATEX.mkdir(parents=True, exist_ok=True)
    CSV.mkdir(parents=True, exist_ok=True)
    a3 = read("s03_alphas.csv")
    r3 = read("s03_returns.csv", index_col=0)
    reb3 = read("s03_rebalancing.csv", index_col=0)
    if a3 is None or r3 is None:
        raise SystemExit("MISSING: output/tables/s03_alphas.csv -> run code/22_s03_accounting.py first")
    a3 = a3.rename(columns={a3.columns[0]: "model"})
    fac = load_factors()
    pd.set_option("display.width", 220)

    # ---- table 1: alphas, 7 models ---------------------------------------------------------------------------
    rows = {}
    for m in MODELS:
        cells = []
        for s in ("ls_gross", "ls_net", "long_net"):
            a, t = alpha_cell(a3, s, "full", m)
            cells += [f"{a:.2f}{star(t)}", f"{t:.2f}"]
        rows[m] = cells
    t1 = pd.DataFrame.from_dict(rows, orient="index", columns=["L/S gross alpha", "L/S gross t", "L/S net alpha", "L/S net t", "Long-only net alpha", "Long-only net t"])
    header = (r" & \multicolumn{2}{c}{Long/short, gross} & \multicolumn{2}{c}{Long/short, net} & "
              r"\multicolumn{2}{c}{Long-only, net} \\" "\n"
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
              r"Model & $\alpha$ & $t$ & $\alpha$ & $t$ & $\alpha$ & $t$ \\")
    n = int(a3[(a3.series == "ls_net") & (a3.period == "full") & (a3.model == "FF6")].n.iloc[0])
    latex_table("tab1_s03_alphas", "Alphas of S-03 against seven factor models", "tab:alphas", t1, "lcccccc",
                f"July 1974 -- December 2025, {n} months. $\\alpha$ in \\% per month, OLS $t$-statistics. "
                "Net returns subtract trading costs (half the bid-ask spread on every traded dollar). "
                "Long-only alphas are computed on returns in excess of the T-bill rate. "
                "$^{*}$: $t \\geq 2.78$.", header=header)

    # ---- table 2: performance ----------------------------------------------------------------------------------
    w = r3.loc[START:END]
    cols = {"L/S gross": perf(w.ls_gross, None), "L/S net": perf(w.ls_net, None),
            "Long-only net": perf(w.long_net, fac.rf), "Market": perf((fac.mktrf + fac.rf).reindex(w.index), fac.rf)}
    t2 = pd.DataFrame(cols)
    after = reb3.loc[START // 100:]
    traded = (after.traded_L + after.traded_S).mean()          # Junes 1974-2025
    extra = pd.DataFrame({
        "L/S gross": [traded, "", after.n_L.median()],
        "L/S net": [traded, 100 * (after.tc_L + after.tc_S).mean(), after.n_L.median()],
        "Long-only net": [after.traded_L.mean(), 100 * after.tc_L.mean(), after.n_L.median()],
        "Market": ["", "", ""]},
        index=["Traded weight per year (both legs for L/S)", "Trading cost (\\% per year)", "Stocks in the long leg (median)"])
    t2 = pd.concat([t2.map(lambda v: f"{v:.2f}"), extra.map(lambda v: f"{v:.2f}" if isinstance(v, float) else v)])
    t2.loc["Stocks in the long leg (median)"] = [f"{float(v):.0f}" if v != "" else "" for v in t2.loc["Stocks in the long leg (median)"]]
    latex_table("tab2_s03_performance", "Performance of S-03", "tab:perf", t2, "lcccc",
                "July 1974 -- December 2025. The long/short portfolio is a zero-investment position (its "
                "Sharpe ratio uses its raw return); long-only and market Sharpe ratios use returns in excess "
                "of the T-bill rate. Market: CRSP value-weighted market (Ken French). Rebalancing once a year, "
                "end of June.")

    # ---- table 3: subperiods -----------------------------------------------------------------------------------
    rows = {}
    for p, label in PERIODS:
        cells = []
        for s in ("ls_gross", "ls_net", "long_net"):
            a, t = alpha_cell(a3, s, p)
            cells += [f"{a:.2f}{star(t)}", f"{t:.2f}"]
        rows[label] = cells
    t3 = pd.DataFrame.from_dict(rows, orient="index", columns=["L/S gross alpha", "L/S gross t", "L/S net alpha", "L/S net t", "Long-only net alpha", "Long-only net t"])
    latex_table("tab3_s03_subperiods", "FF6 alpha of S-03 by subperiod", "tab:sub", t3, "lcccccc",
                "FF6 $\\alpha$ in \\% per month, OLS $t$-statistics. The signals were chosen in 2026 from "
                "published research, so no subperiod is out of sample; the last row starts after the "
                "publication of the R\\&D (2001) and cash-profitability (2016) signals. From 1993 every traded "
                "stock has an observed bid-ask spread (before, missing spreads are imputed with the median of "
                "stocks of the same size). $^{*}$: $t \\geq 2.78$.", header=header.replace("Model", "Period"))

    # ---- table 4: loadings ---------------------------------------------------------------------------------------
    r = a3[(a3.series == "ls_net") & (a3.period == "full") & (a3.model == "FF6")].iloc[0]
    rl = a3[(a3.series == "long_net") & (a3.period == "full") & (a3.model == "FF6")].iloc[0]
    names = {"mktrf5": "Market", "smb5": "Size (SMB)", "hml5": "Value (HML)", "rmw": "Profitability (RMW)",
             "cma": "Investment (CMA)", "umd": "Momentum (UMD)"}
    t4 = pd.DataFrame({"Long/short, net": [f"{r[f'b_{c}']:.2f}" for c in names],
                       "Long-only, net": [f"{rl[f'b_{c}']:.2f}" for c in names]}, index=list(names.values()))
    t4.loc["$R^2$"] = [f"{r.r2:.2f}", f"{rl.r2:.2f}"]
    latex_table("tab4_s03_loadings", "Factor exposures of S-03 (FF6 regression)", "tab:loadings", t4, "lcc",
                "Slopes of the FF6 regression, July 1974 -- December 2025.")

    # ---- table 5: the three strategies -----------------------------------------------------------------------------
    rows = {}
    for spec, pre, desc in [("S-01", "s01", "market, monthly"), ("S-02", "s02", "market, slowed"),
                            ("S-03", "s03", "accounting, annual"), ("S-04", "s04", "S-03 + intangible efficiency")]:
        a = read(f"{pre}_alphas.csv")
        rr = read(f"{pre}_returns.csv", index_col=0)
        if a is None or rr is None:
            print(f"  {pre}: no tables yet, left out of table 5")
            continue
        a = a.rename(columns={a.columns[0]: "model"})
        if pre in ("s03", "s04"):
            rb = read(f"{pre}_rebalancing.csv", index_col=0).loc[START // 100:]
            tw = (rb.traded_L + rb.traded_S).mean() / 12
        else:
            tw = (rr.to_L + rr.to_S).loc[197401:END].mean()
        g, tg = alpha_cell(a, "ls_gross", "full")
        nn, tn = alpha_cell(a, "ls_net", "full")
        nt, tt = alpha_cell(a, "ls_net", "post2003")
        be = f"{200 * g / 100 / tw:.2f}" if g > 0 else "--"
        rows[f"{spec} ({desc})"] = [f"{tw:.2f}", f"{g:.2f}{star(tg)} ({tg:.1f})", f"{nn:.2f}{star(tn)} ({tn:.1f})",
                                   f"{nt:.2f}{star(tt)} ({tt:.1f})", be]
    t5 = pd.DataFrame.from_dict(rows, orient="index",
                                columns=["Traded/month", "$\\alpha$ gross", "$\\alpha$ net", "$\\alpha$ net, 2003+",
                                         "Break-even (\\%)"])
    latex_table("tab5_strategies", "The specifications tested", "tab:strategies", t5, "lccccc",
                "Long/short portfolios, full sample from 1974. FF6 $\\alpha$ in \\% per month ($t$-statistic). "
                "Traded weight: $\\sum_i |w_{i,new} - w_{i,drifted}|$, both legs, per month. Break-even spread: "
                "the uniform bid-ask spread that would cancel the gross alpha. Each was specified before "
                "being run; earlier variants tried are listed in the specification log. "
                "$^{*}$: $t \\geq 2.78$.", size=r"\footnotesize", colsep="3pt")

    # ---- table 6 and 7: robustness (from 30_robustness.py) -----------------------------------------------------------
    rob = read("s03_robustness.csv", index_col=0)
    if rob is None:
        print("\n  s03_robustness.csv missing (run code/30_robustness.py): tables 6 and 7 skipped")
    else:
        t6 = pd.DataFrame({
            "L/S net": [f"{a:.2f}{star(t)} ({t:.1f})" for a, t in zip(rob.ls_net_alpha, rob.ls_net_t)],
            "L/S gross": [f"{a:.2f}{star(t)} ({t:.1f})" for a, t in zip(rob.ls_gross_alpha, rob.ls_gross_t)],
            "L/S net, 2003--2025": [f"{a:.2f}{star(t)} ({t:.1f})" for a, t in zip(rob.ls_net_2003_alpha, rob.ls_net_2003_t)],
            "Long-only net": [f"{a:.2f}{star(t)} ({t:.1f})" for a, t in zip(rob.long_net_alpha, rob.long_net_t)]},
            index=rob.index)
        latex_table("tab6_s03_robustness", "Robustness of S-03", "tab:robust", t6, "lcccc",
                    "FF6 $\\alpha$ in \\% per month ($t$-statistic), July 1974 -- December 2025 unless stated. "
                    "Each line changes one choice of the strategy. Variants 1--5 and 7 were chosen before being "
                    "run; variant 6 was added after a diagnostic run of the same check. "
                    "With equal weights, only the June trades are charged, so read its gross alpha. "
                    "$^{*}$: $t \\geq 2.78$.", colsep="4pt")
        by = read("s03_by_period.csv")
        dec = by[by.group == "decade"].pivot(index="period", columns="series", values=["alpha", "t"])
        order = [p for p in ["1974-1979", "1980s", "1990s", "2000s", "2010s", "2020-2025"] if p in dec.index]
        t7 = pd.DataFrame({"L/S gross": [f"{dec.loc[p, ('alpha', 'ls_gross')]:.2f} ({dec.loc[p, ('t', 'ls_gross')]:.1f})" for p in order],
                           "L/S net": [f"{dec.loc[p, ('alpha', 'ls_net')]:.2f} ({dec.loc[p, ('t', 'ls_net')]:.1f})" for p in order]},
                          index=order)
        pub = by[by.group != "decade"]
        for _, row in pub.iterrows():
            label = (row.group.replace("signal ", "").replace(" (published", ", published").replace(")", "")
                     + ": " + row.period).replace("_", "\\_")
            t7.loc[label] = ["", f"{row.alpha:.2f} ({row.t:.1f})"] \
                if row.series == "ls_net" else [f"{row.alpha:.2f} ({row.t:.1f})", ""]
        plac = read("s03_placebo.csv")
        if plac is not None:
            real = alpha_cell(a3, "ls_gross", "full")[0]
            t7.loc[f"Placebo: {len(plac)} runs, mean (95th percentile)"] = [
                f"{plac.alpha.mean():.2f} ({plac.alpha.quantile(.95):.2f})", ""]
            t7.loc["Placebo runs reaching the real gross alpha"] = [f"{int((plac.alpha >= real).sum())} of {len(plac)}", ""]
        latex_table("tab7_s03_by_period", "S-03 over time, around publication, and placebo", "tab:time", t7, "lcc",
                    "FF6 $\\alpha$ in \\% per month ($t$-statistic). Single-signal rows are the long/short "
                    "portfolio of that signal alone, gross (rd\\_me: sorted among firms with R\\&D). Placebo: the "
                    "same strategy with the scores shuffled at random among stocks each June.")

    # ---- table 8: q5 spanning (from 22_s03_accounting.py) ---------------------------------------------------------
    span = read("s03_spanning.csv", index_col=0)
    if span is None:
        print("\n  s03_spanning.csv missing (run code/22_s03_accounting.py): table 8 skipped")
    else:
        keep = ["S-03 ls_net on FF6", "S-03 ls_net on q5", "S-03 ls_net on FF6 + EG", "EG on FF6",
                "EG on FF6 + S-03 ls_net"]
        labels = ["S-03 net on FF6", "S-03 net on q5", "S-03 net on FF6 + EG", "EG on FF6", "EG on FF6 + S-03 net"]
        sp = span.loc[keep]
        t8 = pd.DataFrame({"$\\alpha$": [f"{a:.2f}{star(t)}" for a, t in zip(sp.alpha_pct, sp.t_ols)],
                           "$t$": [f"{t:.2f}" for t in sp.t_ols],
                           "Slope on EG": [f"{v:.2f}" if pd.notna(v) else "" for v in sp.b_q_eg],
                           "Slope on S-03": [f"{v:.2f}" if pd.notna(v) else "" for v in sp.b_s03_ls_net],
                           "$R^2$": [f"{v:.2f}" for v in sp.r2]}, index=labels)
        latex_table("tab8_s03_spanning", "S-03 and the expected-growth factor of q5", "tab:span", t8, "lccccc",
                    "OLS regressions, July 1974 -- December 2025. EG: expected-growth factor of Hou, Mo, Xue \\& "
                    "Zhang (2021), built from Tobin's q, operating cash flows and the change in ROE. FF6 slopes "
                    "not shown. $^{*}$: $t \\geq 2.78$.")
    # ---- table 10: price impact (from 22_s03_accounting.py) ----------------------------------------------------------
    pim = read("s03_price_impact.csv", index_col=0)
    if pim is None:
        print("\n  s03_price_impact.csv missing (run code/22_s03_accounting.py): table 10 skipped")
    else:
        a_n, t_n = alpha_cell(a3, "ls_net", "full")
        a_l, t_l = alpha_cell(a3, "long_net", "full")
        a_p, t_p = alpha_cell(a3, "ls_net", "post2003")
        sc = 100 * (r3.loc[START:END].tc_L + r3.loc[START:END].tc_S).mean()
        rows = {"Spread only (headline)": [f"{sc:.3f}", "--", f"{a_n:.2f}{star(t_n)} ({t_n:.1f})",
                                                f"{a_p:.2f}{star(t_p)} ({t_p:.1f})", f"{a_l:.2f}{star(t_l)} ({t_l:.1f})"]}
        names = {1e7: "\\$10m", 1e8: "\\$100m", 1e9: "\\$1bn"}
        for _, r in pim.iterrows():
            label = (f"+ impact, {names.get(r.aum_per_leg, r.aum_per_leg)} per leg"
                     + (" (daily vol.)" if r.volume_days > 1 else ""))
            rows[label] = [f"{r.spread_cost_pct_month:.3f}", f"{r.impact_pct_month:.4f}",
                           f"{r.ls_net_pi_full_alpha:.2f}{star(r.ls_net_pi_full_t)} ({r.ls_net_pi_full_t:.1f})",
                           f"{r.ls_net_pi_post2003_alpha:.2f}{star(r.ls_net_pi_post2003_t)} ({r.ls_net_pi_post2003_t:.1f})",
                           f"{r.long_net_pi_full_alpha:.2f}{star(r.long_net_pi_full_t)} ({r.long_net_pi_full_t:.1f})"]
        t10 = pd.DataFrame.from_dict(rows, orient="index",
                                     columns=["Spread cost", "Price impact", "L/S $\\alpha$", "L/S $\\alpha$, 2003+",
                                              "Long-only $\\alpha$"])
        latex_table("tab10_s03_price_impact", "S-03 net of bid-ask spread and price impact", "tab:impact", t10,
                    "lccccc",
                    "Costs in \\% per month (long/short, both legs), July 1974 -- December 2025; FF6 $\\alpha$ in \\% "
                    "per month ($t$-statistic). Price impact (course formula): $\\sum_i \\lambda_i "
                    "\\sqrt{V_0 |\\Delta w_i| / DolVol_i}\\,|\\Delta w_i|$ for each leg of value $V_0$, with the June "
                    "dollar volume and $\\lambda$ = 2.5\\%, 1.5\\%, 1.0\\% for micro, small and large stocks (below the "
                    "NYSE 20th percentile, 20th--50th, above the median). Daily volume: monthly dollar volume / 21. "
                    "Charged at the June rebalancing, on top of the spread cost. $^{*}$: $t \\geq 2.78$.",
                    size=r"\footnotesize", colsep="4pt")
    print(f"\n[LaTeX tables in {LATEX.relative_to(up.ROOT)}, csv copies in {CSV.relative_to(up.ROOT)}]")


if __name__ == "__main__":
    main()
