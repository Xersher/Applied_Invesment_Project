"""
33_risk.py: RESULTS. Value-at-Risk (VaR) and Expected Shortfall (ES) of the headline strategy S-03, with S-04
and the US stock market for comparison.

Run (from the project folder):   python code/33_risk.py        (after 22_s03_accounting.py and 23_s04_...)

  Reads   output/tables/s03_returns.csv, s04_returns.csv (if present), data/processed/03_factors.parquet
  Writes  output/tables/s03_risk.csv                 every series x window x confidence level (95%, 99%)
          output/tables/latex/tab9_s03_risk.tex      full sample, ready for \\input{} (+ report/tab9_s03_risk.csv)
          output/figures/, one chart per file (.png and .pdf; separate files since 9 Nov 2026):
            fig8a_s03_ls_net_growth      long/short net: growth of $1 (gross in grey)
            fig8b_s03_ls_net_monthly     long/short net: monthly returns, months beyond the 95% VaR in orange
            fig8c_s03_ls_net_distribution  long/short net: distribution with the 95% VaR and ES
            fig9a/b/c_s03_long_net_...   the same three charts for the long-only portfolio
  Log     output/logs/33_risk.txt

Definitions (utils_risk.py): one-month horizon; VaR and ES are POSITIVE LOSSES in % per month. Historical
VaR = lower empirical quantile; historical ES = average of the worst (1 - level) share of months (Acerbi &
Tasche 2002); normal VaR / ES as a benchmark (a historical ES above the normal ES = fat left tail);
95% intervals from a 12-month moving-block bootstrap (2,000 draws, fixed seed).
Which returns: long/short series are zero-investment returns, so the loss is per $1 held long and $1 short;
long-only and market are total returns (what a long-only investor loses, not in excess of T-bills).
Net series already include the trading costs, which are charged in July (rebalancing month).
"""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402

import utils_paths as up  # noqa: E402
from utils_evaluate import load_factors  # noqa: E402
from utils_risk import BLOCK, BOOT, CI, LEVELS, SEED, plot_returns_separate, risk_table  # noqa: E402

START, END, SPLIT = 197407, 202512, 200301
WINDOWS = [("1974-2025", START, END), ("1974-2002", START, 200212), ("2003-2025", SPLIT, END)]
LATEX, CSV = up.TABLES / "latex", up.TABLES / "report"


def latex_table(name: str, caption: str, label: str, df: pd.DataFrame, colfmt: str, note: str) -> None:
    """Same layout as the tables of 32_tables_report.py (booktabs, threeparttable, note below) + csv twin."""
    head = " & ".join([""] + [str(c) for c in df.columns]) + r" \\"
    rows = [" & ".join([str(i)] + [str(v) for v in r]) + r" \\" for i, r in zip(df.index, df.to_numpy())]
    tex = "\n".join([r"\begin{table}[H]", r"\centering", r"\begin{threeparttable}",
                     rf"\caption{{{caption}}}\label{{{label}}}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
                     rf"\begin{{tabular}}{{{colfmt}}}",
                     r"\toprule", head, r"\midrule"] + rows +
                    [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}\footnotesize", rf"\item Note: {note}",
                     r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}", ""])
    LATEX.mkdir(parents=True, exist_ok=True)
    CSV.mkdir(parents=True, exist_ok=True)
    (LATEX / f"{name}.tex").write_text(tex)
    df.to_csv(CSV / f"{name}.csv")
    print(f"\n=== {name}: {caption} ===\n{df.to_string()}")


def main() -> None:
    up.start_log(__file__)
    t0 = time.time()
    p3 = up.TABLES / "s03_returns.csv"
    if not p3.exists():
        raise SystemExit("MISSING: output/tables/s03_returns.csv -> run code/22_s03_accounting.py first")
    s03 = pd.read_csv(p3, index_col=0)
    fac = load_factors()
    series = {"S-03 L/S, gross": s03.ls_gross, "S-03 L/S, net": s03.ls_net, "S-03 long-only, net": s03.long_net}
    p4 = up.TABLES / "s04_returns.csv"
    if p4.exists():
        series["S-04 L/S, net"] = pd.read_csv(p4, index_col=0).ls_net
    series["US market"] = fac.mktrf + fac.rf
    df = pd.DataFrame(series).loc[START:END]
    print(f"series: {', '.join(df.columns)}; {START}-{END}; levels {', '.join(f'{100 * l:g}%' for l in LEVELS)}")
    print(f"bootstrap: {BOOT} draws, {BLOCK}-month blocks, seed {SEED}, {100 * CI:g}% intervals\n")

    tab = risk_table(df, LEVELS, WINDOWS, BOOT, BLOCK)
    pd.set_option("display.width", 230)
    for s in df.columns:
        t = tab[tab.series == s]
        print(f"=== {s} ===")
        for _, m in t.drop_duplicates("window").iterrows():
            print(f"  {m['window']} ({m['n']} months): mean {m['mean_pct']:.2f}%, SD {m['sd_pct']:.2f}%, "
                  f"skewness {m['skew']:.2f}, excess kurtosis {m['exkurt']:.2f}, worst month {m['worst_pct']:.2f}% "
                  f"({m['worst_month']})")
        for _, m in t.iterrows():
            print(f"    {m['window']} {100 * m['level']:g}%: VaR {m.var_hist_pct:5.2f} [{m.var_hist_lo:5.2f}, "
                  f"{m.var_hist_hi:5.2f}]  ES {m.es_hist_pct:5.2f} [{m.es_hist_lo:5.2f}, {m.es_hist_hi:5.2f}]  "
                  f"normal VaR {m.var_normal_pct:5.2f}, ES {m.es_normal_pct:5.2f}  ({m.n_tail:.1f} tail months)")
    tab.to_csv(up.TABLES / "s03_risk.csv", index=False)

    # ---- LaTeX table: full sample ----------------------------------------------------------------------------
    full = tab[tab.window == WINDOWS[0][0]]
    rows = {}
    for s in df.columns:
        a, b = full[(full.series == s) & (full.level == 0.95)].iloc[0], full[(full.series == s) & (full.level == 0.99)].iloc[0]
        rows[s] = [f"{a.var_hist_pct:.1f}", f"{a.es_hist_pct:.1f} [{a.es_hist_lo:.1f}, {a.es_hist_hi:.1f}]",
                   f"{b.var_hist_pct:.1f}", f"{b.es_hist_pct:.1f} [{b.es_hist_lo:.1f}, {b.es_hist_hi:.1f}]",
                   f"{b.es_normal_pct:.1f}", f"{a['skew']:.2f}", f"{a['exkurt']:.1f}"]
    t9 = pd.DataFrame.from_dict(rows, orient="index",
                                columns=["VaR 95\\%", "ES 95\\%", "VaR 99\\%", "ES 99\\%", "Normal ES 99\\%",
                                         "Skew", "Ex. kurt."])
    n = int(full.n.iloc[0])
    latex_table("tab9_s03_risk", "Value-at-Risk and Expected Shortfall, one-month horizon", "tab:risk", t9,
                "lccccccc",
                f"July 1974 -- December 2025, {n} months. Historical VaR and ES as monthly losses in \\% (positive "
                "= loss); ES is the average loss in the worst 5\\% (1\\%) of months; at 99\\% only about 6 months are in "
                "the tail. Brackets: 95\\% interval from "
                f"a {BLOCK}-month moving-block bootstrap ({BOOT:,} draws). Normal ES: the ES of a normal "
                "distribution with the same mean and standard deviation. Long/short: zero-investment return per "
                "\\$1 long and \\$1 short; long-only and market: total returns. Net series include trading costs.")

    # ---- figures ------------------------------------------------------------------------------------------------
    up.FIGURES.mkdir(parents=True, exist_ok=True)
    figs = []
    for num, col, gross in [("8", "ls_net", "ls_gross"),
                                  ("9", "long_net", "long_gross")]:
        outs = tuple(up.FIGURES / f"fig{num}{k}_s03_{col}_{kind}"
                     for k, kind in zip("abc", ("growth", "monthly", "distribution")))
        figs += plot_returns_separate(s03[col].loc[START:END].rename(col), outs,
                                      compare=s03[gross], compare_label="gross")
    print("\nfigures (one chart per file):\n  " + "\n  ".join(sorted({p.stem for p in figs})))
    print(f"\n[wrote s03_risk.csv, latex/tab9_s03_risk.tex and {len(figs)} figure files (.png/.pdf); "
          f"{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
