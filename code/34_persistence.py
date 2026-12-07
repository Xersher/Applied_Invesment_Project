"""
34_persistence.py: RESULTS. How slowly does the strategy's information fade? The strategy and each of its
three signals rebuilt with signals 0 to 4 years OLDER than specified.

Run (from the project folder):   python code/34_persistence.py      (after 07_signals_compustat.py; ~1 minute)

  Reads   the same files as 22_s03_accounting.py
  Writes  output/tables/s03_persistence.csv                one row per age of the signals
          output/tables/latex/tab11_s03_persistence.tex    ready for \\input{} (+ report/tab11_s03_persistence.csv)
  Log     output/logs/34_persistence.txt

Question: R&D pays off over many years. Does the R&D signal predict returns only in the year after it is
reported (news the market absorbs quickly), or for years (a persistent characteristic of the firm)?
Method: everything as in 22_s03_accounting.py except that in June t the signals of fiscal year t-1-k are used
(utils_accounting.simulate(lag_years=k)), k = 0 (as specified), 1, 2, 3, 4. The whole signal is k years
older, including the December market cap in the denominators of bm_int and rd_me. A firm needs a Compustat
record k+1 years before formation, so the universe shrinks a little with k (median universe reported).
Reported: FF6 alpha of the composite long/short, net and gross, and of each single-signal long/short
portfolio (gross; rd_me sorted among firms with R&D), July 1974 - December 2025, OLS t.
DISCLOSE: this table was added on 9 Nov 2026 after a diagnostic run of the same calculation; it describes the
headline strategy and selects nothing.
"""
from __future__ import annotations

import time

import pandas as pd

import utils_paths as up
from utils_accounting import SIGNALS, load_inputs, simulate
from utils_evaluate import alpha_table, load_factors

START, END = 197407, 202512
AGES = [0, 1, 2, 3, 4]
LATEX, CSV = up.TABLES / "latex", up.TABLES / "report"
NAMES = {"bm_int": "\\texttt{bm\\_int}", "cop": "\\texttt{cop}", "rd_me": "\\texttt{rd\\_me}"}   # as in Table 7


def star(t: float) -> str:
    return "$^{*}$" if t >= 2.78 else ""


def cell(a: float, t: float) -> str:
    return f"{a:.2f}{star(t)} ({t:.2f})"


def main() -> None:
    up.start_log(__file__)
    up.need(up.FACTORS)
    t0 = time.time()
    fac = load_factors()
    inp = load_inputs()
    rows = []
    for k in AGES:
        res, lg = simulate(inp, lag_years=k)
        w = res.loc[START:END]
        row = {"age_years": k, "universe_median": float(lg.loc[START // 100:].universe.median())}
        for s in ["ls_net", "ls_gross"] + [f"ls_{x}" for x in SIGNALS]:
            f6 = alpha_table(w[s].dropna(), fac).loc["FF6"]
            row[f"{s}_alpha"], row[f"{s}_t"], row[f"{s}_n"] = f6.alpha_pct, f6.t_ols, int(f6.n)
        rows.append(row)
        print(f"k = {k}: composite net {cell(row['ls_net_alpha'], row['ls_net_t'])}, gross "
              f"{cell(row['ls_gross_alpha'], row['ls_gross_t'])}; "
              + "; ".join(f"{s} {cell(row[f'ls_{s}_alpha'], row[f'ls_{s}_t'])}" for s in SIGNALS)
              + f"; median universe {row['universe_median']:.0f}")
    tab = pd.DataFrame(rows).set_index("age_years")
    tab.to_csv(up.TABLES / "s03_persistence.csv")

    # ---- LaTeX table (same layout as 32_tables_report.py) --------------------------------------------------------
    label = {0: "As specified", 1: "1 year older", 2: "2 years older", 3: "3 years older", 4: "4 years older"}
    t11 = pd.DataFrame({
        "Composite, net": [cell(r.ls_net_alpha, r.ls_net_t) for _, r in tab.iterrows()],
        "Composite, gross": [cell(r.ls_gross_alpha, r.ls_gross_t) for _, r in tab.iterrows()],
        **{NAMES[s]: [cell(r[f"ls_{s}_alpha"], r[f"ls_{s}_t"]) for _, r in tab.iterrows()] for s in SIGNALS}},
        index=[label[k] for k in tab.index])
    head = (r" & \multicolumn{2}{c}{Composite} & \multicolumn{3}{c}{Single signals, gross} \\" "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}" "\n"
            + " & ".join(["Age of the signals", "net", "gross"] + [NAMES[s] for s in SIGNALS]) + r" \\")
    body = [" & ".join([i] + list(r)) + r" \\" for i, r in zip(t11.index, t11.to_numpy())]
    note = ("FF6 $\\alpha$ in \\% per month (OLS $t$-statistic), July 1974 -- December 2025. Each row rebuilds the "
            "strategy with signals $k$ years older than specified (as specified: fiscal year $t-1$ in June $t$), including the December market cap in the "
            "denominators of the book-to-market and R\\&D signals; a firm needs a Compustat record $k+1$ years "
            "before formation. Single-signal columns: long the top 10\\%, short the bottom 10\\% of that signal "
            "(NYSE breakpoints), same universe, before costs; R\\&D sorted among firms with R\\&D. "
            "$^{*}$: $t \\geq 2.78$.")
    tex = "\n".join([r"\begin{table}[H]", r"\centering", r"\begin{threeparttable}",
                     r"\caption{How slowly the information fades: the composite with older signals}"
                     r"\label{tab:persistence}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
                     r"\begin{tabular}{lccccc}", r"\toprule", head, r"\midrule"] + body +
                    [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}\footnotesize", rf"\item Note: {note}",
                     r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}", ""])
    LATEX.mkdir(parents=True, exist_ok=True)
    CSV.mkdir(parents=True, exist_ok=True)
    (LATEX / "tab11_s03_persistence.tex").write_text(tex)
    t11.to_csv(CSV / "tab11_s03_persistence.csv")
    print(f"\n{t11.to_string()}")
    print(f"\n[wrote s03_persistence.csv and latex/tab11_s03_persistence.tex; {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
