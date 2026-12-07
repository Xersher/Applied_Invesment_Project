"""
35_cop_cashflow.py: RESULTS. Robustness of S-03 to how cash profitability is measured: cop (balance-sheet
changes, simplified Ball et al. 2016) replaced by cop_cf (the cash-flow statement, see 07_signals_compustat.py).

Run (from the project folder):   python code/35_cop_cashflow.py        (after 07 and 22; about 20 seconds)

  Reads   the same files as 22_s03_accounting.py (07_signals_compustat.parquet must contain cop_cf)
  Writes  output/tables/s03_cop_cf.csv   one row per portfolio: FF6 alphas (net, gross, after 2003, long-only),
                                         q5 alpha and EG slope, trading, over the common window
  Log     output/logs/35_cop_cashflow.txt

Why a separate script (not a variant of 30_robustness.py): cop_cf exists only from fiscal year 1988 (SFAS 95),
so the comparison needs its own window, July 1989 - December 2025, and both portfolios are evaluated on it.
Running it does not touch any table or figure of the frozen run.

DISCLOSE in the paper: added on 10 Nov 2026, AFTER the q5 result was known, as a robustness check of the
"simplified cop" (the file lacks XPP, DRC, DRLT, XACC). Defined before its first run (definition and window
written in this header and in 07_signals_compustat.py); reported whatever it shows; logged in the specification log.
Before July 1989 the variant's score uses bm_int and rd_me only (cop_cf missing); those months are not evaluated.
The July 1989 rebalancing of the variant therefore includes the switch to three signals (one month of extra cost).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import utils_paths as up
from utils_accounting import load_inputs, simulate
from utils_evaluate import MODELS, alpha_table, load_factors, ols

START, END, SPLIT = 198907, 202512, 200301   # first June with cop_cf: 1989 (fiscal years ending in 1988)
BASE = ["bm_int", "cop", "rd_me"]
VARIANT = ["bm_int", "cop_cf", "rd_me"]


def alpha(y: pd.Series, fac: pd.DataFrame, model: str, long_only: bool = False) -> tuple[float, float, int]:
    t = alpha_table(y.dropna(), fac, long_only=long_only).loc[model]
    return round(float(t.alpha_pct), 3), round(float(t.t_ols), 2), int(t.n)


def eg_slope(y: pd.Series, fac: pd.DataFrame) -> float:
    cols = MODELS["q5"]
    d = pd.concat([y.rename("y"), fac[cols]], axis=1, join="inner").dropna()
    return round(float(ols(d.y.to_numpy(), d[cols].to_numpy())["b"][1 + cols.index("q_eg")]), 2)


def row(name: str, res: pd.DataFrame, lg: pd.DataFrame | None, fac: pd.DataFrame, col: str = "ls_net") -> dict:
    w = res.loc[START:END]
    r = {"portfolio": name}
    r["ff6_net_alpha"], r["ff6_net_t"], r["months"] = alpha(w[col], fac, "FF6")
    r["q5_net_alpha"], r["q5_net_t"], _ = alpha(w[col], fac, "q5")
    r["eg_slope"] = eg_slope(w[col], fac)
    if lg is not None:                                   # composite portfolios only
        r["ff6_gross_alpha"], r["ff6_gross_t"], _ = alpha(w.ls_gross, fac, "FF6")
        r["ff6_net_2003_alpha"], r["ff6_net_2003_t"], _ = alpha(res.loc[SPLIT:END, "ls_net"], fac, "FF6")
        r["ff6_long_net_alpha"], r["ff6_long_net_t"], _ = alpha(w.long_net, fac, "FF6", long_only=True)
        after = lg.loc[START // 100:]
        r["traded_per_month"] = round((after.traded_L + after.traded_S).mean() / 12, 3)
        r["stocks_long"] = int(after.n_L.median())
    return r


def main() -> None:
    up.start_log(__file__)
    t0 = time.time()
    fac = load_factors()
    inp = load_inputs()
    if "cop_cf" not in inp["sig"].columns:
        raise SystemExit("cop_cf is not in 07_signals_compustat.parquet: rerun python code/07_signals_compustat.py")

    print(f"cop (balance sheet) vs cop_cf (cash-flow statement), S-03 rules otherwise unchanged; "
          f"window {START}-{END}\n")
    sig = inp["sig"]
    both = sig[sig.form_year >= START // 100][["form_year", "cop", "cop_cf"]].dropna()
    rho = both.groupby("form_year")[["cop", "cop_cf"]].apply(lambda g: g.cop.rank().corr(g.cop_cf.rank()))
    print(f"rank correlation of cop and cop_cf across stocks, each June 1989-2025: median {rho.median():.2f}, "
          f"min {rho.min():.2f} ({rho.idxmin()}), max {rho.max():.2f} ({rho.idxmax()})")

    base_res, base_lg = simulate(inp, signals=BASE)
    var_res, var_lg = simulate(inp, signals=VARIANT)

    rows = [row("S-03 as specified (cop)", base_res, base_lg, fac),
            row("S-03 with cop_cf instead of cop", var_res, var_lg, fac),
            row("single signal: cop", base_res, None, fac, "ls_cop"),
            row("single signal: cop_cf", var_res, None, fac, "ls_cop_cf")]
    out = pd.DataFrame(rows).set_index("portfolio")
    pd.set_option("display.width", 250)
    print("\nFF6 and q5 alphas, % per month (t), July 1989 - December 2025; composites net of trading costs,"
          " single signals gross:")
    print(out.to_string())
    out.to_csv(up.TABLES / "s03_cop_cf.csv")

    d = out.loc["S-03 with cop_cf instead of cop"]
    b = out.loc["S-03 as specified (cop)"]
    print(f"\nReading: replacing cop by cop_cf changes the net FF6 alpha from {b.ff6_net_alpha:.2f} (t {b.ff6_net_t:.2f}) "
          f"to {d.ff6_net_alpha:.2f} (t {d.ff6_net_t:.2f}), and the q5 alpha from {b.q5_net_alpha:.2f} (t {b.q5_net_t:.2f}) "
          f"to {d.q5_net_alpha:.2f} (t {d.q5_net_t:.2f}); EG slope {b.eg_slope:.2f} -> {d.eg_slope:.2f}.")
    print(f"\n[wrote output/tables/s03_cop_cf.csv; {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
