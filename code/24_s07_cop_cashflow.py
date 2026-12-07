"""
24_s07_cop_cashflow.py: STRATEGY S-07. S-03 with cash profitability measured from the cash-flow statement.

Run (from the project folder):   python code/24_s07_cop_cashflow.py
  (after 07_signals_compustat.py has been rerun with the cop_cf signal, and after 22_s03_accounting.py)

  Reads   data/processed/07_signals_compustat.parquet  bm_int, cop_cf, rd_me
          data/processed/02_crsp_panel.parquet, 03_factors.parquet, 05_spreads_monthly.parquet
          output/tables/s03_returns.csv                (to compare with S-03 on the same months)
  Writes  output/tables/s07_returns.csv, s07_alphas.csv, s07_rebalancing.csv   (from July 1989 / June 1989)
  Log     output/logs/24_s07_cop_cashflow.txt

Thesis: as S-03. Only the measure of cash profitability changes: cop (balance-sheet changes, simplified
Ball et al. 2016) is replaced by cop_cf (07_signals_compustat.py):
    cop_cf = (OANCF + XRD + XINT) / AT
operating cash flow from the statement of cash flows, with R&D and interest added back (missing XRD or XINT
count as 0), over total assets; after cash taxes (taxes paid are not in our file).

STATUS (written on 10 Nov 2026, before the first run of THIS script; read before using any number):
  - NOT a pre-registered test. S-07 was defined after the q5 result was known, and its composite was already
    evaluated in 35_cop_cashflow.py (same day: net FF6 0.716%, t 4.25; q5 0.211%, t 1.34, July 1989 - Dec 2025).
    It is a disclosed extension and goes in the specification log.
  - NOT eligible as the headline: OANCF exists only from fiscal year 1988 (SFAS 95), so the strategy can be
    evaluated from July 1989 only: 438 months, short of the project's "more than 50 years" (600 months).
    S-03 stays the headline whatever this script shows; S-07 is reported as a tested extension, next to S-03
    on the same months.
  - Everything else exactly as S-03: equal-weighted average of scaled ranks, at least 2 of the 3 signals,
    size >= NYSE 20th percentile, no financials, top/bottom 10% (NYSE breakpoints), value-weighted, rebalanced
    each June, trading costs with the same spreads, price impact as in 22 (utils_accounting.py / utils_costs.py).
  - Before June 1989 cop_cf is missing for every firm, so the engine's score uses bm_int and rd_me only; those
    months are NOT S-07 and are neither evaluated nor written. The July 1989 cost includes the switch from that
    two-signal portfolio (one month of extra cost, a small penalty against S-07).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import utils_paths as up
from utils_accounting import load_inputs, simulate
from utils_evaluate import MODELS, alpha_table, load_factors, ols

SPEC = "S-07"
PREFIX = "s07"
SIGNALS = ["bm_int", "cop_cf", "rd_me"]
START, END = 198907, 202512          # first June with cop_cf: 1989 (fiscal years ending in 1988)
SPLIT = 200301
WINDOWS = [(START, END, "full"), (START, 200212, "pre2003"), (SPLIT, END, "post2003"),
           (199301, END, "observed spreads"), (201701, END, "post-publication")]


def ff6_q5(y: pd.Series, fac: pd.DataFrame, long_only: bool = False) -> str:
    t = alpha_table(y.dropna(), fac, long_only=long_only)
    return (f"FF6 {t.loc['FF6', 'alpha_pct']:6.3f}% (t {t.loc['FF6', 't_ols']:5.2f}), "
            f"q5 {t.loc['q5', 'alpha_pct']:6.3f}% (t {t.loc['q5', 't_ols']:5.2f})")


def main() -> None:
    up.start_log(__file__)
    up.need(up.FACTORS)
    t0 = time.time()
    print(f"{SPEC}: signals {SIGNALS} (equal weights), >= 2 signals, size >= NYSE 20%, legs top/bottom 10%, "
          f"rebalanced each June, no financials, evaluated {START}-{END}")
    print("STATUS: defined after the q5 result; 438 months (< 600): a disclosed extension, not a headline candidate\n")
    inp = load_inputs()
    if "cop_cf" not in inp["sig"].columns:
        raise SystemExit("cop_cf is missing from 07_signals_compustat.parquet: rerun python code/07_signals_compustat.py")
    fac = load_factors()
    res_all, lg_all = simulate(inp, signals=SIGNALS)
    res, lg = res_all.loc[START:END].copy(), lg_all.loc[START // 100:].copy()

    # ---- the measure: coverage among the firms of the June universe in the first years ------------------------------
    sig = inp["sig"]
    first = sig[sig.form_year.between(1989, 1993)].groupby("form_year").cop_cf.apply(lambda s: s.notna().mean())
    print("Share of PERMNO-years of the Compustat file with cop_cf, first Junes:",
          ", ".join(f"{int(y)} {v:.0%}" for y, v in first.items()))
    cov = sig[sig.form_year.between(1989, 2025)].groupby((sig.form_year // 10) * 10).cop_cf.apply(lambda s: s.notna().mean())
    print("Same, by decade of formation:", ", ".join(f"{int(d)}s {v:.0%}" for d, v in cov.items()))

    # ---- portfolio and costs -------------------------------------------------------------------------------------
    print(f"\nformation years {lg.index.min()}-{lg.index.max()}; holding months {res.index.min()}-{res.index.max()}")
    print(f"universe per June (median): {lg.universe.median():.0f} stocks; stocks per leg (median): "
          f"long {lg.n_L.median():.0f}, short {lg.n_S.median():.0f}")
    tw_month = (lg.traded_L + lg.traded_S).mean() / 12
    print(f"traded weight per year: long {lg.traded_L.mean():.3f}, short {lg.traded_S.mean():.3f} "
          f"-> per month (both legs) {tw_month:.3f}  (June 1989 includes the switch from the two-signal portfolio)")
    print("\nTrading cost per year (% of each leg, charged in July):")
    for a, b in [(1989, 1992), (1993, 2002), (2003, 2025)]:
        x = lg.loc[a:b]
        print(f"  {a}-{b}: long {100 * x.tc_L.mean():.2f}%, short {100 * x.tc_S.mean():.2f}% "
              f"-> long/short {100 * (x.tc_L + x.tc_S).mean() / 12:.3f}% per month")

    # ---- alphas ------------------------------------------------------------------------------------------------------
    pd.set_option("display.width", 220)
    show = ["alpha_pct", "t_ols", "r2", "n", "first", "last", "ann_appraisal"]
    tables = []
    for s in ("ls_net", "ls_gross", "long_net", "long_gross", "ls_net_pi", "long_net_pi"):
        for lo, hi, name in WINDOWS:
            y = res.loc[lo:hi, s].dropna()
            tab = alpha_table(y, fac, long_only=s.startswith("long"))
            tables.append(tab.assign(series=s, window=f"{lo}-{hi}", period=name))
            if name == "full" and not s.endswith("_pi"):
                print(f"\n=== {s}: mean {100 * y.mean():.3f}% per month, t(mean) "
                      f"{y.mean() / y.std() * np.sqrt(len(y)):.2f}, {len(y)} months ===")
                print(tab[show].round(3).to_string())
            elif not s.endswith("_pi"):
                f6 = tab.loc["FF6"]
                print(f"   {name:16s} {lo}-{hi}: FF6 alpha {f6.alpha_pct:6.3f}% (t {f6.t_ols:5.2f}, {int(f6.n)} months)")
    alltab = pd.concat(tables)
    for s in ("ls_net_pi", "long_net_pi"):
        f6 = alltab[(alltab.series == s) & (alltab.period == "full")].loc["FF6"]
        print(f"net of spread AND price impact ($10m per leg), {s}: FF6 {f6.alpha_pct:.3f}% (t {f6.t_ols:.2f})")

    # ---- S-07 next to S-03 on the same months ------------------------------------------------------------------------
    s3 = up.TABLES / "s03_returns.csv"
    print(f"\nS-07 AND S-03 ON THE SAME MONTHS ({START}-{END}; S-03 = 22_s03_accounting.py):")
    if not s3.exists():
        print("  s03_returns.csv missing: run code/22_s03_accounting.py, then this script again")
    else:
        r3 = pd.read_csv(s3, index_col=0).loc[START:END]
        for s, lo_only in [("ls_net", False), ("ls_gross", False), ("long_net", True)]:
            print(f"  {s:8s}  S-07: {ff6_q5(res[s], fac, lo_only)} | S-03: {ff6_q5(r3[s], fac, lo_only)}")
        diff = (res.ls_net - r3.ls_net).dropna()
        print("  S-07 minus S-03, net long/short: " + ff6_q5(diff, fac))

    # ---- q5: spanning by the expected-growth factor (as in 22) ---------------------------------------------------------
    cols6, eg = MODELS["FF6"], fac.q_eg
    print("\nq5 SPANNING (S-07 net long/short):")
    for name, y, X in [("S-07 on FF6 + EG", res.ls_net, fac[cols6 + ["q_eg"]]),
                       ("EG on FF6 + S-07", eg.loc[START:END], fac[cols6].join(res.ls_net.rename("s07")))]:
        d = pd.concat([y.rename("y"), X], axis=1, join="inner").dropna()
        o = ols(d.y.to_numpy(), d.drop(columns="y").to_numpy())
        slope = o["b"][-1]
        print(f"  {name:18s}: alpha {100 * o['b'][0]:6.3f}% (t {o['t'][0]:5.2f}), slope on the last regressor {slope:.2f}")

    print("\nThe single signals (top minus bottom 10%, same universe, gross):")
    for sgl in SIGNALS:
        print(f"   {sgl:7s} {START}-{END}: {ff6_q5(res[f'ls_{sgl}'], fac)}")

    for s in ("ls_net", "long_net"):
        f6 = alltab[(alltab.series == s) & (alltab.period == "full")].loc["FF6"]
        verdict = "t >= 2.78" if f6.t_ols >= 2.78 else "t < 2.78"
        print(f"\nRESULT ({s}, FF6, {START}-{END}, {int(f6.n)} months): alpha {f6.alpha_pct:.3f}% per month, "
              f"t = {f6.t_ols:.2f} ({verdict}). Not a headline candidate: sample shorter than 50 years.")
    g = alltab[(alltab.series == "ls_gross") & (alltab.period == "full")].loc["FF6", "alpha_pct"] / 100
    if g > 0:
        print(f"Break-even spread (uniform, both legs): {200 * g / tw_month:.2f}% full spread")

    res.to_csv(up.TABLES / f"{PREFIX}_returns.csv")
    alltab.to_csv(up.TABLES / f"{PREFIX}_alphas.csv")
    lg.to_csv(up.TABLES / f"{PREFIX}_rebalancing.csv")
    print(f"\n[wrote {PREFIX}_returns.csv, {PREFIX}_alphas.csv, {PREFIX}_rebalancing.csv in output/tables; "
          f"{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
