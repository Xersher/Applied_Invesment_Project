"""
23_s04_intangible_efficiency.py: STRATEGY S-04. S-03 plus a fourth signal: intangible efficiency.

Run (from the project folder):   python code/23_s04_intangible_efficiency.py
  (after 07_signals_compustat.py has been rerun with the eff signal, and after 22_s03_accounting.py)

  Reads   data/processed/07_signals_compustat.parquet  bm_int, cop, rd_me, eff
          data/processed/02_crsp_panel.parquet, 03_factors.parquet, 05_spreads_monthly.parquet
          output/tables/s03_alphas.csv                 (to compare with S-03, decision rule below)
  Writes  output/tables/s04_returns.csv, s04_alphas.csv, s04_rebalancing.csv
  Log     output/logs/23_s04_intangible_efficiency.txt

Thesis: the market treats every dollar of intangible spending (R&D, organization building) alike.
Some firms turn it into cash, others waste it. Firms with a record of turning intangible investment into
cash profits are undervalued, on top of the three S-03 effects.

PRE-REGISTRATION (written on 5 Nov 2026, BEFORE the first run; nothing below may change after it):
  - Signals: bm_int, cop, rd_me (as S-03) + eff (07_signals_compustat.py):
        eff_t = (cash operating profit_t - cash operating profit_t-3) / intangible investment of t-3..t-1
        intangible investment = R&D + 30% of (SG&A - R&D); needs 4 consecutive fiscal years and
        3-year intangible investment >= 1% of total assets.
  - Everything else exactly as S-03: equal-weighted average of scaled ranks, at least 2 signals,
    size >= NYSE 20th percentile, no financials, top/bottom 10% (NYSE breakpoints), value-weighted,
    rebalanced each June, trading costs with the same spreads (utils_accounting.py / utils_costs.py).
  - DECISION RULE: S-04 replaces S-03 as the headline ONLY IF
        (1) its net long/short FF6 alpha 1974-2025 is at least S-03's, AND
        (2) its net long/short FF6 alpha 2003-2025 passes t >= 2.78.
    Otherwise S-03 stays the headline and S-04 is reported as a tested extension. Both are reported.
  - S-04 is the fourth specification tested (S-01, S-02, S-03, S-04); all four go in the report.

NOTES ADDED 7 Nov 2026 (after the first run; the rule above is unchanged):
  - The share-class correction of 07_signals_compustat.py changes eff slightly: its four consecutive years
    are now those of the firm (gvkey), not of the PERMNO, and S-03 / S-04 are rerun on the corrected data.
  - For information only, the log also shows the FF6 alpha of S-04 minus S-03 (is the difference
    significant?). It does not enter the decision rule.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import utils_paths as up
from utils_accounting import load_inputs, simulate
from utils_evaluate import alpha_table, load_factors

SPEC = "S-04"
PREFIX = "s04"
SIGNALS = ["bm_int", "cop", "rd_me", "eff"]
START, END = 197407, 202512
SPLIT = 200301
WINDOWS = [(START, END, "full"), (START, 200212, "pre2003"), (SPLIT, END, "post2003"),
           (199301, END, "observed spreads")]


def main() -> None:
    up.start_log(__file__)
    up.need(up.FACTORS)
    t0 = time.time()
    print(f"{SPEC}: signals {SIGNALS} (equal weights), >= 2 signals, size >= NYSE 20%, legs top/bottom 10%, "
          f"rebalanced each June, no financials, evaluated {START}-{END}\n")
    inp = load_inputs()
    if "eff" not in inp["sig"].columns:
        raise SystemExit("eff is missing from 07_signals_compustat.parquet: rerun python code/07_signals_compustat.py")
    fac = load_factors()
    res, lg = simulate(inp, signals=SIGNALS)

    # ---- the new signal: coverage in the Compustat file (all linked firm-years, not only the S-04 universe) ------
    sig = inp["sig"]
    cov = sig[sig.form_year.between(1975, 2025)].groupby((sig.form_year // 10) * 10).eff.apply(lambda s: s.notna().mean())
    print("Share of PERMNO-years of the Compustat file with an eff value, by decade of formation:",
          ", ".join(f"{int(d)}s {v:.0%}" for d, v in cov.items()))

    # ---- portfolio and costs -------------------------------------------------------------------------------------
    print(f"\nformation years {lg.index.min()}-{lg.index.max()}; holding months {res.index.min()}-{res.index.max()}")
    print(f"universe per June (median): {lg.universe.median():.0f} stocks; stocks per leg (median): "
          f"long {lg.n_L.median():.0f}, short {lg.n_S.median():.0f}")
    after = lg.loc[lg.index >= START // 100]
    tw_month = (after.traded_L + after.traded_S).mean() / 12   # Junes 1974-2025 (initial purchase: June 1969)
    print(f"traded weight per year: long {after.traded_L.mean():.3f}, short "
          f"{after.traded_S.mean():.3f} -> per month (both legs) {tw_month:.3f}")
    print("\nTrading cost per year (% of each leg, charged in July):")
    for a, b in [(1974, 1992), (1993, 2002), (2003, 2025)]:
        x = lg.loc[a:b]
        print(f"  {a}-{b}: long {100 * x.tc_L.mean():.2f}%, short {100 * x.tc_S.mean():.2f}% "
              f"-> long/short {100 * (x.tc_L + x.tc_S).mean() / 12:.3f}% per month")

    # ---- alphas ------------------------------------------------------------------------------------------------------
    pd.set_option("display.width", 220)
    show = ["alpha_pct", "t_ols", "r2", "n", "first", "last", "ann_appraisal"]
    tables = []
    for s in ("ls_net", "ls_gross", "long_net", "long_gross"):
        for lo, hi, name in WINDOWS:
            y = res.loc[lo:hi, s].dropna()
            tab = alpha_table(y, fac, long_only=s.startswith("long"))
            tables.append(tab.assign(series=s, window=f"{lo}-{hi}", period=name))
            if name == "full":
                print(f"\n=== {s}: mean {100 * y.mean():.3f}% per month, t(mean) "
                      f"{y.mean() / y.std() * np.sqrt(len(y)):.2f}, {len(y)} months ===")
                print(tab[show].round(3).to_string())
            else:
                f6 = tab.loc["FF6"]
                print(f"   {name:16s} {lo}-{hi}: FF6 alpha {f6.alpha_pct:6.3f}% (t {f6.t_ols:5.2f}, {int(f6.n)} months)")
    alltab = pd.concat(tables)

    print("\nThe new signal alone (top minus bottom 10% on eff, same universe, gross), FF6 alpha:")
    for lo, hi, name in WINDOWS[:3]:
        f6 = alpha_table(res.loc[lo:hi, "ls_eff"].dropna(), fac).loc["FF6"]
        print(f"   eff     {name:7s} {lo}-{hi}: {f6.alpha_pct:6.3f}% (t {f6.t_ols:5.2f})")
    print("\nCorrelation of the single-signal portfolios:")
    print(res[[f"ls_{s}" for s in SIGNALS]].corr().round(2).to_string())

    for s in ("ls_net", "long_net"):
        f6 = alltab[(alltab.series == s) & (alltab.period == "full")].loc["FF6"]
        verdict = "PASSES t >= 2.78" if f6.t_ols >= 2.78 else "does not pass t >= 2.78"
        print(f"\nHEADLINE ({s}, FF6, {START}-{END}): alpha {f6.alpha_pct:.3f}% per month, t = {f6.t_ols:.2f} -> {verdict}")
    g = alltab[(alltab.series == "ls_gross") & (alltab.period == "full")].loc["FF6", "alpha_pct"] / 100
    if g > 0:
        print(f"Break-even spread (uniform, both legs): {200 * g / tw_month:.2f}% full spread")

    # ---- decision rule (pre-registered) -------------------------------------------------------------------------------
    s3 = up.TABLES / "s03_alphas.csv"
    print("\nDECISION RULE (fixed before the run): S-04 becomes the headline only if (1) its net FF6 alpha "
          "1974-2025 >= S-03's AND (2) its net FF6 alpha 2003-2025 has t >= 2.78")
    a4 = alltab[(alltab.series == "ls_net") & (alltab.period == "full")].loc["FF6"]
    t4 = alltab[(alltab.series == "ls_net") & (alltab.period == "post2003")].loc["FF6"]
    if not s3.exists():
        print("  s03_alphas.csv missing: run code/22_s03_accounting.py, then this script again")
    else:
        a3 = pd.read_csv(s3)
        a3 = a3.rename(columns={a3.columns[0]: "model"})
        r3 = a3[(a3.series == "ls_net") & (a3.period == "full") & (a3.model == "FF6")].iloc[0]
        c1, c2 = a4.alpha_pct >= r3.alpha_pct, t4.t_ols >= 2.78
        print(f"  (1) net FF6 alpha 1974-2025: S-04 {a4.alpha_pct:.3f}% vs S-03 {r3.alpha_pct:.3f}% -> {'yes' if c1 else 'no'}")
        print(f"  (2) net FF6 alpha 2003-2025: S-04 {t4.alpha_pct:.3f}% (t {t4.t_ols:.2f}) -> {'yes' if c2 else 'no'}")
        print("  => " + ("S-04 BECOMES THE HEADLINE." if c1 and c2 else
                         "S-03 STAYS THE HEADLINE; S-04 is reported as a tested extension."))
        # for information (not part of the rule): is S-04 significantly better than S-03?
        r3 = pd.read_csv(up.TABLES / "s03_returns.csv", index_col=0)
        diff = (res.ls_net - r3.ls_net).dropna()
        print("  For information (not part of the rule): FF6 alpha of S-04 minus S-03, net long/short:")
        for lo, hi, name in WINDOWS[:3]:
            f6 = alpha_table(diff.loc[lo:hi], fac).loc["FF6"]
            print(f"     {name:8s} {lo}-{hi}: {f6.alpha_pct:6.3f}% (t {f6.t_ols:5.2f})")

    res.to_csv(up.TABLES / f"{PREFIX}_returns.csv")
    alltab.to_csv(up.TABLES / f"{PREFIX}_alphas.csv")
    lg.to_csv(up.TABLES / f"{PREFIX}_rebalancing.csv")
    print(f"\n[wrote {PREFIX}_returns.csv, {PREFIX}_alphas.csv, {PREFIX}_rebalancing.csv in output/tables; "
          f"{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
