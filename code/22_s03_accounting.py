"""
22_s03_accounting.py: STRATEGY S-03 (headline). Annual long/short on three accounting signals.

Run (from the project folder):   python code/22_s03_accounting.py

  Reads   data/processed/07_signals_compustat.parquet  bm_int, cop, rd_me      (07_signals_compustat.py)
          data/processed/02_crsp_panel.parquet         returns, market caps    (02_build_panel.py)
          data/processed/03_factors.parquet            factors for the alphas  (03_load_factors.py)
          data/processed/05_spreads_monthly.parquet    bid-ask spreads         (05_load_spreads.py)
  Writes  output/tables/s03_returns.csv       monthly returns of every series (gross and net)
          output/tables/s03_alphas.csv        alphas against the 7 models, every series and window
          output/tables/s03_rebalancing.csv   one row per June: stocks, traded weight, costs, concentration
          output/tables/s03_spanning.csv      q5 / expected-growth spanning regressions (both directions)
          output/tables/s03_price_impact.csv  price impact (course formula), $10m per leg + sensitivities
  Log     output/logs/22_s03_accounting.txt

Thesis: the market undervalues (1) firms whose value sits in intangible capital that the balance sheet
ignores, (2) firms whose profits are backed by cash, (3) firms that invest heavily in R&D.

The work is done by utils_accounting.py (also used by 30_robustness.py); this file runs the specification
and writes the report.

Rules (all fixed BEFORE looking at results; any change is a new specification: log it first):
  - Formation at the end of June of year t with accounting data of fiscal years ending in t-1 and
    market cap of December t-1 (07_signals_compustat.py). Held July t to June t+1. One trade a year.
  - Universe in June: common stocks (NYSE/AMEX/Nasdaq), positive market cap, no financial firms
    (SIC 6000-6999), at least 2 of the 3 signals, market cap at or above the NYSE 20th percentile.
  - Score = average of the three cross-sectional ranks scaled to [-0.5, 0.5] (high = buy).
    A missing signal gets the middle rank (0). Equal weights: nothing is estimated, nothing over-fitted.
  - Long leg: score in the top 10% (NYSE breakpoints); short leg: bottom 10%. Value-weighted with the
    previous month's market cap (= buy-and-hold weights within the year).
  - Trading costs (utils_costs.py): sum |w_new - w_drifted| x spread / 2 with the June spreads,
    charged to the July return. Missing spreads (mostly before 1993): median of the same size decile.
  - Price impact (added 7 Nov 2026, reported separately; the headline "net" stays the spread formula):
    course formula sum lambda_i sqrt(V0 |dw_i| / DolVol_i) |dw_i| with V0 = $10 million per leg, June dollar
    volume, lambda 2.5 / 1.5 / 1.0 % for micro / small / large stocks. Series ls_net_pi and long_net_pi are net
    of the spread AND the price impact. Sensitivities: average daily volume instead of monthly, $100m, $1bn.
  - Evaluation (utils_evaluate.py): alphas against CAPM ... q5, OLS t, hurdle t >= 2.78 (one-sided:
    the sign is fixed in advance). Subperiods: Jul 1974 - Dec 2002 and Jan 2003 - Dec 2025. Neither is out
    of sample: the three signals were chosen in 2026 from published papers. The closest thing to an
    out-of-sample test is the post-publication window, Jan 2017 - Dec 2025 (after Chan, Lakonishok &
    Sougiannis 2001 and Ball et al. 2016; bm_int, 2022, is too recent).
  - q5: the expected-growth factor of q5 is built from operating cash flows (Hou, Mo, Xue & Zhang 2021),
    so the script also runs the spanning regressions S-03 on FF6 + EG and EG on FF6 + S-03.
  - Two mandates: long/short (ls = long leg - short leg) and long-only (long leg, excess returns).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import utils_paths as up
from utils_accounting import SIGNALS, load_inputs, simulate
from utils_evaluate import MODELS, alpha_table, load_factors, ols

SPEC = "S-03"
PREFIX = "s03"
START, END = 197407, 202512
SPLIT = 200301           # first month of the test period
WINDOWS = [(START, END, "full"), (START, 200212, "pre2003"), (SPLIT, END, "post2003"),
           (199301, END, "observed spreads"), (201701, END, "post-publication")]


def spanning(y: pd.Series, X: pd.DataFrame, name: str) -> dict:
    """Intercept (% per month), OLS t, R2 and slopes of y on the columns of X, months where all exist."""
    d = pd.concat([y.rename("y"), X], axis=1, join="inner").dropna()
    o = ols(d.y.to_numpy(), d[X.columns].to_numpy())
    return {"regression": name, "alpha_pct": 100 * o["b"][0], "t_ols": o["t"][0], "r2": o["r2"], "n": o["n"],
            **{f"b_{c}": b for c, b in zip(X.columns, o["b"][1:])}}


def main() -> None:
    up.start_log(__file__)
    up.need(up.FACTORS)
    t0 = time.time()
    print(f"{SPEC}: signals {SIGNALS} (equal weights), >= 2 signals, size >= NYSE 20%, "
          f"legs top/bottom 10%, rebalanced each June, no financials, evaluated {START}-{END}\n")
    fac = load_factors()
    inp = load_inputs()
    res, lg = simulate(inp)

    # ---- report: portfolio and costs ----------------------------------------------------------------------
    print(f"formation years {lg.index.min()}-{lg.index.max()}; holding months {res.index.min()}-{res.index.max()}")
    print(f"universe per June (median): {lg.universe.median():.0f} stocks; stocks per leg (median): "
          f"long {lg.n_L.median():.0f}, short {lg.n_S.median():.0f}")
    after = lg.loc[lg.index >= START // 100]       # Junes 1974-2025 (the initial purchase was in June 1969)
    tw_month = (after.traded_L + after.traded_S).mean() / 12
    print(f"traded weight per year: long {after.traded_L.mean():.3f}, short "
          f"{after.traded_S.mean():.3f} -> per month (both legs) {tw_month:.3f}")
    print("\nConcentration of the legs (value weights in June; effective number of stocks = 1 / sum w^2):")
    for a, b in [(1974, 1989), (1990, 2002), (2003, 2019), (2020, 2025)]:
        x = lg.loc[a:b]
        print(f"  {a}-{b}: long: effective N {x.effn_L.mean():5.1f}, largest weight {100 * x.top1_L.mean():4.1f}% "
              f"(max {100 * x.top1_L.max():4.1f}%); short: effective N {x.effn_S.mean():5.1f}, "
              f"largest {100 * x.top1_S.mean():4.1f}%")
    print("\nTrading cost per year (% of each leg, charged in July), by period of formation:")
    for a, b in [(1974, 1992), (1993, 2002), (2003, 2025)]:
        x = lg.loc[a:b]
        print(f"  {a}-{b}: long {100 * x.tc_L.mean():.2f}%, short {100 * x.tc_S.mean():.2f}% "
              f"-> long/short {100 * (x.tc_L + x.tc_S).mean() / 12:.3f}% per month; "
              f"spreads imputed for {100 * (x.imputed_L + x.imputed_S).mean() / 2:.0f}% of traded stocks")

    # ---- report: alphas -------------------------------------------------------------------------------------
    pd.set_option("display.width", 220)
    show = ["alpha_pct", "t_ols", "r2", "n", "first", "last", "ann_appraisal"]
    tables = []
    for s in ("ls_net", "ls_gross", "long_net", "long_gross", "ls_net_pi", "long_net_pi"):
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

    print("\nSingle-signal portfolios (top minus bottom 10%, same universe, gross; rd_me among firms with R&D):")
    for s in SIGNALS:
        for lo, hi, name in WINDOWS[:3]:
            t = alpha_table(res.loc[lo:hi, f"ls_{s}"].dropna(), fac)
            print(f"   {s:<7} {name:8s} {lo}-{hi}: FF6 {t.loc['FF6', 'alpha_pct']:6.3f}% (t {t.loc['FF6', 't_ols']:5.2f}), "
                  f"q5 {t.loc['q5', 'alpha_pct']:6.3f}% (t {t.loc['q5', 't_ols']:5.2f}), EG slope {t.loc['q5', 'b_q_eg']:.2f}")
    print("\nCorrelation of the single-signal portfolios:")
    print(res[[f"ls_{s}" for s in SIGNALS]].corr().round(2).to_string())

    alltab = pd.concat(tables)

    # ---- price impact (course formula) -------------------------------------------------------------------------
    print(f"\nPRICE IMPACT of the June trades (slides 'Portfolio price impact'), V0 = $10 million per leg, June dollar "
          f"volume;\nlambda 2.5 / 1.5 / 1.0% for micro / small / large stocks (NYSE 20th and 50th percentiles):")
    for a, b in [(1974, 1992), (1993, 2002), (2003, 2025)]:
        x = lg.loc[a:b]
        print(f"  {a}-{b}: per year: long {100 * x.pi_L.mean():.3f}%, short {100 * x.pi_S.mean():.3f}% -> long/short "
              f"{100 * (x.pi_L + x.pi_S).mean() / 12:.4f}% per month (spread cost: {100 * (x.tc_L + x.tc_S).mean() / 12:.3f}%); "
              f"traded weight in small/micro stocks {100 * (x.lam_small_L + x.lam_small_S).mean() / 2:.0f}%; "
              f"dollar volume imputed for {100 * (x.dv_imputed_L + x.dv_imputed_S).mean() / 2:.0f}% of traded stocks")
    cases = [("$10m per leg, monthly dollar volume (course formula)", 1e7, 1, res, lg),
             ("$10m per leg, average daily volume (conservative)", 1e7, 21, None, None),
             ("$100m per leg, monthly dollar volume", 1e8, 1, None, None),
             ("$1bn per leg, monthly dollar volume", 1e9, 1, None, None)]
    pim = []
    for label, aum, days, r, l in cases:
        if r is None:
            r, l = simulate(inp, singles=False, impact_aum=aum, impact_days=days)
        row = {"case": label, "aum_per_leg": aum, "volume_days": days,
               "spread_cost_pct_month": 100 * (r.tc_L + r.tc_S).loc[START:END].mean(),
               "impact_pct_month": 100 * (r.pi_L + r.pi_S).loc[START:END].mean(),
               "impact_long_pct_month": 100 * r.pi_L.loc[START:END].mean()}
        for s in ("ls_net_pi", "long_net_pi"):
            for lo, hi, name in WINDOWS[:3]:
                f6 = alpha_table(r.loc[lo:hi, s].dropna(), fac, long_only=s.startswith("long")).loc["FF6"]
                row[f"{s}_{name}_alpha"], row[f"{s}_{name}_t"] = f6.alpha_pct, f6.t_ols
        pim.append(row)
    pim = pd.DataFrame(pim).set_index("case")
    print("\nFF6 alpha net of spread AND price impact, 1974-2025 (% per month, t):")
    for label, r in pim.iterrows():
        print(f"  {label:55s} impact {r.impact_pct_month:.4f}%/month -> L/S {r.ls_net_pi_full_alpha:.3f} "
              f"(t {r.ls_net_pi_full_t:.2f}), long-only {r.long_net_pi_full_alpha:.3f} (t {r.long_net_pi_full_t:.2f})")

    # ---- q5: does the expected-growth factor explain S-03, and does S-03 explain EG? --------------------------
    ff6 = fac[MODELS["FF6"]]
    eg = fac.q_eg.loc[START:END]
    span = []
    for s in ("ls_net", "ls_gross", "long_net"):
        y = res.loc[START:END, s] - (fac.rf.reindex(res.loc[START:END].index) if s.startswith("long") else 0)
        span += [spanning(y, ff6, f"S-03 {s} on FF6"),
                 spanning(y, ff6.join(fac.q_eg), f"S-03 {s} on FF6 + EG"),
                 spanning(y, fac[MODELS["q5"]], f"S-03 {s} on q5")]
    span += [spanning(eg, ff6, "EG on FF6"),
             spanning(eg, ff6.join(res.ls_net.rename("s03_ls_net")), "EG on FF6 + S-03 ls_net")]
    span = pd.DataFrame(span).set_index("regression")
    print("\nq5 SPANNING TESTS, 1974-2025 (alpha in % per month; long_net in excess of the T-bill rate):")
    print(span[["alpha_pct", "t_ols", "r2", "n"] + [c for c in ("b_q_eg", "b_s03_ls_net") if c in span]]
          .round(3).to_string())
    print("Reading: if S-03 has no alpha on FF6 + EG while EG keeps its alpha on FF6 + S-03, S-03 is (mostly)\n"
          "the expected-growth premium, captured less efficiently than by the EG factor itself.")

    for s in ("ls_net", "long_net"):
        f6 = alltab[(alltab.series == s) & (alltab.period == "full")].loc["FF6"]
        verdict = "PASSES t >= 2.78" if f6.t_ols >= 2.78 else "does not pass t >= 2.78"
        print(f"\nHEADLINE ({s}, FF6, {START}-{END}): alpha {f6.alpha_pct:.3f}% per month, t = {f6.t_ols:.2f} -> {verdict}")
    g = alltab[(alltab.series == "ls_gross") & (alltab.period == "full")].loc["FF6", "alpha_pct"] / 100
    if g > 0:
        print(f"Break-even spread (uniform, both legs): {200 * g / tw_month:.2f}% full spread")

    res.to_csv(up.TABLES / f"{PREFIX}_returns.csv")
    alltab.to_csv(up.TABLES / f"{PREFIX}_alphas.csv")
    lg.to_csv(up.TABLES / f"{PREFIX}_rebalancing.csv")
    span.to_csv(up.TABLES / f"{PREFIX}_spanning.csv")
    pim.to_csv(up.TABLES / f"{PREFIX}_price_impact.csv")
    print(f"\n[wrote {PREFIX}_returns.csv, {PREFIX}_alphas.csv, {PREFIX}_rebalancing.csv, {PREFIX}_spanning.csv, {PREFIX}_price_impact.csv in output/tables; "
          f"{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
