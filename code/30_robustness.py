"""
30_robustness.py: RESULTS. Robustness checks of S-03 (the headline strategy).

Run (from the project folder):   python code/30_robustness.py      (about 10-15 minutes: the placebo)

  Reads   the same files as 22_s03_accounting.py
  Writes  output/tables/s03_robustness.csv     one row per variant: FF6 alphas net and gross
          output/tables/s03_by_period.csv      FF6 alpha by decade and around the publication dates
          output/tables/s03_rolling_alpha.csv  60-month rolling FF6 alpha (for 31_figures.py)
          output/tables/s03_placebo.csv        FF6 alpha of every placebo run
  Log     output/logs/30_robustness.txt

All checks were chosen BEFORE seeing their results (5 Nov 2026). Each one asks a question:
  A. VARIANTS of the strategy (does the alpha depend on one arbitrary choice?)
     1. equal weights instead of market-cap weights
     2. spread of the last day of June instead of the June average
     3. trading costs doubled (stress test)
     4. no size filter: microcaps allowed (for information; the mandate excludes them)
     5. accounting data one more year old (if the alpha were a timing error, it would jump or vanish;
        a real but slowly fading signal loses a little)
     6. industry-neutral: score minus its 2-digit SIC industry average (is S-03 just long R&D industries
        and short the rest?). DISCLOSE: added on 7 Nov 2026 after the advisor's diagnostic run of the
        same check, so it is not pre-specified.
     7. at least 2 years of the firm in Compustat (Fama-French screen against back-filled data); added on
        7 Nov 2026 before being run.
  B. TIME (is the alpha spread over the sample, or one lucky decade?)
     6. FF6 alpha by decade
     7. 60-month rolling FF6 alpha
  C. PUBLICATION (McLean & Pontiff 2016: anomalies shrink once published)
     8. each signal before / after its publication: R&D (Chan, Lakonishok & Sougiannis, Dec 2001; sorted
        among firms with R&D), cash-based profitability (Ball et al., 2016); bm_int (2022) is too recent.
  D. PLACEBO (could the method produce this alpha by chance?)
     9. the scores are shuffled at random among the stocks of each June, N_PLACEBO times; everything
        else is unchanged. The placebo alphas should be centred on 0, and almost none should reach the
        real one. The share that does is a simple p-value. Limit: it tests "the scores carry no information",
        not the choice of the three signals among the many published ones (data snooping).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

import utils_paths as up
from utils_accounting import load_inputs, simulate
from utils_costs import Spreads
from utils_evaluate import MODELS, alpha_table, load_factors, ols

START, END, SPLIT = 197407, 202512, 200301
N_PLACEBO = 1000          # number of placebo runs (each takes a few seconds)
FF6 = MODELS["FF6"]


def ff6(y: pd.Series, fac: pd.DataFrame, long_only: bool = False) -> tuple[float, float, int]:
    """FF6 alpha (% per month), its t-statistic and the number of months."""
    t = alpha_table(y.dropna(), fac, long_only=long_only).loc["FF6"]
    return float(t.alpha_pct), float(t.t_ols), int(t.n)


def summary_row(name: str, res: pd.DataFrame, lg: pd.DataFrame, fac: pd.DataFrame) -> dict:
    full, test = res.loc[START:END], res.loc[SPLIT:END]
    row = {"variant": name}
    for s in ("ls_net", "ls_gross", "long_net"):
        a, t, _ = ff6(full[s], fac, s.startswith("long"))
        row[f"{s}_alpha"], row[f"{s}_t"] = round(a, 3), round(t, 2)
    a, t, _ = ff6(test["ls_net"], fac)
    row["ls_net_2003_alpha"], row["ls_net_2003_t"] = round(a, 3), round(t, 2)
    after = lg.loc[START // 100:]                  # Junes 1974-2025 (initial purchase: June 1969)
    row["traded_per_month"] = round((after.traded_L + after.traded_S).mean() / 12, 3)
    row["stocks_long"] = int(after.n_L.median())
    return row


def main() -> None:
    up.start_log(__file__)
    up.need(up.FACTORS)
    t0 = time.time()
    fac = load_factors()
    print("loading data...")
    inp = load_inputs()
    pd.set_option("display.width", 220)

    # ---- A. variants ----------------------------------------------------------------------------------------
    print("\nA. VARIANTS (FF6 alphas in % per month, t in brackets in the csv; 1974-2025 unless stated)")
    base_res, base_lg = simulate(inp)
    rows = [summary_row("S-03 as specified", base_res, base_lg, fac)]
    variants = [("1. equal weights", dict(weighting="ew")),
                ("3. costs doubled", dict(cost_mult=2.0)),
                ("4. microcaps allowed", dict(size_pctl=0.0)),
                ("5. accounting data 1 year older", dict(lag_years=1)),
                ("6. industry-neutral (SIC-2)", dict(industry_neutral=True)),
                ("7. at least 2 years in Compustat", dict(min_years=2))]
    for name, opts in variants:
        r, l = simulate(inp, singles=False, **opts)
        rows.append(summary_row(name, r, l, fac))
        print(f"   done: {name}")
    inp_eom = dict(inp, spreads=Spreads("spread_eom"))
    r, l = simulate(inp_eom, singles=False)
    rows.insert(2, summary_row("2. end-of-month spread", r, l, fac))
    rob = pd.DataFrame(rows).set_index("variant")
    print(rob.to_string())
    print("Note: with equal weights the costs are only counted in June (the monthly rebalancing back to equal\n"
          "weights is not charged), so its net alpha is optimistic; read its gross alpha.")

    # ---- B. time ----------------------------------------------------------------------------------------------
    print("\nB. FF6 ALPHA BY PERIOD (long/short)")
    periods = [(197407, 197912, "1974-1979"), (198001, 198912, "1980s"), (199001, 199912, "1990s"),
               (200001, 200912, "2000s"), (201001, 201912, "2010s"), (202001, 202512, "2020-2025")]
    by = []
    for lo, hi, name in periods:
        for s in ("ls_net", "ls_gross"):
            a, t, n = ff6(base_res.loc[lo:hi, s], fac)
            by.append({"group": "decade", "period": name, "series": s, "alpha": round(a, 3), "t": round(t, 2), "n": n})
    # ---- C. publication -------------------------------------------------------------------------------------
    pub = [("rd_me", "ls_rd_me", "Dec 2001", 200112, 200201), ("cop", "ls_cop", "2016", 201612, 201701)]
    for sig, col, when, last_pre, first_post in pub:
        for lo, hi, name in [(START, last_pre, "before"), (first_post, END, "after")]:
            a, t, n = ff6(base_res.loc[lo:hi, col], fac)
            by.append({"group": f"signal {sig} (published {when})", "period": f"{name} {lo}-{hi}",
                       "series": "gross", "alpha": round(a, 3), "t": round(t, 2), "n": n})
    a, t, n = ff6(base_res.loc[201701:END, "ls_net"], fac)
    by.append({"group": "S-03 after both publications", "period": "201701-202512", "series": "ls_net",
               "alpha": round(a, 3), "t": round(t, 2), "n": n})
    by = pd.DataFrame(by)
    print(by[by.group == "decade"].pivot(index="period", columns="series", values=["alpha", "t"])
          .reindex([p[2] for p in periods]).to_string())
    print("\nC. BEFORE / AFTER PUBLICATION (McLean & Pontiff 2016)")
    print(by[by.group != "decade"].to_string(index=False))

    # rolling 60-month FF6 alpha, for the figure
    roll = []
    y = base_res.loc[START:END, ["ls_net", "ls_gross"]]
    d = y.join(fac[FF6], how="inner")
    for i in range(60, len(d) + 1):
        w = d.iloc[i - 60:i]
        rec = {"YYYYMM": int(w.index[-1])}
        for s in ("ls_net", "ls_gross"):
            o = ols(w[s].to_numpy(), w[FF6].to_numpy())
            rec[f"{s}_alpha"] = 100 * o["b"][0]
            rec[f"{s}_se"] = 100 * o["b"][0] / o["t"][0]
        roll.append(rec)
    roll = pd.DataFrame(roll).set_index("YYYYMM")
    print(f"\nRolling 60-month FF6 alpha (net): positive in {100 * (roll.ls_net_alpha > 0).mean():.0f}% of windows, "
          f"min {roll.ls_net_alpha.min():.2f}%, max {roll.ls_net_alpha.max():.2f}%")

    # ---- D. placebo -----------------------------------------------------------------------------------------
    print(f"\nD. PLACEBO: {N_PLACEBO} runs with shuffled scores (gross long/short, FF6, {START}-{END})")
    real, _, _ = ff6(base_res.loc[START:END, "ls_gross"], fac)
    plac = []
    for k in range(N_PLACEBO):
        r, _ = simulate(inp, shuffle_seed=k, singles=False)
        a, t, _ = ff6(r.loc[START:END, "ls_gross"], fac)
        plac.append({"run": k, "alpha": a, "t": t})
        if (k + 1) % 20 == 0:
            print(f"   {k + 1} runs done ({time.time() - t0:.0f}s)")
    plac = pd.DataFrame(plac)
    p = (plac.alpha >= real).mean()
    print(f"placebo alphas: mean {plac.alpha.mean():.3f}%, std {plac.alpha.std():.3f}%, "
          f"95th percentile {plac.alpha.quantile(0.95):.3f}%, max {plac.alpha.max():.3f}%")
    print(f"real alpha {real:.3f}%: reached by {int((plac.alpha >= real).sum())} of {N_PLACEBO} placebos "
          f"(p = {p:.2f}{', i.e. below 1/' + str(N_PLACEBO) if p == 0 else ''})")

    rob.to_csv(up.TABLES / "s03_robustness.csv")
    by.to_csv(up.TABLES / "s03_by_period.csv", index=False)
    roll.to_csv(up.TABLES / "s03_rolling_alpha.csv")
    plac.to_csv(up.TABLES / "s03_placebo.csv", index=False)
    print(f"\n[wrote s03_robustness.csv, s03_by_period.csv, s03_rolling_alpha.csv, s03_placebo.csv; "
          f"{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
