"""
utils_accounting.py: TOOL (imported, never run on its own). The engine of S-03, the annual strategy on
the three accounting signals of 07_signals_compustat.py.

Used by:   22_s03_accounting.py   simulate(load_inputs())               the strategy as specified
           30_robustness.py       simulate(..., weighting="ew"), ...     variations for robustness
A future accounting variant (S-04, ...) is a new 2x_ file calling simulate() with other settings.

simulate() does, for every June t:
  1. Universe: common stocks (NYSE/AMEX/Nasdaq), positive market cap, no financials (SIC 6000-6999),
     at least MIN_SIGNALS of the signals, market cap >= NYSE size_pctl percentile.
  2. Score = average of the signals' cross-sectional ranks scaled to [-0.5, 0.5]; missing -> 0.
  3. Long leg = top 10% of scores, short leg = bottom 10% (NYSE breakpoints).
  4. Trading cost of each leg (utils_costs.py) with the June spreads, charged to the July return; and,
     separately, the price impact of the June trades for a leg of impact_aum dollars (course formula).
  5. Monthly returns July t to June t+1: value-weighted with the previous month's market cap
     (= buy-and-hold weights within the year), or equal-weighted (weighting="ew").
It returns the monthly returns (gross and net, long/short and long-only, plus one long/short portfolio
per single signal) and one row per June with the number of stocks, traded weight, costs and concentration
(effective number of stocks 1 / sum(w^2) and largest weight of each leg).

Single-signal portfolios: top minus bottom 10% (NYSE breakpoints) of the signal among the stocks that have
it. For rd_me only firms WITH R&D are sorted (rd_me > 0): about half of the universe reports no R&D, all tied
at 0, so a plain sort would short every non-R&D firm instead of a decile (changed 7 Nov 2026).

Options (S-03 values in brackets):
  signals      list of signal columns                                            [bm_int, cop, rd_me]
  weighting    "vw" market-cap weights or "ew" equal weights                    ["vw"]
  size_pctl    minimum size, NYSE percentile (0 = microcaps allowed)            [0.20]
  lag_years    use accounting data this many years OLDER (0 = normal timing)    [0]
  cost_mult    multiply every spread (2 = costs doubled, stress test)           [1.0]
  shuffle_seed if set, the scores are randomly shuffled within each June (placebo test)  [None]
  industry_neutral  score minus its average in the stock's 2-digit SIC industry (industries with at least
               MIN_INDUSTRY stocks that June; stocks of smaller industries are left out)  [False]
  min_years    keep firms with at least this many fiscal years in Compustat (2 = Fama-French screen
               against back-filled data)                                        [1 = no screen]
  impact_aum   value of EACH leg in $ for the price impact (utils_costs.py)      [10,000,000]
  impact_days  1 = June dollar volume (the course formula); 21 = average daily volume   [1]
Price impact is reported in separate series (ls_net_pi, long_net_pi = net of spread AND price impact);
ls_net and long_net stay net of the spread cost only (the professor's formula).
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

import utils_paths as up
from utils_costs import Spreads, cost, impact_inputs, price_impact, traded_weight

SIGNALS = ["bm_int", "cop", "rd_me"]
MIN_SIGNALS = 2          # a stock needs at least 2 of the 3 signals
LEG = 0.10               # long the top 10%, short the bottom 10%
END = 202512
MIN_INDUSTRY = 5         # industry_neutral: an industry needs at least 5 stocks in the June universe
POSITIVE_ONLY = {"rd_me"}  # single-signal sorts of these signals use only stocks with a value > 0


def load_inputs(spread_column: str = "spread") -> dict:
    """Reads the panel, the signals and the spreads once (the slow part), for one or many simulations."""
    up.need(up.SIGNALS_COMPUSTAT, up.CRSP_PANEL, up.SPREADS)
    con = duckdb.connect()
    panel = con.sql(f"""SELECT PERMNO, YYYYMM, ret, me, me_lag, exch, common, eligible, sic,
                               turnover * me * 1000 AS dolvol       -- $ traded in the month (shares x price)
                        FROM read_parquet({up.sql_path(up.CRSP_PANEL)})""").df()
    sig = con.sql(f"SELECT * FROM read_parquet({up.sql_path(up.SIGNALS_COMPUSTAT)})").df()
    hold = panel[panel.eligible.fillna(False).astype(bool)][["PERMNO", "YYYYMM", "ret", "me_lag"]]
    june_all = panel[(panel.YYYYMM % 100 == 6) & panel.common.fillna(False).astype(bool) & (panel.me > 0)
                     & panel.exch.isin(["N", "A", "Q"])]
    return {"sig": sig,
            "june": {int(ym) // 100: g for ym, g in june_all.groupby("YYYYMM")},
            "hold": {int(ym): g for ym, g in hold.groupby("YYYYMM")},
            "spreads": Spreads(spread_column)}


def scaled_rank(x: pd.Series) -> pd.Series:
    """Rank scaled to [-0.5, 0.5]; missing -> 0 (the middle)."""
    r = x.rank(method="average")
    n = x.notna().sum()
    return ((r - 1) / (n - 1) - 0.5).fillna(0.0) if n > 1 else pd.Series(0.0, index=x.index)


def leg_return(members: pd.Index, month: pd.DataFrame, weighting: str) -> float:
    """Return of a leg in one holding month (stocks with a missing return are left out)."""
    m = month[month.PERMNO.isin(members) & month.ret.notna() & (month.me_lag > 0)]
    if not len(m):
        return np.nan
    if weighting == "ew":
        return float(m.ret.mean())
    return float((m.ret * m.me_lag).sum() / m.me_lag.sum())


def simulate(inp: dict, signals: list[str] | None = None, weighting: str = "vw", size_pctl: float = 0.20,
             lag_years: int = 0, cost_mult: float = 1.0, shuffle_seed: int | None = None,
             singles: bool = True, industry_neutral: bool = False, min_years: int = 1,
             impact_aum: float = 1e7, impact_days: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    signals = list(signals or SIGNALS)
    extra = ["n_years"] if min_years > 1 else []
    sig = inp["sig"][["PERMNO", "form_year"] + signals + extra].copy()
    sig["form_year"] = sig.form_year + lag_years           # data of year t-1-lag used in June t
    rng = np.random.default_rng(shuffle_seed) if shuffle_seed is not None else None
    years = sorted(int(y) for y in sig.form_year.unique() if (y * 100 + 7) <= END and int(y) in inp["june"])

    rows, log = [], []
    prev = {"L": None, "S": None}
    for t in years:
        june = inp["june"][t]
        u = june[~june.sic.between(6000, 6999)].merge(sig[sig.form_year == t].drop(columns="form_year"),
                                                      on="PERMNO", how="inner")
        u = u[u[signals].notna().sum(axis=1) >= min(MIN_SIGNALS, len(signals))]
        if min_years > 1:
            u = u[u.n_years >= min_years]
        ny = u.exch == "N"
        if ny.sum() < 30:
            continue
        if size_pctl > 0:
            u = u[u.me >= u.me[ny].quantile(size_pctl)].copy()
            ny = u.exch == "N"
        for s in signals:
            u[f"r_{s}"] = scaled_rank(u[s])
        u["score"] = u[[f"r_{s}" for s in signals]].mean(axis=1)
        if industry_neutral:                               # score relative to the stock's industry
            sic2 = (u.sic.fillna(0) // 100).astype(int)
            size_ind = u.groupby(sic2).score.transform("size")
            u["score"] = u.score - u.groupby(sic2).score.transform("mean")
            u = u[(size_ind >= MIN_INDUSTRY) & (sic2 > 0)].copy()
            ny = u.exch == "N"
        if rng is not None:                                # placebo: scores given to random stocks
            u["score"] = rng.permutation(u.score.to_numpy())
        lo, hi = u.score[ny].quantile([LEG, 1 - LEG])
        members = {"L": pd.Index(u.PERMNO[u.score >= hi]), "S": pd.Index(u.PERMNO[u.score <= lo])}
        single = {}
        if singles:
            for s in signals:                              # one long/short portfolio per signal
                v = u[u[s].notna() & ((u[s] > 0) if s in POSITIVE_ONLY else True)]
                a, b = v[s][v.exch == "N"].quantile([LEG, 1 - LEG])
                single[s] = (pd.Index(v.PERMNO[v[s] >= b]), pd.Index(v.PERMNO[v[s] <= a]))

        # ---- trading in June: traded weight and cost of each leg ------------------------------------------
        me_now = june.set_index("PERMNO").me
        sp, imputed = inp["spreads"].month(t * 100 + 6, june)
        lam, dolvol, dv_imputed = impact_inputs(june)
        rec_log = {"form_year": t, "universe": len(u)}
        for leg in ("L", "S"):
            if weighting == "ew":
                w_new = pd.Series(1.0 / len(members[leg]), index=members[leg])
            else:
                w_new = me_now.reindex(members[leg]) / me_now.reindex(members[leg]).sum()
            old_w, old_me = prev[leg] if prev[leg] is not None else (None, None)
            tw = traded_weight(old_w, me_now, w_new, me_then=old_me)
            prev[leg] = (w_new, me_now.reindex(members[leg]))
            rec_log.update({f"n_{leg}": len(members[leg]), f"traded_{leg}": float(tw.sum()),
                            f"effn_{leg}": float(1 / (w_new ** 2).sum()), f"top1_{leg}": float(w_new.max()),
                            f"tc_{leg}": cost_mult * cost(tw, sp),
                            f"pi_{leg}": price_impact(tw, impact_aum, dolvol, lam, impact_days),
                            f"lam_small_{leg}": float(tw[lam.reindex(tw.index) > 0.010001].sum() / max(tw.sum(), 1e-12)),
                            f"dv_imputed_{leg}": float(dv_imputed.reindex(tw.index, fill_value=True).astype(float).mean()),
                            f"imputed_{leg}": float(imputed.reindex(tw.index, fill_value=True).astype(float).mean())})
        log.append(rec_log)

        # ---- holding: July t to June t+1 --------------------------------------------------------------------
        for k in range(12):
            ym = (t + (6 + k) // 12) * 100 + (6 + k) % 12 + 1
            if ym > END or ym not in inp["hold"]:
                continue
            month = inp["hold"][ym]
            rec = {"YYYYMM": ym, "r_L": leg_return(members["L"], month, weighting),
                   "r_S": leg_return(members["S"], month, weighting),
                   "tc_L": rec_log["tc_L"] if k == 0 else 0.0, "tc_S": rec_log["tc_S"] if k == 0 else 0.0,
                   "pi_L": rec_log["pi_L"] if k == 0 else 0.0, "pi_S": rec_log["pi_S"] if k == 0 else 0.0}
            for s, (top, bot) in single.items():
                rec[f"ls_{s}"] = leg_return(top, month, weighting) - leg_return(bot, month, weighting)
            rows.append(rec)

    res = pd.DataFrame(rows).set_index("YYYYMM").sort_index()
    res["ls_gross"] = res.r_L - res.r_S
    res["ls_net"] = res.ls_gross - res.tc_L - res.tc_S
    res["long_gross"] = res.r_L
    res["long_net"] = res.r_L - res.tc_L
    res["ls_net_pi"] = res.ls_net - res.pi_L - res.pi_S        # net of spread AND price impact
    res["long_net_pi"] = res.long_net - res.pi_L
    return res, pd.DataFrame(log).set_index("form_year")
