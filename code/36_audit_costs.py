"""
36_audit_costs.py: CHECK of the S-03 trading costs (added 11 Nov 2026, after Prof. Goyal asked whether
"6 bps" and "20% turnover" are per month or per year). Changes nothing in the strategy: every number of the
report stays the one written by 22_s03_accounting.py. This script only re-measures the costs.

Run (from the project folder):   python code/36_audit_costs.py      (about 20 seconds)

  Reads   as 22_s03_accounting.py (02 panel, 03 factors, 05 spreads, 07 signals)
  Writes  output/tables/s03_cost_audit.csv   one row per number below
  Log     output/logs/36_audit_costs.txt

The checks
  1. UNITS. Turnover and cost in every convention (per month / per year, one leg / both legs, one-sided /
     two-sided) and the full spread they imply. The course formula cost = sum |dw| x S / 2 gives
     S = 2 x cost / sum |dw|  (sum |dw| counts buys AND sells).
  2. INDEPENDENT REBUILD OF THE TRADES. Holdings drift month by month with total returns (as in Novy-Marx and
     Velikov 2016), so every weight change is a trade, also those that 22 lets happen for free between two
     Junes: dividends reinvested, share issues and buybacks, delisting proceeds. Each month's trades pay the
     previous month-end spreads (same imputation as utils_costs.Spreads).
  3. HOLD-OUT TEST OF THE PRE-1993 IMPUTATION. Junes 1993-1997 (NYSE quotes exist, $1/8 tick as before 1993):
     the NYSE and AMEX quotes are hidden and imputed exactly like utils_costs.Spreads (median of the same NYSE
     size decile), and the cost of the actual S-03 trades is compared with the cost at the observed quotes.
  4. EMPTY SIZE DECILES. Junes in which a NYSE size decile has no observed spread, so that utils_costs falls
     back on the median of ALL stocks (mostly small Nasdaq stocks).
  5. MARGIN. How much larger the costs could be before the headline FF6 t-statistic falls below 2.78.
  6. RAW QUOTES OF LARGE STOCKS (raw daily file of 05): for stocks in the top two NYSE size deciles, the June
     closing spread in ticks ($1/8 until June 1997, $1/16 until January 2001, $0.01 after) and in %. Inside
     spreads of large stocks are 1-2 ticks; much wider closing quotes mean the CRSP quotes overstate costs.
     Note for check 3: its benchmark is these CRSP NYSE/AMEX quotes, so a ratio below 1 there does not prove
     that the imputation understates TRUE costs (Chung & Zhang 2014: CRSP closing spreads track TAQ spreads
     over time only for Nasdaq stocks).
"""
from __future__ import annotations

import time

import duckdb
import numpy as np
import pandas as pd

import utils_paths as up
from utils_accounting import LEG, MIN_SIGNALS, SIGNALS, END, load_inputs, scaled_rank, simulate
from utils_costs import cost, size_deciles, traded_weight
from utils_evaluate import alpha_table, load_factors

START = 197407
HURDLE = 2.78
PERIODS = [(1974, 1992), (1993, 2002), (2003, 2025), (1974, 2025)]
OUT = []


def keep(check: str, item: str, value: float) -> None:
    OUT.append({"check": check, "item": item, "value": value})


def ff6(y: pd.Series, long_only: bool = False, lo: int = START, hi: int = 202512) -> tuple[float, float]:
    t = alpha_table(y.loc[lo:hi].dropna(), FAC, long_only=long_only).loc["FF6"]
    return float(t.alpha_pct), float(t.t_ols)


def members(inp: dict) -> dict:
    """Long and short legs of every June: the selection of utils_accounting.simulate with the S-03 settings."""
    sig = inp["sig"][["PERMNO", "form_year"] + SIGNALS]
    out = {}
    for t in sorted(int(y) for y in sig.form_year.unique() if (y * 100 + 7) <= END and int(y) in inp["june"]):
        june = inp["june"][t]
        u = june[~june.sic.between(6000, 6999)].merge(sig[sig.form_year == t].drop(columns="form_year"),
                                                      on="PERMNO", how="inner")
        u = u[u[SIGNALS].notna().sum(axis=1) >= MIN_SIGNALS]
        ny = u.exch == "N"
        if ny.sum() < 30:
            continue
        u = u[u.me >= u.me[ny].quantile(0.20)].copy()
        ny = u.exch == "N"
        for s in SIGNALS:
            u[f"r_{s}"] = scaled_rank(u[s])
        u["score"] = u[[f"r_{s}" for s in SIGNALS]].mean(axis=1)
        lo, hi = u.score[ny].quantile([LEG, 1 - LEG])
        out[t] = {"L": pd.Index(u.PERMNO[u.score >= hi]), "S": pd.Index(u.PERMNO[u.score <= lo])}
    return out


def impute_like_utils(obs: pd.Series, june: pd.DataFrame) -> pd.Series:
    """utils_costs.Spreads.month() on a given set of observed spreads."""
    cs = june.drop_duplicates("PERMNO").set_index("PERMNO")
    cs = cs[cs.me > 0]
    s = obs.reindex(cs.index)
    dec = size_deciles(cs.me, cs.exch)
    return s.fillna(dec.map(s.groupby(dec).median())).fillna(s.median())


def main() -> None:
    global FAC
    up.start_log(__file__)
    t0 = time.time()
    FAC = load_factors()
    inp = load_inputs()
    sp = inp["spreads"]
    res, lg = simulate(inp, singles=False)
    mem = members(inp)
    assert all(len(mem[t]["L"]) == lg.n_L[t] and len(mem[t]["S"]) == lg.n_S[t] for t in mem), "legs differ from 22"
    tc = res.tc_L + res.tc_S
    a, t = ff6(res.ls_gross - tc)
    print(f"Replication of 22_s03_accounting.py: net FF6 alpha {a:.3f}% (t {t:.2f}); "
          f"mean cost {100 * tc.loc[START:].mean():.4f}% per month\n")

    # ---- 1. units ------------------------------------------------------------------------------------------
    after = lg.loc[1974:]
    tw_y = after.traded_L.mean() + after.traded_S.mean()          # sum |dw| per year, both legs
    c_y = after.tc_L.mean() + after.tc_S.mean()                   # cost per year, both legs (fraction)
    print("1. UNITS (S-03, Junes 1974-2025). The course formula needs sum |dw| (buys + sells):")
    rows = [("sum |dw| (buys + sells), both legs  <- the WEIGHT of the formula", tw_y),
            ("one-sided turnover (buys only), both legs", tw_y / 2),
            ("one-sided turnover per leg (Novy-Marx & Velikov 2016 convention)", tw_y / 4)]
    print(f"   {'':66s} {'per month':>10s} {'per year':>10s}")
    for lab, v in rows:
        print(f"   {lab:66s} {100 * v / 12:9.1f}% {100 * v:9.1f}%")
        keep("1 units", lab + " (per year)", v)
    print(f"   {'trading cost, both legs':66s} {1e4 * c_y / 12:7.1f}bps {1e4 * c_y:7.1f}bps")
    print(f"   implied FULL spread S = 2 x cost / sum|dw| = {200 * c_y / tw_y:.2f}%  (same per month or per year)")
    keep("1 units", "cost both legs (per year)", c_y)
    print("\n   Implied full spread by period (trade-weighted) vs the plain average spread of the traded stocks:")
    for lo, hi in PERIODS:
        x = lg.loc[lo:hi]
        s_tw = 2 * (x.tc_L + x.tc_S).mean() / (x.traded_L + x.traded_S).mean()
        print(f"   {lo}-{hi}: trade-weighted {100 * s_tw:5.2f}%, cost {100 * (x.tc_L + x.tc_S).mean() / 12:.3f}%/month")
        keep("1 units", f"implied full spread {lo}-{hi}", s_tw)

    # ---- 2. independent rebuild, every month ---------------------------------------------------------------
    cs_all = duckdb.sql(f"""SELECT PERMNO, YYYYMM, me, exch FROM read_parquet({up.sql_path(up.CRSP_PANEL)})
                           WHERE common AND me > 0 AND exch IN ('N', 'A', 'Q')""").df()
    cs_by = {int(ym): g for ym, g in cs_all.groupby("YYYYMM")}
    spread_cache: dict[int, pd.Series] = {}
    rec = []
    for leg in ("L", "S"):
        drift = None
        for t in sorted(mem):
            for k in range(12):
                ym = (t + (6 + k) // 12) * 100 + (6 + k) % 12 + 1
                if ym > END or ym not in inp["hold"]:
                    continue
                mo = inp["hold"][ym]
                m = mo[mo.PERMNO.isin(mem[t][leg]) & mo.ret.notna() & (mo.me_lag > 0)].set_index("PERMNO")
                w = m.me_lag / m.me_lag.sum()                      # weights of month ym (as in leg_return)
                if drift is not None:
                    pym = ym - 1 if ym % 100 != 1 else (ym // 100 - 1) * 100 + 12    # trade at end of pym
                    if pym not in spread_cache:
                        spread_cache[pym] = sp.month(pym, cs_by[pym])[0]
                    s = spread_cache[pym]
                    idx = w.index.union(drift.index)
                    d = (w.reindex(idx, fill_value=0) - drift.reindex(idx, fill_value=0)).abs()
                    sv = s.reindex(idx).fillna(s.median())
                    gone = ~idx.isin(w.index)
                    rec.append({"leg": leg, "YYYYMM": ym, "spread_month": pym, "july": k == 0,
                                "tw": d.sum(), "cost": float((d * sv / 2).sum()),
                                "cost_no_exit": float((d * sv / 2)[~gone].sum()) if k else float((d * sv / 2).sum())})
                drift = w * (1 + m.ret)
                drift = drift / drift.sum()
    r = pd.DataFrame(rec)
    r = r[r.YYYYMM >= START]
    per_year = r.groupby(["leg", "july"])[["tw", "cost"]].sum() / (r.YYYYMM.nunique() / 12)
    print("\n2. INDEPENDENT REBUILD (holdings drift with total returns; every month's weight change is a trade):")
    for leg in ("L", "S"):
        j, o = per_year.loc[(leg, True)], per_year.loc[(leg, False)]
        print(f"   {leg}: June trades {j.tw:.3f}/year (22: {lg.loc[1974:, f'traded_{leg}'].mean():.3f}), "
              f"cost {100 * j.cost:.3f}%/year (22: {100 * lg.loc[1974:, f'tc_{leg}'].mean():.3f}%); "
              f"trades July-May NOT charged by 22: {o.tw:.3f}/year, {100 * o.cost:.3f}%/year")
    cm = r.pivot_table(index="YYYYMM", columns="leg", values="cost", aggfunc="sum").reindex(res.index).fillna(0)
    cn = r.pivot_table(index="YYYYMM", columns="leg", values="cost_no_exit", aggfunc="sum").reindex(res.index).fillna(0)
    for lab, c in [("every trade charged (upper bound)", cm), ("delisting exits not charged (cash-outs)", cn)]:
        a, t = ff6(res.ls_gross - c.L - c.S)
        al, tl = ff6(res.long_gross - c.L, True)
        print(f"   {lab:42s}: cost {100 * (c.L + c.S).loc[START:].mean():.4f}%/month -> L/S FF6 {a:.3f} (t {t:.2f}), "
              f"long-only {al:.3f} (t {tl:.2f})")
        keep("2 rebuild", f"{lab}: cost per month", float((c.L + c.S).loc[START:].mean()))
        keep("2 rebuild", f"{lab}: L/S FF6 alpha %", a)
        keep("2 rebuild", f"{lab}: L/S FF6 t", t)

    # ---- 3. hold-out test of the imputation ----------------------------------------------------------------
    prev, tw_june = {"L": None, "S": None}, {}
    for t in sorted(mem):
        me_now = inp["june"][t].set_index("PERMNO").me
        for leg in ("L", "S"):
            w = me_now.reindex(mem[t][leg])
            w = w / w.sum()
            o = prev[leg]
            tw_june[(t, leg)] = traded_weight(o[0] if o else None, me_now, w, me_then=o[1] if o else None)
            prev[leg] = (w, me_now.reindex(mem[t][leg]))
    print("\n3. HOLD-OUT TEST of the pre-1993 imputation (NYSE + AMEX quotes hidden, imputed like utils_costs):")
    ho = []
    for t in range(1993, 1998):
        june = inp["june"][t]
        obs = sp.by_month[t * 100 + 6]
        cs = june.drop_duplicates("PERMNO").set_index("PERMNO")
        na = cs.index[cs.exch.isin(["N", "A"])]
        s_obs = sp.month(t * 100 + 6, june)[0]
        s_imp = impute_like_utils(obs.drop(obs.index.intersection(na)), june)
        c_obs = sum(cost(tw_june[(t, g)], s_obs) for g in "LS")
        c_imp = sum(cost(tw_june[(t, g)], s_imp) for g in "LS")
        ho.append((t, c_obs, c_imp))
        print(f"   June {t}: cost at observed quotes {100 * c_obs:.3f}%, with NYSE/AMEX imputed {100 * c_imp:.3f}% "
              f"(ratio {c_imp / c_obs:.2f})")
    ratio = sum(h[2] for h in ho) / sum(h[1] for h in ho)
    print(f"   1993-1997: imputed / observed = {ratio:.2f}. Below 1: the imputation gives LOWER costs than CRSP's NYSE/AMEX\n"
          f"   closing quotes. Those quotes are themselves wide for large NYSE stocks before 2003 (check 6), so this is a\n"
          f"   stress-test calibration, not proof that the imputation understates true costs.")
    keep("3 hold-out", "imputed / observed cost, Junes 1993-1997", ratio)

    # ---- 4. empty size deciles -------------------------------------------------------------------------------
    print("\n4. EMPTY NYSE SIZE DECILES before 1993 (utils_costs then uses the median of ALL stocks):")
    for t in sorted(mem):
        if t > 1992:
            continue
        june = inp["june"][t]
        cs = june.drop_duplicates("PERMNO").set_index("PERMNO")
        cs = cs[cs.me > 0]
        dec = size_deciles(cs.me, cs.exch)
        n = sp.by_month.get(t * 100 + 6, pd.Series(dtype=float)).reindex(cs.index).groupby(dec).count()
        empty = [d for d in range(10) if n.get(d, 0) == 0]
        if empty and t >= 1974:
            s = sp.month(t * 100 + 6, june)[0]
            print(f"   June {t}: decile(s) {empty} empty -> spread given to those stocks {100 * s[dec.isin(empty)].median():.2f}% "
                  f"(nearest decile with quotes: {100 * s[dec == max(d for d in range(10) if d not in empty)].median():.2f}%)")
            keep("4 empty deciles", f"June {t}", len(empty))

    # ---- 5. margin --------------------------------------------------------------------------------------------
    print("\n5. MARGIN before the headline fails (FF6, OLS t >= 2.78, 1974-2025):")
    for lab, g, c, lo_ in [("L/S", res.ls_gross, tc, False), ("long-only", res.long_gross, res.tc_L, True)]:
        ks = np.arange(1, 20.001, 0.05)
        k = next(k for k in ks if ff6(g - k * c, lo_)[1] < HURDLE)
        print(f"   {lab}: costs can be multiplied by {k:.2f} before t < {HURDLE}")
        keep("5 margin", f"{lab}: cost multiple at t = 2.78", k)
    tw_month = pd.Series(0.0, index=res.index)
    for t, row in lg.iterrows():
        if t * 100 + 7 in tw_month.index:
            tw_month[t * 100 + 7] = row.traded_L + row.traded_S
    s = next(s for s in np.arange(0, 0.2, 0.0005) if ff6(res.ls_gross - tw_month * s / 2)[1] < HURDLE)
    print(f"   L/S: a uniform FULL spread of {100 * s:.2f}% on every trade would bring t to {HURDLE} "
          f"(measured trade-weighted average: {200 * c_y / tw_y:.2f}%)")
    keep("5 margin", "uniform full spread at t = 2.78", s)
    pre = r.spread_month <= 199212
    for mult in (1 / ratio, 2.0):
        c = r.assign(cost=np.where(pre, r.cost * mult, r.cost)).pivot_table(
            index="YYYYMM", columns="leg", values="cost", aggfunc="sum").reindex(res.index).fillna(0)
        a, t = ff6(res.ls_gross - c.L - c.S)
        print(f"   every monthly trade charged AND pre-1993 spreads x {mult:.2f}: cost {100 * (c.L + c.S).loc[START:].mean():.4f}%/month "
              f"-> L/S FF6 {a:.3f} (t {t:.2f})")
        keep("5 margin", f"combined: monthly trades + pre-1993 x{mult:.2f}: L/S FF6 t", t)
    print("\n   For reference, FF6 alpha by period at the measured costs (gross -> net):")
    for lo, hi in [(197407, 199212), (199301, 200212), (200301, 202512)]:
        print(f"   {lo}-{hi}: {ff6(res.ls_gross, lo=lo, hi=hi)[0]:.3f} -> {ff6(res.ls_gross - tc, lo=lo, hi=hi)[0]:.3f}% per month")

    # ---- 6. raw quotes of large stocks ------------------------------------------------------------------------
    print("\n6. RAW CLOSING QUOTES, stocks in the top two NYSE size deciles, June days (05's raw file):")
    con = duckdb.connect()
    con.sql(f"SET temp_directory = {up.sql_path(up.TMP)}")
    reader = (f"read_csv({up.sql_path(up.RAW_SPREADS)}, header = true, all_varchar = true, "
              f"nullstr = ['', 'N/A', 'NA'], delim = ',', quote = '\"', escape = '\"')")
    con.sql(f"""CREATE TABLE dj AS SELECT TRY_CAST(PERMNO AS INTEGER) AS PERMNO, TRY_CAST(YYYYMMDD AS INTEGER) AS ymd,
                       TRY_CAST(DlyBid AS DOUBLE) AS bid, TRY_CAST(DlyAsk AS DOUBLE) AS ask FROM {reader}
                WHERE TRY_CAST(YYYYMMDD AS INTEGER) // 100 % 100 = 6""")
    big = con.sql(f"""
        WITH p AS (SELECT PERMNO, YYYYMM, exch, me FROM read_parquet({up.sql_path(up.CRSP_PANEL)})
                   WHERE common AND me > 0 AND exch IN ('N', 'A', 'Q') AND YYYYMM % 100 = 6),
             bp AS (SELECT YYYYMM, quantile_cont(me, 0.8) AS q80 FROM p WHERE exch = 'N' GROUP BY 1)
        SELECT d.ymd // 10000 AS year, p.exch, count(*) AS days,
               median((ask - bid) / CASE WHEN ymd < 19970602 THEN 0.125 WHEN ymd < 20010129 THEN 0.0625 ELSE 0.01 END) AS ticks,
               100 * median((ask - bid) / ((ask + bid) / 2)) AS spread_pct
        FROM dj d JOIN p ON p.PERMNO = d.PERMNO AND p.YYYYMM = d.ymd // 100 JOIN bp ON bp.YYYYMM = p.YYYYMM
        WHERE p.me >= bp.q80 AND bid > 0 AND ask >= bid AND (ask - bid) / ((ask + bid) / 2) <= 0.5
              AND d.ymd >= 19930101 AND p.exch IN ('N', 'Q')
        GROUP BY 1, 2 ORDER BY 2, 1""").df()
    tab = big.pivot(index="year", columns="exch", values=["ticks", "spread_pct"]).round(2)
    print("   median closing spread in ticks and in % (N = NYSE, Q = Nasdaq):")
    print("   " + tab.to_string().replace("\n", "\n   "))
    for _, rw in big.iterrows():
        keep("6 raw quotes", f"{int(rw.year)} {rw.exch} median ticks", float(rw.ticks))
    jnj = con.sql("SELECT avg(ask - bid), 100 * avg((ask - bid) / ((ask + bid) / 2)), avg((ask + bid) / 2) "
                  "FROM dj WHERE PERMNO = 22111 AND ymd BETWEEN 19990601 AND 19990630").fetchall()[0]
    print(f"   Example: Johnson & Johnson (PERMNO 22111), June 1999: mean closing spread ${jnj[0]:.2f} on a ${jnj[2]:.0f} stock "
          f"({jnj[1]:.2f}%), with a $1/16 tick.")

    pd.DataFrame(OUT).to_csv(up.TABLES / "s03_cost_audit.csv", index=False)
    print(f"\n[wrote s03_cost_audit.csv in output/tables; {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
