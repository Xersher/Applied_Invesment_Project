"""
utils_crsp_composite.py: TOOL (imported, never run on its own). The engine shared by S-01 and S-02:
a monthly composite forecast built from the 18 CRSP signals of 06_signals_crsp.py.

Used by:   20_s01_crsp_monthly.py   run(..., drop=[], smooth=1, exit_share=0.20, min_size=0.0)
           21_s02_crsp_slow.py      run(..., drop=["rev1", "ind_rel1"], smooth=6, exit_share=0.5, min_size=0.2)
A future variant (S-04, ...) is a new 2x_ file calling run() with other settings.

Each month tau (end of month), using only information available at that date:
  1. Cross-section: stocks with at least MIN_CHARS of the 18 signals. Each signal is ranked across stocks
     and scaled to [-0.5, 0.5]; a missing value gets the middle rank, 0.
  2. Weights of the signals (Fama-MacBeth, Lewellen 2015): each month, regress next-month excess returns
     on the ranks (stocks above the NYSE 20th size percentile, so microcaps do not drive the weights).
     The forecast at tau uses the average of ALL slopes known at tau (at least MIN_SLOPES of them):
     the weights are learned in real time, never with future data.
  3. Portfolios: value-weighted, NYSE breakpoints of the forecast, with a buy/hold band (Novy-Marx &
     Velikov 2016): a stock enters the long (short) leg in the top (bottom) 10% and stays until it leaves
     the top (bottom) exit_share. Unbanded deciles are reported as robustness.
  4. Trading costs (utils_costs.py): sum |w_new - w_drifted| x spread / 2, charged to month tau + 1.
  5. Evaluation (utils_evaluate.py): alphas against CAPM ... q5; headline = FF6 alpha of the NET banded
     long/short return, Jan 1974 - Dec 2025, t >= 2.78.

Options of run() (S-01 values in brackets):
  drop        signals left out of the forecast                                     [none]
  smooth      trade on the average of each stock's last K monthly forecasts        [1 = none]
  exit_share  a stock stays in a leg until its forecast leaves the top/bottom X     [0.20]
  min_size    stocks below this NYSE size percentile are never held                 [0.0]
  weighting   "vw" (market-cap weights) or "ew" (equal weights)                     ["vw"]

Outputs, with prefix = s01, s02, ...:
  output/tables/<prefix>_returns.csv   monthly returns of every series, turnover, number of stocks
  output/tables/<prefix>_alphas.csv    alpha tables (all models), every series and window
  output/tables/<prefix>_slopes.csv    monthly Fama-MacBeth slopes (diagnostic)
  data/processed/<script name>_forecasts.parquet   forecast and leg membership per stock-month
"""
from __future__ import annotations

import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import utils_paths as up
from utils_costs import Spreads, cost
from utils_evaluate import alpha_table, load_factors

CHARS = ["size", "price", "rev1", "mom12_2", "mom12_7", "ltrev36_13", "season", "ind_mom6", "ind_rel1",
         "resmom", "nissue12", "cissue36", "dy12", "beta36", "ivol36", "turn12", "maxret12", "hi12"]
MIN_CHARS = 9               # a stock needs at least 9 of the 18 signals
FORMATION_START = 197012    # first month whose signals enter a Fama-MacBeth regression
MIN_SLOPES = 36             # forecasts need at least 36 past monthly slopes
EST_SIZE_PCTL = 0.20        # estimation sample: market cap >= NYSE 20th percentile
ENTER = 0.10                # enter the long (short) leg in the top (bottom) 10%
START, END = 197401, 202512
WINDOWS = [(START, END, "full"), (START, 200212, "pre2003"), (200301, END, "post2003"),
           (199301, END, "observed spreads")]


def to_mi(yyyymm):
    return (np.asarray(yyyymm) // 100) * 12 + np.asarray(yyyymm) % 100 - 1


def to_yyyymm(mi):
    mi = np.asarray(mi)
    return (mi // 12) * 100 + mi % 12 + 1


def scaled_ranks(df: pd.DataFrame, cols: list[str] = CHARS) -> np.ndarray:
    """Cross-sectional ranks scaled to [-0.5, 0.5] per month; missing -> 0 (the median)."""
    out = np.zeros((len(df), len(cols)))
    g = df.groupby("mi")
    for j, c in enumerate(cols):            # one column at a time keeps memory low
        r = g[c].rank(method="average").to_numpy(dtype=float, na_value=np.nan)
        n = g[c].transform("count").to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.where(n > 1, (r - 1) / (n - 1) - 0.5, 0.0)
        out[:, j] = np.where(np.isnan(s), 0.0, s)
    return out


def leg_return(members: np.ndarray, w_base: np.ndarray, r_next: np.ndarray):
    """Weighted next-month return of a leg; stocks with a missing return are dropped and weights renormalized."""
    w = np.where(members, w_base, 0.0)
    ok = members & ~np.isnan(r_next)
    if w.sum() <= 0 or not ok.any():
        return np.nan, w / max(w.sum(), 1e-300), int((members & np.isnan(r_next)).sum())
    w_target = w / w.sum()
    w_ok = np.where(ok, w, 0.0)
    return float((w_ok * np.nan_to_num(r_next)).sum() / w_ok.sum()), w_target, int((members & ~ok).sum())


def traded_weights(prev: pd.Series | None, prev_ret: pd.Series | None, new: pd.Series) -> pd.Series:
    """|w_new - w_drifted| per stock. prev: target weights set one month earlier; prev_ret: their realized
    returns since then (a missing return is treated as 0 for the drift only); new: today's target weights."""
    if prev is None or prev.sum() == 0:
        return new.abs()
    v = prev * (1 + prev_ret.reindex(prev.index).fillna(0.0))
    drift = v / v.sum()
    allidx = drift.index.union(new.index)
    return (new.reindex(allidx, fill_value=0.0) - drift.reindex(allidx, fill_value=0.0)).abs()


def run(script_file: str, spec: str, prefix: str, drop: list[str] | None = None, smooth: int = 1,
        exit_share: float = 0.20, min_size: float = 0.0, weighting: str = "vw") -> None:
    """Runs one specification of the CRSP composite and writes its log and tables (see the top of this file)."""
    drop = list(drop or [])
    bad = [c for c in drop if c not in CHARS]
    if bad:
        raise SystemExit(f"drop: unknown signals {bad}; choose from {CHARS}")
    used = [c for c in CHARS if c not in drop]
    if not ENTER < exit_share <= 0.5:
        raise SystemExit("exit_share must be above the entry share (0.10) and at most 0.5")
    stem = Path(script_file).stem
    up.start_log(script_file)
    up.need(up.SIGNALS_CRSP, up.CRSP_PANEL, up.FACTORS, up.SPREADS)
    t0 = time.time()
    print(f"{spec}: weighting={weighting}, MIN_CHARS={MIN_CHARS}, FORMATION_START={FORMATION_START}, "
          f"MIN_SLOPES={MIN_SLOPES}, EST_SIZE_PCTL={EST_SIZE_PCTL}, band {ENTER:.0%}/{exit_share:.0%}, "
          f"smooth={smooth}, min_size={min_size:.0%}, dropped={drop or 'none'}, evaluated {START}-{END}\n")

    # ---- data --------------------------------------------------------------------------------------------
    con = duckdb.connect()
    df = con.sql(f"""
        WITH c AS (SELECT * FROM read_parquet({up.sql_path(up.SIGNALS_CRSP)})),
             nxt AS (SELECT PERMNO, mi - 1 AS mi, ret AS ret_next
                     FROM read_parquet({up.sql_path(up.CRSP_PANEL)}) WHERE eligible)
        SELECT c.*, nxt.ret_next FROM c LEFT JOIN nxt USING (PERMNO, mi)
        ORDER BY mi, PERMNO""").df()
    fac = load_factors()
    rf = fac["rf"]
    df["n_chars"] = df[CHARS].notna().sum(axis=1)
    df = df[df.n_chars >= MIN_CHARS].reset_index(drop=True)
    df["rf_next"] = rf.reindex(to_yyyymm(df.mi.to_numpy() + 1)).to_numpy()
    R = scaled_ranks(df, used)
    df = df.drop(columns=CHARS)          # raw values no longer needed (memory)
    mi_arr = df.mi.to_numpy()
    bounds = np.r_[0, np.flatnonzero(np.diff(mi_arr)) + 1, len(df)]
    months = mi_arr[bounds[:-1]]
    print(f"cross-sections: {len(df):,} PERMNO-months with >= {MIN_CHARS} characteristics, "
          f"{to_yyyymm(months[0])}-{to_yyyymm(months[-1])}")

    spreads = Spreads()

    me_all = df.me.to_numpy()
    nyse_all = (df.exch.to_numpy() == "N")
    rn_all = df.ret_next.to_numpy()
    y_all = rn_all - df.rf_next.to_numpy()
    perm_all = df.PERMNO.to_numpy()

    # ---- 1. monthly Fama-MacBeth slopes ------------------------------------------------------------------
    slopes, n_est = {}, {}
    form_start_mi = to_mi(FORMATION_START)
    for j, m in enumerate(months):
        if m < form_start_mi:
            continue
        sl = slice(bounds[j], bounds[j + 1])
        me, ny, y = me_all[sl], nyse_all[sl], y_all[sl]
        if ny.sum() < 20:
            continue
        p20 = np.quantile(me[ny], EST_SIZE_PCTL)
        sel = (me >= p20) & ~np.isnan(y)
        if sel.sum() < 50:
            continue
        X = np.column_stack([np.ones(sel.sum()), R[sl][sel]])
        b, *_ = np.linalg.lstsq(X, y[sel], rcond=None)
        slopes[m + 1] = b                     # known at the end of month m + 1 (its return month)
        n_est[m + 1] = int(sel.sum())
    S = pd.DataFrame.from_dict(slopes, orient="index", columns=["const"] + used).sort_index()
    avg = S.expanding().mean()
    cnt = S["const"].expanding().count()
    print(f"Fama-MacBeth: {len(S)} monthly regressions, return months {to_yyyymm(S.index[0])}-"
          f"{to_yyyymm(S.index[-1])}, median {int(np.median(list(n_est.values())))} stocks each")

    # ---- 2. forecasts, portfolios, turnover, costs -------------------------------------------------------
    out, fc_rows = [], []
    state = {k: {"w": None, "ret": None} for k in ("L", "S", "L0", "S0")}
    prev_long, prev_short = pd.Index([]), pd.Index([])
    hist: list[pd.Series] = []          # last K raw forecasts, for --smooth
    for j, m in enumerate(months):
        if m not in avg.index or cnt.loc[m] < MIN_SLOPES:     # slopes with return month <= m
            continue
        sl = slice(bounds[j], bounds[j + 1])
        f_raw = R[sl] @ avg.loc[m, used].to_numpy()
        perm, me, ny, rn = perm_all[sl], me_all[sl], nyse_all[sl], rn_all[sl]
        # Smoothing: average of the stock's forecasts over the last K formation months (only past data).
        hist.append(pd.Series(f_raw, index=perm))
        if len(hist) > smooth:
            hist.pop(0)
        f = (pd.concat(hist, axis=1).mean(axis=1).reindex(perm).to_numpy() if smooth > 1 else f_raw)
        q10, q20, q80, q90 = np.quantile(f[ny], [ENTER, exit_share, 1 - exit_share, 1 - ENTER])
        was_long, was_short = np.isin(perm, prev_long), np.isin(perm, prev_short)
        # Stocks below the NYSE size cut-off are never held (S-01: cut-off 0, so every stock is allowed).
        big = me >= np.quantile(me[ny], min_size) if min_size > 0 else np.ones(len(me), bool)
        long_b = big & ((f >= q90) | (was_long & (f >= q80)))
        short_b = big & ((f <= q10) | (was_short & (f <= q20)))
        long_0, short_0 = big & (f >= q90), big & (f <= q10)
        prev_long, prev_short = pd.Index(perm[long_b]), pd.Index(perm[short_b])
        w_base = me if weighting == "vw" else np.ones(len(me))
        rec = {"YYYYMM": int(to_yyyymm(m + 1))}
        # spreads of this month's stocks (missing ones imputed by NYSE size decile, see utils_costs.py)
        sp, imputed = spreads.month(int(to_yyyymm(m)), pd.DataFrame({"PERMNO": perm, "me": me,
                                                                    "exch": np.where(ny, "N", "")}))
        for leg, members in (("L", long_b), ("S", short_b), ("L0", long_0), ("S0", short_0)):
            r, w_t, n_miss = leg_return(members, w_base, rn)
            w_new = pd.Series(w_t[members], index=perm[members])
            st = state[leg]
            tw = traded_weights(st["w"], st["ret"], w_new)
            rec[f"r_{leg}"], rec[f"to_{leg}"], rec[f"n_{leg}"] = r, tw.sum(), int(members.sum())
            rec[f"miss_{leg}"] = n_miss
            rec[f"tc_{leg}"] = cost(tw, sp)
            rec[f"imp_{leg}"] = float(imputed.reindex(tw.index, fill_value=True).astype(float).mean()) if len(tw) else 0.0
            st["w"], st["ret"] = w_new, pd.Series(rn[members], index=perm[members])
        out.append(rec)
        fc_rows.append(pd.DataFrame({"PERMNO": perm.astype(np.int32), "YYYYMM": np.int32(to_yyyymm(m)),
                                     "forecast": f.astype(np.float32), "long": long_b, "short": short_b,
                                     "ret_next": rn.astype(np.float32)}))
    res = pd.DataFrame(out).set_index("YYYYMM").sort_index()
    res["ls_gross"] = res.r_L - res.r_S
    res["ls_gross_noband"] = res.r_L0 - res.r_S0
    res["long_gross"] = res.r_L
    res["ls_net"] = res.ls_gross - res.tc_L - res.tc_S
    res["ls_net_noband"] = res.ls_gross_noband - res.tc_L0 - res.tc_S0
    res["long_net"] = res.r_L - res.tc_L
    fcs = pd.concat(fc_rows, ignore_index=True)
    duckdb.from_df(fcs).write_parquet(str(up.PROCESSED / f"{stem}_forecasts.parquet"))

    # ---- 3. evaluation -----------------------------------------------------------------------------------
    win = res.loc[START:END]
    print(f"\nPortfolios: holding months {res.index[0]}-{res.index[-1]}; evaluated {START}-{END} = {len(win)} months")
    print(f"stocks per leg (median): long {win.n_L.median():.0f}, short {win.n_S.median():.0f}; "
          f"min {win.n_L.min():.0f} / {win.n_S.min():.0f}")
    print(f"members dropped for a missing next-month return (share of leg-months): "
          f"{(win.miss_L.sum() + win.miss_S.sum()) / (win.n_L.sum() + win.n_S.sum()):.4f}")
    to = win[["to_L", "to_S", "to_L0", "to_S0"]].mean()
    print("\nTraded weight per month, sum |w_new - w_drifted|:")
    print(f"  banded:   long {to.to_L:.3f}, short {to.to_S:.3f}  (both legs {to.to_L + to.to_S:.3f})")
    print(f"  unbanded: long {to.to_L0:.3f}, short {to.to_S0:.3f}")
    print("\nTrading cost per month (% of the long/short portfolio, banded) and share of imputed spreads:")
    for lo, hi in [(START, 199212), (199301, 200212), (200301, END)]:
        x = res.loc[lo:hi]
        print(f"  {lo}-{hi}: {100 * (x.tc_L + x.tc_S).mean():.3f}% per month; spreads imputed for "
              f"{100 * (x.imp_L + x.imp_S).mean() / 2:.0f}% of traded stocks")

    series = ["ls_net", "ls_gross", "ls_net_noband", "ls_gross_noband", "long_net", "long_gross"]
    pd.set_option("display.width", 220)
    tables = []
    show = ["alpha_pct", "t_ols", "r2", "n", "first", "last", "ann_appraisal"]
    for s in series:
        for lo, hi, name in WINDOWS:
            y = res.loc[lo:hi, s].dropna()
            tab = alpha_table(y, fac, long_only=s.startswith("long"))
            tables.append(tab.assign(series=s, window=f"{lo}-{hi}", period=name))
            if name == "full":
                print(f"\n=== {s}: mean {100 * y.mean():.3f}% per month, t(mean) "
                      f"{y.mean() / y.std() * np.sqrt(len(y)):.2f}, {len(y)} months ===")
                if "noband" in s:
                    f6 = tab.loc["FF6"]
                    print(f"   FF6 alpha {f6.alpha_pct:.3f}% (t {f6.t_ols:.2f})")
                else:
                    print(tab[show].round(3).to_string())
            elif "noband" not in s:
                f6 = tab.loc["FF6"]
                print(f"   {name:16s} {lo}-{hi}: FF6 alpha {f6.alpha_pct:6.3f}% (t {f6.t_ols:5.2f}, {int(f6.n)} months)")
    alltab = pd.concat(tables)

    for s in ("ls_net", "long_net"):
        f6 = alltab[(alltab.series == s) & (alltab.period == "full")].loc["FF6"]
        # The sign is fixed in advance (long high forecasts), so the test is one-sided: t >= +2.78.
        verdict = ("PASSES t >= 2.78" if f6.t_ols >= 2.78 else
                   "significantly NEGATIVE (t <= -2.78)" if f6.t_ols <= -2.78 else "does not pass t >= 2.78")
        print(f"\nHEADLINE ({s}, FF6, {START}-{END}): alpha {f6.alpha_pct:.3f}% per month, t = {f6.t_ols:.2f} -> {verdict}")
    g = alltab[(alltab.series == "ls_gross") & (alltab.period == "full")].loc["FF6", "alpha_pct"] / 100
    tw = to.to_L + to.to_S
    print(f"Break-even spread (uniform, both legs): {200 * g / tw:.2f}% full spread" if g > 0 else
          "No positive gross FF6 alpha, so there is no break-even spread.")

    # ---- 4. diagnostics ----------------------------------------------------------------------------------
    Sw = S.loc[to_mi(START):]                     # return months of the evaluation window
    diag = pd.DataFrame({"mean_slope_pct": 100 * Sw[used].mean(),
                         "fm_t": Sw[used].mean() / Sw[used].std() * np.sqrt(Sw[used].count()),
                         "share_positive": (Sw[used] > 0).mean(),
                         "weight_at_end_pct": 100 * avg[used].iloc[-1]})
    print("\nFama-MacBeth slopes on scaled ranks over the evaluation window (DESCRIPTIVE ONLY; the strategy "
          "uses real-time averages):")
    print(diag.round(3).to_string())
    ic = fcs.dropna(subset=["ret_next"]).groupby("YYYYMM")[["forecast", "ret_next"]].apply(
        lambda x: x.forecast.rank().corr(x.ret_next.rank()))
    ic = ic.loc[ic.index >= to_yyyymm(to_mi(START) - 1)]
    print(f"\nRank correlation of forecast with next-month return: mean {ic.mean():.4f}, "
          f"t {ic.mean() / ic.std() * np.sqrt(len(ic)):.2f}, {len(ic)} months")

    res.to_csv(up.TABLES / f"{prefix}_returns.csv")
    alltab.to_csv(up.TABLES / f"{prefix}_alphas.csv")
    S.set_index(pd.Index(to_yyyymm(S.index), name="return_month")).to_csv(up.TABLES / f"{prefix}_slopes.csv")
    print(f"\n[wrote {prefix}_returns.csv, {prefix}_alphas.csv, {prefix}_slopes.csv in output/tables and "
          f"{stem}_forecasts.parquet in data/processed; {time.time() - t0:.0f}s]")
