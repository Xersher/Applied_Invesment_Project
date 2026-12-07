"""
utils_costs.py: TOOL (imported, never run on its own). Bid-ask spreads and trading costs, the same way
for every strategy.

Used by the strategy scripts:
    from utils_costs import Spreads, traded_weight, cost
    spreads = Spreads()                                   # loads 05_spreads_monthly.parquet once
    s, imputed = spreads.month(202306, cross_section)     # one spread per stock + which ones are imputed
    tc = cost(traded_weight(old_w, me_now, new_w), s)     # cost as a fraction of the portfolio

1. TRADING COST (course, session 3):  cost = sum over stocks of |traded weight| x spread / 2
   We buy at the ask and sell at the bid, so each trade pays half the full spread.

2. TRADED WEIGHT: |new weight - drifted old weight|. Between two rebalancings the old weights drift
   with prices; we only pay for the difference between the drifted portfolio and the new one.

3. MISSING SPREADS (decision of 5 Nov 2026):
   - 1993-2025: spreads observed for practically every stock (05_load_spreads.py log).
   - Before 1993: CRSP has almost no NYSE quotes. A stock without a spread gets the MEDIAN SPREAD OF
     STOCKS OF THE SAME SIZE that month (same NYSE size decile). Before 1993 those medians come
     mostly from Nasdaq stocks, whose spreads were wider than NYSE ones of the same size, so costs are
     probably OVERSTATED before 1993: the net results are conservative.
   - If a size decile has no spread that month: median of all stocks that month.
   - If a month has no spread at all (1968-1972, before our strategies start): the nearest later
     month with data is used, and the count is reported.

4. PRICE IMPACT (course, session 3, slides "Price impact", "Portfolio price impact", "Some calculations";
   added 7 Nov 2026). For a leg of value V0, the price impact of a rebalancing, as a fraction of V0, is
       sum over stocks of  lambda_i x sqrt(V0 x |traded weight_i| / DolVol_i) x |traded weight_i|
   DolVol_i = dollar volume of stock i in the rebalancing month (CRSP volume x price). lambda (in %) is
   2.5 for micro, 1.5 for small and 1.0 for large stocks, as in the slides ("for 1% of ADV, price impact
   is 25, 15 and 10 bps"). The slides do not define the size classes; we use Fama & French (2008):
   micro = below the NYSE 20th percentile of market cap, small = 20th to 50th, large = above the NYSE median.
   Missing or zero dollar volumes (all Nasdaq stocks before 1983) get the median of stocks of the same NYSE
   size decile that month, like the spreads.
   The formula of the slide uses the MONTH's dollar volume; the other two slides speak of average DAILY
   volume (ADV). price_impact(..., days=21) gives that more conservative reading.
   Price impact is charged on top of the spread cost; the project's headline "net" return stays the
   professor's spread formula (section 1), and results net of both are reported separately.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

import utils_paths as up

SPREAD_COLUMN = "spread"   # "spread" = monthly average of daily spreads; "spread_eom" = last day of month


class Spreads:
    def __init__(self, column: str = SPREAD_COLUMN):
        up.need(up.SPREADS)
        d = duckdb.sql(f"SELECT PERMNO, YYYYMM, {column} AS s FROM read_parquet({up.sql_path(up.SPREADS)}) "
                       f"WHERE {column} IS NOT NULL").df()
        self.by_month = {int(ym): g.set_index("PERMNO").s for ym, g in d.groupby("YYYYMM")}
        self.months = np.array(sorted(self.by_month))
        self.column = column

    def month(self, yyyymm: int, cross_section: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """Spread of every stock of `cross_section` (columns PERMNO, me, exch: all stocks of that month,
        not only the strategy's) for month yyyymm, imputed by NYSE size decile where missing.
        Returns the spreads and a True/False series 'imputed' (both indexed by PERMNO)."""
        ym = int(yyyymm)
        if ym not in self.by_month:          # no quote at all that month: nearest later month with data
            later = self.months[self.months >= ym]
            ym = int(later[0]) if len(later) else int(self.months[-1])
        obs = self.by_month[ym]
        cs = cross_section.drop_duplicates("PERMNO").set_index("PERMNO")
        cs = cs[cs.me > 0]
        s = obs.reindex(cs.index)
        missing = s.isna()
        if missing.any():
            nyse_me = cs.me[cs.exch == "N"]
            if len(nyse_me) >= 10:
                bp = nyse_me.quantile(np.linspace(0.1, 0.9, 9)).to_numpy()
                dec = pd.Series(np.searchsorted(bp, cs.me.to_numpy(), side="right"), index=cs.index)
            else:
                dec = pd.Series(0, index=cs.index)
            med = s.groupby(dec).median()
            s = s.fillna(dec.map(med)).fillna(s.median() if s.notna().any() else obs.median())
        return s, missing


def traded_weight(old: pd.Series | None, me_now: pd.Series, new: pd.Series,
                  me_then: pd.Series | None = None) -> pd.Series:
    """|w_new - w_drifted| per stock. The old weights drift with market cap since they were set:
    drifted weight = old weight x (market cap now / market cap then), rescaled to sum to 1.
    Without me_then the old portfolio is assumed value-weighted (drifted weight = market cap now / total).
    Stocks of the old portfolio that are no longer listed are already gone (sold at delisting)."""
    if old is None or len(old) == 0:
        return new.abs()
    now = me_now.reindex(old.index)
    v = old * now / me_then.reindex(old.index) if me_then is not None else now
    v = v[(now > 0) & v.notna()]
    drift = v / v.sum() if len(v) and v.sum() > 0 else pd.Series(dtype=float)
    idx = drift.index.union(new.index)
    return (new.reindex(idx, fill_value=0.0) - drift.reindex(idx, fill_value=0.0)).abs()


LAMBDA = {"micro": 2.5, "small": 1.5, "large": 1.0}   # % impact per sqrt(trade / dollar volume), slides
SIZE_CUTS = (0.20, 0.50)                               # NYSE percentiles separating micro / small / large


def size_deciles(me: pd.Series, exch: pd.Series) -> pd.Series:
    """NYSE size decile (0..9) of every stock; all 0 if fewer than 10 NYSE stocks."""
    nyse_me = me[exch == "N"]
    if len(nyse_me) < 10:
        return pd.Series(0, index=me.index)
    bp = nyse_me.quantile(np.linspace(0.1, 0.9, 9)).to_numpy()
    return pd.Series(np.searchsorted(bp, me.to_numpy(), side="right"), index=me.index)


def impact_inputs(cross_section: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """For every stock of cross_section (columns PERMNO, me, exch, dolvol: all stocks of the month): its lambda
    (decimals), its dollar volume ($; missing or zero -> median of the same NYSE size decile) and a True/False
    series 'imputed'. All indexed by PERMNO."""
    cs = cross_section.drop_duplicates("PERMNO").set_index("PERMNO")
    cs = cs[cs.me > 0]
    p20, p50 = cs.me[cs.exch == "N"].quantile(SIZE_CUTS)
    lam = pd.Series(np.where(cs.me < p20, LAMBDA["micro"], np.where(cs.me < p50, LAMBDA["small"], LAMBDA["large"])),
                    index=cs.index) / 100
    dv = cs.dolvol.where(cs.dolvol > 0)
    missing = dv.isna()
    if missing.any():
        dec = size_deciles(cs.me, cs.exch)
        dv = dv.fillna(dec.map(dv.groupby(dec).median())).fillna(dv.median())
    return lam, dv, missing


def price_impact(traded: pd.Series, aum: float, dolvol: pd.Series, lam: pd.Series, days: int = 1) -> float:
    """Slide "Portfolio price impact": sum lambda_i sqrt(V0 |dw_i| / DolVol_i) |dw_i|, a fraction of the leg's
    value V0 = aum (in $). days = 1: the month's dollar volume (the slide); days = 21: an average day's volume."""
    dv = dolvol.reindex(traded.index).fillna(dolvol.median()) / days
    lm = lam.reindex(traded.index).fillna(LAMBDA["large"] / 100)
    return float((lm * np.sqrt(aum * traded / dv) * traded).sum())


def cost(traded: pd.Series, spread: pd.Series) -> float:
    """Professor's formula: sum |traded weight| x spread / 2 (a fraction of the leg's value)."""
    s = spread.reindex(traded.index)
    if s.isna().any():                       # a traded stock outside the cross-section: median spread
        s = s.fillna(spread.median())
    return float((traded * s / 2).sum())
