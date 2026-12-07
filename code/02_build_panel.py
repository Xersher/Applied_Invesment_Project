"""
02_build_panel.py: STEP 2. Builds the clean monthly panel that every later script uses.

Run (from the project folder):   python code/02_build_panel.py

  Reads   data/processed/01_crsp_monthly.parquet     (from 01_load_crsp.py)
  Writes  data/processed/02_crsp_panel.parquet       (one row per stock and month)
  Log     output/logs/02_build_panel.txt

The four rules (each one fixes a known problem of the raw data):
  1. ONE ROW PER STOCK AND MONTH. The raw file repeats a month when a stock has several dividend or
     share records in it (44,335 cases in the audit, always with the same return). We keep one copy.
  2. NO LOOK-AHEAD IN THE UNIVERSE. Whether a stock can be held in month t is decided with the
     information of month t-1 (common stock, NYSE/AMEX/Nasdaq, positive market cap). Consequence: a
     stock that is delisted during month t is still held in month t, and its (often bad) last return
     counts. Deciding on month t itself would drop those returns, because the delisting row no
     longer looks like a normal common stock (audit, section 5a: 32,086 of 34,713 rows).
  3. RETURNS CRSP FLAGS AS UNRELIABLE STAY MISSING (MthRetFlg NT = not traded, GP = price gap > 10 days).
  4. MISSING DELISTING RETURNS (Shumway 1997). When CRSP has no delisting return for a stock that was
     dropped by its exchange (usually for bad performance), we impute -30% if it traded on NYSE/AMEX
     at t-1, -55% if on Nasdaq. Ignoring them would make losers look better than they were.

Units: returns in decimals (0.01 = 1%); market cap in $ thousands; turnover = shares traded / shares.
Main columns written: PERMNO, YYYYMM, mi (month index), ret (return used), me (market cap end of month),
me_lag (market cap end of previous month = weight for value weighting), eligible (can be held this month),
exch / exch_lag (exchange), sic / sic_lag (industry), turnover.
"""
from __future__ import annotations

import time

import duckdb

import utils_paths as up

# Common stocks on NYSE / AMEX / Nasdaq in the CIZ format (same definition as in 01_load_crsp.py)
COMMON = """
    coalesce(ShareType = 'NS', false) AND coalesce(SecurityType = 'EQTY', false)
    AND coalesce(SecuritySubType = 'COM', false) AND coalesce(USIncFlg = 'Y', false)
    AND coalesce(IssuerType IN ('ACOR', 'CORP'), false)
    AND coalesce(PrimaryExch IN ('N', 'A', 'Q'), false)
    AND coalesce(ConditionalType IN ('RW', 'NW'), false)
    AND coalesce(TradingStatusFlg = 'A', false)
"""
SHUMWAY_NYSE_AMEX, SHUMWAY_NASDAQ = -0.30, -0.55   # rule 4


def main() -> None:
    up.start_log(__file__)
    up.need(up.CRSP_MONTHLY)
    src, out = up.CRSP_MONTHLY, up.CRSP_PANEL
    print(f"[input  {src.relative_to(up.ROOT)}]\n[output {out.relative_to(up.ROOT)}]\n")
    t0 = time.time()
    con = duckdb.connect()
    con.sql(f"SET temp_directory = {up.sql_path(up.TMP)}")
    con.sql(f"CREATE VIEW raw AS SELECT * FROM read_parquet({up.sql_path(src)})")

    # ---- rule 1: check that the duplicated months agree, then keep one row per stock-month ------------
    chk = con.sql("""
        SELECT count(*) AS dup_groups,
               sum(CASE WHEN n_ret > 1 THEN 1 ELSE 0 END), sum(CASE WHEN n_cap > 1 THEN 1 ELSE 0 END)
        FROM (SELECT PERMNO, YYYYMM, count(*) AS n, count(DISTINCT MthRet) AS n_ret,
                     count(DISTINCT MthCap) AS n_cap
              FROM raw GROUP BY ALL HAVING n > 1)""").fetchall()[0]
    print(f"Rule 1. duplicated stock-months: {chk[0]:,}; with different returns: {chk[1] or 0:,}; "
          f"with different market caps: {chk[2] or 0:,}")
    if chk[1] or chk[2]:
        print("WARNING: some duplicates disagree; keeping one copy may pick the wrong value.")

    con.sql(f"""
        CREATE TABLE d AS
        SELECT PERMNO, YYYYMM, (YYYYMM // 100) * 12 + (YYYYMM % 100) - 1 AS mi,
               any_value(PERMCO) AS PERMCO, any_value(PrimaryExch) AS exch,
               any_value(SICCD) AS sic, any_value(MthRet) AS MthRet, any_value(MthRetx) AS MthRetx,
               any_value(MthRetFlg) AS MthRetFlg, any_value(MthDelFlg) AS MthDelFlg,
               any_value(MthPrc) AS prc, any_value(MthCap) AS me, any_value(MthVol) AS vol,
               bool_and({COMMON}) AS common
        FROM raw GROUP BY PERMNO, YYYYMM""")

    # delisting action and reason are written on a stock's earlier rows: take the last one known
    con.sql("""
        CREATE TABLE dl AS
        SELECT PERMNO,
               arg_max(DelActionType, YYYYMM) FILTER (WHERE DelActionType IS NOT NULL) AS del_action,
               arg_max(DelReasonType, YYYYMM) FILTER (WHERE DelReasonType IS NOT NULL) AS del_reason
        FROM raw GROUP BY 1""")

    # ---- rules 2, 3, 4 ----------------------------------------------------------------------------------
    con.sql(f"""
        CREATE TABLE p AS
        WITH lagged AS (            -- values of the previous month of the same stock
            SELECT d.*,
                   lag(mi) OVER w AS mi_lag, lag(common) OVER w AS common_lag,
                   lag(me) OVER w AS me_prev_row, lag(exch) OVER w AS exch_lag, lag(sic) OVER w AS sic_lag
            FROM d WINDOW w AS (PARTITION BY PERMNO ORDER BY mi)),
        r AS (
            SELECT l.*, dl.del_action, dl.del_reason,
                   CASE WHEN MthRetFlg IN ('NT', 'GP') THEN NULL ELSE MthRet END AS ret_crsp,     -- rule 3
                   CASE WHEN MthRetFlg IN ('NT', 'GP') THEN NULL ELSE MthRetx END AS retx,
                   (MthDelFlg IN ('M', 'G') AND dl.del_action = 'GDR') AS shumway,               -- rule 4
                   (mi_lag = mi - 1) AS contiguous          -- previous row is really last month
            FROM lagged l LEFT JOIN dl USING (PERMNO))
        SELECT PERMNO, PERMCO, YYYYMM, mi,
               CASE WHEN shumway THEN (1 + coalesce(ret_crsp, 0))
                                      * (1 + CASE WHEN exch_lag IN ('N', 'A') THEN {SHUMWAY_NYSE_AMEX}
                                                  ELSE {SHUMWAY_NASDAQ} END) - 1
                    ELSE ret_crsp END AS ret,
               ret_crsp, retx,
               CASE WHEN contiguous THEN me_prev_row ELSE NULL END AS me_lag,
               me, prc, me / nullif(prc, 0) AS shrout_k,
               vol / nullif(1000 * me / nullif(prc, 0), 0) AS turnover,
               coalesce(contiguous AND common_lag AND me_prev_row > 0, false) AS eligible,    -- rule 2
               common, exch, exch_lag, sic, sic_lag,
               MthRetFlg, MthDelFlg, del_action, del_reason, coalesce(shumway, false) AS shumway
        FROM r""")
    con.sql(f"COPY p TO {up.sql_path(out)} (FORMAT parquet, COMPRESSION zstd)")
    print(f"[wrote {out.name} in {time.time() - t0:.0f}s]")

    # ---- summary ----------------------------------------------------------------------------------------
    print("\nPanel:")
    print(con.sql("""
        SELECT count(*) AS rows, count(DISTINCT PERMNO) AS permnos, min(YYYYMM) AS first_month,
               max(YYYYMM) AS last_month,
               sum(CASE WHEN eligible THEN 1 ELSE 0 END) AS eligible_rows,
               sum(CASE WHEN eligible AND ret IS NULL THEN 1 ELSE 0 END) AS eligible_missing_ret
        FROM p""").df().to_string(index=False))
    print("\nRules 2 and 4. Delisting months kept in the universe, by CRSP flag and action:")
    print(con.sql("""
        SELECT MthDelFlg, del_action, count(*) AS n,
               sum(CASE WHEN shumway THEN 1 ELSE 0 END) AS shumway_imputed,
               round(median(ret_crsp), 4) AS median_ret_crsp, round(median(ret), 4) AS median_ret_used
        FROM p WHERE eligible AND MthDelFlg <> 'N' GROUP BY ALL ORDER BY n DESC LIMIT 12""").df().to_string(index=False))
    print("\nRule 4. Shumway imputations by exchange at t-1:")
    print(con.sql("""
        SELECT exch_lag, count(*) AS n FROM p WHERE eligible AND shumway GROUP BY 1 ORDER BY n DESC
    """).df().to_string(index=False))
    print("\nEligible stocks (December of selected years) and median monthly turnover:")
    print(con.sql("""
        SELECT YYYYMM // 100 AS year, count(*) AS stocks,
               round(median(turnover), 4) AS median_monthly_turnover
        FROM p WHERE eligible AND YYYYMM % 100 = 12 AND YYYYMM // 100 IN (1968, 1973, 1990, 2000, 2010, 2025)
        GROUP BY 1 ORDER BY 1""").df().to_string(index=False))
    print("\nnext step: python code/03_load_factors.py")


if __name__ == "__main__":
    main()
