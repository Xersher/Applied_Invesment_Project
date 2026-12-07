"""
05_load_spreads.py: STEP 5. Turns the daily bid and ask quotes into one bid-ask spread per stock and month.

Run (from the project folder):   python code/05_load_spreads.py

  Reads   data/raw/spreads/spreads_wrds.csv          CRSP daily: PERMNO, date, closing bid, closing ask
                                                     (~97 million rows)
          data/processed/02_crsp_panel.parquet       to measure coverage among the stocks we can hold
  Writes  data/processed/05_spreads_monthly.parquet  columns PERMNO, YYYYMM, spread, spread_eom, n_days
  Log     output/logs/05_load_spreads.txt

Why: trading costs (course, session 3). Buying at the ask and selling at the bid costs half the spread
on each trade:   cost = sum over trades of |traded weight| x spread / 2.
The strategy scripts apply this formula; this script only provides the spreads.

Definition (course, session 3, slide "Measures of spreads"):
    quoted spread (one day) = (Ask - Bid) / Midpoint,    Midpoint = (Ask + Bid) / 2
    It is the FULL spread, in decimals (0.01 = 1%). The strategy scripts divide it by 2.

Monthly value:
    spread      = average of the valid daily spreads of the month   (main measure: less noisy)
    spread_eom  = spread of the last valid day of the month         (alternative: the day we trade)
    n_days      = number of valid days in the month
A day is valid if bid > 0, ask > 0, ask >= bid, and the spread is below MAX_SPREAD (above it, the
quote is almost surely an error or a stale quote). A month needs at least MIN_DAYS valid days.

Nothing is imputed here. Stocks or years without quotes simply have no spread; how to fill them is
decided in the strategy scripts, and the coverage table below shows how big that problem is.
"""
from __future__ import annotations

import time

import duckdb

import utils_paths as up

MAX_SPREAD = 0.50   # a daily quoted spread above 50% of the price is treated as a data error
MIN_DAYS = 5        # minimum number of valid days for a monthly spread


def main() -> None:
    up.start_log(__file__)
    up.need(up.RAW_SPREADS, up.CRSP_PANEL)
    src, out = up.RAW_SPREADS, up.SPREADS
    print(f"[input  {src.relative_to(up.ROOT)}  ({src.stat().st_size / 1e9:.1f} GB)]")
    print(f"[output {out.relative_to(up.ROOT)}]")
    print(f"settings: MAX_SPREAD = {MAX_SPREAD:.0%}, MIN_DAYS = {MIN_DAYS}\n")
    t0 = time.time()

    con = duckdb.connect()
    con.sql(f"SET temp_directory = {up.sql_path(up.TMP)}")
    con.sql("SET preserve_insertion_order = false")

    # ---- 1. daily spreads -> monthly spreads (DuckDB streams the big CSV, nothing loaded in memory) --------
    reader = (f"read_csv({up.sql_path(src)}, header = true, all_varchar = true, "
              f"nullstr = ['', 'N/A', 'NA'], delim = ',', quote = '\"', escape = '\"')")
    # one pass over the file: each day is classified, then summarised per stock and month
    con.sql(f"""
        CREATE VIEW d AS
        WITH x AS (SELECT TRY_CAST(PERMNO AS INTEGER) AS PERMNO, TRY_CAST(YYYYMMDD AS INTEGER) AS ymd,
                          TRY_CAST(DlyBid AS DOUBLE) AS bid, TRY_CAST(DlyAsk AS DOUBLE) AS ask
                   FROM {reader})
        SELECT PERMNO, ymd // 100 AS YYYYMM, ymd, (ask - bid) / ((ask + bid) / 2) AS s,
               CASE WHEN bid IS NULL OR ask IS NULL THEN 'missing'
                    WHEN NOT (bid > 0 AND ask > 0 AND ask >= bid) THEN 'zero_or_crossed'
                    WHEN (ask - bid) / ((ask + bid) / 2) > {MAX_SPREAD} THEN 'too_wide'
                    ELSE 'valid' END AS status
        FROM x WHERE PERMNO IS NOT NULL AND ymd IS NOT NULL""")
    con.sql("""
        CREATE TABLE agg AS
        SELECT PERMNO, YYYYMM, count(*) AS n_rows,
               count(*) FILTER (WHERE status = 'missing') AS n_missing,
               count(*) FILTER (WHERE status = 'zero_or_crossed') AS n_bad,
               count(*) FILTER (WHERE status = 'too_wide') AS n_wide,
               count(*) FILTER (WHERE status = 'valid') AS n_days,
               avg(s) FILTER (WHERE status = 'valid') AS spread,
               arg_max(s, ymd) FILTER (WHERE status = 'valid') AS spread_eom
        FROM d GROUP BY PERMNO, YYYYMM""")
    n = con.sql("SELECT sum(n_rows), sum(n_missing), sum(n_bad), sum(n_wide), sum(n_days) FROM agg").fetchall()[0]
    print(f"daily rows: {n[0]:,}\n  bid or ask missing:            {n[1]:,}\n"
          f"  bid/ask zero, negative, crossed: {n[2]:,}\n  spread above {MAX_SPREAD:.0%}:              {n[3]:,}\n"
          f"  VALID days:                    {n[4]:,}")

    con.sql(f"""
        CREATE TABLE m AS
        SELECT PERMNO, YYYYMM, spread, spread_eom, n_days
        FROM agg WHERE n_days >= {MIN_DAYS}""")
    con.sql(f"COPY m TO {up.sql_path(out)} (FORMAT parquet, COMPRESSION zstd)")
    rows = con.sql("SELECT count(*), count(DISTINCT PERMNO), min(YYYYMM), max(YYYYMM) FROM m").fetchall()[0]
    print(f"[wrote {out.name} in {time.time() - t0:.0f}s: {rows[0]:,} stock-months, {rows[1]:,} stocks, "
          f"{rows[2]} to {rows[3]}]")

    # ---- 2. coverage among the stocks we can hold, and typical spreads ---------------------------------
    # 'big' = above the NYSE 20th size percentile of the month = the universe of S-03 (no microcaps)
    con.sql(f"""
        CREATE TABLE cov AS
        WITH p AS (SELECT PERMNO, YYYYMM, me_lag, exch_lag FROM read_parquet({up.sql_path(up.CRSP_PANEL)})
                   WHERE eligible AND me_lag > 0),
             bp AS (SELECT YYYYMM, quantile_cont(me_lag, 0.2) AS nyse20 FROM p WHERE exch_lag = 'N' GROUP BY 1)
        SELECT p.YYYYMM, p.exch_lag, p.me_lag >= bp.nyse20 AS big, m.spread
        FROM p LEFT JOIN bp USING (YYYYMM) LEFT JOIN m USING (PERMNO, YYYYMM)""")
    print("\nCoverage by year: share of the stocks we can hold that have a spread, and median spread (%)")
    print("(all = every eligible stock; big = above the NYSE 20th size percentile, the S-03 universe)")
    print(con.sql("""
        SELECT YYYYMM // 100 AS year,
               round(avg(CASE WHEN spread IS NOT NULL THEN 1.0 ELSE 0 END), 2) AS cov_all,
               round(avg(CASE WHEN spread IS NOT NULL THEN 1.0 ELSE 0 END) FILTER (WHERE exch_lag = 'N'), 2) AS cov_nyse,
               round(avg(CASE WHEN spread IS NOT NULL THEN 1.0 ELSE 0 END) FILTER (WHERE exch_lag = 'Q'), 2) AS cov_nasdaq,
               round(avg(CASE WHEN spread IS NOT NULL THEN 1.0 ELSE 0 END) FILTER (WHERE big), 2) AS cov_big,
               round(100 * median(spread), 2) AS med_all_pct,
               round(100 * median(spread) FILTER (WHERE big), 2) AS med_big_pct
        FROM cov GROUP BY 1 ORDER BY 1""").df().to_string(index=False))
    print(f"\n[done in {time.time() - t0:.0f}s] next step: python code/06_signals_crsp.py")


if __name__ == "__main__":
    main()
