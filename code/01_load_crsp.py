"""
01_load_crsp.py: STEP 1. Turns the raw CRSP CSV into a compact file, then checks the data.

Run (from the project folder):   python code/01_load_crsp.py      (or the run button in VS Code)

  Reads   data/raw/crsp/crsp_monthly_1968-2025.csv      (2.4 GB, ~90 columns)
  Writes  data/processed/01_crsp_monthly.parquet        (~30 useful columns, much smaller and faster)
  Log     output/logs/01_load_crsp.txt

What it does:
  1. CONVERSION. Keeps only the ~30 columns the project uses (list KEEP below) and saves them as Parquet,
     a compressed column format that later scripts read in seconds instead of minutes.
     DuckDB streams the CSV from disk, so the 2.4 GB never has to fit in memory.
  2. QUALITY REPORT (sections 1 to 8 of the log): coverage, duplicates, values of the filter fields,
     size of the common-stock universe, delistings, missing returns, units, and a check that our
     value-weighted market return matches CRSP's own index (vwretd).

Nothing is filtered or corrected here: this file is a faithful, smaller copy of the raw data.
The cleaning (which stocks are eligible, delisting returns...) happens in 02_build_panel.py.
Expected run time: a few minutes (the conversion); it always rebuilds the file.
"""
from __future__ import annotations

import time

import duckdb

import utils_paths as up

# Columns kept, with their type. Everything is read as text first, then converted safely
# (a bad value becomes missing instead of crashing the conversion).
KEEP = {
    # identifiers and date
    "PERMNO": "INTEGER", "PERMCO": "INTEGER", "YYYYMM": "INTEGER",
    # fields used to define the common-stock universe
    "PrimaryExch": "VARCHAR", "ConditionalType": "VARCHAR", "TradingStatusFlg": "VARCHAR",
    "USIncFlg": "VARCHAR", "IssuerType": "VARCHAR", "SecurityType": "VARCHAR",
    "SecuritySubType": "VARCHAR", "ShareType": "VARCHAR",
    # returns, prices, size, volume
    "MthRet": "DOUBLE", "MthRetx": "DOUBLE", "MthRetFlg": "VARCHAR", "MthDelFlg": "VARCHAR",
    "MthPrc": "DOUBLE", "MthPrcFlg": "VARCHAR", "MthCap": "DOUBLE", "MthPrevCap": "DOUBLE",
    "ShrOut": "DOUBLE", "MthVol": "DOUBLE",
    # delistings
    "DelActionType": "VARCHAR", "DelReasonType": "VARCHAR", "DelPaymentType": "VARCHAR",
    # industry, distributions, CRSP market index
    "SICCD": "INTEGER", "NAICS": "VARCHAR", "DisType": "VARCHAR", "DisDivAmt": "DOUBLE",
    "DisFacShr": "DOUBLE", "vwretd": "DOUBLE",
}

# Common stocks on NYSE / AMEX / Nasdaq in the new CRSP format (CIZ). Equivalent of the old
# "share code 10 or 11, exchange code 1, 2 or 3". Used here only to describe the universe.
COMMON = """
    coalesce(ShareType = 'NS', false) AND coalesce(SecurityType = 'EQTY', false)
    AND coalesce(SecuritySubType = 'COM', false) AND coalesce(USIncFlg = 'Y', false)
    AND coalesce(IssuerType IN ('ACOR', 'CORP'), false)
    AND coalesce(PrimaryExch IN ('N', 'A', 'Q'), false)
    AND coalesce(ConditionalType IN ('RW', 'NW'), false)
    AND coalesce(TradingStatusFlg = 'A', false)
"""


def show(con, title, sql):
    print(f"\n=== {title} ===")
    print(con.sql(sql).df().to_string(index=False))


def main() -> None:
    up.start_log(__file__)
    up.need(up.RAW_CRSP)
    src, out = up.RAW_CRSP, up.CRSP_MONTHLY
    print(f"[input  {src.relative_to(up.ROOT)}]\n[output {out.relative_to(up.ROOT)}]")

    con = duckdb.connect()
    con.sql(f"SET temp_directory = {up.sql_path(up.TMP)}")
    con.sql("SET preserve_insertion_order = false")

    # ---- 1. conversion ---------------------------------------------------------------------------------
    # The CRSP export writes missing values as "N/A"; treat it (and empty fields) as missing.
    reader = f"read_csv({up.sql_path(src)}, header = true, all_varchar = true, nullstr = ['N/A', ''])"
    header = [r[0] for r in con.sql(f"DESCRIBE SELECT * FROM {reader}").fetchall()]
    missing = [c for c in KEEP if c not in header]
    print(f"\nCSV: {len(header)} columns, {len(KEEP) - len(missing)} kept"
          + (f"; NOT FOUND in the CSV: {missing}" if missing else ""))

    t0 = time.time()
    cols = ",\n".join(f'TRY_CAST("{c}" AS {t}) AS "{c}"' for c, t in KEEP.items() if c in header)
    con.sql(f"COPY (SELECT {cols} FROM {reader}) TO {up.sql_path(out)} (FORMAT parquet, COMPRESSION zstd)")
    mb_in, mb_out = src.stat().st_size / 1e6, out.stat().st_size / 1e6
    print(f"[converted in {time.time() - t0:.0f}s: {mb_in:,.0f} MB csv -> {mb_out:,.0f} MB parquet]")

    # ---- 2. quality report -----------------------------------------------------------------------------
    con.sql(f"CREATE VIEW m AS SELECT * FROM read_parquet({up.sql_path(out)})")   # every row
    con.sql(f"CREATE VIEW u AS SELECT * FROM m WHERE {COMMON}")                     # common stocks only

    show(con, "1. Coverage", """
        SELECT count(*) AS rows, count(DISTINCT PERMNO) AS permnos,
               min(YYYYMM) AS first_month, max(YYYYMM) AS last_month,
               count(DISTINCT YYYYMM) AS months FROM m""")

    show(con, "2. Duplicate PERMNO-month rows (02_build_panel keeps one per stock and month)", """
        WITH g AS (SELECT PERMNO, YYYYMM, count(*) AS n, count(DISTINCT MthRet) AS n_ret
                   FROM m GROUP BY ALL HAVING n > 1)
        SELECT count(*) AS dup_groups, coalesce(sum(n), 0) AS rows_involved,
               coalesce(sum(CASE WHEN n_ret > 1 THEN 1 ELSE 0 END), 0) AS groups_with_different_returns
        FROM g""")

    print("\n=== 3. Values of the filter fields (top 10 each) ===")
    for c in ["ShareType", "SecurityType", "SecuritySubType", "USIncFlg", "IssuerType",
              "PrimaryExch", "ConditionalType", "TradingStatusFlg", "MthRetFlg", "MthDelFlg"]:
        rows = con.sql(f'SELECT "{c}", count(*) n FROM m GROUP BY 1 ORDER BY n DESC LIMIT 10').fetchall()
        print(c, {r[0]: r[1] for r in rows})

    show(con, "4a. Common-stock universe", """
        WITH pm AS (SELECT YYYYMM, count(DISTINCT PERMNO) AS n FROM u GROUP BY 1)
        SELECT (SELECT count(DISTINCT PERMNO) FROM u) AS permnos,
               min(YYYYMM) AS first_month, min(n) AS min_per_month,
               CAST(median(n) AS INTEGER) AS median_per_month, max(n) AS max_per_month FROM pm""")
    show(con, "4b. Common stocks by exchange (N = NYSE, A = AMEX, Q = Nasdaq), December of selected years", """
        SELECT YYYYMM // 100 AS year,
               count(DISTINCT PERMNO) FILTER (WHERE PrimaryExch = 'N') AS nyse,
               count(DISTINCT PERMNO) FILTER (WHERE PrimaryExch = 'A') AS amex,
               count(DISTINCT PERMNO) FILTER (WHERE PrimaryExch = 'Q') AS nasdaq
        FROM u WHERE YYYYMM IN (196812, 197312, 199012, 200012, 201012, 202412, 202512)
        GROUP BY 1 ORDER BY 1""")

    # last known delisting reason and exchange of each stock
    con.sql("""CREATE VIEW reason AS
        SELECT PERMNO,
               arg_max(DelReasonType, YYYYMM) FILTER (WHERE DelReasonType IS NOT NULL) AS reason,
               arg_max(DelActionType, YYYYMM) FILTER (WHERE DelActionType IS NOT NULL) AS action,
               arg_max(PrimaryExch, YYYYMM) FILTER (WHERE PrimaryExch IN ('N', 'A', 'Q')) AS last_exch
        FROM m GROUP BY 1""")
    con.sql("CREATE VIEW de AS SELECT m.*, r.reason, r.action, r.last_exch FROM m JOIN reason r USING (PERMNO) "
            "WHERE MthRetFlg = 'DE'")
    show(con, "5a. Delisting months (MthRetFlg = 'DE'); missing ones get a Shumway return in 02", f"""
        SELECT count(*) AS delisting_rows,
               sum(CASE WHEN NOT ({COMMON}) THEN 1 ELSE 0 END) AS dropped_by_row_filters,
               sum(CASE WHEN MthRet IS NULL THEN 1 ELSE 0 END) AS missing_return,
               sum(CASE WHEN MthRet = 0 THEN 1 ELSE 0 END) AS zero_return,
               round(avg(MthRet), 4) AS mean_return, round(median(MthRet), 4) AS median_return
        FROM de""")
    show(con, "5b. Delisting months by reason (top 15)", """
        SELECT reason, action, count(*) AS n,
               sum(CASE WHEN MthRet = 0 THEN 1 ELSE 0 END) AS zero_ret,
               sum(CASE WHEN MthRet IS NULL THEN 1 ELSE 0 END) AS missing_ret,
               round(median(MthRet), 4) AS median_ret
        FROM de GROUP BY ALL ORDER BY n DESC LIMIT 15""")
    show(con, "5c. Delisting months by last exchange", """
        SELECT last_exch, count(*) AS n, round(median(MthRet), 4) AS median_ret,
               sum(CASE WHEN MthRet = 0 THEN 1 ELSE 0 END) AS zero_ret
        FROM de GROUP BY 1 ORDER BY n DESC""")

    show(con, "6. Missing returns among common stocks, by decade", """
        SELECT (YYYYMM // 1000) * 10 AS decade, count(*) AS rows,
               round(avg(CASE WHEN MthRet IS NULL THEN 1.0 ELSE 0.0 END), 4) AS share_missing
        FROM u GROUP BY 1 ORDER BY 1""")

    show(con, "7. Units (MthCap / (price x shares) should be 1; negative prices = bid-ask midpoints)", """
        SELECT round(median(MthCap / (MthPrc * ShrOut)), 4) AS cap_over_prc_x_shrout,
               sum(CASE WHEN MthPrc < 0 THEN 1 ELSE 0 END) AS negative_prices,
               round(median(MthPrc), 2) AS median_price
        FROM m WHERE MthPrc IS NOT NULL AND ShrOut > 0 AND MthCap IS NOT NULL""")

    show(con, "8. Our value-weighted market return vs CRSP's vwretd (correlation should be ~1)", """
        WITH one AS (SELECT PERMNO, YYYYMM, any_value(MthRet) AS r, any_value(MthPrevCap) AS w
                     FROM u WHERE MthRet IS NOT NULL AND MthPrevCap > 0 GROUP BY 1, 2),
             vw AS (SELECT YYYYMM, sum(r * w) / sum(w) AS ours FROM one GROUP BY 1),
             idx AS (SELECT YYYYMM, any_value(vwretd) AS vwretd FROM m GROUP BY 1)
        SELECT count(*) AS months, round(corr(ours, vwretd), 4) AS correlation,
               round(avg(ours - vwretd), 5) AS mean_diff
        FROM vw JOIN idx USING (YYYYMM) WHERE vwretd IS NOT NULL""")

    print(f"\n[done in {time.time() - t0:.0f}s] next step: python code/02_build_panel.py")


if __name__ == "__main__":
    main()
