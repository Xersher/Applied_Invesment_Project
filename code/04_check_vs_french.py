"""
04_check_vs_french.py: STEP 4. Checks the clean panel by rebuilding three famous Ken French series.

Run (from the project folder):   python code/04_check_vs_french.py

  Reads   data/processed/02_crsp_panel.parquet
          data/raw/factors/ff3_factors.csv                    (market factor, already there)
          data/raw/validation/french_size_deciles.csv         (downloaded the first time, then kept)
          data/raw/validation/french_momentum_deciles.csv     (idem)
  Writes  nothing but the log: output/logs/04_check_vs_french.txt  (goes in the report's appendix)

Why: if our panel (universe, returns, delistings, market caps) is right, portfolios built from it the
way Ken French builds his must give the same returns as his. Three tests:
  1. MARKET: value-weighted return of all eligible stocks minus the T-bill rate vs French Mkt-RF.
  2. SIZE DECILES: stocks sorted on June market cap with NYSE breakpoints, held July to June,
     value-weighted (French "Portfolios_Formed_on_ME").
  3. MOMENTUM DECILES: stocks sorted each month on their return from t-12 to t-2, NYSE breakpoints,
     value-weighted (French "10_Portfolios_Prior_12_2").
Pass mark: correlations of about 0.99 or more, mean differences of a few basis points (1 bp = 0.01%).
Small differences are normal: French uses a slightly different universe and his own CRSP vintage.
"""
from __future__ import annotations

import re
import urllib.request
import io
import zipfile

import duckdb
import pandas as pd

import utils_paths as up

FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
DOWNLOADS = {up.RAW_FRENCH_SIZE: "Portfolios_Formed_on_ME_CSV.zip",
             up.RAW_FRENCH_MOM: "10_Portfolios_Prior_12_2_CSV.zip"}


def get_french_file(path) -> None:
    """Download a Ken French zip once and keep the CSV inside it under our own name in data/raw/validation/."""
    if path.exists():
        return
    url = FRENCH_URL + DOWNLOADS[path]
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            blob = resp.read()
    except Exception as e:
        raise SystemExit(f"download failed ({e}).\nDownload {DOWNLOADS[path]} by hand from the Ken French "
                         f"Data Library, unzip it and save the CSV as {path.relative_to(up.ROOT)}")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(z.read(csv_name))


def french_first_block(path) -> pd.DataFrame:
    """First table of a French CSV = monthly value-weighted returns. Percent -> decimal."""
    header, rows = None, []
    for line in path.read_bytes().decode("latin-1").splitlines():
        cells = [c.strip() for c in line.split(",")]
        if header is None:
            if line.strip().startswith(",") and len(cells) >= 2:
                header = ["YYYYMM"] + cells[1:]
                while header[-1] == "":            # trailing comma(s) in the header line
                    header.pop()
            continue
        if re.fullmatch(r"\d{6}", cells[0] or ""):
            row = cells[: len(header)]
            rows.append(row + [""] * (len(header) - len(row)))
        elif rows:
            break
    df = pd.DataFrame(rows, columns=header).set_index("YYYYMM")
    df.index = df.index.astype(int)
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.mask(df <= -99.99) / 100


def deciles(df: pd.DataFrame, what: str) -> pd.DataFrame:
    """The 10 decile columns of a French table (the last 10 columns), renamed p1..p10.
    Taken by position because French renames the middle columns between vintages."""
    out = df.iloc[:, -10:].copy()
    if not (str(out.columns[0]).startswith("Lo") and str(out.columns[-1]).startswith("Hi")):
        raise SystemExit(f"unexpected {what} header in the French file: {list(df.columns)}")
    out.columns = [f"p{k}" for k in range(1, 11)]
    return out


def ten_breaks(alias: str) -> str:
    """SQL: decile number (0..9) = how many of the 9 NYSE breakpoints the value x is above."""
    return " + ".join(f"CAST({alias}.x > bp[{k}] AS INTEGER)" for k in range(1, 10))


def compare(ours: pd.DataFrame, theirs: pd.DataFrame, label: str) -> None:
    both = ours.join(theirs, how="inner", lsuffix="_ours", rsuffix="_french").dropna()
    rows = []
    for k in range(1, 11):
        a, b = both[f"p{k}_ours"], both[f"p{k}_french"]
        rows.append([f"D{k}", a.corr(b), 1e4 * a.mean(), 1e4 * b.mean()])
    a, b = both["p10_ours"] - both["p1_ours"], both["p10_french"] - both["p1_french"]
    rows.append(["D10-D1", a.corr(b), 1e4 * a.mean(), 1e4 * b.mean()])
    out = pd.DataFrame(rows, columns=["portfolio", "corr", "mean_ours_bp", "mean_french_bp"]).round(3)
    print(f"\n=== {label}: {len(both)} months, {both.index.min()} to {both.index.max()} ===")
    print(out.to_string(index=False))


def main() -> None:
    up.start_log(__file__)
    up.need(up.CRSP_PANEL, up.RAW_FF3)
    for path in DOWNLOADS:
        get_french_file(path)
    con = duckdb.connect()
    con.sql(f"""CREATE VIEW p AS SELECT PERMNO, YYYYMM, mi, ret, me, me_lag, exch, exch_lag, common, eligible
                FROM read_parquet({up.sql_path(up.CRSP_PANEL)})""")
    con.sql("CREATE VIEW u AS SELECT * FROM p WHERE eligible AND ret IS NOT NULL")

    # ---- 1. market ------------------------------------------------------------------------------------
    mkt = con.sql("SELECT YYYYMM, sum(ret * me_lag) / sum(me_lag) AS vw FROM u GROUP BY 1").df()
    ff = french_first_block(up.RAW_FF3)
    m = mkt.set_index("YYYYMM").join(ff, how="inner").dropna()
    ex = m["vw"] - m["RF"]
    print(f"\n=== 1. Market: {len(m)} months | correlation with French Mkt-RF {ex.corr(m['Mkt-RF']):.4f} | "
          f"mean ours {1e4 * ex.mean():.1f} bp vs French {1e4 * m['Mkt-RF'].mean():.1f} bp ===")

    # ---- 2. size deciles: June market cap, NYSE breakpoints, held July (t) to June (t+1) ---------------
    size = con.sql(f"""
        WITH june AS (SELECT PERMNO, YYYYMM // 100 AS fy, me AS x, exch
                      FROM p WHERE YYYYMM % 100 = 6 AND common AND me > 0),
             bpt AS (SELECT fy, quantile_cont(x, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) AS bp
                     FROM june WHERE exch = 'N' GROUP BY 1),
             asg AS (SELECT j.PERMNO, j.fy, 1 + {ten_breaks('j')} AS dec FROM june j JOIN bpt USING (fy))
        SELECT u.YYYYMM, a.dec, sum(u.ret * u.me_lag) / sum(u.me_lag) AS r
        FROM u JOIN asg a ON u.PERMNO = a.PERMNO
             AND a.fy = CASE WHEN u.YYYYMM % 100 >= 7 THEN u.YYYYMM // 100 ELSE u.YYYYMM // 100 - 1 END
        GROUP BY 1, 2""").df()
    ours_size = size.pivot(index="YYYYMM", columns="dec", values="r").add_prefix("p")
    compare(ours_size, deciles(french_first_block(up.RAW_FRENCH_SIZE), "size"), "2. Size deciles (VW)")

    # ---- 3. momentum deciles: return from t-12 to t-2, sorted at the end of t-1 ------------------------
    mom = con.sql(f"""
        WITH s AS (
            SELECT PERMNO, YYYYMM, mi, ret, me_lag, exch_lag, eligible,
                   sum(ln(greatest(1 + ret, 1e-6))) OVER w AS cum, count(ret) OVER w AS n_obs
            FROM p WINDOW w AS (PARTITION BY PERMNO ORDER BY mi RANGE BETWEEN 12 PRECEDING AND 2 PRECEDING)),
             f AS (SELECT *, cum AS x FROM s WHERE eligible AND ret IS NOT NULL AND n_obs = 11 AND me_lag > 0),
             bpt AS (SELECT YYYYMM, quantile_cont(x, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) AS bp
                     FROM f WHERE exch_lag = 'N' GROUP BY 1)
        SELECT f.YYYYMM, 1 + {ten_breaks('f')} AS dec, sum(f.ret * f.me_lag) / sum(f.me_lag) AS r
        FROM f JOIN bpt USING (YYYYMM) GROUP BY 1, 2""").df()
    ours_mom = mom.pivot(index="YYYYMM", columns="dec", values="r").add_prefix("p")
    compare(ours_mom, deciles(french_first_block(up.RAW_FRENCH_MOM), "momentum"), "3. Momentum deciles (VW)")
    print("\nnext step: python code/05_load_spreads.py")


if __name__ == "__main__":
    main()
