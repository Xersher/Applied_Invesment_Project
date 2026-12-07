"""
07_signals_compustat.py: STEP 7. The three accounting signals of strategy S-03, one row per stock and
formation year (end of June).

Run (from the project folder):   python code/07_signals_compustat.py

  Reads   data/raw/compustat/compustat_annual_1968-2025.csv  (annual accounts; already linked to CRSP
                                                              through the column LPERMNO)
          data/processed/02_crsp_panel.parquet               (December market cap)
  Writes  data/processed/07_signals_compustat.parquet
  Log     output/logs/07_signals_compustat.txt

In one sentence: from each firm's annual accounts it computes how cheap the firm is once intangible
capital is counted (bm_int), how much cash its operations generate (cop) and how much it spends on R&D
relative to its market value (rd_me).

Timing (Fama-French convention, no look-ahead): accounting data of the fiscal year ending in calendar
year t-1 and the market cap of December t-1 are used to form portfolios at the end of June t, held
July t to June t+1. The gap between fiscal year end and portfolio formation is at least 6 months.

Units: Compustat in $ millions, CRSP market cap in $ thousands; everything is converted to $ millions.

The three signals (all pre-specified; changing a constant below is a NEW specification):
  bm_int  Intangible-adjusted book-to-market (Eisfeldt, Kim & Papanikolaou 2022, simplified):
          (book equity - goodwill + knowledge capital + organization capital) / ME(Dec t-1).
          Knowledge capital: perpetual inventory of R&D (XRD), depreciation DELTA_RD.
          Organization capital: perpetual inventory of GAMMA_SGA x (XSGA - XRD), depreciation DELTA_OC.
          First observation of a firm: stock = flow / (G_INIT + delta).
          Book equity (Fama-French): SEQ (else CEQ + PSTK, else AT - LT) + TXDITC - preferred
          (PSTKRV, else PSTKL, else PSTK, else 0). Missing if the adjusted book equity is <= 0.
  cop     Cash-based operating profitability (Ball, Gerakos, Linnainmaa & Nikolaev 2016, SIMPLIFIED:
          the file has no XPP, DRC, DRLT, XACC):
          [REVT - COGS - (XSGA - XRD) - dRECT - dINVT + dAP] / AT
          Changes are against the previous fiscal year; missing XRD counts as 0.
  rd_me   R&D intensity (Chan, Lakonishok & Sougiannis 2001): XRD / ME(Dec t-1); missing XRD -> 0.
Also kept for reference (not traded): bm (plain book-to-market, same book equity, no intangibles).

Robustness signal (added 10 Nov 2026, AFTER the q5 result was known; defined here before its first run;
used by 35_cop_cashflow.py and by strategy S-07, 24_s07_cop_cashflow.py; never by S-03 itself):
  cop_cf  Cash-based operating profitability from the CASH-FLOW STATEMENT instead of balance-sheet changes:
          (OANCF + XRD + XINT) / AT. OANCF already contains every working-capital change (including the
          prepaid expenses, deferred revenue and accrued expenses that cop leaves out); R&D and interest are
          added back so that, like cop, it is measured before R&D and before financing. Unlike cop it is AFTER
          cash taxes (taxes paid, TXPD, is not in our file). Missing XRD or XINT count as 0, as in cop.
          OANCF exists only from fiscal year 1988 (SFAS 95, statement of cash flows), so cop_cf is missing
          before that: the first June it can be used is June 1989.

Signal added for S-04 (fixed on 5 Nov 2026, before any S-04 result was seen):
  eff     Intangible efficiency: how many dollars of extra cash operating profit a firm produced for each
          dollar it spent on intangibles over the three previous years.
          eff_t = (COP$_t - COP$_t-3) / (INV_t-3 + INV_t-2 + INV_t-1)
          COP$ = cash operating profit in dollars (numerator of cop above);
          INV  = intangible investment = XRD + GAMMA_SGA x (XSGA - XRD), as in the capital stocks.
          Needs four consecutive fiscal years of the same firm (gvkey; until 7 Nov 2026: the same PERMNO,
          see SHARE CLASSES below), and intangible investment over the three years of at least
          MIN_INV_SHARE x total assets (otherwise the ratio divides by almost nothing).
          Closest published ideas: Cohen, Diether & Malloy (2013, R&D -> sales growth) and Hirshleifer,
          Hsu & Li (2013, patents per R&D); here all intangible spending and cash profits are used.

Filters: INDFMT = INDL, DATAFMT = STD, POPSRC = D, CONSOL = C; a PERMNO is required. If a firm has two
fiscal years ending in the same calendar year (change of fiscal year end), the later one is kept.

SHARE CLASSES (correction of 7 Nov 2026). A firm (gvkey) with two listed share classes (Alphabet, Brown-Forman,
Hubbell, Moog, ...: 266 firms) has ONE set of accounts but TWO PERMNOs in the linked file. Everything computed
from the accounts (capital stocks, one-year changes, eff) is now computed once per firm and fiscal year, then
given to each of its PERMNOs; bm_int, bm and rd_me divide by the market cap of the WHOLE firm in December (sum
over the common share classes of its CRSP PERMCO, the Fama-French convention). Before the correction the
perpetual inventory added the same year's R&D and SG&A once per share class, and the ratios divided firm-level
book equity and R&D by the market cap of one class only, which made e.g. Alphabet look about 2.5 times cheaper.

Also written: n_years = number of fiscal years of the firm in the file up to this one (1 = first year), for the
Compustat back-filling check of 30_robustness.py (Fama-French require 2 years).

Missing R&D (XRD) is set to 0 in rd_me, kc and cop (common practice; it departs from "missing is not zero",
so the report must disclose it). About half of the firms report no R&D, so rd_me has a large tie at 0.
"""
from __future__ import annotations

import sys
import time

import duckdb
import numpy as np
import pandas as pd

import utils_paths as up

DELTA_RD, DELTA_OC = 0.15, 0.20     # depreciation of knowledge and organization capital
GAMMA_SGA = 0.30                    # share of (SG&A - R&D) treated as investment in organization capital
G_INIT = 0.10                       # growth rate used to initialize the capital stocks
MIN_INV_SHARE = 0.01                # eff needs 3-year intangible investment >= 1% of total assets
NUM = ["at", "lt", "seq", "ceq", "pstk", "pstkrv", "pstkl", "txditc", "gdwl", "xrd", "xsga",
       "revt", "cogs", "rect", "invt", "ap", "oancf", "xint"]


def perpetual_inventory(firm: np.ndarray, year: np.ndarray, flow: np.ndarray, delta: float) -> np.ndarray:
    """Capital stock K_t = (1 - delta)^gap K_prev + flow_t, firm by firm (rows sorted by firm, year)."""
    k = np.empty(len(flow))
    for i in range(len(flow)):
        if i == 0 or firm[i] != firm[i - 1]:
            k[i] = flow[i] / (G_INIT + delta)
        else:
            gap = max(int(year[i] - year[i - 1]), 1)
            k[i] = (1 - delta) ** gap * k[i - 1] + flow[i]
    return k


def main() -> None:
    up.start_log(__file__)
    up.need(up.RAW_COMPUSTAT, up.CRSP_PANEL)
    t0 = time.time()
    src, OUT = up.RAW_COMPUSTAT, up.SIGNALS_COMPUSTAT
    shown = lambda p: up.shown(p) if hasattr(up, "shown") else str(p)   # works if data/ is outside the project
    print(f"[input  {shown(src)}]\n[input  {shown(up.CRSP_PANEL)}]\n[output {shown(OUT)}]\n")
    print(f"constants: DELTA_RD={DELTA_RD}, DELTA_OC={DELTA_OC}, GAMMA_SGA={GAMMA_SGA}, G_INIT={G_INIT}, "
          f"MIN_INV_SHARE={MIN_INV_SHARE}\n")

    con = duckdb.connect()
    # Company names can contain commas inside quotes (e.g. "OCE NV, Venlo"): set the quote character.
    reader = (f"read_csv({up.sql_path(src)}, header = true, all_varchar = true, "
              f"nullstr = ['', 'N/A', 'NA'], delim = ',', quote = '\"', escape = '\"')")

    # ---- check the columns of the file BEFORE using them (clear message instead of a DuckDB error) -------
    header = {r[0].lower() for r in con.sql(f"DESCRIBE SELECT * FROM {reader}").fetchall()}
    if "lpermno" not in header:
        sys.exit("STOP: the Compustat file has no LPERMNO column, so it is not linked to CRSP.\n"
                 "  -> download it from WRDS > CRSP > CRSP/Compustat Merged > Fundamentals Annual\n"
                 "     (link types LU and LC, primary links P and C), not from Compustat > North America.")
    missing = [x for x in ["gvkey", "datadate", "fyear"] + NUM if x not in header]
    if missing:
        sys.exit(f"STOP: the Compustat file lacks these columns: {', '.join(missing)}.\n"
                 f"  -> add them to the WRDS query and download the file again.\n"
                 f"  columns found: {', '.join(sorted(header))}")
    # the four standard screens: applied if the column is in the file (if not, WRDS applied them already)
    screens = {"indfmt": "INDL", "datafmt": "STD", "popsrc": "D", "consol": "C"}
    where = " AND ".join(f"coalesce({k}, '{v}') = '{v}'" for k, v in screens.items() if k in header) or "true"
    absent = [k for k in screens if k not in header]

    raw_n = con.sql(f"SELECT count(*) FROM {reader}").fetchall()[0][0]
    num = ", ".join(f'TRY_CAST("{c}" AS DOUBLE) AS {c}' for c in NUM)
    # WRDS can export dates as 2019-12-31, 20191231, 12/31/2019, 31DEC2019 or with a time: all accepted
    date_formats = "['%Y-%m-%d', '%Y%m%d', '%m/%d/%Y', '%d/%m/%Y', '%d%b%Y', '%Y-%m-%d %H:%M:%S']"
    c = con.sql(f"""
        SELECT GVKEY AS gvkey, TRY_CAST(TRY_CAST(LPERMNO AS DOUBLE) AS INTEGER) AS PERMNO,
               CAST(try_strptime(trim(datadate), {date_formats}) AS DATE) AS datadate,
               trim(datadate) AS datadate_text,
               TRY_CAST(TRY_CAST(fyear AS DOUBLE) AS INTEGER) AS fyear, {num}
        FROM {reader}
        WHERE {where}
    """).df()
    print(f"Compustat rows: {raw_n:,} raw, {len(c):,} after the INDL/STD/D/C screens"
          + (f" (columns {', '.join(absent)} not in the file: screens assumed done by WRDS)" if absent else ""))
    bad_dates = c.datadate.isna() & c.datadate_text.notna()
    if bad_dates.mean() > 0.01:
        sys.exit(f"STOP: {bad_dates.sum():,} datadate values could not be read, e.g. "
                 f"{c.datadate_text[bad_dates].head(3).tolist()}. Send this line to the team.")
    print(f"rows without a PERMNO (no CRSP link that year): {c.PERMNO.isna().mean():.0%} -> dropped")
    c = c.drop(columns="datadate_text").dropna(subset=["PERMNO", "datadate"])
    c["cal_year"] = pd.to_datetime(c.datadate).dt.year
    # one row per PERMNO and calendar year of the fiscal year end (keep the latest fiscal year end)
    c = c.sort_values(["PERMNO", "cal_year", "datadate"]).drop_duplicates(["PERMNO", "cal_year"], keep="last")
    print(f"rows with a PERMNO, one per PERMNO-year: {len(c):,} ({c.PERMNO.nunique():,} PERMNOs, "
          f"fiscal years ending {c.cal_year.min()}-{c.cal_year.max()})")

    # ---- one accounting row per FIRM (gvkey) and year (see SHARE CLASSES at the top) -------------------------
    links = c[["PERMNO", "gvkey", "cal_year"]].copy()           # which PERMNOs carry the firm's accounts
    dual = links.duplicated(["gvkey", "cal_year"], keep=False)
    print(f"firm-years with more than one PERMNO (share classes): "
          f"{links[dual].drop_duplicates(['gvkey', 'cal_year']).shape[0]:,} ({links[dual].gvkey.nunique():,} firms)"
          f" -> accounts computed once per firm, given to each PERMNO")
    c = (c.sort_values(["gvkey", "cal_year", "datadate", "PERMNO"])
          .drop_duplicates(["gvkey", "cal_year"], keep="last").drop(columns="PERMNO").reset_index(drop=True))
    c["n_years"] = c.groupby("gvkey").cumcount() + 1             # years of the firm in the file so far

    # ---- book equity (Fama-French) ------------------------------------------------------------------------
    se = c.seq.fillna(c.ceq + c.pstk.fillna(0)).fillna(c["at"] - c["lt"])
    ps = c.pstkrv.fillna(c.pstkl).fillna(c.pstk).fillna(0)
    c["be"] = se + c.txditc.fillna(0) - ps

    # ---- capital stocks (firm = gvkey, ordered by fiscal year end) ---------------------------------------
    c = c.sort_values(["gvkey", "cal_year"]).reset_index(drop=True)
    xrd = c.xrd.fillna(0).clip(lower=0).to_numpy()
    sga_inv = (GAMMA_SGA * (c.xsga.fillna(0) - c.xrd.fillna(0))).clip(lower=0).to_numpy()
    firm, yr = c.gvkey.to_numpy(), c.cal_year.to_numpy()
    c["kc"] = perpetual_inventory(firm, yr, xrd, DELTA_RD)
    c["oc"] = perpetual_inventory(firm, yr, sga_inv, DELTA_OC)
    c["be_int"] = c.be - c.gdwl.fillna(0) + c.kc + c.oc

    # ---- cash-based operating profitability (simplified) -------------------------------------------------
    prev = c.groupby("gvkey")[["rect", "invt", "ap", "cal_year"]].shift(1)
    consecutive = (c.cal_year - prev.cal_year) == 1
    d = lambda col: (c[col] - prev[col]).where(consecutive)
    op = c.revt - c.cogs - (c.xsga - c.xrd.fillna(0))
    cop_usd = (op - d("rect").fillna(0) - d("invt").fillna(0) + d("ap").fillna(0)).where(consecutive)
    c["cop"] = cop_usd / c["at"]
    c.loc[~consecutive | (c["at"] <= 0), "cop"] = np.nan   # changes need the previous year
    # robustness only (see cop_cf at the top): the same idea from the cash-flow statement
    c["cop_cf"] = ((c.oancf + c.xrd.fillna(0) + c.xint.fillna(0)) / c["at"]).where(c["at"] > 0)

    # ---- S-04: intangible efficiency (change in cash profit per dollar of past intangible investment) ------
    c["intan_inv"] = xrd + sga_inv                       # same intangible investment as the capital stocks
    c["cop_usd"] = cop_usd
    g = c.groupby("gvkey")                               # c is sorted by gvkey and year, one row per firm-year
    lag3_year = g.cal_year.shift(3)
    inv_3y = g.intan_inv.shift(1) + g.intan_inv.shift(2) + g.intan_inv.shift(3)   # years t-1, t-2, t-3
    ok = ((c.cal_year - lag3_year) == 3) & (c["at"] > 0) & (inv_3y >= MIN_INV_SHARE * c["at"])
    c["eff"] = ((c.cop_usd - g.cop_usd.shift(3)) / inv_3y).where(ok)

    # ---- give the firm's accounts to each of its PERMNOs -----------------------------------------------------
    n_firm_years = len(c)
    c = links.merge(c, on=["gvkey", "cal_year"], how="left", validate="many_to_one")
    if c.duplicated(["PERMNO", "cal_year"]).any() or c["at"].isna().all():
        sys.exit("STOP: the firm-to-PERMNO step produced duplicates or lost the accounts; nothing written.")
    print(f"firm-years: {n_firm_years:,}; PERMNO-years after giving each PERMNO its firm's accounts: {len(c):,}")

    # ---- December market cap of the FIRM, fiscal-year-end calendar year (CRSP, $ thousands -> $ millions) ----
    # Sum over the common share classes of the CRSP firm (PERMCO); a PERMNO without a PERMCO keeps its own cap.
    me = con.sql(f"""SELECT PERMNO, PERMCO, YYYYMM // 100 AS cal_year, me / 1000.0 AS me_permno, common
                    FROM read_parquet({up.sql_path(up.CRSP_PANEL)})
                    WHERE YYYYMM % 100 = 12 AND me > 0""").df()
    me["me_common"] = me.me_permno.where(me.common.fillna(False).astype(bool))
    me["me_firm"] = me.groupby(["PERMCO", "cal_year"]).me_common.transform("sum").where(lambda x: x > 0)
    me["me_dec"] = me.me_firm.fillna(me.me_permno)
    print(f"December market caps: {(me.me_firm > me.me_permno * 1.0001).sum():,} PERMNO-years belong to a firm with "
          f"more than one common share class (firm cap used)")
    c = c.merge(me[["PERMNO", "cal_year", "me_dec"]], on=["PERMNO", "cal_year"], how="left")
    c["bm_int"] = np.where(c.be_int > 0, c.be_int / c.me_dec, np.nan)
    c["bm"] = np.where(c.be > 0, c.be / c.me_dec, np.nan)
    c["rd_me"] = c.xrd.fillna(0).clip(lower=0) / c.me_dec
    c["form_year"] = c.cal_year + 1          # used at the end of June of the next calendar year

    out = c[["PERMNO", "gvkey", "form_year", "datadate", "n_years", "me_dec", "be", "be_int", "kc", "oc",
             "bm", "bm_int", "cop", "rd_me", "intan_inv", "eff", "cop_cf"]].copy()
    out["PERMNO"] = out.PERMNO.astype(np.int64)
    out = out.replace([np.inf, -np.inf], np.nan)
    duckdb.from_df(out).write_parquet(str(OUT))

    print(f"\n[wrote {OUT.name}: {len(out):,} PERMNO-years in {time.time() - t0:.0f}s]")
    print("\nCoverage (share non-missing) and medians, by decade of formation year:")
    out["decade"] = (out.form_year // 10) * 10
    cov = out.groupby("decade")[["me_dec", "bm", "bm_int", "cop", "rd_me", "eff", "cop_cf"]].agg(lambda s: s.notna().mean())
    print(cov.round(2).to_string())
    med = out.groupby("decade")[["bm", "bm_int", "cop", "rd_me", "eff", "cop_cf"]].median()
    print("\nmedians:\n" + med.round(3).to_string())
    share = (out.kc + out.oc) / out.be_int.where(out.be_int > 0)
    print(f"\nmedian share of intangible capital in adjusted book equity: {share.median():.2f}")
    print("\nnext step: the strategies (20_s01_crsp_monthly.py, ...)")


if __name__ == "__main__":
    main()