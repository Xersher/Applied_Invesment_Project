"""
03_load_factors.py: STEP 3. Puts the factors of the seven benchmark models in one monthly file.

Run (from the project folder):   python code/03_load_factors.py

  Reads   data/raw/factors/ff3_factors.csv      Ken French: Mkt-RF, SMB, HML, RF
          data/raw/factors/ff5_factors.csv      Ken French: Mkt-RF, SMB, HML, RMW, CMA, RF
          data/raw/factors/ff_momentum.csv      Ken French: Mom (winners minus losers)
          data/raw/factors/q5_factors_2025.csv  Hou, Mo, Xue & Zhang (global-q.org): q and q5 factors
  Writes  data/processed/03_factors.parquet     (+ 03_factors.csv, same content, to open in Excel)
  Log     output/logs/03_load_factors.txt

Why: the alpha of a strategy is the intercept of a regression of its returns on these factors
(utils_evaluate.py). The seven models and the factors they use:
    CAPM      mktrf
    FF3       mktrf, smb, hml                       (FF3 file)
    FF3+Mom   mktrf, smb, hml, umd
    FF5       mktrf5, smb5, hml5, rmw, cma          (FF5 file)
    FF6       FF5 + umd                             <- headline model of the project
    q         q_mkt, q_me, q_ia, q_roe
    q5        q + q_eg (expected growth)

What it does: reads each file, keeps the monthly table (the French files also contain annual
tables below it), converts percent to decimals (2.89 -> 0.0289), aligns everything by month (YYYYMM),
and prints a few consistency checks. The vintage (which CRSP database the files were built from)
is printed in the log: the report must state it, because the factor files are revised every year.
"""
from __future__ import annotations

import re

import duckdb
import pandas as pd

import utils_paths as up


def read_french(path) -> tuple[pd.DataFrame, str]:
    """First table of a Ken French CSV = the monthly series. Percent -> decimal; -99.99 = missing.
    Returns the table and the file's first line (it states the CRSP vintage)."""
    text = path.read_bytes().decode("latin-1")
    first_line = text.lstrip().splitlines()[0].strip()
    if "CRSP" not in first_line:   # U.S. factors are built from CRSP; international ones are not
        raise SystemExit(f"{path.name}: first line is '{first_line}'.\n"
                         "This is not a U.S. file: download the U.S. version from the Ken French library.")
    header, rows = None, []
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if header is None:                         # the table starts at the line ",Mkt-RF,SMB,..."
            if line.strip().startswith(",") and len(cells) >= 2:
                header = ["YYYYMM"] + cells[1:]
            continue
        if re.fullmatch(r"\d{6}", cells[0] or ""):  # a monthly row: 6 digits, e.g. 192607
            rows.append(cells[: len(header)])
        elif rows:                                  # first non-monthly line after the table: stop
            break
    df = pd.DataFrame(rows, columns=header).set_index("YYYYMM")
    df.index = df.index.astype(int)
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.mask(df <= -99.99) / 100, first_line


def read_q5(path) -> pd.DataFrame:
    """q5 file: columns year, month, R_F, R_MKT, R_ME, R_IA, R_ROE, R_EG (in percent)."""
    q = pd.read_csv(path)
    q.columns = [c.strip().lower() for c in q.columns]
    names = {"r_mkt": "q_mkt", "r_me": "q_me", "r_ia": "q_ia", "r_roe": "q_roe", "r_eg": "q_eg"}
    missing = [c for c in names if c not in q.columns]
    if missing:
        raise SystemExit(f"{path.name}: unexpected columns {list(q.columns)}; missing {missing}")
    q.index = (q["year"] * 100 + q["month"]).astype(int)
    return q[list(names)].rename(columns=names) / 100


def main() -> None:
    up.start_log(__file__)
    up.need(up.RAW_FF3, up.RAW_FF5, up.RAW_MOM, up.RAW_Q5)
    out = up.FACTORS
    print(f"[output {out.relative_to(up.ROOT)}]\n")

    ff3, v3 = read_french(up.RAW_FF3)
    ff5, v5 = read_french(up.RAW_FF5)
    mom, vm = read_french(up.RAW_MOM)
    q5 = read_q5(up.RAW_Q5)
    print("Vintage (first line of each Ken French file; cite it in the report):")
    for p, v in [(up.RAW_FF3, v3), (up.RAW_FF5, v5), (up.RAW_MOM, vm)]:
        print(f"  {p.name:18s} {v}")
    print(f"  {up.RAW_Q5.name:18s} q5 factors, 2025 vintage (global-q.org)\n")

    ff3 = ff3.rename(columns={"Mkt-RF": "mktrf", "SMB": "smb", "HML": "hml", "RF": "rf"})
    ff5 = ff5.rename(columns={"Mkt-RF": "mktrf5", "SMB": "smb5", "HML": "hml5", "RMW": "rmw",
                              "CMA": "cma", "RF": "rf5"})
    mom = mom.rename(columns={mom.columns[0]: "umd"})
    f = ff3.join([ff5, mom, q5], how="outer").sort_index()
    f.index.name = "YYYYMM"

    # Each model uses the factors of its own file (FF3 file for CAPM / FF3 / FF3+Mom, FF5 file for
    # FF5 / FF6), so small differences between the two files are harmless; they are only reported.
    both = f.dropna(subset=["mktrf", "mktrf5"])
    print("Consistency of the FF3 and FF5 files:")
    for a, b, label in [("mktrf", "mktrf5", "Mkt-RF"), ("hml", "hml5", "HML"), ("rf", "rf5", "RF")]:
        d = (both[a] - both[b]).abs()
        print(f"  {label:6s}: {int((d > 1e-9).sum())} of {len(d)} months differ, "
              f"max difference {100 * d.max():.2f} percentage points")
    c = f[["mktrf", "q_mkt"]].dropna()
    print(f"  Market factor, French vs q5 file: correlation {c.mktrf.corr(c.q_mkt):.4f}")
    f = f.drop(columns="rf5")

    duckdb.from_df(f.reset_index()).write_parquet(str(out))
    f.reset_index().to_csv(out.with_suffix(".csv"), index=False)

    print("\nFirst and last month, and average per month (%), by factor:")
    span = pd.DataFrame({c: [f[c].first_valid_index(), f[c].last_valid_index(), round(100 * f[c].mean(), 3)]
                         for c in f.columns}, index=["first", "last", "mean_%"]).T
    span[["first", "last"]] = span[["first", "last"]].astype(int)
    print(span.to_string())
    print(f"\n[wrote {out.name} and {out.with_suffix('.csv').name}]")
    print("next step: python code/04_check_vs_french.py (optional) or python code/05_load_spreads.py")


if __name__ == "__main__":
    main()
