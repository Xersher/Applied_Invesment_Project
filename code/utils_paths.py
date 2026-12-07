"""
utils_paths.py: the project's toolbox. Every folder and file name is written HERE, once.

Every numbered script imports it, so no script ever types a path. If a file is renamed, only this file
changes. It finds the project folder by itself (the folder that contains code/), so it works on every
teammate's computer as long as the layout is the same:

    AI_Project/
    ├── code/                 the scripts (01_..., 02_...) and the utils_ files
    ├── data/raw/             downloaded files, NEVER modified
    │   ├── crsp/             CRSP_MonthlyDataStock.csv
    │   ├── compustat/        compustat_annual_1968-2025.csv
    │   ├── factors/          ff3_factors.csv, ff5_factors.csv, ff_momentum.csv, q5_factors_2025.csv
    │   │                     (or the names Ken French / global-q gave them, see RAW FILES below)
    │   ├── spreads/          crsp_daily_bidask_1968_2025(.csv)
    │   └── validation/       2 Ken French portfolio files, only for the check of step 04
    ├── data/processed/       files created by the scripts; the number = the script that wrote it
    └── output/               tables/, figures/, logs/ (every script saves a copy of its printout)

Teammates do not have to rename their downloads: for each raw file, the first name in its list that
exists is used (the names other teammates use are listed too).

Data folder somewhere else? Create code/paths_local.py (personal, keep it out of git) with one line:
    DATA = "/path/to/your/data"

Check your setup:   python code/utils_paths.py     (shows, for each file, the one it found)
"""
from __future__ import annotations

import atexit
import sys
from pathlib import Path

# ---- folders ------------------------------------------------------------------------------------------
CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
DATA = ROOT / "data"
try:                                   # optional personal override (see the top of this file)
    from paths_local import DATA as _LOCAL_DATA
    DATA = Path(_LOCAL_DATA).expanduser().resolve()
except ImportError:
    pass
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
TMP = PROCESSED / "duckdb_tmp"        # scratch space DuckDB uses for very large queries
OUTPUT = ROOT / "output"
TABLES = OUTPUT / "tables"
FIGURES = OUTPUT / "figures"
LOGS = OUTPUT / "logs"


def first_existing(folder: Path, *names: str) -> Path:
    """The first of `names` that exists in `folder`. If none exists, the first name (so that a
    MISSING message tells which file to put there)."""
    for n in names:
        if (folder / n).exists():
            return folder / n
    return folder / names[0]


# ---- raw files (downloaded, never modified) ----------------------------------------------------------
# WRDS, CRSP monthly stock file (CIZ)
RAW_CRSP = first_existing(RAW / "crsp", "CRSP_MonthlyDataStock.csv", "crsp_monthly_1968-2025.csv")
# WRDS, Compustat annual
RAW_COMPUSTAT = first_existing(RAW / "compustat", "compustat_annual_1968-2025.csv")
# WRDS, CRSP daily bid and ask (DuckDB reads it as CSV with or without the .csv extension)
RAW_SPREADS = first_existing(RAW / "spreads", "crsp_daily_bidask_1968_2025.csv", "crsp_daily_bidask_1968_2025",
                             "crsp_daily_bidask_1968_2025.csv.gz", "spreads_wrds.csv")
# Ken French (U.S. files) and global-q.org: short names, then the names of the original downloads
RAW_FF3 = first_existing(RAW / "factors", "ff3_factors.csv", "F-F_Research_Data_Factors.csv")    # Mkt-RF, SMB, HML, RF
RAW_FF5 = first_existing(RAW / "factors", "ff5_factors.csv", "F-F_Research_Data_5_Factors_2x3.csv")  # + RMW, CMA
RAW_MOM = first_existing(RAW / "factors", "ff_momentum.csv", "F-F_Momentum_Factor.csv")           # Mom (UMD)
RAW_Q5 = first_existing(RAW / "factors", "q5_factors_2025.csv", "q5_factors_monthly_2025.csv")    # q and q5 factors
# only for the check of step 04 (downloaded automatically by 04_check_vs_french.py if missing)
RAW_FRENCH_SIZE = RAW / "validation" / "french_size_deciles.csv"     # Ken French: Portfolios_Formed_on_ME
RAW_FRENCH_MOM = RAW / "validation" / "french_momentum_deciles.csv"  # Ken French: 10_Portfolios_Prior_12_2

# ---- processed files (number = script that creates it) ----------------------------------------------
CRSP_MONTHLY = PROCESSED / "01_crsp_monthly.parquet"         # 01_load_crsp.py
CRSP_PANEL = PROCESSED / "02_crsp_panel.parquet"             # 02_build_panel.py
FACTORS = PROCESSED / "03_factors.parquet"                   # 03_load_factors.py
SPREADS = PROCESSED / "05_spreads_monthly.parquet"           # 05_load_spreads.py
SIGNALS_CRSP = PROCESSED / "06_signals_crsp.parquet"         # 06_signals_crsp.py
SIGNALS_COMPUSTAT = PROCESSED / "07_signals_compustat.parquet"  # 07_signals_compustat.py


def shown(p: Path) -> str:
    """A path for printing: relative to the project folder when it is inside it, full path otherwise."""
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def need(*files: Path) -> None:
    """Stop with a clear message if an input file is missing (instead of a long DuckDB error)."""
    for f in files:
        if not f.exists():
            maker = {CRSP_MONTHLY: "01_load_crsp.py", CRSP_PANEL: "02_build_panel.py",
                     FACTORS: "03_load_factors.py", SPREADS: "05_load_spreads.py",
                     SIGNALS_CRSP: "06_signals_crsp.py", SIGNALS_COMPUSTAT: "07_signals_compustat.py"}.get(f)
            hint = (f"run code/{maker} first" if maker else
                    "check the file name and folder in data/raw/ (python code/utils_paths.py shows what is found)")
            sys.exit(f"MISSING: {f}\n  -> {hint}")


def sql_path(p: Path | str) -> str:
    """A path written as a DuckDB text value (works with spaces and apostrophes in folder names)."""
    return "'" + str(p).replace("'", "''") + "'"


def ensure_dirs() -> None:
    """Create the output folders if they do not exist yet (never touches data/raw)."""
    for d in (PROCESSED, TMP, OUTPUT, TABLES, FIGURES, LOGS):
        d.mkdir(parents=True, exist_ok=True)


class _Tee:
    """Writes everything twice: on the screen and in the log file."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            if not getattr(st, "closed", False):
                st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            if not getattr(st, "closed", False):
                st.flush()


def start_log(script_file: str, suffix: str = "") -> Path:
    """From now on, also save everything the script prints to output/logs/<script name><suffix>.txt.
    Call it with __file__: start_log(__file__) in 01_load_crsp.py writes output/logs/01_load_crsp.txt."""
    ensure_dirs()
    path = LOGS / f"{Path(script_file).stem}{suffix}.txt"
    fh = open(path, "w", encoding="utf-8")
    original = sys.stdout
    sys.stdout = _Tee(original, fh)

    def _close() -> None:  # restore the screen output first, then close the log file
        sys.stdout.flush()
        sys.stdout = original
        fh.close()

    atexit.register(_close)
    return path


if __name__ == "__main__":
    print(f"project folder: {ROOT}")
    print(f"data folder:    {DATA}{'   (from code/paths_local.py)' if DATA != ROOT / 'data' else ''}\n")
    print("raw files (must exist):")
    for p in (RAW_CRSP, RAW_COMPUSTAT, RAW_SPREADS, RAW_FF3, RAW_FF5, RAW_MOM, RAW_Q5):
        print(f"  {'OK     ' if p.exists() else 'MISSING'} {shown(p)}")
    print("\nprocessed files (created by the scripts):")
    for p in (CRSP_MONTHLY, CRSP_PANEL, FACTORS, SPREADS, SIGNALS_CRSP, SIGNALS_COMPUSTAT):
        print(f"  {'OK     ' if p.exists() else 'not yet'} {shown(p)}")