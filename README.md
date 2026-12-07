# AI Project

Long-short U.S. equity strategies built from CRSP and Compustat, evaluated net of trading costs against
seven factor models (CAPM to q5).

This repository holds **the code only**. The data (WRDS licence, about 9 GB) and the results (tables,
figures, logs) stay on each person's computer. Each teammate downloads the data once (section 3), and
running the code rebuilds every result (section 5).

---

## 1. Project structure

```
<project folder>/                  the folder you cloned (any name works)
├── README.md                      this file
├── .gitignore                     keeps data, results and personal files out of GitHub
│
├── code/                          ── in GitHub ──
│   ├── 00_run_all.py              runs every step in order
│   ├── 01_ … 07_                  data steps: CRSP, panel, factors, check vs French, spreads, signals
│   ├── 20_ … 24_                  strategies S-01, S-02, S-03 (headline), S-04, S-07
│   ├── 30_ … 37_                  results for the report: robustness, figures, tables, risk, audits
│   ├── utils_*.py                 shared tools: paths, evaluation, costs, strategy engines, risk
│   ├── README.md                  what each script reads, writes and does
│   └── requirements.txt           Python packages
│
├── data/                          ── NOT in GitHub: create it yourself (section 3) ──
│   ├── raw/                       downloaded files, never modified
│   │   ├── crsp/                  CRSP_MonthlyDataStock.csv             (~2.3 GB)
│   │   ├── compustat/             compustat_annual_1968-2025.csv        (~125 MB)
│   │   ├── spreads/               crsp_daily_bidask_1968_2025.csv       (~5.6 GB)
│   │   ├── factors/               F-F_Research_Data_Factors.csv
│   │   │                          F-F_Research_Data_5_Factors_2x3.csv
│   │   │                          F-F_Momentum_Factor.csv
│   │   │                          q5_factors_monthly_2025.csv
│   │   └── validation/            filled automatically by step 04
│   └── processed/                 written by the scripts (01_….parquet to 07_….parquet)
│
└── output/                        ── NOT in GitHub: written by the scripts ──
    ├── tables/                    CSV results, latex/ (tables for \input{}), report/
    ├── figures/                   PNG and PDF figures
    └── logs/                      one log per script
```

`data/processed/` and `output/` are created by the scripts; only `data/raw/` has to be set up by hand.
Folders such as `paper/` or `Claude outputs/` may exist on some computers: they are not in the
repository and the code does not use them.

---

## 2. Install

Python 3.10 or newer.

```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r code/requirements.txt      # duckdb, numpy, pandas, matplotlib
```

---

## 3. Create the data folders and add the raw files

From the project folder (or create the folders by hand):

```bash
mkdir -p data/raw/crsp data/raw/compustat data/raw/spreads data/raw/factors data/raw/validation
```

Then put each file below in its folder. File names matter: the scripts look for the names given here
(other accepted names are listed in `code/utils_paths.py`).

### CRSP monthly stock file (WRDS) → `data/raw/crsp/CRSP_MonthlyDataStock.csv`

- CRSP monthly stock file in the **new CIZ format** (columns like `MthRet`, `MthCap`, `ShareType`),
  January 1968 to December 2025, all stocks, CSV with a header row.
- Columns used (the file can have more):
  `PERMNO, PERMCO, YYYYMM, PrimaryExch, ConditionalType, TradingStatusFlg, USIncFlg, IssuerType,
  SecurityType, SecuritySubType, ShareType, MthRet, MthRetx, MthRetFlg, MthDelFlg, MthPrc, MthPrcFlg,
  MthCap, MthPrevCap, ShrOut, MthVol, DelActionType, DelReasonType, DelPaymentType, SICCD, NAICS,
  DisType, DisDivAmt, DisFacShr, vwretd`
- Also accepted under the name `crsp_monthly_1968-2025.csv`.

### Compustat annual (WRDS) → `data/raw/compustat/compustat_annual_1968-2025.csv`

- WRDS › CRSP › **CRSP/Compustat Merged** › Fundamentals Annual (not Compustat › North America: the file
  needs the `LPERMNO` column to link to CRSP). Link types LU and LC, primary links P and C.
  Fiscal years 1968 to 2025.
- Columns used:
  `gvkey, lpermno, datadate, fyear, at, lt, seq, ceq, pstk, pstkrv, pstkl, txditc, gdwl, xrd, xsga,
  revt, cogs, rect, invt, ap, oancf, xint`
- Standard screens: `indfmt = INDL, datafmt = STD, popsrc = D, consol = C`. If these columns are in the
  file, step 07 applies the screens itself.
- Step 07 stops with a clear message if a column is missing.

### CRSP daily bid and ask (WRDS) → `data/raw/spreads/crsp_daily_bidask_1968_2025.csv`

- CRSP daily stock file (CIZ), 1968 to 2025, all stocks. Columns used: `PERMNO, YYYYMMDD, DlyBid, DlyAsk`
  (others are ignored). About 97 million rows.
- Also accepted: the same name without `.csv`, with `.csv.gz`, or `spreads_wrds.csv`.

### Factors (free downloads) → `data/raw/factors/`

- **Ken French data library**, U.S. research factors, monthly: download the CSV versions of
  *Fama/French 3 Factors*, *Fama/French 5 Factors (2x3)* and *Momentum Factor (Mom)*, unzip them and keep
  the original names (`F-F_Research_Data_Factors.csv`, `F-F_Research_Data_5_Factors_2x3.csv`,
  `F-F_Momentum_Factor.csv`). Step 03 stops if a file is not the U.S. version.
- **global-q.org**: monthly q5 factors, 2025 vintage → `q5_factors_monthly_2025.csv`.
- **Vintage matters.** The team's Ken French files were built from the **202608 CRSP database** (this is
  stated on the first line of each file). Newer downloads give slightly different numbers. To reproduce
  the report exactly, ask a teammate for the same factor files.

### Validation files → `data/raw/validation/`

Nothing to do: step 04 downloads two Ken French portfolio files the first time it runs (internet needed).

---

## 4. Check the setup

```bash
python code/utils_paths.py
```

It prints `OK` or `MISSING` for each raw file. Fix every `MISSING` before running.

**Data stored somewhere else** (an external drive, for example)? Create `code/paths_local.py` with one line:

```python
DATA = "/path/to/your/data"
```

This file is personal: `.gitignore` keeps it out of GitHub.

---

## 5. Run

```bash
python code/00_run_all.py              # the whole project, in order
python code/00_run_all.py --list       # the scripts, and what is already done
python code/00_run_all.py 22 30-39     # only some scripts (by number)
```

The first run takes a while because it builds `data/processed/` from the large raw files. After that,
the data steps are skipped as long as their output exists and is newer than the script. Strategies and
results always run. Everything is written to `output/`; each script's printout is saved in `output/logs/`.

`code/README.md` lists every script with what it reads, writes and does.

---

## 6. Rules

- Never edit anything in `data/raw/`. `data/processed/` and `output/` can be deleted and rebuilt at any time.
- Never commit data or results. `.gitignore` blocks them; check `git status` before each commit.
  CRSP and Compustat data are licensed by WRDS and must not be published.
- Every number in the report comes from a script in `code/`.
