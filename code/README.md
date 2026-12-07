# code/ — how the project runs

Run everything from the project folder (`AI_Project/`):

```bash
python code/00_run_all.py            # the whole project, in order (or the run button on 00_run_all.py)
python code/00_run_all.py --list     # the scripts, in order, and what is already done
python code/00_run_all.py 22 30-39   # only some scripts (by number)
```

Each script writes its printout to `output/logs/<script name>.txt`.

## The scripts, in the order they run

| # | Script | Reads | Writes | What it does |
|---|---|---|---|---|
| **Data and signals** (run once; skipped by 00 when their output exists and is newer than the script) |||||
| 01 | `01_load_crsp.py` | `data/raw/crsp/` | `01_crsp_monthly.parquet` | CRSP CSV → compact file + quality report |
| 02 | `02_build_panel.py` | 01 | `02_crsp_panel.parquet` | clean monthly panel: one row per stock-month, universe decided at t−1, Shumway delisting returns |
| 03 | `03_load_factors.py` | `data/raw/factors/` | `03_factors.parquet` | factors of the 7 models (CAPM … q5) |
| 04 | `04_check_vs_french.py` | 02, French files | log only | our market, size and momentum portfolios vs Ken French's |
| 05 | `05_load_spreads.py` | `data/raw/spreads/` | `05_spreads_monthly.parquet` | daily bid/ask → monthly quoted spread |
| 06 | `06_signals_crsp.py` | 02, 03 | `06_signals_crsp.parquet` | 18 market signals (S-01, S-02) |
| 07 | `07_signals_compustat.py` | `data/raw/compustat/`, 02 | `07_signals_compustat.parquet` | accounting signals of S-03 and S-04 (one set of accounts per firm, firm-level market cap: see the share-class note in the script); also `cop_cf`, cash profitability from the cash-flow statement (1988+), for the robustness check of 35 |
| **Strategies** (one file per strategy; a new one is `23_s04_….py`) |||||
| 20 | `20_s01_crsp_monthly.py` | 02, 03, 05, 06 | `output/tables/s01_*` | S-01: monthly composite of 18 market signals |
| 21 | `21_s02_crsp_slow.py` | same | `output/tables/s02_*` | S-02: S-01 slowed down (lower turnover) |
| 22 | `22_s03_accounting.py` | 02, 03, 05, 07 | `output/tables/s03_*` | **S-03 (headline)**: annual composite of 3 accounting signals; also the q5 spanning tests (`s03_spanning.csv`) and the price impact, $10m per leg (`s03_price_impact.csv`) |
| 23 | `23_s04_intangible_efficiency.py` | as 22, + `s03_*` | `output/tables/s04_*` | S-04: S-03 + intangible efficiency, with its pre-registered decision rule |
| 24 | `24_s07_cop_cashflow.py` | as 22 (needs `cop_cf` from 07), + `s03_returns.csv` | `output/tables/s07_*` | S-07: S-03 with cash profitability from the cash-flow statement (`cop_cf`); July 1989 - Dec 2025 only (438 months); defined 10 Nov 2026 after the q5 result: disclosed extension, not a headline candidate |
| **Results for the report** |||||
| 30 | `30_robustness.py` | as 22 | `output/tables/s03_robustness.csv`, … | robustness of S-03: variants (incl. industry-neutral, 2-year Compustat screen), decades, publication, placebo (~1.5 min) |
| 31 | `31_figures.py` | tables of 20–30 | `output/figures/fig1-7*.png/.pdf` | the figures of the report |
| 32 | `32_tables_report.py` | tables of 20–30 | `output/tables/latex/tab1-8*.tex`, `tab10*.tex` | tables 1–8 and 10 of the report (tab8: q5 spanning; tab10: price impact), ready for `\input{}` |
| 33 | `33_risk.py` | `s03_returns.csv`, `s04_returns.csv`, 03 | `s03_risk.csv`, `latex/tab9_s03_risk.tex`, `fig8a-c` (long/short) and `fig9a-c` (long-only): growth of $1, monthly returns with the VaR, distribution with VaR and ES, one chart per file | Value-at-Risk and Expected Shortfall (95%, 99%, bootstrap intervals) |
| 34 | `34_rolling_q5.py` | `s03_returns.csv`, `s03_rolling_alpha.csv`, 03 | `s03_rolling_q5.csv`, `fig10_s03_rolling_q5`, `fig11_s03_tstat_rolling_q5` | 60-month rolling q5 alpha of S-03 (net) and its t-statistic, with the FF6 lines of figures 2 and 6 for reference |
| 35 | `35_cop_cashflow.py` | as 22 (needs `cop_cf` from 07) | `s03_cop_cf.csv` | robustness: S-03 with `cop` measured from the cash-flow statement, July 1989 - December 2025 (added 10 Nov 2026, after the q5 result: disclose) |
| 34 | `34_persistence.py` | as 22 | `s03_persistence.csv`, `latex/tab11_s03_persistence.tex` | how slowly the information fades: the composite and each signal with signals 0-4 years older (~1 min) |
| 36 | `36_audit_costs.py` | as 22 | `s03_cost_audit.csv` | check of the S-03 trading costs (added 11 Nov 2026, Prof. Goyal's units question): turnover and cost in every convention and the implied spread; independent month-by-month rebuild of the trades; hold-out test of the pre-1993 spread imputation (1993-97); empty size deciles; cost margin before t < 2.78. Changes no headline number |
| 37 | `37_fig_gross_alpha.py` | `s03_rolling_alpha.csv`, `s03_alphas.csv` | `fig12_s03_rolling_alpha_gross.png/.pdf` | 60-month rolling FF6 alpha of S-03 gross of costs (with ± 2 s.e.), net alpha overlaid; the gap is the trading cost (added 11 Nov 2026; style imported from 31) |

## Tools (imported by the scripts, never run on their own)

| File | What it holds |
|---|---|
| `utils_paths.py` | every folder and file name of the project; logs; `python code/utils_paths.py` checks the setup |
| `utils_evaluate.py` | alphas against the 7 models (OLS t, hurdle 2.78) |
| `utils_costs.py` | spreads (with imputation before 1993), trading costs and price impact (course formula), same for every strategy |
| `utils_crsp_composite.py` | the engine of S-01 and S-02 |
| `utils_accounting.py` | the engine of S-03 and S-04 (also used by 30) |
| `utils_risk.py` | VaR, ES, bootstrap intervals and the return figure (used by 33) |

## Rules

- Never edit anything in `data/raw/`. Everything in `data/processed/` and `output/` can be deleted and rebuilt.
- Every number in the report comes from a script in this folder.
- Changing a constant of a strategy creates a new specification: log it in §12 of `context_ai_project.md` first.
