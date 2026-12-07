"""
20_s01_crsp_monthly.py: STRATEGY S-01. Monthly long/short on a composite of the 18 CRSP signals.

Run (from the project folder):   python code/20_s01_crsp_monthly.py

  Reads   data/processed/06_signals_crsp.parquet, 02_crsp_panel.parquet, 03_factors.parquet,
          05_spreads_monthly.parquet
  Writes  output/tables/s01_returns.csv, s01_alphas.csv, s01_slopes.csv
          data/processed/20_s01_crsp_monthly_forecasts.parquet
  Log     output/logs/20_s01_crsp_monthly.txt

Idea: every month, combine the 18 market signals of 06_signals_crsp.py into one forecast of next month's
return, with weights learned in real time from past Fama-MacBeth regressions (Lewellen 2015). Buy the
top 10% of forecasts, short the bottom 10%, with a buy/hold band to limit trading.
All the work is done by utils_crsp_composite.py; this file only sets the options of S-01.
"""
from utils_crsp_composite import run

if __name__ == "__main__":
    run(__file__, spec="S-01", prefix="s01",
        drop=[],              # all 18 signals
        smooth=1,             # trade on this month's forecast
        exit_share=0.20,      # stay in a leg until the forecast leaves the top/bottom 20%
        min_size=0.0)         # every stock can be held
