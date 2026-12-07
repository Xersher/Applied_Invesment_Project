"""
21_s02_crsp_slow.py: STRATEGY S-02. The S-01 composite, slowed down to cut trading costs.

Run (from the project folder):   python code/21_s02_crsp_slow.py

  Reads   same files as 20_s01_crsp_monthly.py
  Writes  output/tables/s02_returns.csv, s02_alphas.csv, s02_slopes.csv
          data/processed/21_s02_crsp_slow_forecasts.parquet
  Log     output/logs/21_s02_crsp_slow.txt

Why: S-01 earns a gross alpha but trades so much that costs eat it. S-02 changes four things, all
fixed before running it:
  1. drops the two 1-month signals (rev1, ind_rel1), which create most of the turnover;
  2. trades on the average of the last 6 monthly forecasts (a slower signal);
  3. keeps a stock in its leg until its forecast leaves the top/bottom 50% (wide band);
  4. never holds stocks below the NYSE 20th size percentile (expensive to trade).
All the work is done by utils_crsp_composite.py; this file only sets the options of S-02.
"""
from utils_crsp_composite import run

if __name__ == "__main__":
    run(__file__, spec="S-02", prefix="s02",
        drop=["rev1", "ind_rel1"],   # 1-month signals: most of the turnover
        smooth=6,                    # average of the last 6 monthly forecasts
        exit_share=0.5,              # stay in a leg until the forecast leaves the top/bottom 50%
        min_size=0.2)                # never hold stocks below the NYSE 20th size percentile
