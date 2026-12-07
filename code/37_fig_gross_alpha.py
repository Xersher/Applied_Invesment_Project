"""
37_fig_gross_alpha.py: FIGURE. 60-month rolling FF6 alpha of S-03 GROSS of trading costs, with the net alpha
of Figure 2 for comparison (added 11 Nov 2026). The vertical gap between the two lines is the trading cost.

Run (from the project folder):   python code/37_fig_gross_alpha.py      (after 22 and 30)

  Reads   output/tables/s03_rolling_alpha.csv   (30_robustness.py: 60-month FF6 alpha and standard error,
                                                  gross and net, window ending in each month)
          output/tables/s03_alphas.csv          (22_s03_accounting.py: full-sample FF6 alphas)
  Writes  output/figures/fig12_s03_rolling_alpha_gross.png (+ .pdf)
  Log     output/logs/37_fig_gross_alpha.txt

Style: the rcParams, dates() and split_line() of 31_figures.py (imported), so it matches Figures 1-7. The gross
line uses a darker step of the project teal (#2A9D8F) so that a thin line stays legible on white (contrast >= 3:1);
the light teal (#73C9C3) is kept for the +/- 2 standard-error band, and the net line keeps the red of Figure 3.
"""
from __future__ import annotations

import importlib

import matplotlib.pyplot as plt
import pandas as pd

import utils_paths as up

f31 = importlib.import_module("31_figures")       # same style as the other figures (rcParams set on import)
TEAL_DARK, TEAL_LIGHT, RED = "#2A9D8F", f31.BLUE, f31.ORANGE
INK, MUTED = f31.INK, f31.MUTED


def main() -> None:
    up.start_log(__file__)
    roll = f31.read("s03_rolling_alpha.csv")
    full = f31.read("s03_alphas.csv").reset_index()
    full = full[(full.model == "FF6") & (full.period == "full")].set_index("series")
    g_all, n_all, t_all = full.loc["ls_gross", "alpha_pct"], full.loc["ls_net", "alpha_pct"], full.loc["ls_gross", "t_ols"]

    d = f31.dates(roll.index)
    fig, ax = plt.subplots()
    ax.fill_between(d, roll.ls_gross_alpha - 2 * roll.ls_gross_se, roll.ls_gross_alpha + 2 * roll.ls_gross_se,
                    color=TEAL_LIGHT, alpha=0.35, lw=0, label="gross ± 2 standard errors")
    ax.plot(d, roll.ls_gross_alpha, color=TEAL_DARK, lw=2, label="FF6 alpha, gross (60-month window)")
    ax.plot(d, roll.ls_net_alpha, color=RED, lw=1.2, label="FF6 alpha, net")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(g_all, color=TEAL_DARK, lw=0.9, ls=":")
    ax.text(1.0, g_all, f" full sample,\n gross {g_all:.2f}%", transform=ax.get_yaxis_transform(),
            va="center", ha="left", fontsize=8.5, color=MUTED)
    ax.set_ylabel("% per month")
    f31.split_line(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8.5, ncol=3)
    f31.save(fig, "fig12_s03_rolling_alpha_gross")

    # ---- the numbers the figure shows ------------------------------------------------------------------------
    gap = roll.ls_gross_alpha - roll.ls_net_alpha
    tg = roll.ls_gross_alpha / roll.ls_gross_se
    print(f"\nFull sample 1974-2025: FF6 alpha gross {g_all:.3f}% (t {t_all:.2f}), net {n_all:.3f}% per month")
    print(f"60-month windows ending {roll.index.min()}-{roll.index.max()} ({len(roll)} windows):")
    print(f"  gross alpha > 0 in {100 * (roll.ls_gross_alpha > 0).mean():.0f}% of windows; "
          f"gross t >= 2 in {100 * (tg >= 2).mean():.0f}%; gross t >= 2.78 in {100 * (tg >= 2.78).mean():.0f}%")
    for lo, hi, lab in [(197906, 200212, "windows ending 1979-2002"), (200301, 202512, "windows ending 2003-2025")]:
        x = gap.loc[lo:hi]
        print(f"  gross minus net (= trading cost) {lab}: mean {x.mean():.3f}%, max {x.max():.3f}% per month")
    print(f"  lowest gross alpha {roll.ls_gross_alpha.min():.2f}% (window ending {roll.ls_gross_alpha.idxmin()}), "
          f"highest {roll.ls_gross_alpha.max():.2f}% (ending {roll.ls_gross_alpha.idxmax()})")


if __name__ == "__main__":
    main()
