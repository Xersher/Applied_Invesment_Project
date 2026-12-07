"""
utils_risk.py: TOOL (imported, never run on its own). Value-at-Risk (VaR) and Expected Shortfall (ES) of
monthly returns, and three separate charts of a return series. Used by 33_risk.py.

    from utils_risk import var_es, risk_table, plot_returns_separate
    var_es(r, level=0.99)        # r: monthly returns in decimals -> dict of losses (decimals)
    risk_table(df)               # every column of df, every level and window -> DataFrame (in %)
    plot_returns_separate(r, (up.FIGURES / "fig8a", up.FIGURES / "fig8b", up.FIGURES / "fig8c"), compare=r_gross)

Definitions. Horizon one month; p = 1 - level (0.05 for 95%). VaR and ES are POSITIVE LOSSES in % per month:
"VaR 95% = 4.0" means a monthly return of -4.0% or worse in 5% of months.
  - Historical VaR = -r_(ceil(n p)): the lower empirical p-quantile of the n monthly returns sorted ascending.
  - Historical ES  = minus the average return of the worst n p months (Acerbi & Tasche 2002, Journal of Banking &
                     Finance; when n p is not an integer the boundary month gets weight n p - floor(n p)).
                     Always >= VaR. The headline estimate: no distributional assumption.
  - Normal VaR/ES  = -(mu + sigma z_p) and -(mu - sigma phi(z_p) / p) with the sample mean and SD. A benchmark
                     only: a historical ES well above the normal ES means a fat left tail (skewness and excess
                     kurtosis are reported alongside).
  - Confidence interval of the historical estimates: moving-block bootstrap (blocks of BLOCK months keep the
    clustering of volatility; BOOT draws; fixed seed, so every run gives the same numbers), 95% percentile
    interval. At 99%, 618 months leave about 6 months in the tail: always quote the interval with a 99% figure.
These are descriptive statistics of the realised returns; they do not change the strategy.
(Ported on 7 Nov 2026 from the advisor's risk_measures.py of 2 Nov, written for the earlier code layout.)
"""
from __future__ import annotations

from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

LEVELS = (0.95, 0.99)
BOOT = 2000                 # bootstrap draws (0 = no confidence intervals)
BLOCK = 12                  # block length in months
CI = 0.95                   # coverage of the bootstrap interval
SEED = 20261102             # fixed, so every run gives the same intervals

BLUE, ORANGE = "#73C9C3", "#F45757"          # same series colours as 31_figures.py
INK, INK2, MUTED, GRAY = "#343155", "#554E9F", "#685ED7",  "#6b6b66"
GRID, AXIS, SURFACE = "#e4e3df", "#c3c2b7", "#ffffff"
RC = {"font.family": "sans-serif", "font.size": 8.5, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
      "savefig.facecolor": SURFACE, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": "#6b6b66",
      "axes.titlecolor": "#6b6b66", "axes.titlesize": 9, "axes.titlelocation": "left", "axes.titlepad": 6,
      "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
      "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66",
      "xtick.labelcolor": "#6b6b66", "ytick.labelcolor": "#6b6b66", "xtick.major.size": 3, "ytick.major.size": 0,
      "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "savefig.dpi": 200, "pdf.fonttype": 42}


# ---------------------------------------------------------------------------------------------------------
# VaR and ES
# ---------------------------------------------------------------------------------------------------------
def _n_tail(n: int, level: float) -> float:
    """n p, the number of months in the tail (rounded so that 600 x 0.05 is exactly 30)."""
    return round(n * (1 - level), 9)


def _hist_var_es(sorted_r: np.ndarray, level: float) -> tuple:
    """Historical VaR and ES (losses, decimals) from returns sorted ascending along the last axis."""
    n = sorted_r.shape[-1]
    m = _n_tail(n, level)
    k = int(np.floor(m))
    var = -sorted_r[..., int(np.ceil(m)) - 1]
    es = -(sorted_r[..., :k].sum(axis=-1) + (m - k) * sorted_r[..., min(k, n - 1)]) / m
    return var, es


def var_es(r, level: float = 0.95) -> dict:
    """Historical and normal VaR and ES of one series of returns (decimals). Losses are positive, in decimals."""
    x = pd.Series(r, dtype=float).dropna().to_numpy()
    if len(x) < 2:
        raise ValueError("need at least 2 returns")
    if not 0.5 < level < 1:
        raise ValueError("level must be between 0.5 and 1, e.g. 0.95")
    p = 1 - level
    var_h, es_h = _hist_var_es(np.sort(x), level)
    mu, sd = x.mean(), x.std(ddof=1)
    z = NormalDist().inv_cdf(p)
    return {"level": level, "n": len(x), "n_tail": _n_tail(len(x), level),
            "var_hist": float(var_h), "es_hist": float(es_h),
            "var_normal": float(-(mu + sd * z)), "es_normal": float(-(mu - sd * NormalDist().pdf(z) / p))}


def block_bootstrap(x: np.ndarray, levels=LEVELS, boot: int = BOOT, block: int = BLOCK, ci: float = CI,
                    seed: int = SEED) -> dict:
    """Moving-block bootstrap percentile intervals of the historical VaR and ES (losses, decimals).
    Returns {level: (var_lo, var_hi, es_lo, es_hi)}."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, size=(boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(boot, -1)[:, :n]
    draws = np.sort(x[idx], axis=1)
    q = [(1 - ci) / 2, 1 - (1 - ci) / 2]
    out = {}
    for lv in levels:
        v, e = _hist_var_es(draws, lv)
        out[lv] = (*np.quantile(v, q), *np.quantile(e, q))
    return out


def risk_table(returns, levels=LEVELS, windows=None, boot: int = BOOT, block: int = BLOCK) -> pd.DataFrame:
    """One row per series x window x level, everything in % per month (VaR, ES as positive losses).
    returns: a Series or DataFrame of monthly returns (decimals) indexed by YYYYMM.
    windows: list of (label, first YYYYMM or None, last YYYYMM or None); default: every month."""
    df = (returns.to_frame() if isinstance(returns, pd.Series) else returns).sort_index()
    windows = windows or [("all", None, None)]
    rows = []
    for s in df.columns:
        for label, lo, hi in windows:
            x = df[s].loc[lo:hi].dropna().astype(float)
            if len(x) < 24:
                continue
            base = {"series": s, "window": label, "first": int(x.index.min()), "last": int(x.index.max()),
                    "n": len(x), "mean_pct": 100 * x.mean(), "sd_pct": 100 * x.std(), "skew": x.skew(),
                    "exkurt": x.kurt(), "worst_pct": 100 * x.min(), "worst_month": int(x.idxmin())}
            cis = block_bootstrap(x.to_numpy(), levels, boot, block) if boot else {}
            for lv in levels:
                v = var_es(x, lv)
                row = {**base, "level": lv, "n_tail": v["n_tail"],
                       "var_hist_pct": 100 * v["var_hist"], "var_hist_lo": np.nan, "var_hist_hi": np.nan,
                       "es_hist_pct": 100 * v["es_hist"], "es_hist_lo": np.nan, "es_hist_hi": np.nan,
                       "var_normal_pct": 100 * v["var_normal"], "es_normal_pct": 100 * v["es_normal"]}
                if lv in cis:
                    row.update(zip(["var_hist_lo", "var_hist_hi", "es_hist_lo", "es_hist_hi"],
                                   (100 * c for c in cis[lv])))
                rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------
# Figures: three SEPARATE charts, one file each (changed 9 Nov 2026; before, one image with three panels)
#   growth        growth of $1 (log scale), optionally with a comparison series in grey (e.g. gross)
#   monthly       monthly returns over time, months with a loss larger than the historical VaR in orange
#   distribution  histogram of monthly returns with the historical VaR and ES and the normal density
# plot_returns_separate() writes the three files; plot_returns() still draws the old three-panel image
# with the same drawing functions (kept for slides, not used by 33_risk.py).
# ---------------------------------------------------------------------------------------------------------
CHART_SIZE = (7, 3.8)     # inches, one chart per file (same width as the figures of 31_figures.py)


def _dates(yyyymm) -> pd.DatetimeIndex:
    return pd.to_datetime(np.asarray(yyyymm).astype(int).astype(str), format="%Y%m")


def _right_label(ax, y, text, dy: float = 0) -> None:
    ax.annotate(text, xy=(1, y), xycoords=("axes fraction", "data"), xytext=(4, dy), textcoords="offset points",
                color="#6b6b66", fontsize=7.5, va="center", ha="left", annotation_clip=False)


def _date_axis(ax, y: pd.Series, split: int | None) -> None:
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator(10, month=1, day=1))
    ax.xaxis.set_minor_locator(mdates.YearLocator(5, month=1, day=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", which="minor", length=2, color=AXIS)
    if split and y.index[0] < split <= y.index[-1]:
        ax.axvline(_dates([split])[0], color=AXIS, lw=0.8, zorder=1)


def _prepare(r, compare, var_level):
    y = pd.Series(r, dtype=float).dropna().sort_index()
    c = None if compare is None else pd.Series(compare, dtype=float).sort_index().loc[y.index[0]:y.index[-1]].dropna()
    return y, c, var_es(y, var_level)


def draw_growth(ax, y: pd.Series, c: pd.Series | None = None, label: str = "net", compare_label: str = "gross",
                split: int | None = 200301) -> str:
    """Growth of $1 on ax (log scale; cumulative sum of returns if a month loses 100% or more). Returns a title."""
    import matplotlib.ticker as mticker
    log = not ((y <= -1).any() or (c is not None and (c <= -1).any()))

    def grow(s):
        return (1 + s).cumprod() if log else 100 * s.cumsum()

    def end(val):
        if not log:
            return f"{val:.0f}%"
        return f"${val:,.0f}" if val >= 100 else (f"${val:,.2f}" if val >= 1 else f"${val:.2g}")

    lines, ends = [], []
    if c is not None and len(c):
        gc = grow(c)
        lines.append(gc)
        ax.plot(_dates(gc.index), gc, color=ORANGE, lw=1.2, zorder=2, label=compare_label)
        ends.append(gc.iloc[-1])
    g = grow(y)
    lines.append(g)
    x = _dates(y.index)
    ax.plot(x, g, color=BLUE, lw=1.5, zorder=3, label=label)
    ax.plot(x[-1:], g.iloc[-1:], "o", ms=5, color=BLUE, mec=SURFACE, mew=1.5, zorder=4)
    ends.append(g.iloc[-1])
    # end-of-line values; pushed apart vertically when the two lines end close to each other
    both_all = pd.concat(lines)
    if log:
        span = np.log10(both_all.max()) - np.log10(both_all.min()) if both_all.min() > 0 else 1.0
        gap = abs(np.log10(ends[0]) - np.log10(ends[-1])) / max(span, 1e-9) if len(ends) == 2 and min(ends) > 0 else 1
    else:
        span = both_all.max() - both_all.min()
        gap = abs(ends[0] - ends[-1]) / max(span, 1e-9) if len(ends) == 2 else 1
    push = 5 if gap < 0.06 else 0
    for val in ends:
        _right_label(ax, val, end(val), dy=(push if val == max(ends) else -push) if len(ends) == 2 else 0)
    if c is not None and len(c):
        ax.legend(loc="upper left", frameon=False, fontsize=7.5, handlelength=1.6)
    _date_axis(ax, y, split)
    if log:
        ax.set_yscale("log")
        both = pd.concat(lines)
        decades = np.log10(max(both.max(), 1)) - np.log10(min(both.min(), 1))
        subs = (1, 2, 5) if decades <= 2.5 else (1,)       # fewer ticks when the range is wide
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=subs))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda val, _: f"${val:g}"))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.axhline(1, color=AXIS, lw=0.8, zorder=1)
        return f"Growth of $1 invested in {_dates(y.index[:1])[0]:%B %Y} (log scale)"
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    return "Cumulative return, sum of monthly returns, % (a month lost 100% or more)"


def draw_monthly(ax, y: pd.Series, v: dict, split: int | None = 200301) -> str:
    """Monthly returns on ax, months with a loss larger than the historical VaR in orange. Returns a title."""
    lvl = f"{100 * v['level']:g}%"
    x = _dates(y.index)
    tail = (y < -v["var_hist"]).to_numpy()
    ax.vlines(x[~tail], 0, 100 * y.to_numpy()[~tail], color=BLUE, lw=0.5, zorder=3)
    ax.vlines(x[tail], 0, 100 * y.to_numpy()[tail], color=ORANGE, lw=0.9, zorder=4)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    ax.axhline(-100 * v["var_hist"], color="#6b6b66", lw=0.8, ls=(0, (4, 3)), zorder=2)
    _right_label(ax, -100 * v["var_hist"], f"{lvl} VaR\n{-100 * v['var_hist']:.1f}%")
    w = y.idxmin()
    xw = _dates([w])[0]
    right_half = xw > x[0] + (x[-1] - x[0]) * 0.75
    ax.annotate(f"worst {xw:%b %Y}: {100 * y[w]:.1f}%", xy=(xw, 100 * y[w]),
                xytext=(-5 if right_half else 5, 0), textcoords="offset points", color="#6b6b66", fontsize=7.5,
                va="center", ha="right" if right_half else "left")
    ax.set_ylabel("monthly return, %")
    _date_axis(ax, y, split)
    return


def draw_distribution(ax, y: pd.Series, v: dict) -> str:
    """Histogram of monthly returns on ax with the historical VaR and ES and the normal density. Returns a title.
    The bin edges are aligned on the VaR, so the orange bins hold exactly the months beyond it."""
    lvl = f"{100 * v['level']:g}%"
    pct = 100 * y.to_numpy()
    cut, es_x = -100 * v["var_hist"], -100 * v["es_hist"]
    span = pct.max() - pct.min() or 1.0
    iqr = np.subtract(*np.percentile(pct, [75, 25]))
    n_bins = np.clip(span / (2 * iqr / len(pct) ** (1 / 3)) if iqr > 0 else 50, 30, 120)   # Freedman-Diaconis
    width = span / n_bins
    n_lo = int(np.ceil((cut - pct.min()) / width))
    n_hi = max(1, int(np.ceil((pct.max() - cut) / width)))
    edges = cut + width * np.arange(-n_lo, n_hi + 1)
    counts, _ = np.histogram(pct, edges)
    is_tail = edges[:-1] < cut - 1e-12
    ax.bar(edges[:-1], counts, width=width, align="edge", color=np.where(is_tail, ORANGE, BLUE),
           edgecolor=SURFACE, linewidth=0.4, zorder=3)
    grid = np.linspace(edges[0], edges[-1], 400)
    mu, sd = pct.mean(), pct.std(ddof=1)
    ax.plot(grid, len(pct) * width * np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)),
            color="#6b6b66", lw=1.0, ls=(0, (4, 3)), zorder=4)
    ax.set_ylim(0, counts.max() * 1.3)
    ax.set_xlim(edges[0] - width, edges[-1] + width)
    x0, x1 = ax.get_xlim()
    frac = lambda v_: (v_ - x0) / (x1 - x0)  # noqa: E731
    var_txt, es_txt = f"VaR {lvl}: {cut:.2f}%", f"ES {lvl}: {es_x:.2f}%"
    if frac(cut) < 0.78 and frac(es_x) > 0.22:
        labels = [(cut, var_txt, "left", -2), (es_x, es_txt, "right", -2)]
    elif frac(cut) < 0.78:
        labels = [(cut, var_txt, "left", -2), (cut, es_txt, "left", -13)]
    else:
        labels = [(es_x, var_txt, "right", -2), (es_x, es_txt, "right", -13)]
    for xv, ls in ((cut, (0, (4, 3))), (es_x, (0, (1, 2)))):
        ax.axvline(xv, color="#6b6b66", lw=0.9, ls=ls, zorder=5)
    for xv, txt, ha, dy in labels:
        ax.annotate(txt, xy=(xv, 1), xycoords=("data", "axes fraction"), xytext=(3 if ha == "left" else -3, dy),
                    textcoords="offset points", color="#6b6b66", fontsize=7.5, va="top", ha=ha,
                    bbox={"boxstyle": "square,pad=0.15", "fc": SURFACE, "ec": "none"})
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    ax.set_xlabel("monthly return, %")
    ax.set_ylabel("months")
    return 


def _save(fig, out, formats) -> list[Path]:
    import matplotlib.pyplot as plt
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out.parent / f"{out.name}.{fmt}"
        fig.savefig(p)
        paths.append(p)
    plt.close(fig)
    return paths


def plot_returns_separate(r: pd.Series, outs: tuple, *, compare: pd.Series | None = None,
                          compare_label: str = "gross", label: str | None = None, var_level: float = 0.95,
                          split: int | None = 200301, formats=("png", "pdf")) -> list[Path]:
    """The three charts of one series of monthly returns (decimals, indexed by YYYYMM), each in its own file.
    outs: three paths without extension, for (growth, monthly, distribution). name: first line of each chart,
    e.g. "Long/short portfolio, net of trading costs". Returns the files written."""
    import matplotlib.pyplot as plt
    if len(outs) != 3:
        raise ValueError("outs needs three paths: growth, monthly, distribution")
    y, c, v = _prepare(r, compare, var_level)
    label = label or ("net" if compare is not None else str(y.name))
    written = []
    for out, kind in zip(outs, ("growth", "monthly", "distribution")):
        with plt.rc_context(RC):
            fig, ax = plt.subplots(figsize=CHART_SIZE)
            if kind == "growth":
                sub = draw_growth(ax, y, c, label, compare_label, split)
            elif kind == "monthly":
                sub = draw_monthly(ax, y, v, split)
            else:
                sub = draw_distribution(ax, y, v)
            fig.subplots_adjust(left=0.09, right=0.87, top=0.83, bottom=0.14)
            written += _save(fig, out, formats)
    return written


def plot_returns(r: pd.Series, out=None, *, compare: pd.Series | None = None,
                 compare_label: str = "gross", label: str | None = None, var_level: float = 0.95,
                 split: int | None = 200301, formats=("png", "pdf")):
    """The same three charts stacked in ONE image (the layout used until 9 Nov 2026), for slides.
    out: path without extension (saves one file per format and closes the figure). Returns the Figure."""
    import matplotlib.pyplot as plt
    y, c, v = _prepare(r, compare, var_level)
    label = label or ("net" if compare is not None else str(y.name))
    lvl = f"{100 * var_level:g}%"
    sub = (f"{y.index[0]}-{y.index[-1]}, N = {len(y)} months; mean {100 * y.mean():.2f}%, SD {100 * y.std():.2f}% "
           f"per month. Historical {lvl} VaR {100 * v['var_hist']:.2f}%, ES {100 * v['es_hist']:.2f}% "
           f"(normal: {100 * v['var_normal']:.2f}%, {100 * v['es_normal']:.2f}%), monthly loss.")
    with plt.rc_context(RC):
        fig = plt.figure(figsize=(7.0, 8.6))
        gs = fig.add_gridspec(3, 1, hspace=0.5)
        ax_a, ax_b, ax_c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
        fig.text(0.08, 0.975, color="#6b6b66", fontsize=10.5, fontweight="bold", va="top")
        fig.text(0.08, 0.952, sub, color="#6b6b66", fontsize=8, va="top", wrap=True)
        fig.subplots_adjust(left=0.08, right=0.88, top=0.87, bottom=0.06)
        if out is not None:
            _save(fig, out, formats)
    return fig
