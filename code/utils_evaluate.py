"""
utils_evaluate.py: TOOL (imported, never run on its own). Alphas of a strategy against the seven models.

Used by every strategy script:
    from utils_evaluate import alpha_table, load_factors
    table = alpha_table(monthly_returns, load_factors())          # one row per model

What an alpha is: we regress the strategy's monthly returns on the factors of a model,
    r_t = alpha + b1 x factor1_t + ... + error_t
The intercept alpha is the return the factors cannot explain. Its t-statistic says whether it could
be luck: the project's hurdle is t >= 2.78, the multiple-testing hurdle of Hou, Xue & Zhang (2020, RFS).

Conventions:
  - Long/short returns are regressed as they are (no money invested, so no risk-free rate to remove);
    long-only returns are first turned into excess returns over the T-bill rate (long_only=True).
  - Headline: FF6 alpha with OLS t-statistic. Newey-West t-statistics are optional (nw_lags).
  - Each model uses every month where the strategy and all its factors exist; N and dates are reported.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

import utils_paths as up

MODELS = {
    "CAPM": ["mktrf"],
    "FF3": ["mktrf", "smb", "hml"],
    "FF3+Mom": ["mktrf", "smb", "hml", "umd"],
    "FF5": ["mktrf5", "smb5", "hml5", "rmw", "cma"],
    "FF6": ["mktrf5", "smb5", "hml5", "rmw", "cma", "umd"],
    "q": ["q_mkt", "q_me", "q_ia", "q_roe"],
    "q5": ["q_mkt", "q_me", "q_ia", "q_roe", "q_eg"],
}
HURDLE = 2.78   # 1.96 = usual 5% test; 2.78 = multiple-testing hurdle of Hou, Xue & Zhang (2020)


def load_factors(path: str | None = None) -> pd.DataFrame:
    """Monthly factors indexed by YYYYMM (data/processed/03_factors.parquet by default)."""
    path = str(path or up.FACTORS)
    f = duckdb.read_parquet(path).df() if path.endswith(".parquet") else pd.read_csv(path)
    return f.set_index("YYYYMM").sort_index()


def ols(y: np.ndarray, x: np.ndarray, nw_lags: int | None = None) -> dict:
    """OLS with an intercept. Returns coefficients, OLS t-stats, optional Newey-West t-stats, R2."""
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    e = y - X @ b
    k = X.shape[1]
    se = np.sqrt(np.diag(xtx_inv) * (e @ e) / (n - k))
    out = {"b": b, "t": b / se, "r2": 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean())), "n": n,
           "resid_sd": np.sqrt((e @ e) / (n - k))}
    if nw_lags:
        xe = X * e[:, None]
        s = xe.T @ xe
        for lag in range(1, nw_lags + 1):
            w = 1 - lag / (nw_lags + 1)  # Bartlett kernel
            g = xe[lag:].T @ xe[:-lag]
            s += w * (g + g.T)
        cov = xtx_inv @ s @ xtx_inv * n / (n - k)
        out["t_nw"] = b / np.sqrt(np.diag(cov))
    return out


def alpha_table(ret: pd.Series, factors: pd.DataFrame, long_only: bool = False,
                nw_lags: int | None = None) -> pd.DataFrame:
    """One row per model: monthly alpha (%), t-stats, R2, N, sample, factor loadings."""
    y_all = ret.astype(float)
    if long_only:
        y_all = y_all - factors["rf"].reindex(y_all.index)
    rows = []
    for name, cols in MODELS.items():
        d = pd.concat([y_all.rename("y"), factors[cols]], axis=1, join="inner").dropna()
        if len(d) < 24:
            continue
        r = ols(d["y"].to_numpy(), d[cols].to_numpy(), nw_lags)
        row = {"model": name, "alpha_pct": 100 * r["b"][0], "t_ols": r["t"][0]}
        if nw_lags:
            row["t_nw"] = r["t_nw"][0]
        row.update({"r2": r["r2"], "n": r["n"], "first": int(d.index.min()), "last": int(d.index.max()),
                    "ann_appraisal": r["b"][0] / r["resid_sd"] * np.sqrt(12),
                    "passes_2.78": abs(r["t"][0]) >= HURDLE})
        row.update({f"b_{c}": v for c, v in zip(cols, r["b"][1:])})
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")
