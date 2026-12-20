"""Stationarity, roll-gap, and data-quality diagnostics for Phase 1."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from commodity_quant.phase1.roller import RollResult


def _adf_t_stat(series: np.ndarray, max_lag: int = 1) -> float:
    """Simple Augmented Dickey-Fuller t-statistic (constant, no trend) using OLS."""
    y = series[np.isfinite(series)]
    dy = np.diff(y)
    y_lag = y[:-1]
    n = len(dy)
    if n < max_lag + 5:
        return np.nan

    cols = [np.ones(n - max_lag), y_lag[max_lag:]]
    for lag in range(1, max_lag + 1):
        cols.append(dy[max_lag - lag : n - lag])

    X = np.column_stack(cols)
    target = dy[max_lag:]
    beta, _, _, _ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ beta
    dof = len(target) - X.shape[1]
    s2 = float(np.sum(resid**2) / dof)
    cov = s2 * np.linalg.inv(X.T @ X)
    se_gamma = float(np.sqrt(cov[1, 1]))
    return float(beta[1] / se_gamma)


def compute_diagnostics(
    results: Dict[str, RollResult],
    rolling_vol_window: int = 63,
) -> pd.DataFrame:
    """Compute Phase 1 quality, roll-continuity, and stationarity metrics per commodity."""
    rows = []
    for sym, res in results.items():
        df = res.series
        rl = res.roll_log

        log_ret = df["log_return"].dropna()
        adj_log_ret = df["ratio_adj_log_return"].dropna()
        common_idx = log_ret.index.intersection(adj_log_ret.index)

        # Verify mathematical identity: single-contract log return == ratio-adjusted log return
        max_return_diff = float(
            np.max(np.abs(log_ret.loc[common_idx] - adj_log_ret.loc[common_idx]))
        )

        # Raw roll gap statistics (what WOULD have corrupted returns without adjustment)
        n_rolls = len(rl)
        n_oi_rolls = int((rl["reason"] == "oi_crossover").sum()) if n_rolls else 0
        n_exp_rolls = int((rl["reason"] == "expiry_fallback").sum()) if n_rolls else 0
        mean_abs_gap_pct = float(rl["raw_gap_pct"].abs().mean() * 100.0) if n_rolls else 0.0
        max_abs_gap_pct = float(rl["raw_gap_pct"].abs().max() * 100.0) if n_rolls else 0.0

        # Return distribution & stationarity checks
        ann_vol = float(log_ret.std(ddof=1) * np.sqrt(252) * 100.0)
        rolling_vol = log_ret.rolling(rolling_vol_window).std(ddof=1) * np.sqrt(252) * 100.0
        vol_iqr = float(rolling_vol.quantile(0.75) - rolling_vol.quantile(0.25))

        # ADF t-stat: prices should be non-stationary (~ > -2.86), returns strongly stationary (<< -3.43)
        adf_price = _adf_t_stat(np.log(df["ratio_adj_close"].to_numpy(dtype=float)))
        adf_return = _adf_t_stat(log_ret.to_numpy(dtype=float))

        # Compare roll-day |return| vs non-roll-day |return| (should show no artificial jump)
        roll_mask = df["is_roll_day"] & df["log_return"].notna()
        non_roll_mask = (~df["is_roll_day"]) & df["log_return"].notna()
        mean_abs_ret_roll = float(df.loc[roll_mask, "log_return"].abs().mean() * 100.0)
        mean_abs_ret_non_roll = float(df.loc[non_roll_mask, "log_return"].abs().mean() * 100.0)

        rows.append(
            {
                "symbol": sym,
                "start_date": str(df.index[0].date()),
                "end_date": str(df.index[-1].date()),
                "trading_days": len(df),
                "n_rolls": n_rolls,
                "oi_rolls": n_oi_rolls,
                "expiry_rolls": n_exp_rolls,
                "skipped_files": len(res.skipped_files),
                "mean_abs_raw_gap_pct": round(mean_abs_gap_pct, 3),
                "max_abs_raw_gap_pct": round(max_abs_gap_pct, 3),
                "max_adj_vs_single_diff": max_return_diff,
                "ann_vol_pct": round(ann_vol, 2),
                "rolling_vol_iqr_pct": round(vol_iqr, 2),
                "skew": round(float(stats.skew(log_ret)), 3),
                "excess_kurtosis": round(float(stats.kurtosis(log_ret)), 3),
                "adf_log_price_t": round(adf_price, 2),
                "adf_log_return_t": round(adf_return, 2),
                "roll_day_abs_ret_pct": round(mean_abs_ret_roll, 3),
                "non_roll_abs_ret_pct": round(mean_abs_ret_non_roll, 3),
            }
        )

    return pd.DataFrame(rows).set_index("symbol")


def plot_phase1_diagnostics(
    results: Dict[str, RollResult],
    output_dir: str | Path,
    rolling_vol_window: int = 63,
) -> Path:
    """Generate diagnostic plots comparing raw vs ratio-adjusted prices and rolling volatility."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    symbols = list(results.keys())
    n = len(symbols)
    cols = 2
    rows = (n + 1) // 2

    # 1. Raw vs Ratio-Adjusted Continuous Price Series
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.2 * rows), sharex=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, sym in zip(axes_flat, symbols):
        df = results[sym].series
        ax.plot(df.index, df["raw_close"], label="Unadjusted (Raw)", alpha=0.55, linewidth=0.9)
        ax.plot(df.index, df["ratio_adj_close"], label="Ratio Back-Adjusted", linewidth=1.1)
        ax.set_title(f"{sym}: Raw vs. Ratio-Adjusted Close")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")
    for ax in axes_flat[n:]:
        ax.set_visible(False)
    fig.suptitle("Phase 1: Continuous Futures Series (OI Crossover + Ratio Back-Adjustment)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    price_plot_path = out / "phase1_continuous_prices.png"
    fig.savefig(price_plot_path, dpi=150)
    plt.close(fig)

    # 2. Rolling Annualized Volatility of Single-Contract Log Returns
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.0 * rows), sharex=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, sym in zip(axes_flat, symbols):
        df = results[sym].series
        rvol = df["log_return"].rolling(rolling_vol_window).std(ddof=1) * np.sqrt(252) * 100.0
        ax.plot(df.index, rvol, linewidth=0.9, color="#1f77b4")
        ax.axhline(rvol.median(), color="crimson", linestyle="--", linewidth=0.8, label=f"Median {rvol.median():.1f}%")
        ax.set_title(f"{sym}: {rolling_vol_window}-Day Rolling Annualized Vol (%)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")
    for ax in axes_flat[n:]:
        ax.set_visible(False)
    fig.suptitle("Phase 1: Volatility Regimes Across Single-Contract Log Returns", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out / "phase1_rolling_volatility.png", dpi=150)
    plt.close(fig)

    return price_plot_path
