"""End-to-end Phase 1 pipeline runner and CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import pandas as pd

from commodity_quant.config import ProjectConfig, load_config
from commodity_quant.phase1.diagnostics import compute_diagnostics, plot_phase1_diagnostics
from commodity_quant.phase1.loader import load_commodity_contracts
from commodity_quant.phase1.roller import RollResult, build_continuous_series


def run_phase1(config: ProjectConfig) -> tuple[Dict[str, RollResult], pd.DataFrame, pd.DataFrame]:
    """Execute Phase 1 across all configured commodities and persist outputs."""
    processed_dir = config.processed_data_dir
    processed_dir.mkdir(parents=True, exist_ok=True)
    per_asset_dir = processed_dir / "continuous"
    rolls_dir = processed_dir / "rolls"
    per_asset_dir.mkdir(parents=True, exist_ok=True)
    rolls_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, RollResult] = {}
    for sym, spec in config.universe.items():
        zip_path = config.raw_data_dir / spec.zip_file
        contracts, skipped = load_commodity_contracts(sym, zip_path)
        res = build_continuous_series(
            symbol=sym,
            contracts=contracts,
            start_date=config.phase1.start_date,
            end_date=config.phase1.end_date,
            min_oi_threshold=config.phase1.min_oi_threshold,
            skipped_files=skipped,
        )
        results[sym] = res

        res.series.to_csv(per_asset_dir / f"{sym}_continuous.csv")
        res.roll_log.to_csv(rolls_dir / f"{sym}_rolls.csv")

    # Aligned panel of single-contract log returns across the universe (input to Phase 2)
    log_returns_panel = pd.DataFrame(
        {sym: res.series["log_return"] for sym, res in results.items()}
    ).sort_index()
    log_returns_panel.to_csv(processed_dir / "log_returns_panel.csv")

    # Aligned panel of raw active prices and volumes (needed later for Phase 3 & Phase 4)
    raw_prices_panel = pd.DataFrame(
        {sym: res.series["raw_close"] for sym, res in results.items()}
    ).sort_index()
    raw_prices_panel.to_csv(processed_dir / "raw_prices_panel.csv")

    volumes_panel = pd.DataFrame(
        {sym: res.series["volume"] for sym, res in results.items()}
    ).sort_index()
    volumes_panel.to_csv(processed_dir / "volumes_panel.csv")

    diag_df = compute_diagnostics(results, rolling_vol_window=config.phase1.rolling_vol_window)
    diag_df.to_csv(processed_dir / "phase1_diagnostics.csv")

    plot_phase1_diagnostics(
        results,
        output_dir=config.output_dir,
        rolling_vol_window=config.phase1.rolling_vol_window,
    )

    return results, log_returns_panel, diag_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1: Futures Data Prep & Rolling")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to project config.yaml",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    _, panel, diag = run_phase1(cfg)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    print("\n=== Phase 1 Diagnostics ===")
    print(diag.to_string())
    print(
        f"\nAligned log-returns panel: {panel.shape[0]} dates x {panel.shape[1]} assets "
        f"(complete rows without NaNs: {panel.dropna().shape[0]})"
    )
    print(f"Saved processed outputs to: {cfg.processed_data_dir}")
    print(f"Saved diagnostic charts to: {cfg.output_dir}")


if __name__ == "__main__":
    main()
