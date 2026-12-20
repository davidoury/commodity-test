"""Continuous futures series builder with Open Interest crossover and Ratio back-adjustment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from commodity_quant.phase1.loader import ContractData


@dataclass(frozen=True)
class RollEvent:
    """Record of a single contract roll event."""

    date: pd.Timestamp
    from_contract: str
    to_contract: str
    from_close: float
    to_close: float
    roll_ratio: float
    raw_gap_pct: float
    from_oi: float
    to_oi: float
    reason: str  # "oi_crossover" or "expiry_fallback"


@dataclass
class RollResult:
    """Complete output of Phase 1 rolling for a single commodity."""

    symbol: str
    series: pd.DataFrame     # Continuous price, single-contract log returns, volume, OI, active contract
    roll_log: pd.DataFrame   # Chronological table of RollEvents
    skipped_files: List[str]


def build_continuous_series(
    symbol: str,
    contracts: List[ContractData],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    min_oi_threshold: int = 0,
    skipped_files: Optional[List[str]] = None,
) -> RollResult:
    """Construct a continuous ratio-adjusted series and single-contract log returns.

    Rules implemented:
    1. Roll trigger: Strictly forward Open Interest crossover. On each trading day t,
       if any later-expiring contract has higher Open Interest than the currently active
       contract (and >= min_oi_threshold), we roll at the close of day t into the
       later-expiring contract with the highest Open Interest.
       If the active contract reaches its last trading day without an OI crossover,
       we force an expiry roll at close t into the highest-OI later contract.
    2. Single-contract log returns: On every day t (including roll days), the log return
       is computed strictly within the contract held from close t-1 to close t:
           r_t = ln(P_held[t] / P_held[t-1])
       No return is ever calculated across two different contracts.
    3. Ratio back-adjustment: On roll day t with roll ratio rho = P_new[t] / P_old[t],
       all prior adjusted prices (< t) are multiplied by rho, anchoring the most recent
       price to actual market price. Mathematically, ln(P_adj[t] / P_adj[t-1]) equals
       the single-contract log return on every day, including roll days.
    """
    if not contracts:
        raise ValueError(f"No contracts provided for {symbol}")

    # Ensure chronological expiry ordering
    ordered = sorted(contracts, key=lambda c: c.expiry_key)
    by_code: Dict[str, ContractData] = {c.code: c for c in ordered}
    expiry_rank: Dict[str, int] = {c.code: i for i, c in enumerate(ordered)}

    # Build unified calendar of all dates present across contracts
    all_dates = sorted(set().union(*(c.df.index for c in ordered)))
    if start_date is not None:
        ts_start = pd.Timestamp(start_date)
        all_dates = [d for d in all_dates if d >= ts_start]
    if end_date is not None:
        ts_end = pd.Timestamp(end_date)
        all_dates = [d for d in all_dates if d <= ts_end]

    if not all_dates:
        raise ValueError(f"No trading dates in requested range for {symbol}")

    # Pre-index contract lookup by date for fast iteration
    date_to_contracts: Dict[pd.Timestamp, List[ContractData]] = {d: [] for d in all_dates}
    for c in ordered:
        for d in c.df.index:
            if d in date_to_contracts:
                date_to_contracts[d].append(c)

    # Select initial active contract on the first date with available contracts:
    # highest Open Interest, breaking ties by nearest expiry.
    active: Optional[ContractData] = None
    records: List[dict] = []
    roll_events: List[RollEvent] = []
    prev_close_held: Optional[float] = None

    for d in all_dates:
        avail = date_to_contracts[d]
        if not avail:
            continue

        if active is None:
            active = max(
                avail,
                key=lambda c: (float(c.df.at[d, "open_interest"]), -expiry_rank[c.code]),
            )
            row = active.df.loc[d]
            close_val = float(row["close"])
            records.append(
                {
                    "date": d,
                    "held_contract": active.code,
                    "active_contract": active.code,
                    "held_close": close_val,
                    "raw_close": close_val,
                    "log_return": np.nan,
                    "simple_return": np.nan,
                    "volume": float(row["volume"]),
                    "open_interest": float(row["open_interest"]),
                    "is_roll_day": False,
                    "roll_ratio": 1.0,
                }
            )
            prev_close_held = close_val
            continue

        # Check if currently active contract has a bar on date d
        if d not in active.df.index:
            # Rare data gap or unexpected delisting after last observed bar
            later = [c for c in avail if expiry_rank[c.code] > expiry_rank[active.code]]
            if d > active.last_date and later:
                # Active expired without overlap; switch cleanly without cross-contract return
                active = max(
                    later,
                    key=lambda c: (float(c.df.at[d, "open_interest"]), -expiry_rank[c.code]),
                )
                row = active.df.loc[d]
                close_val = float(row["close"])
                records.append(
                    {
                        "date": d,
                        "held_contract": active.code,
                        "active_contract": active.code,
                        "held_close": close_val,
                        "raw_close": close_val,
                        "log_return": np.nan,
                        "simple_return": np.nan,
                        "volume": float(row["volume"]),
                        "open_interest": float(row["open_interest"]),
                        "is_roll_day": True,
                        "roll_ratio": 1.0,
                    }
                )
                prev_close_held = close_val
            continue

        # Normal trading day: active contract is held from previous close to today's close
        held_contract = active
        held_row = held_contract.df.loc[d]
        held_close = float(held_row["close"])
        held_oi = float(held_row["open_interest"])
        held_vol = float(held_row["volume"])

        # Single-contract log return strictly within held_contract
        if prev_close_held is not None and prev_close_held > 0 and held_close > 0:
            log_ret = float(np.log(held_close / prev_close_held))
            simple_ret = float(np.expm1(log_ret))
        else:
            log_ret = np.nan
            simple_ret = np.nan

        # Evaluate strictly forward roll trigger at close of day d
        later_avail = [c for c in avail if expiry_rank[c.code] > expiry_rank[held_contract.code]]
        roll_target: Optional[ContractData] = None
        roll_reason: Optional[str] = None

        if later_avail:
            best_later = max(
                later_avail,
                key=lambda c: (float(c.df.at[d, "open_interest"]), -expiry_rank[c.code]),
            )
            best_later_oi = float(best_later.df.at[d, "open_interest"])

            if best_later_oi > held_oi and best_later_oi >= min_oi_threshold:
                roll_target = best_later
                roll_reason = "oi_crossover"
            elif d >= held_contract.last_date:
                roll_target = best_later
                roll_reason = "expiry_fallback"

        if roll_target is not None and roll_reason is not None:
            target_row = roll_target.df.loc[d]
            target_close = float(target_row["close"])
            target_oi = float(target_row["open_interest"])
            target_vol = float(target_row["volume"])
            ratio = target_close / held_close

            roll_events.append(
                RollEvent(
                    date=d,
                    from_contract=held_contract.code,
                    to_contract=roll_target.code,
                    from_close=held_close,
                    to_close=target_close,
                    roll_ratio=ratio,
                    raw_gap_pct=(target_close / held_close) - 1.0,
                    from_oi=held_oi,
                    to_oi=target_oi,
                    reason=roll_reason,
                )
            )

            records.append(
                {
                    "date": d,
                    "held_contract": held_contract.code,
                    "active_contract": roll_target.code,
                    "held_close": held_close,
                    "raw_close": target_close,
                    "log_return": log_ret,
                    "simple_return": simple_ret,
                    "volume": target_vol,
                    "open_interest": target_oi,
                    "is_roll_day": True,
                    "roll_ratio": ratio,
                }
            )
            # Transition into roll_target at close d; tomorrow's return uses target_close
            active = roll_target
            prev_close_held = target_close
        else:
            records.append(
                {
                    "date": d,
                    "held_contract": held_contract.code,
                    "active_contract": held_contract.code,
                    "held_close": held_close,
                    "raw_close": held_close,
                    "log_return": log_ret,
                    "simple_return": simple_ret,
                    "volume": held_vol,
                    "open_interest": held_oi,
                    "is_roll_day": False,
                    "roll_ratio": 1.0,
                }
            )
            prev_close_held = held_close

    series_df = pd.DataFrame(records).set_index("date")

    # Apply backward ratio adjustment:
    # For each roll at index i with ratio rho = P_new[i] / P_old[i],
    # all prices strictly before i are multiplied by rho.
    # Equivalently, cumulative backward product of future roll ratios!
    ratios = series_df["roll_ratio"].to_numpy(dtype=float)
    n = len(ratios)
    cum_factor = np.ones(n, dtype=float)
    running = 1.0
    for i in range(n - 1, -1, -1):
        cum_factor[i] = running
        if ratios[i] != 1.0:
            running *= ratios[i]

    series_df["ratio_adj_close"] = series_df["raw_close"].to_numpy(dtype=float) * cum_factor

    # Also compute log return directly from ratio_adj_close as an audit column
    series_df["ratio_adj_log_return"] = np.log(
        series_df["ratio_adj_close"] / series_df["ratio_adj_close"].shift(1)
    )

    roll_log_df = pd.DataFrame([vars(e) for e in roll_events])
    if not roll_log_df.empty:
        roll_log_df = roll_log_df.set_index("date")

    return RollResult(
        symbol=symbol.upper(),
        series=series_df,
        roll_log=roll_log_df,
        skipped_files=skipped_files or [],
    )
