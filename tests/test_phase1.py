"""Unit and integration tests for Phase 1 futures loading, OI rolling, and ratio adjustment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from commodity_quant.config import load_config
from commodity_quant.phase1.loader import ContractData, load_commodity_contracts, parse_contract_filename
from commodity_quant.phase1.roller import build_continuous_series


def _make_contract(
    symbol: str,
    code: str,
    year: int,
    month: int,
    dates: list[str],
    closes: list[float],
    ois: list[float],
) -> ContractData:
    df = pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [100.0] * len(dates),
            "open_interest": ois,
        },
        index=pd.to_datetime(dates),
    )
    df.index.name = "date"
    return ContractData(
        symbol=symbol,
        code=code,
        delivery_year=year,
        delivery_month=month,
        df=df,
    )


def test_parse_contract_filename_filters_strays():
    assert parse_contract_filename("CL", "CL90H.txt") == ("CL90H", 1990, 3)
    assert parse_contract_filename("CL", "CL02Z.TXT") == ("CL02Z", 2002, 12)
    # Stray Cocoa files in c.zip and duplicate in gc.zip must be rejected
    assert parse_contract_filename("C", "CC02U.TXT") is None
    assert parse_contract_filename("C", "CC02Z.TXT") is None
    assert parse_contract_filename("GC", "GC001F.txt") is None


def test_oi_crossover_single_contract_log_return_equals_ratio_adjusted():
    """Verify exact mathematical identity: single-contract log returns == ratio-adjusted log returns."""
    dates = ["2000-01-03", "2000-01-04", "2000-01-05", "2000-01-06", "2000-01-07"]

    # Front contract F: closes 100 -> 102 -> 104 (OI drops on Jan 5 so roll triggers at Jan 5 close)
    c_front = _make_contract(
        "CL", "CL00F", 2000, 1,
        dates[:4],
        closes=[100.0, 102.0, 104.0, 105.0],
        ois=[500.0, 400.0, 200.0, 50.0],
    )
    # Next contract G: trades at +10% contango (114.4 vs 104.0 on roll day Jan 5)
    c_next = _make_contract(
        "CL", "CL00G", 2000, 2,
        dates,
        closes=[110.0, 112.2, 114.4, 116.688, 115.52112],
        ois=[100.0, 250.0, 600.0, 800.0, 900.0],
    )

    res = build_continuous_series("CL", [c_front, c_next])
    s = res.series

    # Exactly 1 roll on 2000-01-05 from CL00F to CL00G
    assert len(res.roll_log) == 1
    assert res.roll_log.index[0] == pd.Timestamp("2000-01-05")
    assert res.roll_log.iloc[0]["from_contract"] == "CL00F"
    assert res.roll_log.iloc[0]["to_contract"] == "CL00G"
    assert res.roll_log.iloc[0]["reason"] == "oi_crossover"
    assert np.isclose(res.roll_log.iloc[0]["roll_ratio"], 114.4 / 104.0)

    # Expected strictly single-contract log returns:
    # Jan 4: CL00F (102/100)
    # Jan 5 (roll day): CL00F (104/102) -- NOT 114.4/102!
    # Jan 6: CL00G (116.688/114.4)
    # Jan 7: CL00G (115.52112/116.688)
    expected = np.array([
        np.log(102.0 / 100.0),
        np.log(104.0 / 102.0),
        np.log(116.688 / 114.4),
        np.log(115.52112 / 116.688),
    ])
    actual_single = s["log_return"].dropna().to_numpy()
    actual_ratio_adj = s["ratio_adj_log_return"].dropna().to_numpy()

    assert np.allclose(actual_single, expected, atol=1e-12)
    assert np.allclose(actual_ratio_adj, expected, atol=1e-12)
    # Most recent ratio-adjusted price must equal actual raw market price
    assert np.isclose(s["ratio_adj_close"].iloc[-1], s["raw_close"].iloc[-1])


def test_roll_is_strictly_forward_never_bounces_back():
    """Even if old contract's OI temporarily rebounds after a roll, never roll backward."""
    dates = ["2000-01-03", "2000-01-04", "2000-01-05", "2000-01-06"]
    c1 = _make_contract("CL", "CL00F", 2000, 1, dates, [20, 21, 22, 23], [500, 200, 900, 100])
    c2 = _make_contract("CL", "CL00G", 2000, 2, dates, [22, 23, 24, 25], [100, 400, 300, 600])

    res = build_continuous_series("CL", [c1, c2])
    assert len(res.roll_log) == 1
    assert list(res.series["active_contract"]) == ["CL00F", "CL00G", "CL00G", "CL00G"]


def test_real_crude_oil_archive_continuity():
    """Integration check on the real TurtleTrader cl.zip archive."""
    cfg = load_config(Path("config.yaml"))
    contracts, skipped = load_commodity_contracts("CL", cfg.raw_data_dir / "cl.zip")
    assert len(contracts) == 235
    assert skipped == []

    res = build_continuous_series(
        "CL",
        contracts,
        start_date=cfg.phase1.start_date,
        end_date=cfg.phase1.end_date,
    )
    df = res.series
    valid = df.dropna(subset=["log_return", "ratio_adj_log_return"])
    max_diff = np.max(np.abs(valid["log_return"] - valid["ratio_adj_log_return"]))
    assert max_diff < 1e-11
    assert len(res.roll_log) > 200
