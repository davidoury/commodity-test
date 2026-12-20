"""Loader for raw individual commodity futures contracts from TurtleTrader .zip archives."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# Standard CME/CBOT/NYMEX/COMEX futures delivery month codes
MONTH_CODES: Dict[str, int] = {
    "F": 1,   # January
    "G": 2,   # February
    "H": 3,   # March
    "J": 4,   # April
    "K": 5,   # May
    "M": 6,   # June
    "N": 7,   # July
    "Q": 8,   # August
    "U": 9,   # September
    "V": 10,  # October
    "X": 11,  # November
    "Z": 12,  # December
}


@dataclass(frozen=True)
class ContractData:
    """Single futures delivery contract with chronological daily OHLCV + Open Interest."""

    symbol: str
    code: str               # e.g. "CL90H"
    delivery_year: int      # e.g. 1990
    delivery_month: int     # e.g. 3
    df: pd.DataFrame        # DatetimeIndex, columns: open, high, low, close, volume, open_interest

    @property
    def expiry_key(self) -> Tuple[int, int]:
        return (self.delivery_year, self.delivery_month)

    @property
    def first_date(self) -> pd.Timestamp:
        return self.df.index[0]

    @property
    def last_date(self) -> pd.Timestamp:
        return self.df.index[-1]


def parse_contract_filename(symbol: str, filename: str) -> Tuple[str, int, int] | None:
    """Parse a contract filename like 'CL90H.txt' into (code, year, month).

    Returns None for stray/non-matching files (such as Cocoa CC02U/CC02Z inside c.zip
    or duplicate GC001F inside gc.zip).
    """
    base = Path(filename).stem.upper()
    pattern = rf"^({re.escape(symbol.upper())})(\d{{2}})([FGHJKMNQUVXZ])$"
    match = re.match(pattern, base)
    if not match:
        return None

    _, yy_str, month_code = match.groups()
    yy = int(yy_str)
    # Archive spans 1959..2002; treat >= 50 as 19xx and < 50 as 20xx
    year = 1900 + yy if yy >= 50 else 2000 + yy
    month = MONTH_CODES[month_code]
    return base, year, month


def _parse_contract_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Parse either headerless YYMMDD or headered MM/DD/YYYY TurtleTrader contract CSV."""
    text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return pd.DataFrame()

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return pd.DataFrame()

    first_token = lines[0].split(",")[0].strip().strip('"')
    has_header = not (first_token.isdigit() or "/" in first_token)
    body = "\n".join(lines[1:] if has_header else lines)
    if not body:
        return pd.DataFrame()

    df = pd.read_csv(
        io.StringIO(body),
        header=None,
        names=["date", "open", "high", "low", "close", "volume", "open_interest"],
        dtype={"date": str},
    )

    date_str = df["date"].str.strip().str.strip('"')
    if date_str.iloc[0].isdigit() and len(date_str.iloc[0]) == 6:
        yy = date_str.str.slice(0, 2).astype(int)
        yyyy = yy.where(yy < 50, 1900 + yy).where(yy >= 50, 2000 + yy)
        iso = yyyy.astype(str) + date_str.str.slice(2, 6)
        df["date"] = pd.to_datetime(iso, format="%Y%m%d", errors="coerce")
    else:
        df["date"] = pd.to_datetime(date_str, format="%m/%d/%Y", errors="coerce")

    for col in ["open", "high", "low", "close", "volume", "open_interest"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date", "close"])
    df = df[df["close"] > 0]
    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    df["open_interest"] = df["open_interest"].fillna(0.0).clip(lower=0.0)
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    df = df.set_index("date")
    return df


def load_commodity_contracts(
    symbol: str,
    zip_path: str | Path,
) -> Tuple[List[ContractData], List[str]]:
    """Load all valid individual contracts from a TurtleTrader .zip archive.

    Returns:
        (contracts_sorted_by_expiry, skipped_filenames)
    """
    zip_path = Path(zip_path)
    contracts: List[ContractData] = []
    skipped: List[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in sorted(zf.namelist()):
            if member.endswith("/"):
                continue
            parsed = parse_contract_filename(symbol, member)
            if parsed is None:
                skipped.append(member)
                continue

            code, year, month = parsed
            raw_bytes = zf.read(member)
            df = _parse_contract_csv(raw_bytes)
            if df.empty:
                skipped.append(member)
                continue

            contracts.append(
                ContractData(
                    symbol=symbol.upper(),
                    code=code,
                    delivery_year=year,
                    delivery_month=month,
                    df=df,
                )
            )

    contracts.sort(key=lambda c: c.expiry_key)
    return contracts, skipped
