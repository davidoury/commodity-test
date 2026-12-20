# Commodity Quantitative Portfolio Construction

Hands-on quantitative futures portfolio construction pipeline built on real individual commodity futures contracts.

## Setup

```bash
UV_PYTHON_INSTALL_DIR=.python uv venv --python 3.12
uv pip install scikit-learn scipy cvxpy numpy pandas matplotlib pyyaml pytest
```

## Raw Data

Place the 8 TurtleTrader individual-contract `.zip` archives (`cl.zip`, `ho.zip`, `gc.zip`, `si.zip`, `hg.zip`, `c.zip`, `s.zip`, `w.zip`) into `data/raw/`. Raw archives and generated outputs are excluded from Git via `.gitignore`.

## Phase 1: Data Preparation, Rolling & Stationarity

- **Roll trigger:** Strictly forward Open Interest crossover (with expiry fallback)
- **Gap adjustment:** Ratio (proportional) back-adjustment
- **Target series:** Single-contract log returns (`log_return`, with `simple_return` stored for portfolio P&L aggregation)

Run tests and Phase 1 pipeline:

```bash
.venv/bin/pytest -v
PYTHONPATH=src .venv/bin/python -m commodity_quant.phase1.pipeline
```
