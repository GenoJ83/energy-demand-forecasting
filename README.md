# Smart Grid Energy Demand Forecasting

[![CI](https://github.com/GenoJ83/energy-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/GenoJ83/energy-demand-forecasting/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Hourly electrical load forecasting toolkit with **strictly causal lag/Fourier/thermal features**, **expanding-window walk-forward backtesting**, **conformal `p10`/`p50`/`p90` prediction intervals**, and a **probabilistic CLI**.

## Key Capabilities

- **Walk-Forward Backtester (`src/pipeline/backtest.py`)**: Strictly chronological expanding folds (`train_end_idx < test_start_idx`) benchmarked against a 24-hour Seasonal-Naive baseline using MAE, RMSE, WAPE, Pinball loss, and 80% interval coverage.
- **Causal Fourier-Lag Forecaster**: Uses strictly past demand (`t-1`, `t-24`, `t-168`, rolling 24h mean), daily/weekly Fourier harmonics, and nonlinear heating/cooling degree deviations with JSON serialization.
- **CLI (`energy-forecast`)**: Run multi-fold backtests or multi-step probabilistic forecasts with table or `--json` output.

## Quickstart

```bash
pip install -e .

# Run 4-fold x 24h chronological walk-forward backtest
python -m src.cli.forecast_cli backtest --days 90 --folds 4 --horizon 24

# Generate a 12-hour probabilistic forecast
python -m src.cli.forecast_cli forecast --horizon 12
```

## Captured Walk-Forward Backtest (4 Folds x 24h, `v1.1.0`)

| Model | MAE (MW) | RMSE (MW) | WAPE (%) | 80% CI Coverage | Skill vs. Naive |
|---|---:|---:|---:|---:|---:|
| Seasonal-Naive (`t-24h`) | 25.65 | 30.86 | 4.35% | — | Baseline |
| **Fourier-Lag Ridge** | **8.66** | **11.13** | **1.47%** | **92.7%** | **+66.2%** |

## Running Tests & Quality Gates

```bash
ruff check src/pipeline/backtest.py src/cli/forecast_cli.py tests/test_e2e_backtest_and_cli.py
mypy src/pipeline/backtest.py src/cli/forecast_cli.py
pytest --cov=src/pipeline --cov-report=term-missing tests/
```
