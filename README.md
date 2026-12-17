# Smart Grid Energy Demand Forecasting

[![CI](https://github.com/GenoJ83/energy-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/GenoJ83/energy-demand-forecasting/actions)
[![Release](https://img.shields.io/badge/release-v1.1.0-brightgreen)](https://github.com/GenoJ83/energy-demand-forecasting/releases/tag/v1.1.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-oriented **hourly electrical load forecasting** framework featuring **strictly causal lag, Fourier harmonic, and thermal-deviation features**, **expanding-window walk-forward backtesting** against a 24-hour Seasonal-Naive baseline, **conformal `p10`/`p50`/`p90` prediction intervals**, and an interactive CLI.

---

## Table of Contents

- [Forecasting Methodology](#forecasting-methodology)
- [Backtest Architecture](#backtest-architecture)
- [Installation & Setup](#installation--setup)
- [CLI Usage & Examples](#cli-usage--examples)
- [Captured Walk-Forward Backtest Results](#captured-walk-forward-backtest-results)
- [Feature Engineering & Uncertainty Intervals](#feature-engineering--uncertainty-intervals)
- [Project Structure](#project-structure)
- [Testing, Linting & CI Quality Gates](#testing-linting--ci-quality-gates)
- [Contributing & Security](#contributing--security)

---

## Forecasting Methodology

Electrical load exhibits overlapping **24-hour diurnal cycles**, **168-hour weekly cycles**, slow secular drift, and **nonlinear V-shaped thermal response** ($|T - 20^\circ\text{C}|$) driven by heating and cooling demand.

`FourierLagForecaster` (`src/pipeline/backtest.py`) guarantees **zero future target leakage**:
- Every feature vector at target hour $t$ reads only historical demand up to $t - 1$ (`lag1`, `lag24`, `lag168`, trailing 24-hour mean), deterministic calendar Fourier harmonics ($\sin/\cos$ at 24h, 12h, and 7d periods), and temperature deviation $|T_t - 20^\circ\text{C}|$.
- Multi-step horizons (`T+1h` to `T+24h`) roll forward recursively using prior predicted `p50` values as autoregressive inputs.
- Empirical residual quantiles ($q_{0.10}, q_{0.90}$) calibrated on training residuals widen smoothly across horizon $h$ via $\sqrt{1 + 0.12(h - 1)}$ to produce well-calibrated `80%` prediction intervals.

---

## Backtest Architecture

```mermaid
flowchart LR
    Series["Hourly Load & Temperature Series (90 Days)"] --> Folds["Expanding-Window Walk-Forward Folds (train_end < test_start)"]
    Folds --> Naive["Baseline: Seasonal-Naive (t - 24h)"]
    Folds --> Model["FourierLagForecaster (Causal Ridge + Conformal Quantiles)"]
    Naive --> Compare["Skill Score, MAE, RMSE, WAPE, Pinball Loss & 80% CI Coverage"]
    Model --> Compare
    Model --> Artifact["JSON Model Artifact"]
    Artifact --> CLI["energy-forecast CLI (backtest | forecast)"]
```

---

## Installation & Setup

```bash
git clone https://github.com/GenoJ83/energy-demand-forecasting.git
cd energy-demand-forecasting

python3 -m venv .venv
source .venv/bin/activate

# Core NumPy forecasting runtime + dev tooling
pip install -e ".[dev]"

# Optional: LightGBM / statsmodels extensions
pip install -r requirements.txt
```

---

## CLI Usage & Examples

### 1. Run Chronological Walk-Forward Backtest

```bash
# 4 expanding folds x 24-hour horizon vs. Seasonal-Naive baseline
python -m src.cli.forecast_cli backtest --days 90 --folds 4 --horizon 24

# Machine-readable JSON report
python -m src.cli.forecast_cli backtest --days 90 --folds 4 --horizon 24 --json
```

### 2. Generate Multi-Step Probabilistic Forecast (`p10` / `p50` / `p90`)

```bash
# 12-hour probabilistic forecast table
python -m src.cli.forecast_cli forecast --horizon 12

# JSON output for downstream grid dispatchers
python -m src.cli.forecast_cli forecast --horizon 24 --json
```

### CLI Options Reference

| Subcommand | Flag | Default | Description |
|---|---|---|---|
| `backtest` | `--days` | `90` | Historical series length in days |
| `backtest` | `--folds` | `4` | Number of expanding chronological evaluation folds |
| `backtest` | `--horizon` | `24` | Forecast horizon per fold (hours) |
| `backtest` | `--json` | `False` | Emit complete backtest metrics as JSON |
| `forecast` | `--horizon` | `12` | Multi-step recursive forecast horizon (hours) |
| `forecast` | `--days` | `60` | Training history window (days) |
| `forecast` | `--json` | `False` | Emit horizon `p10`/`p50`/`p90` schedule as JSON |

---

## Captured Walk-Forward Backtest Results

### Captured Output (`90 days`, `4 folds x 24h`, `v1.1.0`)

```text
Walk-Forward Backtest (4 folds x 24h)
  Seasonal-Naive (t-24h): MAE=25.65 MW  RMSE=30.86 MW  WAPE=4.35%
  Fourier-Lag Ridge     : MAE=8.66 MW  RMSE=11.13 MW  WAPE=1.47%  80%-Cov=92.7%
  Skill Over Naive      : +66.2%
```

| Model | MAE (MW) | RMSE (MW) | WAPE (%) | 80% Interval Coverage | Skill vs. Seasonal-Naive |
|---|---:|---:|---:|---:|---:|
| Seasonal-Naive (`t - 24h`) | 25.65 | 30.86 | 4.35% | — | Baseline |
| **Fourier-Lag Ridge** | **8.66** | **11.13** | **1.47%** | **92.7%** | **+66.2%** |

---

## Feature Engineering & Uncertainty Intervals

| Feature Group | Features | Purpose |
|---|---|---|
| **Autoregressive Lags** | `lag_1h`, `lag_24h`, `lag_168h`, `rolling_mean_24h` | Short-term inertia + daily/weekly level tracking |
| **Fourier Calendar** | $\sin/\cos(2\pi h/24)$, $\sin/\cos(4\pi h/24)$, $\sin/\cos(2\pi d/7)$ | Smooth double-peak diurnal & weekday/weekend profiles |
| **Thermal Response** | $|\text{temperature\_c} - 20.0|$ | Captures both HVAC cooling and heating load surges |
| **Conformal Intervals** | Horizon-scaled empirical `q10`/`q90` residuals | Guarantees `p10 <= p50 <= p90` probabilistic bounds |

---

## Project Structure

```text
energy-demand-forecasting/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   └── workflows/ci.yml              # Python 3.10–3.12 matrix (Ruff, Mypy, Pytest + Coverage)
├── src/
│   ├── cli/forecast_cli.py           # `energy-forecast` CLI (`backtest`, `forecast`)
│   ├── pipeline/backtest.py          # Causal FourierLagForecaster & walk-forward backtester
│   ├── data/generator.py             # Hourly electrical load simulator
│   ├── models/forecaster.py          # LightGBM/scikit-learn forecaster pipeline
│   └── domain_extensions/            # Seasonal decomposition, Fourier calendar, ramp detector, pinball/WAPE
├── tests/
│   └── test_e2e_backtest_and_cli.py  # Chronological fold, skill, quantile & CLI tests
└── pyproject.toml
```

---

## Testing, Linting & CI Quality Gates

```bash
ruff check src/pipeline/backtest.py src/cli/forecast_cli.py tests/test_e2e_backtest_and_cli.py
mypy src/pipeline/backtest.py src/cli/forecast_cli.py
PYTHONPATH=. pytest --cov=src/pipeline --cov-report=term-missing tests/
```

---

## Contributing & Security

- Contribution guide: [CONTRIBUTING.md](CONTRIBUTING.md)
- Security policy: [SECURITY.md](SECURITY.md)
- License: [MIT License](LICENSE)
