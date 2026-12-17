"""End-to-end chronological leakage, baseline skill, serialization, and CLI tests for energy-demand-forecasting."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

from src.pipeline.backtest import FourierLagForecaster, generate_hourly_series, run_walk_forward_backtest


def test_walk_forward_folds_are_strictly_chronological_and_beat_naive():
    rep = run_walk_forward_backtest(days=75, n_folds=3, horizon_h=24, seed=42)
    for b in rep["fold_bounds"]:
        assert b["train_end_idx"] < b["test_start_idx"] <= b["test_end_idx"]
    assert rep["fourier_lag_ridge"]["mae_mw"] < rep["seasonal_naive_24h"]["mae_mw"]
    assert rep["skill_over_naive_pct"] > 10.0


def test_quantile_ordering_and_model_roundtrip(tmp_path):
    series = generate_hourly_series(days=45, seed=9)
    model = FourierLagForecaster(alpha=5.0).fit(series)
    path = model.save_json(tmp_path / "energy_model.json")
    reloaded = FourierLagForecaster.load_json(path)

    temps = np.array([19.5, 20.0, 22.0, 24.5, 21.0, 18.0])
    p1 = model.predict_recursive(series.demand_mw, int(series.hours[-1]) + 1, temps)
    p2 = reloaded.predict_recursive(series.demand_mw, int(series.hours[-1]) + 1, temps)
    assert p1 == p2
    for row in p1:
        assert row["p10_mw"] <= row["p50_mw"] <= row["p90_mw"]


def test_energy_cli_backtest_and_forecast_json():
    bt = subprocess.run(
        [sys.executable, "-m", "src.cli.forecast_cli", "backtest", "--days", "60", "--folds", "2", "--horizon", "12", "--json"],
        capture_output=True, text=True, check=True,
    )
    bt_data = json.loads(bt.stdout)
    assert bt_data["skill_over_naive_pct"] > 5.0

    fc = subprocess.run(
        [sys.executable, "-m", "src.cli.forecast_cli", "forecast", "--horizon", "6", "--json"],
        capture_output=True, text=True, check=True,
    )
    fc_data = json.loads(fc.stdout)
    assert len(fc_data["forecast"]) == 6
