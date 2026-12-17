"""CLI tool for walk-forward energy backtesting and multi-step quantile grid load forecasting."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from src.pipeline.backtest import FourierLagForecaster, generate_hourly_series, run_walk_forward_backtest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="energy-forecast", description="Smart Grid Energy Forecaster CLI")
    sub = parser.add_subparsers(dest="command")

    p_bt = sub.add_parser("backtest", help="Run chronological walk-forward backtest vs seasonal-naive")
    p_bt.add_argument("--days", type=int, default=90)
    p_bt.add_argument("--folds", type=int, default=4)
    p_bt.add_argument("--horizon", type=int, default=24)
    p_bt.add_argument("--json", action="store_true")

    p_fc = sub.add_parser("forecast", help="Generate multi-horizon probabilistic forecast")
    p_fc.add_argument("--horizon", type=int, default=12)
    p_fc.add_argument("--days", type=int, default=60)
    p_fc.add_argument("--json", action="store_true")

    # Preserve legacy `--horizon` flag directly on root command
    parser.add_argument("--horizon", type=int, default=6, help="Forecast horizon in hours")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.command == "backtest":
        rep = run_walk_forward_backtest(days=args.days, n_folds=args.folds, horizon_h=args.horizon)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            sn = rep["seasonal_naive_24h"]
            ml = rep["fourier_lag_ridge"]
            print(f"Walk-Forward Backtest ({rep['folds']} folds x {rep['horizon_h']}h)")
            print(f"  Seasonal-Naive (t-24h): MAE={sn['mae_mw']:.2f} MW  RMSE={sn['rmse_mw']:.2f} MW  WAPE={sn['wape_pct']:.2f}%")
            print(f"  Fourier-Lag Ridge     : MAE={ml['mae_mw']:.2f} MW  RMSE={ml['rmse_mw']:.2f} MW  WAPE={ml['wape_pct']:.2f}%  80%-Cov={ml['interval_80_coverage_pct']:.1f}%")
            print(f"  Skill Over Naive      : +{rep['skill_over_naive_pct']:.1f}%")
        return 0

    days = getattr(args, "days", 60)
    series = generate_hourly_series(days=days, seed=42)
    model = FourierLagForecaster(alpha=5.0).fit(series)
    future_temps = np.full(args.horizon, float(series.temperature_c[-1]))
    preds = model.predict_recursive(series.demand_mw, start_hour=int(series.hours[-1]) + 1, future_temps=future_temps)
    if args.json:
        print(json.dumps({"horizon_h": args.horizon, "forecast": preds}, indent=2))
    else:
        print(f"Smart Grid Load Forecast (Horizon: {args.horizon}h)")
        for row in preds:
            print(f"  T+{row['horizon_h']:02d}h: {row['p50_mw']:6.2f} MW  (80% CI: [{row['p10_mw']:.2f}, {row['p90_mw']:.2f}])")
    return 0


if __name__ == "__main__":
    sys.exit(main())
