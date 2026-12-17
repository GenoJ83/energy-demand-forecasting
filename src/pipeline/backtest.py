"""Rolling-origin walk-forward backtester comparing Seasonal-Naive vs. Fourier-Lag-Thermal Ridge Forecaster."""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LoadSeries:
    hours: np.ndarray
    demand_mw: np.ndarray
    temperature_c: np.ndarray


def generate_hourly_series(days: int = 90, seed: int = 42) -> LoadSeries:
    """Deterministic hourly grid load series with daily/weekly seasonality and nonlinear thermal demand."""
    rng = np.random.default_rng(seed)
    n = days * 24
    hours = np.arange(n, dtype=np.int64)
    hod = hours % 24
    dow = (hours // 24) % 7
    doy = (hours // 24) % 365

    trend = np.linspace(500.0, 545.0, n)
    daily = 120.0 * np.sin(2.0 * np.pi * hod / 24.0) - 35.0 * np.cos(4.0 * np.pi * hod / 24.0)
    weekly = 45.0 * np.sin(2.0 * np.pi * dow / 7.0)
    temp = 18.0 + 10.0 * np.sin(2.0 * np.pi * doy / 365.0) + 4.0 * np.sin(2.0 * np.pi * hod / 24.0) + rng.normal(0.0, 2.0, n)
    thermal = 5.5 * np.abs(temp - 20.0)
    noise = rng.normal(0.0, 11.0, n)
    demand = np.round(trend + daily + weekly + thermal + noise, 2)
    return LoadSeries(hours=hours, demand_mw=demand, temperature_c=np.round(temp, 2))


def build_feature_row(history_mw: np.ndarray, hour_idx: int, temperature_c: float) -> np.ndarray:
    """Builds strictly causal features using only lags >= 1 (zero lookahead)."""
    lag1 = history_mw[-1]
    lag24 = history_mw[-24]
    lag168 = history_mw[-168]
    roll24 = float(np.mean(history_mw[-24:]))
    hod = hour_idx % 24
    dow = (hour_idx // 24) % 7
    return np.array([
        1.0,
        lag1,
        lag24,
        lag168,
        roll24,
        float(np.sin(2.0 * np.pi * hod / 24.0)),
        float(np.cos(2.0 * np.pi * hod / 24.0)),
        float(np.sin(4.0 * np.pi * hod / 24.0)),
        float(np.cos(4.0 * np.pi * hod / 24.0)),
        float(np.sin(2.0 * np.pi * dow / 7.0)),
        float(np.cos(2.0 * np.pi * dow / 7.0)),
        float(abs(temperature_c - 20.0)),
    ], dtype=np.float64)


class FourierLagForecaster:
    """Causal Ridge time-series forecaster with conformal residual quantile intervals."""

    MIN_HISTORY = 168

    def __init__(self, alpha: float = 5.0) -> None:
        self.alpha = alpha
        self.weights: np.ndarray | None = None
        self.q10_resid: float = -15.0
        self.q90_resid: float = 15.0

    def _design_matrix(self, series: LoadSeries, start_idx: int, end_idx: int) -> tuple[np.ndarray, np.ndarray]:
        rows = [
            build_feature_row(series.demand_mw[:t], int(series.hours[t]), float(series.temperature_c[t]))
            for t in range(start_idx, end_idx)
        ]
        return np.vstack(rows), series.demand_mw[start_idx:end_idx]

    def fit(self, series: LoadSeries, end_idx: int | None = None) -> FourierLagForecaster:
        end = len(series.demand_mw) if end_idx is None else end_idx
        if end <= self.MIN_HISTORY + 48:
            raise ValueError("Require at least 216 hourly observations to fit")
        X, y = self._design_matrix(series, self.MIN_HISTORY, end)
        reg = self.alpha * np.eye(X.shape[1])
        reg[0, 0] = 0.0  # do not regularize intercept
        self.weights = np.linalg.solve(X.T @ X + reg, X.T @ y)
        residuals = y - X @ self.weights
        self.q10_resid = float(np.quantile(residuals, 0.10))
        self.q90_resid = float(np.quantile(residuals, 0.90))
        return self

    def predict_recursive(self, history_mw: np.ndarray, start_hour: int, future_temps: np.ndarray) -> list[dict[str, float]]:
        if self.weights is None:
            raise RuntimeError("Forecaster is not fitted")
        buf = list(history_mw.astype(float))
        out: list[dict[str, float]] = []
        for step, temp_c in enumerate(future_temps):
            feat = build_feature_row(np.array(buf, dtype=np.float64), start_hour + step, float(temp_c))
            p50 = float(feat @ self.weights)
            # Horizon uncertainty widens gently with sqrt(step + 1)
            scale = float(np.sqrt(1.0 + 0.12 * step))
            p10 = p50 + self.q10_resid * scale
            p90 = p50 + self.q90_resid * scale
            buf.append(p50)
            out.append({
                "horizon_h": step + 1,
                "p10_mw": round(min(p10, p50), 2),
                "p50_mw": round(p50, 2),
                "p90_mw": round(max(p90, p50), 2),
            })
        return out

    def save_json(self, path: str | pathlib.Path) -> pathlib.Path:
        if self.weights is None:
            raise RuntimeError("Cannot save unfitted forecaster")
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "version": "1.1.0",
                    "alpha": self.alpha,
                    "weights": self.weights.tolist(),
                    "q10_resid": self.q10_resid,
                    "q90_resid": self.q90_resid,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load_json(cls, path: str | pathlib.Path) -> FourierLagForecaster:
        d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        m = cls(alpha=float(d["alpha"]))
        m.weights = np.array(d["weights"], dtype=np.float64)
        m.q10_resid = float(d["q10_resid"])
        m.q90_resid = float(d["q90_resid"])
        return m


def _pinball(y: np.ndarray, yhat: np.ndarray, q: float) -> float:
    err = y - yhat
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def run_walk_forward_backtest(days: int = 90, n_folds: int = 4, horizon_h: int = 24, seed: int = 42) -> dict[str, Any]:
    """Expanding-window walk-forward backtest comparing Seasonal-Naive (t-24h) vs FourierLagForecaster."""
    series = generate_hourly_series(days=days, seed=seed)
    total = len(series.demand_mw)
    first_cutoff = total - n_folds * horizon_h
    if first_cutoff < FourierLagForecaster.MIN_HISTORY + 72:
        raise ValueError("Series too short for requested folds and horizon")

    naive_errs: list[np.ndarray] = []
    model_errs: list[np.ndarray] = []
    actuals_all: list[np.ndarray] = []
    p10_all: list[np.ndarray] = []
    p50_all: list[np.ndarray] = []
    p90_all: list[np.ndarray] = []
    fold_bounds: list[dict[str, int]] = []

    for f in range(n_folds):
        cutoff = first_cutoff + f * horizon_h
        test_end = cutoff + horizon_h
        fold_bounds.append({"train_end_idx": cutoff - 1, "test_start_idx": cutoff, "test_end_idx": test_end - 1})

        model = FourierLagForecaster(alpha=5.0).fit(series, end_idx=cutoff)
        preds = model.predict_recursive(
            series.demand_mw[:cutoff],
            start_hour=int(series.hours[cutoff]),
            future_temps=series.temperature_c[cutoff:test_end],
        )
        y_true = series.demand_mw[cutoff:test_end]
        naive_pred = series.demand_mw[cutoff - 24 : test_end - 24]
        p10 = np.array([p["p10_mw"] for p in preds])
        p50 = np.array([p["p50_mw"] for p in preds])
        p90 = np.array([p["p90_mw"] for p in preds])

        actuals_all.append(y_true)
        naive_errs.append(y_true - naive_pred)
        model_errs.append(y_true - p50)
        p10_all.append(p10)
        p50_all.append(p50)
        p90_all.append(p90)

    y_all = np.concatenate(actuals_all)
    n_err = np.concatenate(naive_errs)
    m_err = np.concatenate(model_errs)

    naive_mae = float(np.mean(np.abs(n_err)))
    model_mae = float(np.mean(np.abs(m_err)))
    naive_rmse = float(np.sqrt(np.mean(n_err ** 2)))
    model_rmse = float(np.sqrt(np.mean(m_err ** 2)))
    denom = float(np.sum(np.abs(y_all)))
    naive_wape = float(np.sum(np.abs(n_err)) / max(denom, 1e-9) * 100.0)
    model_wape = float(np.sum(np.abs(m_err)) / max(denom, 1e-9) * 100.0)
    skill_pct = (1.0 - model_mae / max(naive_mae, 1e-9)) * 100.0

    p10_cat, p50_cat, p90_cat = np.concatenate(p10_all), np.concatenate(p50_all), np.concatenate(p90_all)
    coverage80 = float(np.mean((y_all >= p10_cat) & (y_all <= p90_cat)) * 100.0)

    return {
        "folds": n_folds,
        "horizon_h": horizon_h,
        "fold_bounds": fold_bounds,
        "seasonal_naive_24h": {"mae_mw": round(naive_mae, 2), "rmse_mw": round(naive_rmse, 2), "wape_pct": round(naive_wape, 2)},
        "fourier_lag_ridge": {
            "mae_mw": round(model_mae, 2),
            "rmse_mw": round(model_rmse, 2),
            "wape_pct": round(model_wape, 2),
            "pinball_p10": round(_pinball(y_all, p10_cat, 0.10), 2),
            "pinball_p50": round(_pinball(y_all, p50_cat, 0.50), 2),
            "pinball_p90": round(_pinball(y_all, p90_cat, 0.90), 2),
            "interval_80_coverage_pct": round(coverage80, 1),
        },
        "skill_over_naive_pct": round(skill_pct, 2),
    }
