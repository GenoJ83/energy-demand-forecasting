from typing import Sequence


def pinball_loss(y_true: Sequence[float], y_pred: Sequence[float], quantile: float = 0.9) -> float:
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must be in (0, 1)")
    losses = []
    for y, yhat in zip(y_true, y_pred):
        diff = y - yhat
        losses.append(max(quantile * diff, (quantile - 1.0) * diff))
    return round(sum(losses) / max(1, len(losses)), 6)


def wape(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    denom = sum(abs(y) for y in y_true)
    if denom <= 1e-12:
        return 0.0
    return round(sum(abs(y - yhat) for y, yhat in zip(y_true, y_pred)) / denom, 6)


def smape(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    vals = []
    for y, yhat in zip(y_true, y_pred):
        denom = abs(y) + abs(yhat)
        vals.append(0.0 if denom <= 1e-12 else 2.0 * abs(y - yhat) / denom)
    return round(sum(vals) / max(1, len(vals)), 6)
