from typing import Dict, List, Sequence


class AdditiveSeasonalDecomposer:
    """Decomposes a periodic load series into trend, seasonal, and residual components."""

    def __init__(self, period: int = 24) -> None:
        if period < 2:
            raise ValueError("period must be >= 2")
        self.period = period

    def decompose(self, series: Sequence[float]) -> Dict[str, List[float]]:
        n = len(series)
        if n < self.period:
            raise ValueError("series length must be >= period")
        half = self.period // 2
        trend: List[float] = []
        for i in range(n):
            lo = max(0, i - half)
            hi = min(n, i + half + 1)
            trend.append(sum(series[lo:hi]) / (hi - lo))
        detrended = [y - t for y, t in zip(series, trend)]
        season_means = []
        for pos in range(self.period):
            vals = detrended[pos::self.period]
            season_means.append(sum(vals) / len(vals))
        mean_offset = sum(season_means) / self.period
        season_means = [s - mean_offset for s in season_means]
        seasonal = [season_means[i % self.period] for i in range(n)]
        residual = [y - t - s for y, t, s in zip(series, trend, seasonal)]
        return {"trend": trend, "seasonal": seasonal, "residual": residual}
