from typing import List, Sequence, Tuple


def detect_peak_ramps(load_mw: Sequence[float], max_ramp_mw: float) -> List[Tuple[int, float]]:
    """Identifies consecutive timesteps where grid demand ramp exceeds safe threshold."""
    alerts: List[Tuple[int, float]] = []
    for i in range(1, len(load_mw)):
        delta = load_mw[i] - load_mw[i - 1]
        if abs(delta) >= max_ramp_mw:
            alerts.append((i, round(delta, 3)))
    return alerts
