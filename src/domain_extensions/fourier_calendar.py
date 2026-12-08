import math
from typing import Dict


class FourierCalendarEncoder:
    """Encodes cyclic time indices (hour-of-day, day-of-year) into Fourier sine/cosine harmonics."""

    def __init__(self, period: float, harmonics: int = 2) -> None:
        self.period = period
        self.harmonics = harmonics

    def encode(self, index: float) -> Dict[str, float]:
        features: Dict[str, float] = {}
        for k in range(1, self.harmonics + 1):
            angle = 2.0 * math.pi * k * index / self.period
            features[f"sin_{k}"] = round(math.sin(angle), 6)
            features[f"cos_{k}"] = round(math.cos(angle), 6)
        return features
