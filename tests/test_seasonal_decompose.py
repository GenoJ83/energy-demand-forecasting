from src.domain_extensions.seasonal_decompose import AdditiveSeasonalDecomposer


def test_additive_decomposition_reconstructs_series():
    series = [100.0 + 0.5 * i + (10.0 if i % 4 == 0 else -3.3333) for i in range(16)]
    dec = AdditiveSeasonalDecomposer(period=4).decompose(series)
    for y, t, s, r in zip(series, dec["trend"], dec["seasonal"], dec["residual"]):
        assert abs((t + s + r) - y) < 1e-9
