from src.domain_extensions.forecast_metrics import pinball_loss, smape, wape
from src.domain_extensions.fourier_calendar import FourierCalendarEncoder


def test_fourier_periodicity():
    enc = FourierCalendarEncoder(period=24.0, harmonics=2)
    assert enc.encode(0.0) == enc.encode(24.0)


def test_quantile_and_percentage_metrics():
    y = [100.0, 200.0, 300.0]
    yhat = [110.0, 190.0, 300.0]
    assert pinball_loss(y, yhat, quantile=0.5) == round((10.0 * 0.5 + 10.0 * 0.5) / 3.0, 6)
    assert wape(y, yhat) == round(20.0 / 600.0, 6)
    assert smape(y, yhat) > 0.0
