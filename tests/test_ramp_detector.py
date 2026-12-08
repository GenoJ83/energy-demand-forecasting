from src.domain_extensions.ramp_detector import detect_peak_ramps


def test_detect_peak_ramps():
    ramps = detect_peak_ramps([100.0, 108.0, 145.0, 140.0, 95.0], max_ramp_mw=30.0)
    assert ramps == [(2, 37.0), (4, -45.0)]
