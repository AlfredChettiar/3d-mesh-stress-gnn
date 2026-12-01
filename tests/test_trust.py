import math

from src.trust import TrustConfig, check_roles, ensemble_stamp, fit_floor, grade, peak_band_pct


def test_band_is_floor_and_spread_in_quadrature():
    assert peak_band_pct(0.0, 4.0) == 4.0
    assert peak_band_pct(1.0, 0.0, z=2.0) == 2.0
    assert math.isclose(peak_band_pct(1.5, 2.0, z=2.0), 13 ** 0.5)


def test_floor_reaches_target_coverage():
    errs = [0.5, -1.0, 1.5, -2.0, 2.5, 3.0, -3.5, 4.0, 6.0, -8.0]
    spreads = [0.2] * 10
    cfg = TrustConfig(coverage=0.8)
    f = fit_floor(errs, spreads, cfg)
    inside = sum(abs(e) <= peak_band_pct(s, f, cfg.z) + 1e-12 for e, s in zip(errs, spreads))
    assert inside / len(errs) >= cfg.coverage
    assert fit_floor(errs, spreads, TrustConfig(coverage=0.5)) < f   # smaller floor for lower coverage


def test_spread_that_already_covers_the_error_needs_no_floor():
    assert fit_floor([1.0, -1.0, 0.5], [1.0, 1.0, 1.0], TrustConfig(coverage=0.5)) == 0.0


def test_too_few_cases_for_coverage_raises():
    try:
        fit_floor([1.0, 2.0], [0.1, 0.1], TrustConfig(coverage=0.9))
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_shared_bias_no_longer_graded_high():
    # tight spread, 8 % peak error: HIGH from spread alone, not once a 5 %+ floor is applied
    assert grade(peak_band_pct(0.3, 0.0), []) == "HIGH"
    assert grade(peak_band_pct(0.3, 5.5), []) == "MEDIUM"
    assert grade(peak_band_pct(0.3, 11.0), []) == "LOW"
    assert grade(1.0, ["outside training range"]) == "LOW"


def test_check_roles_rejects_blind_cases():
    cases = {"d1": {"a": {"role": "val"}, "b": {"role": "test"}}}
    check_roles(["a"], cases)
    try:
        check_roles(["a", "b"], cases)
    except ValueError as e:
        assert "b" in str(e)
        return
    raise AssertionError("expected ValueError")


def test_ensemble_stamp():
    assert ensemble_stamp("/k/runs/all/transolver/20261201-025624_9ddb83b_seed3/model.pt") == "20261201-025624_9ddb83b"
    assert ensemble_stamp(r"C:\r\x_abc_seed0\model.pt") == "x_abc"
