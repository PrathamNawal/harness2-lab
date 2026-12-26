import pytest

from evals.stats import outcomes, paired_diff, pass_rate


def test_pass_rate_weighs_cases_equally():
    assert pass_rate({"x": [True], "y": [False, False, False]}) == 0.5


def test_paired_diff_direction_and_interval():
    before = {f"c{i}": [False, False] for i in range(10)}
    after = {f"c{i}": [True, i % 2 == 0] for i in range(10)}
    diff, low, high = paired_diff(before, after)
    assert diff == pytest.approx(0.75)
    assert 0 < low <= diff <= high <= 1
    assert paired_diff(before, after) == (diff, low, high)  # seeded


def test_no_difference_includes_zero():
    a = {"x": [True, False], "y": [False, True], "z": [True, True]}
    diff, low, high = paired_diff(a, a)
    assert diff == 0 and low <= 0 <= high


def test_refuses_errors_and_mismatched_cases():
    with pytest.raises(ValueError, match="errored"):
        outcomes({"results": [{"id": "x", "all_passed": False, "error": "boom"}]})
    with pytest.raises(ValueError):
        pass_rate({"x": [True, None]})
    with pytest.raises(ValueError, match="different cases"):
        paired_diff({"x": [True]}, {"y": [True]})
