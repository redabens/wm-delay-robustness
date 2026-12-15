import numpy as np
import pytest

from wmdelay.bootstrap import bootstrap_ci, median, paired_bootstrap_diff, success_rate


def test_success_rate_interval_contains_estimate_and_is_reproducible():
    succ = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    a = bootstrap_ci(succ, success_rate, n_resamples=2000, seed=3)
    b = bootstrap_ci(succ, success_rate, n_resamples=2000, seed=3)
    assert a == b
    assert a.estimate == pytest.approx(0.8)
    assert 0.0 <= a.low <= a.estimate <= a.high <= 1.0
    assert a.low < 0.8 < a.high


def test_constant_values_give_a_zero_width_interval():
    ci = bootstrap_ci([1.0] * 10, success_rate, n_resamples=500)
    assert (ci.low, ci.estimate, ci.high) == (1.0, 1.0, 1.0)


def test_median_statistic_is_row_wise():
    x = np.array([[1.0, 2.0, 30.0], [4.0, 5.0, 6.0]])
    assert median(x).tolist() == [2.0, 5.0]
    assert bootstrap_ci([0.5, 1.0, 40.0], median, n_resamples=500).estimate == 1.0


def test_paired_difference_cancels_shared_episodes():
    ref = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]
    # Identical runs: the paired difference is exactly 0 on every resample.
    same = paired_bootstrap_diff(ref, ref, success_rate, n_resamples=500)
    assert (same.low, same.estimate, same.high) == (0.0, 0.0, 0.0)
    # Two extra failures on episodes that succeeded in the reference.
    worse = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
    d = paired_bootstrap_diff(worse, ref, success_rate, n_resamples=2000)
    assert d.estimate == pytest.approx(-0.2)
    assert d.high <= 0.0  # the paired run can never do better than the reference here


def test_paired_difference_needs_the_same_number_of_episodes():
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1, 0], [1, 0, 1])


def test_invalid_arguments():
    with pytest.raises(ValueError):
        bootstrap_ci([], success_rate)
    with pytest.raises(ValueError):
        bootstrap_ci([1, 0], success_rate, level=1.5)
    with pytest.raises(ValueError):
        bootstrap_ci([1, 0], success_rate, n_resamples=0)
