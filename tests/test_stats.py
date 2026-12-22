import numpy as np
import pytest
from scipy.stats import spearmanr

from korsaat.stats import clustered_rate, rank_agreement, rate_interval, trials_for_margin


def test_trials_needed_per_point():
    assert trials_for_margin(0.10) == 97


def test_perfect_score_still_leaves_doubt():
    value, low, high = rate_interval(29, 29)
    assert (value, high) == (1, 1)
    assert low == pytest.approx(0.881, abs=1e-3)


def test_rate_interval_contains_the_truth_often_enough():
    hits = np.random.default_rng(1).binomial(40, 0.8, size=2000)
    intervals = [rate_interval(int(h), 40) for h in hits]
    assert np.mean([low <= 0.8 <= high for _, low, high in intervals]) >= 0.95


def test_repeated_frames_do_not_count_as_evidence():
    # 20 gün, her günün 100 karesi birbirinin aynısı: aslında 20 gözlem var, 2000 değil
    days = np.array([0, 1] * 10)
    by_day = clustered_rate(days * 100, np.full(20, 100))
    by_frame = rate_interval(1000, 2000)
    assert by_day.value == by_frame.value == 0.5
    assert by_day.high - by_day.low > 5 * (by_frame.high - by_frame.low)


def test_days_without_people_are_ignored():
    hits, seen = np.full(12, 3), np.full(12, 4)
    with_empty_days = clustered_rate(np.append(hits, [0, 0]), np.append(seen, [0, 0]))
    assert with_empty_days == clustered_rate(hits, seen)


def test_too_few_days_are_refused():
    with pytest.raises(ValueError, match="en az 10"):
        clustered_rate([3, 4], [5, 5])


def test_rank_agreement_matches_scipy():
    rng = np.random.default_rng(2)
    predicted = rng.random(60)
    observed = predicted + rng.normal(0, 0.3, 60)
    value, low, high = rank_agreement(predicted, observed)
    assert value == pytest.approx(spearmanr(predicted, observed).statistic)
    assert low < value < high


def test_constant_map_is_refused():
    with pytest.raises(ValueError, match="aynı"):
        rank_agreement(np.full(20, 0.5), np.arange(20))
