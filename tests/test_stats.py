import numpy as np
import pytest
from scipy.stats import spearmanr

from korsaat.stats import day_bootstrap, rank_agreement, rate_interval, trials_for_margin


def found_share(counts):
    return counts[..., 0] / counts[..., 1]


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
    by_day = day_bootstrap([[0, 100], [100, 100]] * 10, found_share)
    by_frame = rate_interval(1000, 2000)
    assert by_day.value == by_frame.value == 0.5
    assert by_day.high - by_day.low > 5 * (by_frame.high - by_frame.low)


def test_few_days_still_contain_the_truth_often_enough(monkeypatch):
    # Az gün payı eklenmeseydi 12 günlük aralık gerçeği ancak %90 dolayında içerirdi.
    monkeypatch.setattr("korsaat.stats.RESAMPLES", 2000)
    rng = np.random.default_rng(3)
    inside = 0
    for _ in range(400):
        chance = rng.beta(8, 2, size=12)  # günden güne değişen, ortalaması 0,8 olan yakalama
        hits = rng.binomial(25, chance)
        _, low, high = day_bootstrap(np.stack([hits, np.full(12, 25)], axis=1), found_share)
        inside += low <= 0.8 <= high
    assert inside / 400 >= 0.92


def test_days_without_people_are_ignored():
    days = [[3, 4]] * 6 + [[4, 4]] * 6
    assert day_bootstrap(days + [[0, 0]] * 5, found_share) == day_bootstrap(days, found_share)


def test_too_few_days_are_refused():
    with pytest.raises(ValueError, match="en az 10"):
        day_bootstrap([[3, 5], [4, 5]], found_share)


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


def test_more_draws_do_not_narrow_the_interval():
    rng = np.random.default_rng(0)
    counts = np.column_stack([rng.integers(0, 21, 60), np.full(60, 20)])

    def rate(total):
        return total[..., 0] / total[..., 1]

    few, many = (day_bootstrap(counts, rate, draws=draws) for draws in (2_000, 50_000))
    assert few != many
    assert few.high - few.low == pytest.approx(many.high - many.low, rel=0.1)
