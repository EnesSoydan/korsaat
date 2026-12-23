import numpy as np
import pytest

from korsaat.recall import hour_gap
from korsaat.temperature import rate_by_band, temperature_band, temperature_gap, year_gap

DATES = [
    f"{year}{month:02d}{day:02d}"
    for year, months in ((2020, (4, 5, 6)), (2021, (1, 2, 3)))
    for month in months
    for day in range(1, 29)
]
SECOND_YEAR = "20210101"


def record(chance):
    """Gerçektekine benzeyen yapay kayıt: ilk yıl sıcak, ikinci yıl soğuk; geceler hep daha serin.

    `chance(day, hour, celsius)` bir insanın bulunma olasılığını verir.
    """
    rng = np.random.default_rng(0)
    place, hours, _ = (axis.ravel() for axis in np.indices((len(DATES), 24, 6)))
    days = np.array(DATES)[place]
    of_the_day = rng.uniform(0, 26, len(DATES)) - 10 * (np.array(DATES) >= SECOND_YEAR)
    celsius = of_the_day[place] + 6 * np.sin((hours - 9) * np.pi / 12)  # en sıcak saat 15
    sizes = rng.integers(0, 3, len(days))
    return days, hours, sizes, celsius, rng.random(len(days)) < chance(days, hours, celsius)


def test_bands_change_at_the_written_limits():
    celsius = [-11.4, 0.9, 1, 5.9, 6, 9.9, 10, 14.9, 15, 29.1]
    assert temperature_band(celsius).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_a_drop_is_found_at_either_end():
    warm_is_harder = record(lambda day, hour, celsius: np.where(celsius < 15, 0.9, 0.6))
    best, worst, gap = temperature_gap(*warm_is_harder)
    assert (best, worst) == (0, 4)
    assert 0.25 < gap.low < 0.3 < gap.high < 0.35
    cold_is_harder = record(lambda day, hour, celsius: np.where(celsius < 1, 0.6, 0.9))
    assert temperature_gap(*cold_is_harder)[:2] == (4, 0)


def test_the_time_of_day_is_not_mistaken_for_temperature():
    people = record(lambda day, hour, celsius: np.where(hour < 6, 0.4, 0.9))
    days, _, sizes, celsius, found = people
    ignoring_time = hour_gap(days, temperature_band(celsius), sizes, found, only=(0, 4))
    assert (ignoring_time.best, ignoring_time.worst) == (4, 0)
    assert ignoring_time.gap.low > 0.1
    assert temperature_gap(*people).gap.low <= 0


def test_the_gate_compares_the_two_ends_of_the_chart():
    people = record(
        lambda day, hour, celsius: np.select([celsius < 1, celsius < 10], [0.8, 0.2], 0.7)
    )
    rates, (best, worst, gap) = rate_by_band(*people), temperature_gap(*people)
    assert list(rates) == [0, 1, 2, 3, 4]
    assert (best, worst) == (0, 4)  # en kötüsü ortadakiler, ama karara girmezler
    assert gap.value == pytest.approx(rates[0].value - rates[4].value)


def test_a_camera_change_between_the_years_is_noticed():
    changed = record(lambda day, hour, celsius: np.where(day < SECOND_YEAR, 0.6, 0.9))
    assert temperature_gap(*changed).gap.low > 0.1  # sıcaklık farkı sanılıp kapıdan geçerdi
    best, worst, gap = year_gap(*changed)
    assert (best, worst) == (1, 0)
    assert gap.value == pytest.approx(0.3, abs=0.03)


def test_a_true_temperature_effect_does_not_look_like_a_camera_change():
    warm_is_harder = record(lambda day, hour, celsius: np.where(celsius < 15, 0.9, 0.6))
    assert year_gap(*warm_is_harder).gap.value < 0.03
