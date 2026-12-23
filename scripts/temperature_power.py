"""İkinci sorunun kapısı ne kadar küçük bir farkı görebilir? Ölçümden önce hesaplanır.

    uv run scripts/temperature_power.py

Yöntem scripts/gate_power.py ile aynı: günler, sıcaklıklar ve insanlar gerçek, kimin bulunduğu
uydurma. Bu kez yakalama oranı en soğuk parçadan en sıcağa doğru eşit adımlarla düşürülür. İki yıl
arasına hiçbir fark konmaz; ikinci şartın boş yere durdurup durdurmadığı da böylece görülür.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial

import numpy as np
from gate_power import (
    CASES,
    DATA,
    EQUAL_REPEATS,
    REPEATS,
    gate_people,
    gate_thresholds,
    log_share,
    make_up,
)

from korsaat.ltd import read_tables, read_temperatures
from korsaat.runs import Run
from korsaat.temperature import (
    CONFIDENCE,
    LIMITS,
    SHARED,
    WARMEST,
    alike,
    temperature_band,
    temperature_gap,
    year_gap,
)

GAPS = (0.10, 0.15, 0.175, 0.20, 0.25)
CASE = CASES["observed"]


def main() -> None:
    thresholds = gate_thresholds("sicaklik")
    params = {"thresholds": thresholds, "case": CASE, "limits": LIMITS, "shared": SHARED}
    params["confidence"] = CONFIDENCE
    with Run("sicaklik-gucu", params=params, seed=0) as run:
        run.log(**describe())  # sıcaklık tablosu yoksa burada, tek süreçte yazılır
        for name in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / name)
        with ProcessPoolExecutor() as pool:
            for gap in (0.0, *GAPS):
                repeats = range(REPEATS if gap else EQUAL_REPEATS)
                lows, between_years = np.array(list(pool.map(partial(gate_values, gap), repeats))).T
                same_years = between_years <= thresholds["year_gap"]
                key = f"gap_{gap * 100:g}".replace(".", "_")
                if not gap:
                    log_share(run, f"{key}_claim", lows > 0)
                passed = lows >= thresholds["temperature_gap_low"]
                log_share(run, f"{key}_pass", passed & same_years)
                log_share(run, f"{key}_years_stop", ~same_years)


def gate_values(gap: float, seed: int) -> tuple[float, float]:
    """Sıcakla soğuk arasına `gap` kadar fark koyar, kapının baktığı iki sayıyı ölçer."""
    people, (days, celsius) = gate_people(), gate_weather()
    drop = gap * temperature_band(celsius) / WARMEST
    found = make_up(np.array(CASE.rates)[people.size] - drop, CASE.spread, seed)
    seen = days, people.hour, people.size, celsius, found
    return temperature_gap(*seen, seed).gap.low, year_gap(*seen, seed).gap.value


@cache
def gate_weather() -> tuple[np.ndarray, np.ndarray]:
    """Kapı ölçümüne giren her insanın görüldüğü gün ve o andaki hava sıcaklığı."""
    labels, _ = read_tables(DATA)
    frame = gate_people().frame
    return labels.days[frame], read_temperatures(DATA, labels.names)[frame]


def describe() -> dict[str, float]:
    """Sıcaklık parçalarına ve iki yıla kaç gün, kaç insan düştüğü."""
    people, (days, celsius) = gate_people(), gate_weather()
    bands, cells = temperature_band(celsius), alike(people.hour, people.size)
    first_year = days < "20210101"
    numbers = {}
    for band in range(WARMEST + 1):
        here = bands == band
        by_cell = [len(np.unique(days[here & (cells == cell)])) for cell in np.unique(cells)]
        numbers |= {
            f"band_{band}_people": here.sum(),
            f"band_{band}_days_2020": len(np.unique(days[here & first_year])),
            f"band_{band}_days_2021": len(np.unique(days[here & ~first_year])),
            f"band_{band}_sparsest_days": min(by_cell),
        }
    shared = (celsius >= SHARED[0]) & (celsius < SHARED[1])
    warmth = [celsius[shared & year].mean() for year in (first_year, ~first_year)]
    return numbers | {"shared_2020_warmer_by": warmth[0] - warmth[1]}


if __name__ == "__main__":
    main()
