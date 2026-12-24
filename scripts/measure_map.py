"""Kör nokta haritasını çıkarır ve sınar: kamera insanları hep aynı yerlerde mi kaçırıyor?

    uv run scripts/measure_map.py

Modelleri yeniden çalıştırmaz, ilk ölçümün sakladığı tahminleri okur. Kurallar docs/tasarim.md
dosyasında.
"""

import numpy as np
from measure_temperature import DATA, saved_guesses

from korsaat.ltd import Labels, read_tables, read_temperatures
from korsaat.recall import compare_frames, enters_gate
from korsaat.runs import Run
from korsaat.scene_map import (
    CELL,
    CONFIDENCE,
    HEIGHT_GROUPS,
    WARM,
    cell_rate,
    examine,
    foot_cell,
    map_cells,
    mean_by_day,
    rate_of_height,
    worst_elsewhere,
)

BLIND_BELOW = 0.5  # aralığı tümüyle bunun altında kalan hücre kör sayılır


def main() -> None:
    params = {"cell": CELL, "warm": WARM, "height_groups": HEIGHT_GROUPS}
    params |= {"confidence": CONFIDENCE, "blind_below": BLIND_BELOW}
    with Run("harita", gate="harita", params=params, seed=0) as run:
        labels, groups = read_tables(DATA)
        celsius = read_temperatures(DATA, labels.names)
        for name in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / name)
        guesses = saved_guesses(run, len(labels.names))
        run.log(**measure(labels, groups, celsius >= WARM, guesses))
        found = run.record["metrics"]
        for name in ("map_agreement_halves", "map_gain_low"):
            print(f"{name}: {found[name]:.3f}")
        for weather in ("cold", "warm"):
            print(f"{weather}: {found[f'{weather}_blind_cells']:.0f} kör hücre")
            for name in ("agreement", "distance", "gain", "worst_fifth", "best_fifth", "shadow"):
                value, low, high = (
                    found[f"{weather}_{name}{end}"] for end in ("", "_low", "_high")
                )
                print(f"  {name}: {value:.3f} [{low:.3f}, {high:.3f}]")


def measure(
    labels: Labels, groups: np.ndarray, warm: np.ndarray, guesses: list[np.ndarray]
) -> dict[str, float]:
    """Önce kapının baktığı iki sayı, sonra haritanın kendisi ve karara girmeyen ayrıntılar."""
    found, _ = compare_frames(labels.person_frame, labels.boxes, guesses)
    gate = enters_gate(labels.person_frame, labels.boxes)
    frame, boxes, found = labels.person_frame[gate], labels.boxes[gate], found[gate].astype(float)
    days, halves, warm = labels.days[frame], groups[frame], warm[frame]
    cells, heights = foot_cell(boxes), boxes[:, 3]
    on_map = map_cells(cells, days, 2 * (halves == "B") + warm)

    exams, numbers = [], {"people": len(frame), "map_cells": len(on_map)}
    for weather, here in (("cold", ~warm), ("warm", warm)):
        people = [column[here] for column in (days, halves, cells, heights, found)]
        exams.append(examine(*people, on_map))
        for name, value in exams[-1]._asdict().items():
            numbers |= value.named(f"{weather}_{name}")
        numbers |= describe(weather, *people, on_map)
    return {
        "map_agreement_halves": min(exam.agreement.value for exam in exams),
        "map_gain_low": min(exam.gain.low for exam in exams),
    } | numbers


def describe(
    weather: str,
    days: np.ndarray,
    halves: np.ndarray,
    cells: np.ndarray,
    heights: np.ndarray,
    found: np.ndarray,
    on_map: np.ndarray,
) -> dict[str, float]:
    """Tek haritanın hücreleri ve en kötü yerlerinin öteki günlerdeki durumu."""
    extra = found - rate_of_height(heights, halves, found)  # aynı boydakilerden ne kadar iyi
    inside = np.isin(cells, on_map)
    days, halves, cells, found, extra = (
        column[inside] for column in (days, halves, cells, found, extra)
    )
    numbers = {}
    for name, chosen_by, shown in (
        ("worst_fifth", found, found),
        ("best_fifth", -found, found),
        ("shadow", extra, extra),  # uzaklığına göre en kötü çıkan yerler
    ):
        there = worst_elsewhere(halves, cells, chosen_by)
        numbers |= mean_by_day(days[there], shown[there]).named(f"{weather}_{name}")
    blind = 0
    for cell in on_map:
        here = cells == cell
        rate = cell_rate(days[here], found[here])
        blind += rate.high < BLIND_BELOW
        numbers |= rate.named(f"{weather}_cell_{cell}")
        numbers |= mean_by_day(days[here], extra[here]).named(f"{weather}_cell_{cell}_extra")
    return numbers | {f"{weather}_blind_cells": blind}


if __name__ == "__main__":
    main()
