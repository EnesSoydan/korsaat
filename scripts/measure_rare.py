"""Az geçilen hücreleri gerçek insanlarla ölçer: hangileri haritaya girebilir?

    uv run scripts/measure_rare.py

Önce kareler inmiş olmalı: uv run scripts/download_rare.py. Kurallar docs/tasarim.md dosyasında.
"""

import json
from typing import NamedTuple

import numpy as np
from draw_summary import last_record
from measure import DATA, look, trained_models
from measure_temperature import saved_guesses

from korsaat.ltd import Labels, read_tables, read_temperatures
from korsaat.recall import compare_frames, enters_gate
from korsaat.runs import Run
from korsaat.scene_map import (
    CELL,
    RARE_CELLS,
    WARM,
    foot_cell,
    guess_from_height,
    mean_by_day,
    measured_cells,
)
from korsaat.stats import MIN_GROUPS, spearman

RARE = DATA / "seyrek"
WIDEST = 0.40  # bundan geniş aralıkla ölçülen hücre haritaya girmez
BLIND_BELOW = 0.5
WEATHERS = ("cold", "warm")


class People(NamedTuple):
    """Ölçüme giren insanlar; her biri bir etiket."""

    name: np.ndarray  # karesinin adı
    person: np.ndarray
    day: np.ndarray
    half: np.ndarray
    warm: np.ndarray
    cell: np.ndarray
    height: np.ndarray
    found: np.ndarray

    def only(self, chosen: np.ndarray) -> "People":
        return People(*(column[chosen] for column in self))


def main() -> None:
    params = {"rare_cells": RARE_CELLS.tolist(), "cell": CELL, "warm": WARM}
    params |= {"widest": WIDEST, "blind_below": BLIND_BELOW}
    with Run("seyrek-olcum", gate="seyrek-olcum", params=params, seed=0) as run:
        for name in ("frames.csv", "people.csv"):
            run.add_input(DATA / name)
        models = trained_models(run.record["inputs"])
        first, groups = read_tables(DATA)
        known = measured_people(
            first, groups, read_temperatures(DATA, first.names), saved_guesses(run, len(groups))
        )
        for name in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(RARE / name)
        old_map = last_record("harita")
        run.add_input(old_map)

        labels, groups = read_tables(RARE)
        guesses = look(run, models, labels, groups)
        people = measured_people(labels, groups, read_temperatures(RARE, labels.names), guesses)
        fresh = people.only(~np.isin(people.name, first.names))
        old = json.loads(old_map.read_text(encoding="utf-8"))["metrics"]
        run.log(**join(people.only(np.isin(people.cell, RARE_CELLS)), known))
        run.log(**repeat_old_map(fresh, old))
        report(run.record["metrics"])


def measured_people(
    labels: Labels, groups: np.ndarray, celsius: np.ndarray, guesses: list[np.ndarray]
) -> People:
    found, _ = compare_frames(labels.person_frame, labels.boxes, guesses)
    gate = enters_gate(labels.person_frame, labels.boxes)
    frame, boxes = labels.person_frame[gate], labels.boxes[gate]
    return People(
        labels.names[frame],
        labels.person_id[gate],
        labels.days[frame],
        groups[frame],
        celsius[frame] >= WARM,
        foot_cell(boxes),
        boxes[:, 3],
        found[gate].astype(float),
    )


def join(rare: People, known: People) -> dict[str, float]:
    """Haritaya giren hücrelerin oranı ve aynı boydaki insanlardan farkı.

    Gün kuralını sağlayan ama aralığı geniş kalan hücreler `wide_` önekiyle yazılır.
    """
    numbers = {"rare_boxes": len(rare.cell), "rare_people": len(np.unique(rare.person))}
    numbers |= {"rare_days": len(np.unique(rare.day))}
    expected = np.empty(len(rare.cell))
    for hot in (False, True):
        here, there = rare.warm == hot, known.only(known.warm == hot)
        same_height = there.height, there.half, there.found
        expected[here] = guess_from_height(rare.height[here], rare.half[here], same_height)
    rates = measured_cells(rare.cell, rare.day, rare.half, rare.warm, rare.found)
    joined = [
        cell for cell, pair in rates.items() if all(rate.high - rate.low <= WIDEST for rate in pair)
    ]
    for cell, pair in rates.items():
        prefix = "" if cell in joined else "wide_"
        for weather, hot, rate in zip(WEATHERS, (False, True), pair, strict=True):
            here = (rare.cell == cell) & (rare.warm == hot)
            extra = mean_by_day(rare.day[here], (rare.found - expected)[here])
            numbers |= rate.named(f"{prefix}{weather}_cell_{cell}")
            numbers |= extra.named(f"{prefix}{weather}_cell_{cell}_extra")
            numbers[f"{prefix}{weather}_cell_{cell}_people"] = len(np.unique(rare.person[here]))
    for place, weather in enumerate(WEATHERS):
        blind = sum(rates[cell][place].high < BLIND_BELOW for cell in joined)
        numbers[f"{weather}_new_blind_cells"] = blind
    return numbers | {"day_rule_cells": len(rates), "new_cells": len(joined)}


def repeat_old_map(fresh: People, old: dict[str, float]) -> dict[str, float]:
    """Kontrol: ilk ölçümde olmayan kareler, bilinen hücrelerde aynı haritayı mı veriyor?"""
    numbers = {}
    for weather, hot in zip(WEATHERS, (False, True), strict=True):
        pairs = []
        for cell in np.unique(fresh.cell):
            here = (fresh.cell == cell) & (fresh.warm == hot)
            if f"{weather}_cell_{cell}" in old and len(np.unique(fresh.day[here])) >= MIN_GROUPS:
                pairs.append((old[f"{weather}_cell_{cell}"], fresh.found[here].mean()))
        before, now = np.array(pairs).T
        numbers[f"{weather}_known_cells"] = len(pairs)
        numbers[f"{weather}_known_agreement"] = float(spearman(before, now, axis=-1))
        numbers[f"{weather}_known_shift"] = float((now - before).mean())
    agreement = min(numbers[f"{weather}_known_agreement"] for weather in WEATHERS)
    return numbers | {"fresh_known_boxes": len(fresh.cell), "known_agreement": agreement}


def report(numbers: dict[str, float]) -> None:
    print(f"Gün kuralını sağlayan {numbers['day_rule_cells']:.0f} hücre,", end=" ")
    print(f"haritaya giren {numbers['new_cells']:.0f}")
    for weather in WEATHERS:
        print(
            f"{weather}: bilinen {numbers[f'{weather}_known_cells']:.0f} hücrede uyum"
            f" {numbers[f'{weather}_known_agreement']:.3f}, ortalama fark"
            f" {100 * numbers[f'{weather}_known_shift']:+.1f} puan"
        )


if __name__ == "__main__":
    main()
