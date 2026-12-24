"""`seyrek-yerler` kapısının son iki sınavı neyi ayırt edebiliyor? Ölçümden önce hesaplanır.

    uv run scripts/rare_power.py

Gerçek insanların sonuçları scripts/map_power.py ile aynı yöntemle uydurulur: bir oranın üstüne her
hücrede bütün günlerde aynı kalan bir fark konur. Oran iki varsayımla kurulur. `height` yalnız
etiketin boyuna bakar. `hidden` insanın ne kadarının gizli olduğunu da hesaba katar; etkisi,
haritası zaten ölçülmüş 86 hücreden alınır. Seyrek hücrelerin gerçek sonucu hiç kullanılmaz.

Etiketsiz harita, hücrenin uzaklıktan beklenenden ne kadar saptığının yalnız bir kısmını bilir. Hiç
bilmiyorsa ya da sapmaları yanlış hücrelerde sanıyorsa kapıdan geçmemesi gerekir.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path

import numpy as np
from compose import people, saved_scene
from gate_power import CASES, DATA, EQUAL_REPEATS, REPEATS, gate_thresholds, log_share, make_up
from map_power import DRAWS, height_rate, read_scene
from measure_temperature import saved_guesses
from placement_power import PER_CELL, PLACE_SPREAD, place_people

from korsaat.placement import preparation
from korsaat.recall import compare_frames, enters_gate
from korsaat.runs import Run
from korsaat.scene_map import (
    COLUMNS,
    CONFIDENCE,
    RARE_CELLS,
    ROWS,
    cell_centers,
    compare_maps,
    rank_people,
)

CASE = CASES["observed"]
WRONG = "wrong"  # sapmaların büyüklüğü doğru, yerleri karışık
KNOWN = (0.0, WRONG, 0.25, 0.5, 0.75, 1.0)  # haritanın, sapmaların ne kadarını bildiği
HEIGHT_GROUPS = 10
SHARES = (0.6, 0.7, 0.8, 0.9)  # görünen boy payının sınırları
FEWEST = 100  # bundan az insan olan grubun oranı yerine boy grubunun oranı kullanılır


def main() -> None:
    limits = gate_thresholds("seyrek-yerler")
    params = {"thresholds": limits, "case": CASE, "place_spread": PLACE_SPREAD}
    params |= {"per_cell": PER_CELL, "confidence": CONFIDENCE, "rare_cells": RARE_CELLS.tolist()}
    with Run("seyrek-gucu", params=params, seed=0) as run:
        for name in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / name)
        saved_scene(run)
        scene = read_scene()
        rare = np.isin(scene.cell, RARE_CELLS)
        run.log(rare_people=rare.sum(), rare_days=len(np.unique(scene.day[rare])))
        rates = {"height": height_rate(scene.height), "hidden": rate_by_view(run)}
        with ProcessPoolExecutor() as pool:
            for name, rate in rates.items():
                np.save(run.folder / f"{name}.npy", rate)
                for known in KNOWN:
                    repeats = range(EQUAL_REPEATS if known in (0.0, WRONG) else REPEATS)
                    trial = partial(gate_values, run.folder / f"{name}.npy", known)
                    agreement, gain_low, rare_gain, rare_low = np.array(
                        list(pool.map(trial, repeats))
                    ).T
                    key = f"{name}_{known if known == WRONG else f'{known * 100:g}'}"
                    run.log(**{f"{key}_agreement": agreement.mean()})
                    run.log(**{f"{key}_rare_gain": rare_gain.mean()})
                    second = agreement >= limits["map_agreement"]
                    second &= gain_low > limits["map_gain_low"]
                    third = rare_low > limits["rare_gain_low"]
                    log_share(run, f"{key}_known_cells", second)
                    log_share(run, f"{key}_rare_cells", third)
                    log_share(run, f"{key}_both", second & third)


def rate_by_view(run: Run) -> np.ndarray:
    """Haritadaki hücrelerde aynı boyda ve aynı ölçüde gizli görünenlerin gerçek bulunma oranı."""
    labels, _, _ = people()
    ground, _ = saved_scene()
    found, _ = compare_frames(
        labels.person_frame, labels.boxes, saved_guesses(run, len(labels.names))
    )
    gate = enters_gate(labels.person_frame, labels.boxes)
    x, y, width, height = labels.boxes[gate].astype(float).T
    share = height / ground.height_under(y, x + width / 2)
    limits = np.quantile(height, np.arange(1, HEIGHT_GROUPS) / HEIGHT_GROUPS)
    by_height, by_share = np.digitize(height, limits), np.digitize(share, SHARES)
    known = np.isin(read_scene().cell, read_scene().on_map)
    counts = np.zeros((HEIGHT_GROUPS, len(SHARES) + 1, 2))
    np.add.at(counts[..., 0], (by_height[known], by_share[known]), found[gate][known])
    np.add.at(counts[..., 1], (by_height[known], by_share[known]), 1)
    whole = counts.sum(axis=1, keepdims=True)
    enough = counts[..., 1] >= FEWEST
    rate = np.where(
        enough, counts[..., 0] / np.maximum(counts[..., 1], 1), whole[..., 0] / whole[..., 1]
    )
    return rate[by_height, by_share]


@cache
def saved_rates(path: Path) -> np.ndarray:
    return np.load(path)


def gate_values(path: Path, known: float | str, seed: int) -> tuple[float, float, float, float]:
    """Kapının sayıları: uyum, rakipten farkın alt ucu, seyrek yerlerdeki fark ve alt ucu."""
    scene, (ground, _) = read_scene(), saved_scene()
    rng = np.random.default_rng([seed, 3])
    cells = np.concatenate([scene.on_map, RARE_CELLS])
    shift = rng.normal(0, PLACE_SPREAD, ROWS * COLUMNS)
    rates = np.clip(saved_rates(path) + shift[scene.cell], 0.02, 0.98)
    found = make_up(rates, CASE.spread, seed)
    size = ground.height_at(*cell_centers(np.arange(ROWS * COLUMNS)))
    prepare, exams, placed = preparation(scene.day), [], []
    for here in (~scene.warm, scene.warm):
        people = np.maximum(np.bincount(scene.cell[here], minlength=len(size)), 1)
        away = np.bincount(scene.cell[here], rates[here], len(size)) / people - height_rate(size)
        if known == WRONG:
            away[cells] = rng.permutation(away[cells])
        told = np.clip(height_rate(size) + (1 if known == WRONG else known) * away, 0.02, 0.98)
        days = np.unique(scene.day[here & ~prepare])
        placed.append(place_people(told, days, np.sort(cells), rng))
        real = tuple(column[here] for column in (scene.day, scene.cell, scene.height, found))
        exams.append(compare_maps(real, placed[-1], scene.on_map, seed, DRAWS, size[scene.on_map]))
    day, cell, hit = (np.concatenate(column) for column in zip(*placed, strict=True))
    warm = np.repeat([False, True], [len(side[0]) for side in placed])
    rare = rank_people(
        (scene.day, scene.warm, scene.cell, found),
        (day, warm, cell, hit),
        RARE_CELLS,
        size[RARE_CELLS],
        seed,
        DRAWS,
    )
    agreement = min(exam.agreement.value for exam in exams)
    return agreement, min(exam.gain.low for exam in exams), rare.gain.value, rare.gain.low


if __name__ == "__main__":
    main()
