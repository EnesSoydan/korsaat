"""Sahneyi, piksellerin gün içinde nasıl ısındığına bakarak yüzeylere ayırır ve ilk sınavını yapar.

    uv run scripts/measure_surfaces.py

Sınav: yalnız sahneye bakıp insanların bacaklarının gizlendiği hücreleri bulabiliyor muyuz? Model
çalışmaz. Doğru cevap, haritadaki hücrelerin etiketlerinden gelir. Ayar burada yapılır ve denenen
her ayar kayda yazılır; seyrek hücrelerin etiketleri kullanılmaz. Kurallar docs/tasarim.md
dosyasında.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from compose import DATA, clips, open_clip, people, saved_scene

from korsaat.ltd import read_temperatures
from korsaat.recall import enters_gate
from korsaat.runs import Run
from korsaat.scene import SHAPE, Ground
from korsaat.scene_map import WARM, foot_cell, map_cells
from korsaat.surfaces import (
    group_surfaces,
    hidden_height,
    hidden_points,
    relative_warmth,
    road_surfaces,
)

SHORT = 0.85  # ortanca boyu beklenenin bu payından kısa olan hücrede bacaklar gizli sayılır
WHOLE = 0.9  # bundan uzun görünen insanın ayağı yolun yerini gösterir
GROUPS, SMOOTHS = (6, 8, 10, 12, 15), (0, 3, 5)
LIMITS = (0.2, 0.3, 0.4, 0.5)  # noktalarının bu kadarında bacak gizliyse hücreye gizli denir
EDGE = 286  # bundan aşağıda biten kutuyu görüntünün alt kenarı kesmiştir
SPOT = 3  # piksel; kısa kutular hep aynı küçük noktada mı bitiyor diye bakılan genişlik


def main() -> None:
    params = {"short": SHORT, "whole": WHOLE, "groups": GROUPS, "smooths": SMOOTHS}
    params |= {"limits": LIMITS}
    with Run("yuzeyler", gate="seyrek-yerler", params=params, seed=1) as run:
        for name in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / name)
        ground, _ = saved_scene(run)
        curves = warming_curves()
        np.savez_compressed(run.folder / "curves.npz", curves=curves.astype(np.float32))

        cells, hidden, feet = known_people(run, ground)
        best = (-1.0,)
        for groups, smooth in product(GROUPS, SMOOTHS):
            surface = group_surfaces(curves.reshape(-1, *SHAPE), groups, smooth)
            road = road_surfaces(surface, feet)
            points, short = hidden_points(hidden_height(surface, road, ground), ground, SHORT)
            share = short[cells] / np.maximum(points[cells], 1)
            for limit in LIMITS:
                said = share >= limit
                right = (said & hidden).sum()
                score = 2 * right / (said.sum() + hidden.sum())
                run.log(**{f"f1_{groups}_{smooth}_{limit * 100:g}": score})
                best = max(best, (score, groups, smooth, limit, right, said.sum()))
        score, groups, smooth, limit, right, said = best
        run.log(hidden_cells_f1=score, best_groups=groups, best_smooth=smooth, best_limit=limit)
        run.log(best_right=right, best_said=said)
        print(f"En iyi F1 {score:.2f}: {groups} yüzey, süzgeç {smooth}, sınır {limit}")
        print(
            f"Gizli dediği {said} hücrenin {right} tanesi doğru; gerçekte {hidden.sum()} hücre var"
        )


def warming_curves() -> np.ndarray:
    """(hava, saat, satır, sütun): her pikselin soğuk ve sıcak günlerdeki 24 saatlik eğrisi."""
    labels, _, _ = people()
    warm = read_temperatures(DATA, labels.names) >= WARM
    total, count = np.zeros((2, 24, *SHAPE)), np.zeros((2, 24, 1, 1))
    with ProcessPoolExecutor() as pool:
        for frames, scene in zip(
            clips(), pool.map(clip_warmth, clips(), chunksize=16), strict=True
        ):
            at = int(warm[frames[0]]), labels.hours[frames[0]]
            total[at] += scene
            count[at] += 1
    return total / count


def clip_warmth(frames: np.ndarray) -> np.ndarray:
    return relative_warmth(open_clip(frames).scene)


def known_people(run: Run, ground: Ground) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Haritadaki hücreler, hangilerinde bacakların gizli olduğu ve bacağı görünenlerin ayakları."""
    labels, groups, _ = people()
    gate = enters_gate(labels.person_frame, labels.boxes)
    frame, boxes = labels.person_frame[gate], labels.boxes[gate].astype(float)
    warm = read_temperatures(DATA, labels.names)[frame] >= WARM
    cell = foot_cell(boxes)
    cells = map_cells(cell, labels.days[frame], 2 * (groups[frame] == "B") + warm)
    known = np.isin(cell, cells)
    cell, (x, y, width, height) = cell[known], boxes[known].T
    share = height / ground.height_under(y, x + width / 2)
    hidden = np.array([np.median(share[cell == one]) < SHORT for one in cells])
    feet = np.column_stack([x + width / 2, y + height])
    run.log(map_cells=len(cells), hidden_cells=hidden.sum())
    for one in cells[hidden]:  # bacak neden kısa görünüyor: görüntünün kenarı mı, sabit bir şey mi
        ends = feet[(cell == one) & (share < SHORT)]
        _, spots = np.unique(np.round(ends / SPOT), axis=0, return_counts=True)
        run.log(**{f"cell_{one}_at_edge": (ends[:, 1] >= EDGE).mean()})
        run.log(**{f"cell_{one}_same_spot": spots.max() / len(ends)})
    return cells, hidden, feet[share >= WHOLE]


if __name__ == "__main__":
    main()
