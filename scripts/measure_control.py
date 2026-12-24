"""Kontrol deneyi: model, bizim koyduğumuz insanı gerçeği kadar buluyor mu?

    uv run scripts/measure_control.py --prepare   # 21 hazırlık günü, iki yapıştırma yöntemi
    uv run scripts/measure_control.py             # kalan 160 gün, seçilen yöntem

Kurallar docs/tasarim.md dosyasında. Koşul sağlanmazsa harita ölçülmez.
"""

import argparse
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import NamedTuple

import numpy as np
from compose import (
    DATA,
    boxes_in,
    clips,
    cut_person,
    cuttable_people,
    finish,
    guess,
    open_clip,
    people,
    saved_scene,
)
from measure import trained_models
from measure_temperature import saved_guesses

from korsaat.placement import CLEAR, RAW, alone, erase, place, preparation, stand, visible
from korsaat.recall import compare_frames, enters_gate, size_group
from korsaat.runs import Run
from korsaat.scene import Ground, region
from korsaat.scene_map import mean_by_day

FAR_SHARE = 0.8  # uzaktaki boy, yakındakinin en çok bu kadarı
TOLERANCE, SIZE_TOLERANCE = 0.05, 0.10
SIZES = ("far", "middle", "near")


class Swap(NamedTuple):
    """Bir karede yerine kendi görüntüsü konan insan."""

    person: int  # kareden silinen
    source: int  # yerine konan; aynı insanın kesildiği etiket
    shown: np.ndarray


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prepare", action="store_true", help="hazırlık günlerinde dene")
    prepare = parser.parse_args().prepare
    name = "kontrol-hazirlik" if prepare else "kontrol"
    params = {"far_share": FAR_SHARE, "tolerance": TOLERANCE, "size_tolerance": SIZE_TOLERANCE}
    with Run(name, params=params | {"raw": RAW}, seed=0) as run:
        for table in ("frames.csv", "people.csv"):
            run.add_input(DATA / table)
        models = trained_models(run.record["inputs"][:2])
        for path in models.values():
            run.add_input(path)
        ground, seen = saved_scene(run)
        labels, _, _ = people()
        before, _ = compare_frames(
            labels.person_frame, labels.boxes, saved_guesses(run, len(labels.names))
        )
        in_preparation = preparation(labels.days)
        chosen = [part for part in clips() if in_preparation[part[0]] == prepare]
        for raw in (False, True) if prepare else (RAW,):
            method = "raw" if raw else "poisson"
            for part, pick in (("same", same_place), ("far", far_view)):
                swaps, found = look_again(
                    chosen, partial(pick, ground, seen), ground, seen, raw, models
                )
                numbers = describe(swaps, before, found, seen)
                run.log(**{f"{method}_{part}_{key}": value for key, value in numbers.items()})
                report(f"{method} {part}", numbers)
        if not prepare:
            run.log(passed=passes(run.record["metrics"]))
            print("Koşul sağlandı." if run.record["metrics"]["passed"] else "Koşul sağlanmadı.")


def look_again(chosen, pick, ground, seen, raw, models) -> tuple[list[Swap], np.ndarray]:
    """Kareleri yeniden kurar, modele gösterir; konan her insanın bulunup bulunmadığını verir."""
    swaps: dict[int, list[Swap]] = {}

    def composed() -> Iterator[tuple[int, np.ndarray]]:
        with ProcessPoolExecutor() as pool:
            work = partial(rebuild, pick, ground, seen, raw)
            for result in pool.map(work, chosen, chunksize=4):
                for frame, image, swapped in result:
                    swaps[frame] = swapped
                    yield frame, image

    guesses = dict(guess(models, composed()))
    ordered, found = [], []
    for frame in sorted(swaps):
        _, _, starts = people()
        boxes = boxes_in(frame).copy()
        places = [swap.person - starts[frame] for swap in swaps[frame]]
        boxes[places] = [swap.shown for swap in swaps[frame]]
        hits, _ = compare_frames(np.zeros(len(boxes), int), boxes, [guesses[frame]])
        ordered += swaps[frame]
        found.append(hits[places])
    return ordered, np.concatenate(found)


def rebuild(pick, ground: Ground, seen: np.ndarray, raw: bool, frames: np.ndarray) -> list:
    """Bir klipte seçilen insanları siler, yerlerine kendi görüntülerini koyar."""
    clip = open_clip(frames)
    labels, _, starts = people()
    pairs = pick(frames)
    cuts = {source: cut_person(clip, source) for source in {source for _, source in pairs}}
    result = []
    for at, frame in enumerate(frames):
        here = [pair for pair in pairs if starts[frame] <= pair[0] < starts[frame + 1]]
        image, swapped = clip.images[at], []
        for person, _ in here:
            image = erase(image, clip.scene, labels.boxes[person])
        for person, source in here:
            spot = stand(labels.boxes[person], labels.boxes[source], ground, seen)
            image = place(image, cuts[source], spot, seen, raw)
            swapped.append(Swap(person, source, spot.shown))
        if here:
            result.append((frame, finish(clip, at, image), swapped))
    return result


def same_place(ground: Ground, seen: np.ndarray, frames: np.ndarray) -> list[tuple[int, int]]:
    return [(person, person) for person in cuttable_people(frames, ground, seen)]


def far_view(ground: Ground, seen: np.ndarray, frames: np.ndarray) -> list[tuple[int, int]]:
    """Klipteki yakın görüntüsü kesilebilen insanların uzak görüntüleri: (uzak, yakın) çiftleri."""
    labels, _, starts = people()
    heights = labels.boxes[:, 3]
    nearest: dict[int, int] = {}
    for person in cuttable_people(frames, ground, seen):
        name = labels.person_id[person]
        if name not in nearest or heights[person] > heights[nearest[name]]:
            nearest[name] = person
    pairs = []
    for frame in frames:
        boxes = boxes_in(frame)
        clear = enters_gate(np.zeros(len(boxes)), boxes) & alone(boxes)
        for person in starts[frame] + np.flatnonzero(clear):
            source = nearest.get(labels.person_id[person])
            if source is None or heights[person] > FAR_SHARE * heights[source]:
                continue
            target = labels.boxes[person]
            if visible(stand(target, labels.boxes[source], ground, seen), target):
                pairs.append((person, source))
    return pairs


def describe(
    swaps: list[Swap], before: np.ndarray, found: np.ndarray, seen: np.ndarray
) -> dict[str, float]:
    """Gerçek insanın ve yerine konanın bulunma oranı ile ikisinin farkı, aralığıyla."""
    labels, _, _ = people()
    person = np.array([swap.person for swap in swaps])
    days, boxes = labels.days[labels.person_frame[person]], labels.boxes[person]
    real, sizes = before[person], size_group(boxes)
    behind = np.array([(seen[region(box)] < CLEAR).mean() > 0.05 for box in boxes])
    parts = {"all": np.ones(len(person), bool)}
    parts |= {name: sizes == size for size, name in enumerate(SIZES)} | {"behind": behind}
    numbers = {"people": len(person), "days": len(np.unique(days))}
    for name, part in parts.items():
        if len(np.unique(days[part])) < 10:
            continue
        numbers[f"{name}_people"] = int(part.sum())
        numbers |= mean_by_day(days[part], real[part]).named(f"{name}_real")
        numbers |= mean_by_day(days[part], found[part]).named(f"{name}_placed")
        gap = found[part].astype(float) - real[part]
        numbers |= mean_by_day(days[part], gap).named(f"{name}_gap")
    return numbers


def passes(numbers: dict[str, float]) -> bool:
    """Farkların aralığı, ölçümden önce yazılan payların içinde mi?"""
    method = "raw" if RAW else "poisson"
    limits = {f"{method}_same_all": TOLERANCE, f"{method}_far_all": TOLERANCE}
    limits |= {f"{method}_far_{size}": SIZE_TOLERANCE for size in SIZES}
    return all(
        -limit < numbers[f"{name}_gap_low"] and numbers[f"{name}_gap_high"] < limit
        for name, limit in limits.items()
    )


def report(title: str, numbers: dict[str, float]) -> None:
    print(f"{title}: {numbers['people']} insan, {numbers['days']} gün")
    for name in ("all", *SIZES, "behind"):
        if f"{name}_gap" not in numbers:
            continue
        real, placed = numbers[f"{name}_real"], numbers[f"{name}_placed"]
        gap, low, high = (100 * numbers[f"{name}_gap{end}"] for end in ("", "_low", "_high"))
        print(
            f"  {name:7} {numbers[f'{name}_people']:6} insan  gerçek {100 * real:.1f}"
            f"  konan {100 * placed:.1f}  fark {gap:+.1f} [{low:+.1f}, {high:+.1f}]",
            flush=True,
        )


if __name__ == "__main__":
    main()
