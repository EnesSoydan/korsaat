"""Yerleştirilen insanlardan kör nokta haritası çıkarır, gerçek haritayla karşılaştırır.

    uv run scripts/measure_placed_map.py --count   # modele göstermeden, kaç insan konabildiğini say
    uv run scripts/measure_placed_map.py

Önce kontrol deneyinin koşulu sağlanmış olmalı. Kurallar docs/tasarim.md dosyasında.
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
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

from korsaat.ltd import read_temperatures
from korsaat.placement import (
    MAX_ENLARGE,
    RAW,
    Spot,
    alone,
    full_height,
    place,
    preparation,
    shown_part,
    stand,
    visible,
)
from korsaat.recall import MIN_HEIGHT, compare_frames, enters_gate
from korsaat.runs import ROOT, Run
from korsaat.scene import Ground
from korsaat.scene_map import (
    CELL,
    COLUMNS,
    CONFIDENCE,
    WARM,
    Exam,
    cell_rate,
    compare_maps,
    foot_cell,
    map_cells,
)
from korsaat.stats import MIN_GROUPS

PER_CELL = 400  # her hücreye soğuk ve sıcak havada konacak insan
ROUND = 100  # hücreler sırayla bu kadar insan alır; kareler ilk hücrelere gitmesin
FEWEST = 100  # bundan az insan konabilen hücre karşılaştırılmaz
PER_FRAME = 4
APART = 2 * CELL  # piksel; insan, konacağı yerin bundan yakınından kesilmez
TRIES = 40  # aranan her insan için denenecek yer
KINDS = ("label", "ground")  # yer ve boy etiketten; ikisi de yalnız zeminin eğiminden
WEATHERS = ("cold", "warm")


class Trial(NamedTuple):
    """Bir kareye konan tek insan."""

    frame: int
    source: int  # kesildiği etiket
    spot: Spot
    cell: int


class Donors(NamedTuple):
    """Bir klipte kesilebilen insanlar."""

    frames: np.ndarray
    person: np.ndarray
    foot: np.ndarray
    height: np.ndarray


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", action="store_true", help="modele göstermeden yalnız say")
    only_count = parser.parse_args().count
    params = {"raw": RAW, "per_cell": PER_CELL, "fewest": FEWEST, "per_frame": PER_FRAME}
    params |= {"apart": APART, "cell": CELL, "warm": WARM, "confidence": CONFIDENCE}
    control = None if only_count else passed_control()
    name, gate = ("yerlestirme-sayimi", None) if only_count else ("yerlestirme", "ilk-surum")
    with Run(name, gate=gate, params=params, seed=0) as run:
        for table in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / table)
        ground, seen = saved_scene(run)
        labels, groups, _ = people()
        warm = read_temperatures(DATA, labels.names) >= WARM
        real = np.flatnonzero(enters_gate(labels.person_frame, labels.boxes))
        frame, cells = labels.person_frame[real], foot_cell(labels.boxes[real])
        on_map = map_cells(cells, labels.days[frame], 2 * (groups[frame] == "B") + warm[frame])
        donors = find_donors(ground, seen)
        pickers = [Picker(kind, ground, seen, real, cells, warm) for kind in KINDS]
        with ProcessPoolExecutor(len(KINDS)) as pool:
            make = partial(plan, donors=donors, warm=warm, on_map=on_map)
            plans = dict(zip(KINDS, pool.map(make, pickers), strict=True))
        for kind in KINDS:
            enough = full_cells(plans[kind], warm, on_map)
            run.log(**{f"{kind}_people": len(plans[kind]), f"{kind}_cells": len(enough)})
            print(f"{kind}: {len(plans[kind])} insan, yeterince insan konan {len(enough)} hücre")
        if only_count:
            return

        models = trained_models(run.record["inputs"][:2])
        for path in (*models.values(), control):
            run.add_input(path)
        found, _ = compare_frames(
            labels.person_frame, labels.boxes, saved_guesses(run, len(labels.names))
        )
        measured = labels.days[frame], cells, labels.boxes[real, 3], found[real]
        for kind, trials in plans.items():
            hits = look(trials, seen, models)
            save(run.folder / f"{kind}.npz", trials, hits)
            enough = full_cells(trials, warm, on_map)
            exams, numbers = compare(measured, warm[frame], trials, hits, warm, enough)
            if kind == "label":
                run.log(map_agreement=min(exam.agreement.value for exam in exams))
                run.log(map_gain_low=min(exam.gain.low for exam in exams))
            run.log(**{f"{kind}_{key}": value for key, value in numbers.items()})
            report(kind, exams)


def passed_control() -> Path:
    """Kontrol deneyinin son kaydı; koşulu sağlanmadıysa harita ölçülmez."""
    records = sorted((ROOT / "runs").glob("*-kontrol/run.json"))
    if not records:
        raise FileNotFoundError("Önce kontrol deneyi: uv run scripts/measure_control.py")
    if not json.loads(records[-1].read_text(encoding="utf-8"))["metrics"].get("passed"):
        raise ValueError("Kontrol deneyinin koşulu sağlanmadı, harita ölçülmez.")
    return records[-1]


def find_donors(ground: Ground, seen: np.ndarray) -> list[Donors]:
    """Hazırlık günleri dışındaki kliplerde kesilebilen insanlar."""
    labels, _, _ = people()
    in_preparation = preparation(labels.days)
    chosen = [frames for frames in clips() if not in_preparation[frames[0]]]
    with ProcessPoolExecutor() as pool:
        good = pool.map(partial(cuttable_people, ground=ground, seen=seen), chosen, chunksize=16)
        donors = []
        for frames, person in zip(chosen, good, strict=True):
            if len(person):
                x, y, width, height = labels.boxes[person].astype(float).T
                foot = np.column_stack([x + width / 2, y + height])
                donors.append(Donors(frames, person, foot, height))
    return donors


class Picker:
    """Bir hücrede insanın duracağı yeri seçer.

    `label`: o hücreden aynı havada geçmiş gerçek bir insanın yeri ve boyu.
    `ground`: hücrenin rastgele bir noktası, boyu yalnız zeminin eğiminden.
    """

    def __init__(
        self,
        kind: str,
        ground: Ground,
        seen: np.ndarray,
        real: np.ndarray,
        cells: np.ndarray,
        warm: np.ndarray,
    ) -> None:
        self.kind, self.ground, self.seen = kind, ground, seen
        labels, _, _ = people()
        self.boxes = labels.boxes.astype(float)
        self.passers: dict[tuple[int, bool], np.ndarray] = {}
        weather = warm[labels.person_frame[real]]
        for cell in np.unique(cells):
            for hot in (False, True):
                self.passers[cell, hot] = real[(cells == cell) & (weather == hot)]

    def spot(
        self, cell: int, hot: bool, donors: Donors, rng: np.random.Generator
    ) -> tuple[int, Spot] | None:
        """(kesilecek insan, konacağı yer); uygun insan ya da yer yoksa None."""
        if self.kind == "label":
            target = self.boxes[rng.choice(self.passers[cell, hot])]
            foot = np.array([target[0] + target[2] / 2, target[1] + target[3]])
            height = full_height(target, self.ground)
        else:
            row, column = divmod(cell, COLUMNS)
            foot = CELL * (np.array([column, row]) + rng.random(2))
            height = float(self.ground.height_at(*foot))
            if height < MIN_HEIGHT:
                return None
        far = np.hypot(*(donors.foot - foot).T) >= APART
        good = np.flatnonzero(far & (donors.height * MAX_ENLARGE >= height))
        if not len(good):
            return None
        source = donors.person[rng.choice(good)]
        person = self.boxes[source]
        if self.kind == "label":
            spot = stand(target, person, self.ground, self.seen)
        else:
            width = person[2] * height / person[3]
            target = np.array([foot[0] - width / 2, foot[1] - height, width, height])
            spot = Spot(target, np.inf, shown_part(target, np.inf, self.seen))
        return (source, spot) if visible(spot, target) else None


def plan(
    pick: Picker, donors: list[Donors], warm: np.ndarray, on_map: np.ndarray, seed: int = 0
) -> list[Trial]:
    """Kimin hangi kareye konacağını seçer.

    Günler sırayla kullanılır. Hücreler yüzer yüzer dolar ve en az seçeneği olan öne geçer; bir
    kareye en çok dört insan konduğu için kareler yoksa kolay hücrelere giderdi.
    """
    rng = np.random.default_rng(seed)
    labels, _, _ = people()
    by_day: dict[bool, dict[str, list[Donors]]] = {
        False: defaultdict(list),
        True: defaultdict(list),
    }
    for part in donors:
        by_day[bool(warm[part.frames[0]])][labels.days[part.frames[0]]].append(part)
    taken: dict[int, list[np.ndarray]] = defaultdict(list)
    chosen: dict[tuple[int, bool], list[Trial]] = {
        (int(cell), hot): [] for cell in on_map for hot in (False, True)
    }
    yields = dict.fromkeys(chosen, 0.0)
    for goal in range(ROUND, PER_CELL + 1, ROUND):
        for (cell, hot), trials in sorted(chosen.items(), key=lambda item: yields[item[0]]):
            days = [by_day[hot][day] for day in rng.permutation(sorted(by_day[hot]))]
            tried = 0
            while len(trials) < goal and tried < TRIES * ROUND:
                day = days[tried % len(days)]
                trial = try_once(pick, day[rng.integers(len(day))], cell, hot, taken, rng)
                tried += 1
                if trial is not None:
                    trials.append(trial)
            yields[cell, hot] = len(trials) / tried if tried else yields[cell, hot]
    return [trial for trials in chosen.values() for trial in trials]


def try_once(
    pick: Picker,
    donors: Donors,
    cell: int,
    hot: bool,
    taken: dict[int, list[np.ndarray]],
    rng: np.random.Generator,
) -> Trial | None:
    """Rastgele bir kareye bir insan koymayı dener; kimseye değmiyorsa kareye yazar."""
    frame = int(rng.choice(donors.frames))
    if len(taken[frame]) >= PER_FRAME:
        return None
    found = pick.spot(cell, hot, donors, rng)
    if found is None:
        return None
    source, spot = found
    if not alone(np.vstack([spot.whole, boxes_in(frame), *taken[frame]]))[0]:
        return None
    taken[frame].append(spot.whole)
    return Trial(frame, int(source), spot, cell)


def look(trials: list[Trial], seen: np.ndarray, models: dict[str, Path]) -> np.ndarray:
    """Kareleri kurar, modele gösterir; konan her insanın bulunup bulunmadığını verir."""
    by_frame: dict[int, list[int]] = defaultdict(list)
    for number, trial in enumerate(trials):
        by_frame[trial.frame].append(number)
    jobs = []
    for frames in clips():
        here = [trials[number] for frame in frames for number in by_frame.get(int(frame), [])]
        if here:
            jobs.append((frames, here))

    def composed() -> Iterator[tuple[int, np.ndarray]]:
        with ProcessPoolExecutor() as pool:
            for images in pool.map(partial(put_people, seen), jobs, chunksize=4):
                yield from images

    hits = np.zeros(len(trials), bool)
    for frame, boxes in guess(models, composed()):
        numbers = by_frame[frame]
        shown = [trials[number].spot.shown for number in numbers]
        everyone = np.vstack([boxes_in(frame), *shown])
        found, _ = compare_frames(np.zeros(len(everyone), int), everyone, [boxes])
        hits[numbers] = found[-len(numbers) :]
    return hits


def put_people(
    seen: np.ndarray, job: tuple[np.ndarray, list[Trial]]
) -> list[tuple[int, np.ndarray]]:
    """Bir klibin karelerine seçilen insanları koyar."""
    frames, trials = job
    clip = open_clip(frames)
    cuts = {source: cut_person(clip, source) for source in {trial.source for trial in trials}}
    images: dict[int, np.ndarray] = {}
    for trial in trials:
        at = int(np.searchsorted(frames, trial.frame))
        image = images.get(at, clip.images[at])
        images[at] = place(image, cuts[trial.source], trial.spot, seen, RAW)
    return [(int(frames[at]), finish(clip, at, image)) for at, image in images.items()]


def full_cells(trials: list[Trial], warm: np.ndarray, on_map: np.ndarray) -> np.ndarray:
    """İki havada da yeterince insan ve yeterince ayrı gün düşen hücreler."""
    labels, _, _ = people()
    frame, cell = np.array([trial.frame for trial in trials]), np.array([t.cell for t in trials])
    _, day = np.unique(labels.days, return_inverse=True)
    good = []
    for place_ in on_map:
        counts = []
        for hot in (False, True):
            here = (cell == place_) & (warm[frame] == hot)
            counts.append(here.sum() >= FEWEST and len(np.unique(day[frame[here]])) >= MIN_GROUPS)
        good.append(all(counts))
    return on_map[good]


def save(path: Path, trials: list[Trial], hits: np.ndarray) -> None:
    frames, sources, cells = (
        np.array([getattr(trial, name) for trial in trials]) for name in ("frame", "source", "cell")
    )
    shown = np.array([trial.spot.shown for trial in trials])
    np.savez_compressed(path, frame=frames, source=sources, cell=cells, shown=shown, found=hits)


def compare(
    measured: tuple[np.ndarray, ...],
    real_warm: np.ndarray,
    trials: list[Trial],
    hits: np.ndarray,
    warm: np.ndarray,
    cells: np.ndarray,
) -> tuple[list[Exam], dict[str, float]]:
    """Soğuk ve sıcak haritanın sınavı, hücrelerin oranlarıyla birlikte."""
    labels, _, _ = people()
    frame, cell = np.array([trial.frame for trial in trials]), np.array([t.cell for t in trials])
    exams, numbers = [], {}
    for weather, hot in zip(WEATHERS, (False, True), strict=True):
        placed_here, real_here = warm[frame] == hot, real_warm == hot
        real = tuple(column[real_here] for column in measured)
        placed = labels.days[frame][placed_here], cell[placed_here], hits[placed_here]
        exams.append(compare_maps(real, placed, cells))
        for name, value in exams[-1]._asdict().items():
            numbers |= value.named(f"{weather}_{name}")
        for one in cells:
            inside = placed[1] == one
            rate = cell_rate(placed[0][inside], placed[2][inside])
            numbers |= rate.named(f"{weather}_cell_{one}")
    return exams, numbers


def report(kind: str, exams: list[Exam]) -> None:
    for weather, exam in zip(WEATHERS, exams, strict=True):
        print(f"{kind} {weather}")
        for name, value in exam._asdict().items():
            print(f"  {name}: {value.value:.3f} [{value.low:.3f}, {value.high:.3f}]", flush=True)


if __name__ == "__main__":
    main()
