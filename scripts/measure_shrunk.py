"""Model küçültülünce haritanın neresi değişiyor? Aynı insanlar iki sürümde de sayılır.

    uv run scripts/measure_shrunk.py

Önce scripts/shrink.py ve scripts/look_shrunk.py çalışmış olmalı. Burada ekran kartı gerekmez,
yalnız saklanan kutular okunur. Kurallar docs/tasarim.md dosyasında.
"""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from draw_summary import last_record
from measure import DATA
from measure_rare import BLIND_BELOW, RARE, WEATHERS, People, measured_people
from measure_temperature import saved_guesses

from korsaat.ltd import Labels, read_tables, read_temperatures
from korsaat.recall import MIN_SCORE, FrameScores, enters_gate, frame_scores
from korsaat.runs import Run
from korsaat.scene_map import cell_rate, mean_by_day
from korsaat.shrunk import cell_changes, equal_alarm_score, gathered, surely_lost

VERSIONS = {"fp32": 32, "fp16": 16, "int8": 8}
SAME = 0.995  # FP32 sürüm insanların en az bu kadarında asıl modelle aynı kararı vermeli
LOST = 0.05  # bir hücrenin kaybı bundan büyükse ve kesinse hücre bozulmuş sayılır
WEAKEST = 5  # hücrelerin en zayıf beşte biri


class Part(NamedTuple):
    """Ölçümün iki bölümünden biri: ilk seçim ya da az geçilen yerler."""

    labels: Labels
    groups: np.ndarray
    chosen: np.ndarray  # ölçüme giren ve haritanın hücrelerinden geçen insanların sırası
    people: People  # onlar, asıl modelin sonuçlarıyla
    original: list[np.ndarray]


def main() -> None:
    params = {"same": SAME, "lost": LOST, "min_score": MIN_SCORE}
    with Run("kucuk-model", gate="kucuk-model", params=params, seed=0) as run:
        for name in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / name)
        parts = {"first": first_part(run), "rare": rare_part(run)}
        people = joined(parts)
        weak = in_weakest_cells(people)
        run.log(people=len(people.cell), cells=len(np.unique(people.cell)))

        looked = last_record("kucuk-bakis").parent
        run.add_input(looked / "guesses-original.npz")
        labels, groups = parts["first"].labels, parts["first"].groups
        allowed = {
            group: (own_scores(labels, groups, looked, "original", group).alarm >= MIN_SCORE).sum()
            for group in "AB"
        }
        run.log(**{f"own_alarms_{group.lower()}": count for group, count in allowed.items()})
        run.log(original_alarms=alarm_rate(parts["first"], parts["first"].original))
        for version, bits in VERSIONS.items():
            run.add_input(looked / f"guesses-{bits}.npz")
            limits = {
                group: equal_alarm_score(
                    own_scores(labels, groups, looked, bits, group).alarm, allowed[group]
                )
                for group in "AB"
            }
            run.log(**{f"{version}_score_{group.lower()}": s for group, s in limits.items()})
            run.log(**compare_version(version, parts, people, weak, looked, limits))
            report(version, run.record["metrics"])

        numbers = run.record["metrics"]
        if numbers["fp32_same_share"] < SAME:
            raise ValueError("FP32 sürüm asıl modelle aynı kararı vermiyor, önce bu düzeltilmeli.")
        run.log(int8_loss_low=min(numbers[f"int8_{weather}_change_low"] for weather in WEATHERS))
        run.log(int8_lost_cells=sum(numbers[f"int8_{weather}_lost_cells"] for weather in WEATHERS))


def first_part(run: Run) -> Part:
    record = last_record("harita")
    run.add_input(record)
    labels, groups = read_tables(DATA)
    return part(DATA, labels, groups, saved_guesses(run, len(groups)), record)


def rare_part(run: Run) -> Part:
    record = last_record("seyrek-olcum")
    for path in (record, record.parent / "guesses.npz"):
        run.add_input(path)
    labels, groups = read_tables(RARE)
    saved = np.load(record.parent / "guesses.npz")
    original = by_frame(saved["frame"], saved["boxes"], np.arange(len(groups)))
    return part(RARE, labels, groups, original, record)


def part(
    folder: Path, labels: Labels, groups: np.ndarray, original: list[np.ndarray], record: Path
) -> Part:
    """Bölümün, haritada oranı olan hücrelerden geçen insanları."""
    numbers = json.loads(record.read_text(encoding="utf-8"))["metrics"]
    cells = [cell for cell in range(192) if f"cold_cell_{cell}" in numbers]
    people = measured_people(labels, groups, read_temperatures(folder, labels.names), original)
    here = np.isin(people.cell, cells)
    chosen = np.flatnonzero(enters_gate(labels.person_frame, labels.boxes))[here]
    return Part(labels, groups, chosen, people.only(here), original)


def joined(parts: dict[str, Part]) -> People:
    columns = zip(*(part.people for part in parts.values()), strict=True)
    return People(*(np.concatenate(column) for column in columns))


def by_frame(frame: np.ndarray, boxes: np.ndarray, frames: np.ndarray) -> list[np.ndarray]:
    """Art arda saklanan kutular, istenen kareler için kare kare."""
    starts, ends = np.searchsorted(frame, frames), np.searchsorted(frame, frames + 1)
    return [boxes[start:end] for start, end in zip(starts, ends, strict=True)]


def read_guesses(path: Path, name: str, frames: np.ndarray) -> list[np.ndarray]:
    saved = np.load(path)
    if not np.isin(frames, saved[f"{name}_looked"]).all():
        raise ValueError(f"{path.name} içinde bakılmamış kareler var.")
    return by_frame(saved[f"{name}_frame"], saved[f"{name}_boxes"], frames)


def own_scores(
    labels: Labels, groups: np.ndarray, looked: Path, version: int | str, group: str
) -> FrameScores:
    """Bir modelin, kendi grubunda eğitime girmeyen günlerdeki sonuçları. Eşik burada seçilir."""
    path = looked / f"guesses-{version}.npz"
    frames = np.load(path)["own_looked"]
    frames = frames[groups[frames] == group]
    few = labels.only(frames)
    return frame_scores(few.person_frame, few.boxes, read_guesses(path, "own", frames))


def in_weakest_cells(people: People) -> np.ndarray:
    """Asıl modelin, o havada en az insan bulduğu beşte bir hücreden geçenler."""
    weak = np.zeros(len(people.cell), bool)
    for hot in (False, True):
        here = people.warm == hot
        cells, place = np.unique(people.cell[here], return_inverse=True)
        rates = np.bincount(place, people.found[here]) / np.bincount(place)
        worst = np.argsort(rates, kind="stable")[: round(len(cells) / WEAKEST)]
        weak |= here & np.isin(people.cell, cells[worst])
    return weak


def compare_version(
    version: str,
    parts: dict[str, Part],
    people: People,
    weak: np.ndarray,
    looked: Path,
    limits: dict[str, float],
) -> dict[str, float]:
    """Bir sürümün asıl modelden farkı: önce eşik aynıyken, sonra yeniden seçilince."""
    path = looked / f"guesses-{VERSIONS[version]}.npz"
    found_by = []
    for name, part in parts.items():
        guesses = read_guesses(path, name, np.arange(len(part.groups)))
        found_by.append(frame_scores(part.labels.person_frame, part.labels.boxes, guesses).person)
        if name == "first":
            alarms = alarm_rate(part, guesses, limits)
    found_by = np.concatenate(
        [score[part.chosen] for score, part in zip(found_by, parts.values(), strict=True)]
    )
    untuned = found_by >= MIN_SCORE
    tuned = found_by >= model_limit(people.half, limits)
    numbers = {
        f"{version}_alarms": alarms,
        f"{version}_same_share": (untuned == people.found).mean(),
    }
    numbers |= changes(f"{version}_untuned", people, untuned, weak)
    return numbers | changes(version, people, tuned, weak)


def model_limit(measured_group: np.ndarray, limits: dict[str, float]) -> np.ndarray:
    """Bir grubun günlerine öteki grubun modeli bakar; eşik de o modelin eşiğidir."""
    return np.where(measured_group == "A", limits["B"], limits["A"])


def alarm_rate(
    part: Part, guesses: list[np.ndarray], limits: dict[str, float] | None = None
) -> float:
    """Kare başına boşa çizilen kutu."""
    scores = frame_scores(part.labels.person_frame, part.labels.boxes, guesses)
    limits = limits or {"A": MIN_SCORE, "B": MIN_SCORE}
    passed = scores.alarm >= model_limit(part.groups[scores.alarm_frame], limits)
    return passed.sum() / len(guesses)


def changes(name: str, people: People, found: np.ndarray, weak: np.ndarray) -> dict[str, float]:
    """Ortalama değişim, hücre hücre değişim ve kaybın zayıf hücrelerde toplanıp toplanmadığı.

    Ortalama aynı kalsa bile bulunan insanlar değişmiş olabilir; yeni kaçanların ve yeni bulunanların
    payı ayrıca yazılır. Kör hücrelerin listesi değiştiyse kaçının değiştiği de.
    """
    numbers = {}
    for weather, hot in zip(WEATHERS, (False, True), strict=True):
        here = people.warm == hot
        day, cell, before, after = (
            people.day[here],
            people.cell[here],
            people.found[here],
            found[here],
        )
        numbers |= mean_by_day(day, after - before).named(f"{name}_{weather}_change")
        numbers |= gathered(day, weak[here], before, after).named(f"{name}_{weather}_gathered")
        by_cell = cell_changes(day, cell, before, after)
        numbers[f"{name}_{weather}_lost_cells"] = len(surely_lost(by_cell, LOST))
        numbers[f"{name}_{weather}_newly_missed"] = (after < before).mean()
        numbers[f"{name}_{weather}_newly_found"] = (after > before).mean()
        blind, now_blind = blind_cells(day, cell, before), blind_cells(day, cell, after)
        numbers[f"{name}_{weather}_blind_cells"] = len(now_blind)
        numbers[f"{name}_{weather}_blind_changed"] = len(blind ^ now_blind)
        for one, change in by_cell.items():
            numbers |= change.named(f"{name}_{weather}_cell_{one}")
    return numbers


def blind_cells(day: np.ndarray, cell: np.ndarray, found: np.ndarray) -> set[int]:
    """İnsanların yarısından çoğunun kaçtığı kesin olan hücreler."""
    rates = {int(one): cell_rate(day[cell == one], found[cell == one]) for one in np.unique(cell)}
    return {one for one, rate in rates.items() if rate.high < BLIND_BELOW}


def report(version: str, numbers: dict[str, float]) -> None:
    print(f"{version}: aynı karar %{100 * numbers[f'{version}_same_share']:.2f}", end=", ")
    print(
        f"eşik {numbers[f'{version}_score_a']:.3f} ve {numbers[f'{version}_score_b']:.3f}", end=", "
    )
    print(f"yanlış alarm {numbers['original_alarms']:.3f} -> {numbers[f'{version}_alarms']:.3f}")
    for name in (f"{version}_untuned", version):
        for weather in WEATHERS:
            change, low, high = (
                100 * numbers[f"{name}_{weather}_change{end}"] for end in ("", "_low", "_high")
            )
            print(
                f"  {name} {weather}: {change:+.2f} [{low:+.2f}, {high:+.2f}] puan,"
                f" bozulan hücre {numbers[f'{name}_{weather}_lost_cells']:.0f},"
                f" zayıf yerlerde fazladan {100 * numbers[f'{name}_{weather}_gathered']:+.2f},"
                f" yeni kaçan %{100 * numbers[f'{name}_{weather}_newly_missed']:.2f},"
                f" yeni bulunan %{100 * numbers[f'{name}_{weather}_newly_found']:.2f},"
                f" kör hücre {numbers[f'{name}_{weather}_blind_cells']:.0f}"
                f" ({numbers[f'{name}_{weather}_blind_changed']:.0f} değişti)",
                flush=True,
            )


if __name__ == "__main__":
    main()
