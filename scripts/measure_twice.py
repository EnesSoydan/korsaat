"""Haritanın gösterdiği yere büyüterek ikinci kez bakınca orada daha çok insan bulunuyor mu?

    uv run scripts/measure_twice.py --prepare
    uv run scripts/measure_twice.py

Önce scripts/look_twice.py çalışmış olmalı. `--prepare` yöntemi ve üç kontrolünü yalnız 18 hazırlık
gününde dener. Onsuz, kalan 163 günde ölçer ve `buyutec` kapısının kaydını yazar. Burada ekran kartı
gerekmez, yalnız saklanan kutular okunur. Kurallar docs/tasarim.md dosyasında.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
from draw_summary import last_record, metrics
from guesses import read_guesses
from look_twice import views, weak_places
from measure import DATA
from measure_rare import WEATHERS, People, measured_people
from measure_shrunk import LOST, Part, blind_cells, first_part, rare_part

from korsaat.ltd import Labels, read_temperatures, training_frames
from korsaat.recall import MIN_SCORE, FrameScores, enters_gate, frame_scores
from korsaat.runs import Run
from korsaat.scene_map import cell_rate, foot_cell, mean_by_day
from korsaat.second_look import SMALL, Window, inside, join
from korsaat.shrunk import cell_changes, equal_alarm_score, surely_lost
from korsaat.stats import MIN_GROUPS

VIEWS = ("window", "plain", "elsewhere", "whole")  # ilki ölçülen yöntem, ötekiler kontrol
Places = dict[str, tuple[np.ndarray, Window]]  # her modelin zayıf hücreleri ve penceresi


class Sheet(NamedTuple):
    """Sayılacak kareler ve içlerinden sayıma giren insanlar."""

    name: str  # look_twice.py içindeki kare listesi: own, first ya da rare
    labels: Labels
    frames: np.ndarray  # karelerin o listedeki sırası
    model: np.ndarray  # her kareye bakan model
    first: list[np.ndarray]  # birinci bakışta çizilen kutular
    chosen: np.ndarray  # haritanın hücrelerinden geçen insanların etiketlerdeki sırası
    people: People  # onlar, birinci bakışın sonuçlarıyla

    def models(self) -> np.ndarray:
        """Sayıma giren her insana bakan model."""
        return self.model[self.labels.person_frame[self.chosen]]

    def weak(self, places: Places) -> np.ndarray:
        """Sayıma giren insanlardan, bakan modelin haritasına göre zayıf hücrede duranlar."""
        models = self.models()
        return np.logical_or.reduce(
            [
                (models == one) & np.isin(self.people.cell, cells)
                for one, (cells, _) in places.items()
            ]
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true", help="yalnız 18 hazırlık günü")
    prepare = parser.parse_args().prepare
    name, gate = ("buyutec-hazirlik", None) if prepare else ("buyutec", "buyutec")
    params = {"min_score": MIN_SCORE, "small": SMALL, "lost": LOST}
    with Run(name, gate=gate, params=params, seed=0) as run:
        for table in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / table)
        parts = {"first": first_part(run), "rare": rare_part(run)}
        looked, first_look = last_record("ikinci-bakis"), last_record("kucuk-bakis").parent
        for path in (looked, first_look / "guesses-original.npz"):
            run.add_input(path)
        for view in VIEWS:
            run.add_input(looked.parent / f"guesses-{view}.npz")
        places = weak_places(parts)
        check_windows(places, metrics(looked))

        own = own_sheet(parts, first_look / "guesses-original.npz")
        days = np.unique(own.labels.days)
        sheets = [own] if prepare else [own, *(measured(part, days) for part in parts.items())]
        jobs = [(looked.parent, view, sheet, places) for view, sheet in product(VIEWS, sheets)]
        with ProcessPoolExecutor(6) as pool:
            counted = list(pool.map(count, jobs))
        scores = {
            (view, sheet.name): one for (_, view, sheet, _), one in zip(jobs, counted, strict=True)
        }

        limits = {view: equal_limits(own, scores[view, "own"]) for view in VIEWS}
        for view in VIEWS:
            prefix = "" if view == VIEWS[0] else f"{view}_"
            run.log(**{f"{prefix}score_{model.lower()}": s for model, s in limits[view].items()})
        counts = sheets if prepare else sheets[1:]
        for view in VIEWS:
            seen = {sheet.name: scores[view, sheet.name] for sheet in counts}
            run.log(**compare(view, counts, seen, places, limits[view]))
        if not prepare:
            main_view = {sheet.name: scores[VIEWS[0], sheet.name] for sheet in counts}
            run.log(**details(counts, main_view, places, limits[VIEWS[0]]))
            run.log(**reasons(parts, counts, places))
            found = run.record["metrics"]
            run.log(weather_gain_low=min(found["cold_gain_low"], found["warm_gain_low"]))
        report(run.record["metrics"])


def check_windows(places: Places, looked: dict[str, float]) -> None:
    """Karelere bugünkü haritanın söylediği pencereyle bakılmış olmalı."""
    for model, (_, window) in places.items():
        if (looked[f"{model.lower()}_left"], looked[f"{model.lower()}_top"]) != window[:2]:
            raise ValueError("Harita değişmiş. Önce scripts/look_twice.py yeniden çalışmalı.")


def own_sheet(parts: dict[str, Part], path: Path) -> Sheet:
    """Hazırlık günleri: her model, kendi grubunda eğitime girmeyen günlere bakar."""
    part = parts["first"]
    frames = np.load(path)["own_looked"]
    labels, model = part.labels.only(frames), part.groups[frames]
    celsius = read_temperatures(DATA, part.labels.names)[frames]
    first = read_guesses(path, "own", frames)
    people = measured_people(labels, model, celsius, first)
    cells = np.unique(np.concatenate([part.people.cell for part in parts.values()]))
    here = np.isin(people.cell, cells)
    chosen = np.flatnonzero(enters_gate(labels.person_frame, labels.boxes))[here]
    return Sheet("own", labels, frames, model, first, chosen, people.only(here))


def measured(named: tuple[str, Part], left_out: np.ndarray) -> Sheet:
    """Ölçümün bir bölümü, hazırlık günleri çıkarılmış olarak."""
    name, part = named
    frames = np.flatnonzero(~np.isin(part.labels.days, left_out))
    counts = np.isin(np.arange(len(part.labels.person_frame)), part.chosen)
    chosen = np.flatnonzero(counts[np.isin(part.labels.person_frame, frames)])
    return Sheet(
        name,
        part.labels.only(frames),
        frames,
        np.where(part.groups[frames] == "A", "B", "A"),
        [part.original[frame] for frame in frames],
        chosen,
        part.people.only(~np.isin(part.people.day, left_out)),
    )


def count(job: tuple[Path, str, Sheet, Places]) -> FrameScores:
    """Asıl modelin birinci bakışına, saklanan ikinci bakışlardan biri eklenince ne oluyor?"""
    folder, view, sheet, places = job
    second = read_guesses(folder / f"guesses-{view}.npz", sheet.name, sheet.frames)
    where = {model: views(window)[view][0] for model, (_, window) in places.items()}
    return joined_scores(sheet, sheet.first, second, where)


def joined_scores(
    sheet: Sheet, first: list[np.ndarray], second: list[np.ndarray], where: dict[str, Window]
) -> FrameScores:
    """İki bakış kare kare birleştirilince kim bulunuyor, hangi kutular boşa çiziliyor?

    `where`, her modelin ikinci kez baktığı yer.
    """
    looks = zip(first, second, sheet.model, strict=True)
    boxes = [join(one, two, where[model]) for one, two, model in looks]
    return frame_scores(sheet.labels.person_frame, sheet.labels.boxes, boxes)


def first_scores(sheet: Sheet) -> FrameScores:
    return frame_scores(sheet.labels.person_frame, sheet.labels.boxes, sheet.first)


def equal_limits(
    sheet: Sheet, twice: FrameScores, only: np.ndarray | None = None
) -> dict[str, float]:
    """Her modelin, yanlış alarmı bu karelerde birinci bakıştaki kadar tutan güven eşiği.

    `only` verilirse yalnız onun seçtiği karelerdeki yanlış alarmlar sayılır.
    """
    once, limits = first_scores(sheet), {}
    for model in "AB":
        here = sheet.model == model
        if only is not None:
            here &= only
        allowed = (once.alarm[here[once.alarm_frame]] >= MIN_SCORE).sum()
        limits[model] = equal_alarm_score(twice.alarm[here[twice.alarm_frame]], allowed)
    return limits


def by_model(model: np.ndarray, limits: dict[str, float]) -> np.ndarray:
    return np.where(model == "A", limits["A"], limits["B"])


def alarms(sheet: Sheet, scores: FrameScores, limits: dict[str, float]) -> np.ndarray:
    """Eşiği geçen boş kutular."""
    return scores.alarm >= by_model(sheet.model[scores.alarm_frame], limits)


class Counted(NamedTuple):
    """Sayıma giren bütün insanlar ve iki yolda bulunup bulunmadıkları."""

    people: People
    weak: np.ndarray  # haritanın öteki yarısına göre zayıf hücrede
    before: np.ndarray
    after: np.ndarray


def gather(
    sheets: list[Sheet], seen: dict[str, FrameScores], places: Places, limits: dict[str, float]
) -> Counted:
    columns = zip(*(sheet.people for sheet in sheets), strict=True)
    people = People(*(np.concatenate(column) for column in columns))
    model = np.concatenate([sheet.models() for sheet in sheets])
    score = np.concatenate([seen[sheet.name].person[sheet.chosen] for sheet in sheets])
    weak = np.concatenate([sheet.weak(places) for sheet in sheets])
    return Counted(people, weak, people.found.astype(bool), score >= by_model(model, limits))


def compare(
    view: str,
    sheets: list[Sheet],
    seen: dict[str, FrameScores],
    places: Places,
    limits: dict[str, float],
) -> dict[str, float]:
    """Bir ikinci bakışın ne kazandırdığı: zayıf hücrelerde, başka yerlerde, yanlış alarmda."""
    counted = gather(sheets, seen, places, limits)
    day, warm, weak = counted.people.day, counted.people.warm, counted.weak
    change = counted.after.astype(float) - counted.before
    prefix, numbers = "" if view == VIEWS[0] else f"{view}_", {}
    for name, here in (
        ("weak_gain", weak),
        ("cold_gain", weak & ~warm),
        ("warm_gain", weak & warm),
        ("other_change", ~weak),
        ("map_change", weak | ~weak),
    ):
        numbers |= mean_of(day[here], change[here], prefix + name)
    # Yanlış alarm, kareleri her saatten eşit seçilen ilk bölümde sayılır.
    sheet, once = sheets[0], first_scores(sheets[0])
    before = alarms(sheet, once, {"A": MIN_SCORE, "B": MIN_SCORE}).sum()
    after = alarms(sheet, seen[sheet.name], limits).sum()
    if view == VIEWS[0]:
        numbers |= {"days": len(np.unique(day)), "frames": len(sheet.frames)}
        numbers |= {"weak_labels": weak.sum(), "other_labels": (~weak).sum()}
        numbers["weak_people"] = len(np.unique(counted.people.person[weak]))
        numbers["alarms_before"] = before / len(sheet.frames)
    numbers[f"{prefix}alarms"] = after / len(sheet.frames)
    return numbers | {f"{prefix}alarm_growth": after / before - 1}


def mean_of(day: np.ndarray, values: np.ndarray, name: str) -> dict[str, float]:
    """Ortalama ve aralığı. Gün azsa aralık güvenilir olmaz, yalnız ortalama yazılır."""
    if len(np.unique(day)) < MIN_GROUPS:
        return {name: values.mean()}
    return mean_by_day(day, values).named(name)


def details(
    sheets: list[Sheet], seen: dict[str, FrameScores], places: Places, limits: dict[str, float]
) -> dict[str, float]:
    """Büyüteçli ölçümün ayrıntısı: oranlar, hücreler, kör hücreler, boya göre kazanç."""
    counted = gather(sheets, seen, places, limits)
    people, weak, before, after = counted
    change, numbers = after.astype(float) - before, {}
    parts = {"weak": weak, "cold_weak": weak & ~people.warm, "warm_weak": weak & people.warm}
    for name, here in (parts | {"other": ~weak}).items():
        for when, found in (("before", before), ("after", after)):
            numbers |= mean_by_day(people.day[here], found[here]).named(f"{name}_{when}")
        numbers[f"{name}_newly_found"] = (change[here] > 0).mean()
        numbers[f"{name}_newly_missed"] = (change[here] < 0).mean()
    short = people.height < SMALL
    numbers["weak_short_share"] = short[weak].mean()
    numbers |= mean_by_day(people.day[weak & short], change[weak & short]).named("weak_short_gain")
    numbers |= mean_by_day(people.day[weak & ~short], change[weak & ~short]).named("weak_tall_gain")

    for weather, hot in zip(WEATHERS, (False, True), strict=True):
        here = people.warm == hot
        day, cell = people.day[here], people.cell[here]
        changed = cell_changes(day, cell, before[here], after[here])
        numbers[f"{weather}_better_cells"] = sum(one.low > 0 for one in changed.values())
        numbers[f"{weather}_worse_cells"] = sum(one.high < 0 for one in changed.values())
        numbers[f"{weather}_lost_cells"] = len(surely_lost(changed, LOST))
        for when, found in (("before", before[here]), ("after", after[here])):
            numbers[f"{weather}_blind_{when}"] = len(blind_cells(day, cell, found.astype(float)))
            for one in changed:
                rate = cell_rate(day[cell == one], found[cell == one])
                numbers |= rate.named(f"{weather}_cell_{one}_{when}")
        for one, moved in changed.items():
            numbers |= moved.named(f"{weather}_cell_{one}_change")
    return numbers | evenly(sheets, seen, places) | window_alarms(sheets[0], seen, places, limits)


def evenly(sheets: list[Sheet], seen: dict[str, FrameScores], places: Places) -> dict[str, float]:
    """Yanlış alarm ölçülen günlerde de tam eşit tutulsa kazanç ne olurdu? Karara girmez."""
    limits = equal_limits(sheets[0], seen[sheets[0].name])
    counted = gather(sheets, seen, places, limits)
    change = counted.after.astype(float) - counted.before
    return mean_by_day(counted.people.day[counted.weak], change[counted.weak]).named("even_gain")


def window_alarms(
    sheet: Sheet, seen: dict[str, FrameScores], places: Places, limits: dict[str, float]
) -> dict[str, float]:
    """Kare başına yanlış alarmın pencerenin içindeki bölümü, önce ve sonra."""
    numbers = {}
    old = {"A": MIN_SCORE, "B": MIN_SCORE}
    for when, scores, limit in (
        ("before", first_scores(sheet), old),
        ("after", seen[sheet.name], limits),
    ):
        kept, model = alarms(sheet, scores, limit), sheet.model[scores.alarm_frame]
        within = sum(
            inside(scores.alarm_box[kept & (model == one)], window).sum()
            for one, (_, window) in places.items()
        )
        numbers[f"window_alarms_{when}"] = within / len(sheet.frames)
    return numbers


def reasons(parts: dict[str, Part], sheets: list[Sheet], places: Places) -> dict[str, float]:
    """Zayıf hücrelerde kaçanlar ne kadar küçük? Model kutu çizmiş mi, eğitimde o yerler var mı?"""
    sizes, scores = [], []
    for sheet in sheets:
        missed = sheet.chosen[sheet.weak(places) & (sheet.people.found == 0)]
        sizes.append(sheet.labels.boxes[missed, 2:])
        scores.append(first_scores(sheet).person[missed])
    width, height = np.median(np.concatenate(sizes), axis=0)
    numbers = {"missed_width": width, "missed_height": height}
    numbers["missed_unsure"] = (np.concatenate(scores) > 0).mean()
    labels, groups = parts["first"].labels, parts["first"].groups
    counts, cell = enters_gate(labels.person_frame, labels.boxes), foot_cell(labels.boxes)
    for model, (cells, _) in places.items():
        trained = np.unique(training_frames(labels, groups, model)[0])
        here = counts & np.isin(labels.person_frame, trained)
        numbers[f"training_weak_{model.lower()}"] = np.isin(cell[here], cells).mean()
    return numbers


def report(numbers: dict[str, float]) -> None:
    def shown(name: str) -> str:
        ends = [100 * numbers[name + end] for end in ("", "_low", "_high") if name + end in numbers]
        return f"{ends[0]:+.1f}" + (f" [{ends[1]:+.1f}, {ends[2]:+.1f}]" if len(ends) > 1 else "")

    print(f"{numbers['days']:.0f} gün, zayıf hücrelerde {numbers['weak_labels']:.0f} etiket")
    for view in VIEWS:
        prefix = "" if view == VIEWS[0] else f"{view}_"
        gains = ", ".join(
            f"{words} {shown(prefix + name)}"
            for name, words in (
                ("weak_gain", "zayıf"),
                ("cold_gain", "soğuk"),
                ("warm_gain", "sıcak"),
                ("other_change", "öteki"),
                ("map_change", "bütün harita"),
            )
        )
        print(
            f"{view}: {gains}; yanlış alarm {100 * numbers[f'{prefix}alarm_growth']:+.1f}%, eşik"
            f" {numbers[f'{prefix}score_a']:.3f} ve {numbers[f'{prefix}score_b']:.3f}"
        )


if __name__ == "__main__":
    main()
