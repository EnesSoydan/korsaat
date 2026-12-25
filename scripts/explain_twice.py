"""Büyüteç sıcak günlerde neden kazandırmadı? Sonuç görüldükten sonra yapılan bir inceleme.

    uv run scripts/explain_twice.py

Önce scripts/measure_twice.py çalışmış olmalı. Üç şeye bakar: tek güven eşiği soğuk ve sıcak
günlerde aynı işi mi görüyor, insan çevresinden ne kadar ayrılıyor, büyüteç yalnız soğukta açık
olsaydı ne kazandırırdı? Sorular sonuç görüldükten sonra doğduğu için hiçbir sayı kapının
kararına girmez.
"""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from draw_summary import last_record, metrics
from look_twice import weak_places
from measure import DATA
from measure_rare import WEATHERS
from measure_shrunk import blind_cells, first_part, rare_part
from measure_twice import (
    Counted,
    Places,
    Sheet,
    alarms,
    count,
    equal_limits,
    first_scores,
    gather,
    measured,
    own_sheet,
)

from korsaat.ltd import read_temperatures
from korsaat.recall import MIN_SCORE, FrameScores
from korsaat.runs import Run
from korsaat.scene_map import WARM, mean_by_day

GROUPS = {"faint": (0, 20), "middle": (20, 40), "clear": (40, 256)}  # insanla çevresinin gri farkı
MARGIN = 3  # piksel; insanın çevresi diye bakılan şeridin kalınlığı
OLD = {"A": MIN_SCORE, "B": MIN_SCORE}  # büyüteçsiz bakışın güven eşiği


def main() -> None:
    params = {"groups": GROUPS, "margin": MARGIN}
    with Run("buyutec-neden", params=params, seed=0) as run:
        for table in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / table)
        parts = {"first": first_part(run), "rare": rare_part(run)}
        measurement, looked = last_record("buyutec"), last_record("ikinci-bakis")
        original = last_record("kucuk-bakis").parent / "guesses-original.npz"
        for path in (measurement, original, looked.parent / "guesses-window.npz"):
            run.add_input(path)
        places, numbers = weak_places(parts), metrics(measurement)
        own = own_sheet(parts, original)
        days = np.unique(own.labels.days)
        sheets = [measured(part, days) for part in parts.items()]
        with ProcessPoolExecutor(3) as pool:
            jobs = [(looked.parent, "window", sheet, places) for sheet in (own, *sheets)]
            tuned, *rest = pool.map(count, jobs)
        seen = dict(zip(parts, rest, strict=True))

        # Kapıda kullanılan tek eşik, iki havada kaç yanlış alarma izin verdi?
        first, both = sheets[0], {}
        celsius = read_temperatures(DATA, parts["first"].labels.names)
        warm = celsius[first.frames] >= WARM
        limits = {"A": numbers["score_a"], "B": numbers["score_b"]}
        for weather, hot in zip(WEATHERS, (False, True), strict=True):
            here = warm == hot
            for when, scores, limit in (
                ("before", first_scores(first), OLD),
                ("after", seen["first"], limits),
            ):
                run.log(**{f"{weather}_alarms_{when}": alarm_rate(first, scores, limit, here)})
            # Yanlış alarm o havanın kendi içinde eşit tutulsa ne olurdu?
            even = equal_limits(first, seen["first"], here)
            run.log(**{f"{weather}_score_{model.lower()}": one for model, one in even.items()})
            both[weather] = gather(sheets, seen, places, even)
        counted = by_weather(both)
        for weather, hot in zip(WEATHERS, (False, True), strict=True):
            here = counted.people.warm == hot
            day, cell = counted.people.day[here], counted.people.cell[here]
            blind = blind_cells(day, cell, counted.after[here].astype(float))
            run.log(**{f"{weather}_even_blind": len(blind)})

        weak = counted.weak
        day, hot_day, before = (
            counted.people.day[weak],
            counted.people.warm[weak],
            counted.before[weak],
        )
        change = counted.after[weak].astype(float) - before
        run.log(**mean_by_day(day, change).named("even_gain"))
        gap = np.concatenate([heat_gaps(sheet, places) for sheet in sheets])
        for weather, here in zip(WEATHERS, (~hot_day, hot_day), strict=True):
            run.log(**mean_by_day(day[here], change[here]).named(f"{weather}_even_gain"))
            run.log(**{f"{weather}_heat_gap": np.median(gap[here])})
        for name, (low, high) in GROUPS.items():
            here = (gap >= low) & (gap < high)
            run.log(**{f"{name}_before": before[here].mean()})
            run.log(**mean_by_day(day[here], change[here]).named(f"{name}_gain"))
            for weather, side in zip(WEATHERS, (~hot_day, hot_day), strict=True):
                run.log(**{f"{name}_share_{weather}": here[side].mean()})

        # Büyüteç yalnız soğukta açık olsaydı? Eşik, kapıdaki gibi hazırlık günlerinden seçilir.
        limits = equal_limits(own, tuned, celsius[own.frames] < WARM)
        run.log(**cold_only(sheets, seen, places, limits, ~warm))
        report(run.record["metrics"])


def alarm_rate(
    sheet: Sheet, scores: FrameScores, limits: dict[str, float], here: np.ndarray
) -> float:
    """Seçilen karelerde kare başına yanlış alarm."""
    return (alarms(sheet, scores, limits) & here[scores.alarm_frame]).sum() / here.sum()


def cold_only(
    sheets: list[Sheet],
    seen: dict[str, FrameScores],
    places: Places,
    limits: dict[str, float],
    cold_frames: np.ndarray,
) -> dict[str, float]:
    """Sıcakta kapalı duran büyütecin soğuk günlerdeki kazancı. Sıcakta hiçbir şey değişmez."""
    first, counted = sheets[0], gather(sheets, seen, places, limits)
    before = alarm_rate(first, first_scores(first), OLD, cold_frames)
    after = alarm_rate(first, seen[first.name], limits, cold_frames)
    numbers = {f"cold_only_score_{model.lower()}": one for model, one in limits.items()}
    numbers["cold_only_alarm_growth"] = after / before - 1
    day, cold = counted.people.day, ~counted.people.warm
    change = counted.after.astype(float) - counted.before
    for name, here in (("gain", counted.weak), ("other_change", ~counted.weak)):
        here = here & cold
        numbers |= mean_by_day(day[here], change[here]).named(f"cold_only_{name}")
    found = counted.after[cold].astype(float)
    blind = blind_cells(day[cold], counted.people.cell[cold], found)
    return numbers | {"cold_only_blind": len(blind)}


def by_weather(both: dict[str, Counted]) -> Counted:
    """Soğuk günlerin insanları soğuğun, sıcak günlerinki sıcağın eşiğiyle bulunmuş sayılır."""
    cold, warm = both["cold"], both["warm"]
    return cold._replace(after=np.where(cold.people.warm, warm.after, cold.after))


def heat_gaps(sheet: Sheet, places: Places) -> np.ndarray:
    """Zayıf hücrelerdeki her insanın, çevresinden kaç gri seviye ayrıldığı.

    Termal görüntüde gri seviye sıcaklığa bağlıdır. Fark küçükse insan zeminle karışır.
    """
    chosen = sheet.chosen[sheet.weak(places)]
    frame, boxes = sheet.labels.person_frame[chosen], sheet.labels.boxes[chosen]
    cuts = np.flatnonzero(np.diff(frame)) + 1
    paths = [DATA / sheet.labels.names[one] for one in frame[np.concatenate([[0], cuts])]]
    with ThreadPoolExecutor(12) as pool:
        return np.concatenate(list(pool.map(frame_gaps, paths, np.split(boxes, cuts))))


def frame_gaps(path: Path, boxes: np.ndarray) -> list[float]:
    return gaps_in(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), boxes)


def gaps_in(image: np.ndarray, boxes: np.ndarray) -> list[float]:
    """Kutunun orta yarısının ortalaması ile kutuyu saran şeridin ortancası arasındaki fark."""
    gaps = []
    for x, y, width, height in boxes:
        left, top = max(int(x), 0), max(int(y), 0)
        right, bottom = int(np.ceil(x + width)), int(np.ceil(y + height))
        body = image[top:bottom, int(x + width / 4) : int(np.ceil(x + 3 * width / 4))]
        side, above = min(left, MARGIN), min(top, MARGIN)
        shown = image[top - above : bottom + MARGIN, left - side : right + MARGIN]
        around = np.ones(shown.shape, bool)
        around[above : above + bottom - top, side : side + right - left] = False
        gaps.append(abs(body.mean() - np.median(shown[around])))
    return gaps


def report(numbers: dict[str, float]) -> None:
    for weather in WEATHERS:
        before, after = (numbers[f"{weather}_alarms_{when}"] for when in ("before", "after"))
        gain, low, high = (
            100 * numbers[f"{weather}_even_gain{end}"] for end in ("", "_low", "_high")
        )
        print(
            f"{weather}: kare başına yanlış alarm {before:.3f} -> {after:.3f}; o havada eşit"
            f" tutulsaydı {gain:+.1f} [{low:+.1f}, {high:+.1f}] puan, kör hücre"
            f" {numbers[f'{weather}_even_blind']:.0f}; insanın çevresinden farkı"
            f" {numbers[f'{weather}_heat_gap']:.0f} gri seviye"
        )
    for name, (low, high) in GROUPS.items():
        gain = [100 * numbers[f"{name}_gain{end}"] for end in ("", "_low", "_high")]
        print(
            f"fark {low}-{high}: soğukta %{100 * numbers[f'{name}_share_cold']:.0f}, sıcakta"
            f" %{100 * numbers[f'{name}_share_warm']:.0f}; önce bulunan"
            f" %{100 * numbers[f'{name}_before']:.1f}, kazanç {gain[0]:+.1f}"
            f" [{gain[1]:+.1f}, {gain[2]:+.1f}]"
        )
    gain, low, high = (100 * numbers[f"cold_only_gain{end}"] for end in ("", "_low", "_high"))
    print(
        f"yalnız soğukta açık olsaydı: soğukta {gain:+.1f} [{low:+.1f}, {high:+.1f}] puan, yanlış"
        f" alarm {100 * numbers['cold_only_alarm_growth']:+.1f}%, kör hücre"
        f" {numbers['cold_only_blind']:.0f}"
    )


if __name__ == "__main__":
    main()
