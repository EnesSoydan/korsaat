"""İkinci soruyu ölçer: yakalama oranı soğuk ve sıcak havada farklı mı?

    uv run scripts/measure_temperature.py

Modelleri yeniden çalıştırmaz, ilk ölçümün sakladığı tahminleri okur. Kurallar docs/tasarim.md
dosyasında.
"""

import json

import numpy as np

from korsaat.ltd import Labels, read_tables, read_temperatures
from korsaat.recall import compare_frames, enters_gate, size_group
from korsaat.runs import ROOT, Run
from korsaat.temperature import (
    CONFIDENCE,
    LIMITS,
    SHARED,
    rate_by_band,
    temperature_gap,
    year_gap,
)

DATA = ROOT / "data/ltdv2"
SIZES = ("far", "middle", "near")


def main() -> None:
    params = {"limits": LIMITS, "shared": SHARED, "confidence": CONFIDENCE}
    with Run("sicaklik", gate="sicaklik", params=params, seed=0) as run:
        labels, _ = read_tables(DATA)
        celsius = read_temperatures(DATA, labels.names)
        for name in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / name)
        run.log(**measure(labels, celsius, saved_guesses(run, len(labels.names))))
        found = run.record["metrics"]
        for name in ("temperature_gap", "year_gap"):
            value, low, high = (found[name + end] for end in ("", "_low", "_high"))
            print(f"{name}: {value:.3f} [{low:.3f}, {high:.3f}]")
        print(f"best_band: {found['best_band']:.0f}, best_year: {found['best_year']:.0f}")


def saved_guesses(run: Run, frames: int) -> list[np.ndarray]:
    """İlk ölçümde modellerin her karede çizdiği kutular: x1, y1, x2, y2, güven."""
    records = sorted((ROOT / "runs").glob("*-saatler/run.json"))
    if not records:
        raise FileNotFoundError("Önce ilk ölçümü yap: uv run scripts/measure.py")
    first = json.loads(records[-1].read_text(encoding="utf-8"))
    if first["status"] != "ok" or first["inputs"][:2] != run.record["inputs"][:2]:
        raise ValueError("Son ölçümün tahminleri bugünkü karelere ve insanlara ait değil.")
    path = records[-1].parent / "guesses.npz"
    run.add_input(path)
    saved = np.load(path)
    return np.split(saved["boxes"], np.searchsorted(saved["frame"], np.arange(1, frames)))


def measure(labels: Labels, celsius: np.ndarray, guesses: list[np.ndarray]) -> dict[str, float]:
    """Önce kapının baktığı iki fark, sonra karara girmeyen ayrıntılar; hepsi aralığıyla."""
    found, alarms = compare_frames(labels.person_frame, labels.boxes, guesses)
    gate = enters_gate(labels.person_frame, labels.boxes)
    frame, sizes = labels.person_frame[gate], size_group(labels.boxes[gate])
    people = labels.days[frame], labels.hours[frame], sizes, celsius[frame], found[gate]

    best, worst, gap = temperature_gap(*people)
    numbers = gap.named("temperature_gap") | {"best_band": best, "worst_band": worst}
    best, _, gap = year_gap(*people)
    numbers |= gap.named("year_gap") | {"best_year": 2020 + best, "boxes": len(frame)}

    for band, rate in rate_by_band(*people).items():
        numbers |= rate.named(f"band_{band}")
    for size, name in enumerate(SIZES):
        same_size = [column[sizes == size] for column in people]
        for band, rate in rate_by_band(*same_size).items():
            numbers |= rate.named(f"band_{band}_{name}")
    # Kare başına yanlış alarmın hesabı da aynı; insan yerine kareler, bulunan yerine alarm sayılır.
    everything = labels.days, labels.hours, 0 * alarms, celsius, alarms
    for band, rate in rate_by_band(*everything).items():
        numbers |= rate.named(f"band_{band}_alarms")
    return numbers


if __name__ == "__main__":
    main()
