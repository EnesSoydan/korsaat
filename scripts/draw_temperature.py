"""Sıcaklık ölçümünün son kaydından docs/sicaklik.png grafiğini çizer. Model ve veri gerekmez.

uv run scripts/draw_temperature.py
"""

import json
from itertools import pairwise

import matplotlib.pyplot as plt
from draw_hours import SOFT_TEXT, TEXT, draw, mark, percent

from korsaat.runs import ROOT
from korsaat.temperature import COLDEST, LIMITS, SHARED, WARMEST

PICTURE = ROOT / "docs/sicaklik.png"


def main() -> None:
    records = sorted((ROOT / "runs").glob("*-sicaklik/run.json"))
    if not records:
        raise FileNotFoundError("Önce ölç: uv run scripts/measure_temperature.py")
    numbers = json.loads(records[-1].read_text(encoding="utf-8"))["metrics"]

    plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9}
    figure, (rates, alarms) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, height_ratios=[3, 1], layout="constrained"
    )
    title = "Kamera soğukta mı, sıcakta mı daha çok insan kaçırıyor?"
    figure.suptitle(title, x=0.01, ha="left", size=13, weight="bold", color=TEXT)

    middle = range(COLDEST + 1, WARMEST)  # karara girmeyen parçalar
    summary = f"En soğuk ile en sıcak arasındaki fark {interval(numbers, 'temperature_gap')}"
    draw(rates, numbers, "band_{}", f"Bulunan insanların yüzdesi. {summary}", quiet=middle)
    rates.set_ylim(0, 100)
    for band in (COLDEST, WARMEST):
        mark(rates, numbers, "band_{}", band, above=band == numbers["best_band"])

    draw(alarms, numbers, "band_{}_alarms", "100 karede yanlış alarm", quiet=middle)
    alarms.set_ylim(0, 1.1 * alarms.get_ylim()[1])
    names = [f"{low}-{high}" for low, high in pairwise(LIMITS)]
    names = [f"{LIMITS[0]}'in altı", *names, f"{LIMITS[-1]} ve üstü"]
    alarms.set_xticks(range(len(names)), names)
    alarms.set_xlabel("Hava sıcaklığı, derece", color=SOFT_TEXT)
    notes = (
        "Nokta ölçülen değer, çizgi %95 güven aralığı; iki farkın aralığı %97,5. Gri parçalar"
        " karara girmez.\nSıcaklık aynıyken"
        f" ({SHARED[0]}-{SHARED[1]} derece) 2020 ile 2021 arasındaki fark"
        f" {interval(numbers, 'year_gap')}.\n"
        f"Veri: LTDv2, CC BY-NC 4.0. Kayıt: runs/{records[-1].parent.name}"
    )
    figure.supxlabel(notes, x=0.01, ha="left", size=8, color=SOFT_TEXT)
    figure.savefig(PICTURE, dpi=200, facecolor="white")


def interval(numbers: dict[str, float], name: str) -> str:
    value, low, high = (percent(numbers[name + end]) for end in ("", "_low", "_high"))
    return f"{value} puan [{low}, {high}]"


if __name__ == "__main__":
    main()
