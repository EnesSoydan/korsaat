"""Sonuç sayfalarındaki özet grafiği son iki ölçümün kaydından çizer. Model ve veri gerekmez.

    uv run scripts/draw_summary.py

Uzaklık, sıcaklık ve saat aynı ölçekte yan yana durur. İki dil ve iki tema için dört resim yazar;
Sayfa, GitHub'ın açık veya koyu temasına uyanı gösterir.
"""

import json
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
from draw_hours import LIGHT, Look, draw, mark, with_sign

from korsaat.recall import HOURS, MIN_HEIGHT, SIZE_LIMITS
from korsaat.runs import ROOT
from korsaat.temperature import COLDEST, LIMITS, WARMEST

DISTANCES = ("near", "middle", "far")
HEIGHTS = (
    f"{SIZE_LIMITS[1]}+",
    f"{SIZE_LIMITS[0]}-{SIZE_LIMITS[1]}",
    f"{MIN_HEIGHT}-{SIZE_LIMITS[0]}",
)
BANDS = [f"band_{band}" for band in range(len(LIMITS) + 1)]
HOUR_NAMES = [f"hour_{hour:02d}" for hour in range(HOURS)]
BAND_LABELS = [
    f"<{LIMITS[0]}",
    *(f"{low}-{high}" for low, high in pairwise(LIMITS)),
    f"≥{LIMITS[-1]}",
]
DARK = Look("#0d1117", "#efefef", "#9c9c9c", "#262c34", "#4a525c", "#338ced", "#8c8c8c")
WORDS = {
    ("ozet.png", "ozet-koyu.png"): {
        "title": "Modelin bulduğu insanların yüzdesi en çok uzaklıkla değişiyor",
        "panels": ("Uzaklık", "Hava sıcaklığı", "Günün saati"),
        "distances": ("Yakın", "Orta", "Uzak"),
        "units": ("Görüntüdeki boy, piksel", "°C", "Saat"),
        "notes": (
            "Nokta ölçülen değer, çizgi %95 güven aralığı. Sıcaklık ve saat karşılaştırılırken"
            " yakın, orta ve uzaktakilerin payı sabit tutuldu.\n"
            "Soğuk günler 2021'den, sıcak günler neredeyse hep 2020'den: ortadaki fark yalnız"
            " sıcaklığa bağlanamaz.\n"
            "Veri: LTDv2, CC BY-NC 4.0. Kayıtlar: {}"
        ),
        "write": with_sign,
    },
    ("summary.png", "summary-dark.png"): {
        "title": "The share of people the model finds changes most with distance",
        "panels": ("Distance", "Air temperature", "Hour of day"),
        "distances": ("Near", "Middle", "Far"),
        "units": ("Height in the image, pixels", "°C", "Hour"),
        "notes": (
            "Dot: measured value, line: 95% confidence interval. For temperature and hour, the"
            " mix of near, middle and far people is held constant.\n"
            "The cold days are from 2021 and nearly all warm days from 2020, so the middle panel"
            " is not the effect of temperature alone.\n"
            "Data: LTDv2, CC BY-NC 4.0. Records: {}"
        ),
        "write": lambda share: f"{100 * share:.1f}%",
    },
}


def main() -> None:
    hours, temperatures = (last_record(name) for name in ("saatler", "sicaklik"))
    source = ", ".join(f"runs/{path.parent.name}" for path in (hours, temperatures))
    for pictures, words in WORDS.items():
        for picture, look in zip(pictures, (LIGHT, DARK), strict=True):
            draw_summary(metrics(hours), metrics(temperatures), words, look, source)
            plt.savefig(ROOT / "docs" / picture, dpi=200, facecolor=look.surface)
            plt.close()


def last_record(name: str) -> Path:
    records = sorted((ROOT / "runs").glob(f"*-{name}/run.json"))
    if not records:
        raise FileNotFoundError(f"runs/ altında {name} kaydı yok, önce ölç")
    return records[-1]


def metrics(record: Path) -> dict[str, float]:
    return json.loads(record.read_text(encoding="utf-8"))["metrics"]


def draw_summary(
    hours: dict[str, float], temperatures: dict[str, float], words: dict, look: Look, source: str
) -> None:
    plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9.5}
    figure, (distance, temperature, hour) = plt.subplots(
        1, 3, figsize=(9, 4.2), sharey=True, width_ratios=[3, 5, 10], layout="constrained"
    )
    figure.suptitle(words["title"], x=0.01, ha="left", size=13, weight="bold", color=look.text)
    labels = {"write": words["write"], "look": look}

    draw(distance, hours, DISTANCES, words["panels"][0], look=look)
    for place in range(len(DISTANCES)):
        mark(distance, hours, DISTANCES, place, above=False, **labels)
    groups = [f"{name}\n{size}" for name, size in zip(words["distances"], HEIGHTS, strict=True)]
    distance.set_xticks(range(len(DISTANCES)), groups)
    distance.set_xlim(-0.6, len(DISTANCES) - 0.4)

    draw(temperature, temperatures, BANDS, words["panels"][1], look=look)
    for band in (COLDEST, WARMEST):
        above = band == temperatures["best_band"]
        mark(temperature, temperatures, BANDS, band, above, **labels)
    temperature.set_xticks(range(len(BANDS)), BAND_LABELS)
    temperature.set_xlim(-0.6, len(BANDS) - 0.4)

    draw(hour, hours, HOUR_NAMES, words["panels"][2], look=look)
    for which in ("best_hour", "worst_hour"):
        above = which == "best_hour"
        mark(hour, hours, HOUR_NAMES, int(hours[which]), above, **labels)
    hour.set_xticks(range(0, HOURS, 3), [f"{which:02d}" for which in range(0, HOURS, 3)])

    for axes, unit in zip((distance, temperature, hour), words["units"], strict=True):
        axes.set_ylim(0, 100)
        axes.set_xlabel(unit, size=8.5, color=look.soft_text)
    notes = words["notes"].format(source)
    figure.supxlabel(notes, x=0.01, ha="left", size=8.5, color=look.soft_text)


if __name__ == "__main__":
    main()
