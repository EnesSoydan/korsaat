"""Gerçek insanların ve yerleştirilenlerin haritasını yan yana çizer.

    uv run scripts/draw_placed_map.py

Soldaki haritalar son harita kaydından, sağdakiler son yerleştirme kaydından gelir. Arkadaki sahne
için data/ gerekir.
"""

import matplotlib.pyplot as plt
from draw_map import WEATHERS, Map, draw_maps, paint_rate, weather_scenes
from draw_summary import DARK, last_record, metrics

from korsaat.runs import ROOT

WORDS = {
    "yerlestirme.png": {
        "title": "Yerleştirilen insanlar aynı yerleri mi gösteriyor?",
        "explanation": (
            "Solda kayıttaki gerçek insanlar, sağda görüntüye bizim koyduklarımız. Sayı, o hücrede"
            " yüzde kaçının bulunduğu; turuncu\nkoyulaştıkça kaçan artıyor. Beyaz çerçeve kör"
            " hücre: %95 güvenle, yarısından çoğu kaçıyor. Sayı yazmayan hücrede en az %80'i"
            " bulundu."
        ),
        "weathers": ("Soğuk günler", "Sıcak günler"),
        "people": ("gerçek insanlar", "konan insanlar"),
        "obstacles": ("direk", "halatlar"),
        "notes": (
            "Konan insanlar aynı kayıttan kesildi; yerleri ve boyları, o hücreden aynı havada"
            " geçmiş gerçek insanlardan alındı. Oran tek kareye göre.\nArkadaki sahne gündüz"
            " karelerinin ortancası. Veri: LTDv2, CC BY-NC 4.0. Kayıtlar: {}"
        ),
    },
    "placed.png": {
        "title": "Do the placed people point to the same spots?",
        "explanation": (
            "Left: the real people in the recording. Right: people we put into the image. Each"
            " number is the share found in that cell, in percent;\nthe stronger the orange, the"
            " more were missed. White frame: a blind cell; with 95% confidence, more than half are"
            " missed. No number: at least 80% found."
        ),
        "weathers": ("Cold days", "Warm days"),
        "people": ("real people", "placed people"),
        "obstacles": ("pole", "cables"),
        "notes": (
            "Placed people were cut from the same recording; their positions and heights come from"
            " real people who passed that cell in the same weather. Rates are per frame.\nThe"
            " scene behind is the median of daytime frames. Data: LTDv2, CC BY-NC 4.0. Records: {}"
        ),
    },
}


def main() -> None:
    records = [last_record(name) for name in ("harita", "yerlestirme")]
    real, placed = (metrics(record) for record in records)
    placed = {name.removeprefix("label_"): value for name, value in placed.items()}
    source = ", ".join(f"runs/{record.parent.name}" for record in records)
    scenes = weather_scenes()
    for picture, words in WORDS.items():
        maps = [
            Map(f"{weather_name}: {people}", scene, numbers, weather)
            for weather, weather_name, scene in zip(
                WEATHERS, words["weathers"], scenes, strict=True
            )
            for people, numbers in zip(words["people"], (real, placed), strict=True)
        ]
        notes = words["notes"].format(source)
        draw_maps(maps, paint_rate, words["title"], words["explanation"], notes, words["obstacles"])
        plt.savefig(ROOT / "docs" / picture, dpi=200, facecolor=DARK.surface)
        plt.close()


if __name__ == "__main__":
    main()
