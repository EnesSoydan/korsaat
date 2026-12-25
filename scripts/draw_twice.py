"""İkinci bakıştan önce ve sonra kör nokta haritası.

    uv run scripts/draw_twice.py

Son büyüteç ölçümünün 163 gününden çizer. Üst sıra soğuk, alt sıra sıcak günler; solda yalnız
birinci bakış, sağda ikisi birlikte. Kesik çizgi büyütülen yerdir. Arkadaki sahne için data/
gerekir.
"""

import re
from itertools import product

import matplotlib.pyplot as plt
from draw_map import DARK, VIEW, WEATHERS, Map, draw_maps, paint_rate, weather_scenes
from draw_summary import last_record, metrics
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

from korsaat.runs import ROOT
from korsaat.second_look import Window

TIMES = ("before", "after")
MAGNIFIED = "#f2c744"  # büyütülen yerin çerçevesi
WORDS = {
    "buyutec.png": {
        "panels": (
            "Soğuk günler, tek bakış",
            "Soğuk günler, büyüteçle",
            "Sıcak günler, tek bakış",
            "Sıcak günler, büyüteçle",
        ),
        "title": "Büyüteç kör noktaları azaltıyor mu?",
        "explanation": (
            "Sayı, o hücreden geçen insanların yüzde kaçının bulunduğu. Beyaz çerçeve kör hücre:"
            " %95 güvenle, yarısından çoğu kaçıyor.\nKesik çizginin içi iki kat büyütülüp modele"
            " bir daha gösterildi. Sayı yazmayan hücrede en az %80'i bulundu."
        ),
        "notes": (
            "Aynı insanlar iki yolda da sayıldı. Yalnız yöntemin ayarında kullanılmayan {:.0f} gün"
            " sayıldığı için oranlar ana haritadakinden\nbiraz farklı. Veri: LTDv2, CC BY-NC 4.0."
            " Kayıt: {}"
        ),
        "obstacles": ("direk", "halatlar"),
    },
    "second-look.png": {
        "panels": (
            "Cold days, one look",
            "Cold days, with the magnifier",
            "Warm days, one look",
            "Warm days, with the magnifier",
        ),
        "title": "Does the magnifier shrink the blind spots?",
        "explanation": (
            "Each number is the share of people found in that cell, in percent. White frame: a"
            " blind cell; with 95% confidence, more than half are missed.\nThe area inside the"
            " dashed line was enlarged twice and shown to the model again. Cells without a number"
            " found at least 80%."
        ),
        "notes": (
            "The same people are counted both ways. Only the {:.0f} days not used for tuning the"
            " method count, so the rates differ a little from\nthe main map. Data: LTDv2, CC BY-NC"
            " 4.0. Record: {}"
        ),
        "obstacles": ("pole", "cables"),
    },
}


def main() -> None:
    record = last_record("buyutec")
    numbers, scenes = metrics(record), weather_scenes()
    looked = metrics(last_record("ikinci-bakis"))
    # İki modelin pencereleri bir iki piksel farklı olabilir; A modelininki çizilir.
    window = Window(int(looked["a_left"]), int(looked["a_top"]))
    for picture, words in WORDS.items():
        maps = [
            Map(words["panels"][2 * row + side], scenes[row], only(numbers, when), weather)
            for (row, weather), (side, when) in product(enumerate(WEATHERS), enumerate(TIMES))
        ]
        notes = words["notes"].format(numbers["days"], f"runs/{record.parent.name}")
        draw_maps(maps, paint_rate, words["title"], words["explanation"], notes, words["obstacles"])
        for axes in plt.gcf().axes[1::2]:
            outline(axes, window)
        plt.savefig(ROOT / "docs" / picture, dpi=200, facecolor=DARK.surface)
        plt.close()


def only(numbers: dict[str, float], when: str) -> dict[str, float]:
    """Önceki ya da sonraki oranlar, haritanın beklediği adlarla: cold_cell_12, cold_cell_12_low."""
    pattern = re.compile(rf"((?:cold|warm)_cell_\d+)_{when}(|_low|_high)")
    matches = {name: pattern.fullmatch(name) for name in numbers}
    return {match[1] + match[2]: numbers[name] for name, match in matches.items() if match}


def outline(axes: Axes, window: Window) -> None:
    """Büyütülen yerin, haritada görünen bölümü."""
    left, top = max(window.left, VIEW[0] + 1.5), max(window.top, VIEW[3] + 1.5)
    size = window.left + window.width - left, window.top + window.height - top
    style = {"edgecolor": MAGNIFIED, "linewidth": 1.6, "linestyle": (0, (4, 2.5))}
    axes.add_patch(Rectangle((left, top), *size, fill=False, zorder=5, **style))


if __name__ == "__main__":
    main()
