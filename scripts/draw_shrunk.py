"""Model 8 bite küçültülünce haritanın nerede değiştiğini çizer.

    uv run scripts/draw_shrunk.py

Üst sırada eşik asıl modeldeki gibi, alt sırada yanlış alarm eşit kalacak biçimde yeniden seçilmiş.
Sayılar son ölçümden, arkadaki sahne indirilen karelerden gelir; bu yüzden data/ gerekir.
"""

import matplotlib.pyplot as plt
from draw_map import (
    BETTER,
    DARK,
    MISSED,
    WEATHERS,
    Map,
    draw_maps,
    paint_cell,
    weather_scenes,
)
from draw_summary import last_record, metrics
from matplotlib.axes import Axes

from korsaat.runs import ROOT

FULL_CHANGE = 0.05  # değişimin bu kadarında renk en koyu
SMALLEST = 0.01  # bundan küçük değişime sayı yazılmaz
ROWS = ("int8_untuned", "int8")
WORDS = {
    "kucuk-model.png": {
        "panels": (
            "Soğuk günler, eşik aynı",
            "Sıcak günler, eşik aynı",
            "Soğuk günler, eşik yeniden seçildi",
            "Sıcak günler, eşik yeniden seçildi",
        ),
        "title": "Model 8 bite küçültülünce harita nerede değişiyor?",
        "explanation": (
            "Sayı, bulunan insan oranının kaç puan değiştiği. Turuncu kayıp, mavi kazanç; 5 puanda"
            " renk en koyu.\nBir puandan küçük değişimlere sayı yazılmadı."
        ),
        "notes": (
            "Aynı insanlar iki sürümde de sayıldı. Yeni eşik, kare başına yanlış alarm asıl"
            " modeldeki kadar olsun diye, modelin ölçmediği günlerde seçildi.\nVeri: LTDv2,"
            " CC BY-NC 4.0. Kayıt: {}"
        ),
        "obstacles": ("direk", "halatlar"),
    },
    "small-model.png": {
        "panels": (
            "Cold days, same threshold",
            "Warm days, same threshold",
            "Cold days, threshold chosen again",
            "Warm days, threshold chosen again",
        ),
        "title": "Where does the map change when the model shrinks to 8 bits?",
        "explanation": (
            "Each number is the change in the share of people found, in points. Orange is a loss,"
            " blue a gain; the colour is strongest at 5 points.\nChanges below one point have no"
            " number."
        ),
        "notes": (
            "The same people are counted in both versions. The new threshold keeps false alarms per"
            " frame equal to the original model's; it was chosen on days that model does not"
            " measure.\nData: LTDv2, CC BY-NC 4.0. Record: {}"
        ),
        "obstacles": ("pole", "cables"),
    },
}


def main() -> None:
    record = last_record("kucuk-model")
    numbers, scenes = metrics(record), weather_scenes()
    for picture, words in WORDS.items():
        maps = [
            Map(words["panels"][2 * row + side], scenes[side], only(numbers, version), weather)
            for row, version in enumerate(ROWS)
            for side, weather in enumerate(WEATHERS)
        ]
        notes = words["notes"].format(f"runs/{record.parent.name}")
        draw_maps(
            maps, paint_change, words["title"], words["explanation"], notes, words["obstacles"]
        )
        plt.savefig(ROOT / "docs" / picture, dpi=200, facecolor=DARK.surface)
        plt.close()


def only(numbers: dict[str, float], version: str) -> dict[str, float]:
    """Bir sürümün sayıları, haritanın beklediği adlarla: cold_cell_12, warm_cell_12..."""
    start = f"{version}_"
    return {
        name.removeprefix(start): value for name, value in numbers.items() if name.startswith(start)
    }


def paint_change(axes: Axes, place: tuple[int, int], numbers: dict[str, float], name: str) -> None:
    change = numbers[name]
    text = f"{100 * change:+.0f}".replace("-", "−") if abs(change) >= SMALLEST else ""
    color = MISSED if change < 0 else BETTER
    paint_cell(axes, place, color, min(abs(change) / FULL_CHANGE, 1), text)


if __name__ == "__main__":
    main()
