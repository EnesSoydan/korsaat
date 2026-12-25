"""Sonuç sayfalarındaki akış şemasını çizer. İki dil ve iki tema için dört resim yazar.

    uv run scripts/draw_flow.py

Şemayı önce GitHub canlı çiziyordu (Mermaid), bazı tarayıcılarda yazıların sağı kesildi. Resim her
yerde aynı görünür. Yerine sığmayan bir yazı olursa betik durur.
"""

from itertools import pairwise

import matplotlib.pyplot as plt
from draw_hours import LIGHT, Look
from draw_summary import DARK
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch

from korsaat.runs import ROOT

WIDTH, HEIGHT = 900, 1322  # 100 birim bir inç
MIDDLE = WIDTH / 2
LINE = 19
GAP = 12  # yazının iki yanında en az bu kadar boşluk kalır

# Sol, üst, en, boy
BANDS = {
    "data": (10, 10, 880, 128),
    "model": (10, 172, 880, 188),
    "decision": (10, 406, 880, 154),
    "map": (10, 594, 880, 154),
    "placement": (10, 782, 880, 154),
    "device": (10, 970, 880, 154),
    "magnifier": (10, 1158, 880, 154),
}
BOXES = {
    "labels": (25, 46, 250, 78),
    "chosen": (325, 46, 250, 78),
    "frames": (625, 46, 250, 78),
    "days_a": (25, 208, 170, 62),
    "model_a": (305, 208, 170, 62),
    "days_b": (25, 284, 170, 62),
    "model_b": (305, 284, 170, 62),
    "compare": (675, 208, 200, 138),
    "hour": (25, 442, 260, 104),
    "weather": (320, 442, 260, 104),
    "go_on": (615, 442, 260, 104),
    "cells": (25, 630, 260, 104),
    "holds": (320, 630, 260, 104),
    "blind": (615, 630, 260, 104),
    "put": (25, 818, 260, 104),
    "same": (320, 818, 260, 104),
    "rare": (615, 818, 260, 104),
    "shrink": (25, 1006, 260, 104),
    "kept": (320, 1006, 260, 104),
    "program": (615, 1006, 260, 104),
    "zoom": (25, 1194, 260, 104),
    "gain": (320, 1194, 260, 104),
    "verdict": (615, 1194, 260, 104),
}
ARROWS = [
    ("labels", "chosen", None),
    ("chosen", "frames", None),
    ("days_a", "model_a", "trains"),
    ("days_b", "model_b", "trains"),
    ("model_a", "compare", "measures_b"),
    ("model_b", "compare", "measures_a"),
    ("hour", "weather", None),
    ("weather", "go_on", None),
    ("cells", "holds", None),
    ("holds", "blind", None),
    ("put", "same", None),
    ("same", "rare", None),
    ("shrink", "kept", None),
    ("kept", "program", None),
    ("zoom", "gain", None),
    ("gain", "verdict", None),
]

# Kutular: başlık, açıklama, varsa sonuç
WORDS = {
    ("akis.png", "akis-koyu.png"): {
        "data": "1. Veri",
        "labels": ("Etiketler", "181 gün,\n373.149 kare"),
        "chosen": ("Kare seçimi", "her saatten 1.290,\ntoplam 30.960 kare"),
        "frames": ("Kısmi indirme", "48 GB'lık zip'ten\nyalnız seçilen kareler"),
        "model": "2. Eğitim ve ölçüm",
        "days_a": ("A günleri", "91 gün"),
        "model_a": ("A modeli", "YOLO26n"),
        "days_b": ("B günleri", "90 gün"),
        "model_b": ("B modeli", "YOLO26n"),
        "trains": "eğitir",
        "measures_b": "B günlerini ölçer",
        "measures_a": "A günlerini ölçer",
        "compare": ("Etiketle\nkarşılaştırma", "bulundu, kaçtı,\nyanlış alarm"),
        "result": "yakalama oranı ve güven aralığı",
        "decision": "3. Karar",
        "hour": ("Kapı 1: saat", "fark en az 10 puan mı?", "gösterilemedi"),
        "weather": (
            "Kapı 2: sıcaklık",
            "fark en az 10 puan ve\nyıldan bağımsız mı?",
            "yıl şartı kıl payı sağlanmadı",
        ),
        "go_on": ("Devam kararı", "yıl farkının sınırı", "7,5 puandan 10'a çıktı"),
        "map": "4. Harita",
        "cells": ("Hücreler", "86 yer, 24×24 piksel;\nsoğuk ve sıcak günler ayrı"),
        "holds": ("Kapı 3: harita", "görmediği günlerde de\ntutuyor mu?", "tutuyor, kapı geçildi"),
        "blind": (
            "Kör hücreler",
            "insanların yarısından\nçoğunun kaçtığı yerler",
            "soğukta 4, sıcakta 8",
        ),
        "placement": "5. Yerleştirme ve az geçilen yerler",
        "put": (
            "İnsan koymak",
            "kayıttan kesilen insan\nbaşka bir yere konur",
            "kontrol deneyi geçildi",
        ),
        "same": ("Kapı 4: yerleştirme", "aynı zayıf yerler\nçıkıyor mu?", "çıkıyor, kapı geçildi"),
        "rare": (
            "Kapı 6: az geçilen yerler",
            "10.454 kare daha inince\nharitaya giriyorlar mı?",
            "11 hücre girdi, toplam 97",
        ),
        "device": "6. Cihaz",
        "shrink": (
            "Küçültme",
            "32 bitlik sayılar\n16 ve 8 bite yuvarlanır",
            "TensorRT ile derlenir",
        ),
        "kept": (
            "Kapı 7: küçük model",
            "8 bitte harita\naynı kalıyor mu?",
            "kalıyor, kapı geçildi",
        ),
        "program": (
            "Kapı 8: C++ uygulaması",
            "Python'la aynı kararlar,\nkamera hızında mı?",
            "evet, kapı geçildi",
        ),
        "magnifier": "7. Kör noktalara büyüteç",
        "zoom": (
            "İkinci bakış",
            "en zayıf yer iki kat\nbüyütülüp yeniden gösterilir",
            "yerini harita söyler",
        ),
        "gain": (
            "Kapı 9: büyüteç",
            "zayıf yerlerde daha çok\ninsan bulunuyor mu?",
            "soğukta evet, sıcakta hayır",
        ),
        "verdict": (
            "Karar",
            "iki havada da kazanç\nşartı sağlanmadı",
            "uygulamaya eklenmedi",
        ),
    },
    ("flow.png", "flow-dark.png"): {
        "data": "1. Data",
        "labels": ("Labels", "181 days,\n373,149 frames"),
        "chosen": ("Frame selection", "1,290 per hour of day,\n30,960 in total"),
        "frames": ("Partial download", "only the chosen frames\nfrom a 48 GB zip"),
        "model": "2. Training and measuring",
        "days_a": ("A days", "91 days"),
        "model_a": ("Model A", "YOLO26n"),
        "days_b": ("B days", "90 days"),
        "model_b": ("Model B", "YOLO26n"),
        "trains": "trains",
        "measures_b": "measures B days",
        "measures_a": "measures A days",
        "compare": ("Compare\nwith labels", "found, missed,\nfalse alarm"),
        "result": "recall and confidence intervals",
        "decision": "3. Decision",
        "hour": ("Gate 1: hour", "at least 10 points apart?", "not shown"),
        "weather": (
            "Gate 2: temperature",
            "at least 10 points apart,\nand not due to the year?",
            "year check narrowly failed",
        ),
        "go_on": ("Going on", "limit on the year gap", "raised from 7.5 to 10 points"),
        "map": "4. Map",
        "cells": ("Cells", "86 places, 24×24 pixels;\ncold and warm days apart"),
        "holds": ("Gate 3: map", "does it hold on days\nit has not seen?", "it does, gate passed"),
        "blind": (
            "Blind cells",
            "places where more than\nhalf are missed",
            "4 on cold days, 8 on warm",
        ),
        "placement": "5. Placed people and rarely walked places",
        "put": (
            "Placing people",
            "cut from the footage and\nput somewhere else",
            "control test passed",
        ),
        "same": ("Gate 4: placement", "does it give the same\nweak spots?", "it does, gate passed"),
        "rare": (
            "Gate 6: rarely walked places",
            "can they join the map\nwith 10,454 more frames?",
            "11 cells joined, 97 in all",
        ),
        "device": "6. Device",
        "shrink": (
            "Shrinking",
            "32-bit numbers are\nrounded to 16 and 8 bits",
            "compiled with TensorRT",
        ),
        "kept": (
            "Gate 7: small model",
            "does the map stay\nthe same in 8 bits?",
            "it does, gate passed",
        ),
        "program": (
            "Gate 8: C++ program",
            "same decisions as Python,\nat camera speed?",
            "yes, gate passed",
        ),
        "magnifier": "7. A magnifier for the blind spots",
        "zoom": (
            "Second look",
            "the weakest area, enlarged\ntwice, is shown again",
            "the map says where",
        ),
        "gain": (
            "Gate 9: magnifier",
            "are more people found\nin the weak places?",
            "cold days yes, warm days no",
        ),
        "verdict": (
            "Decision",
            "a gain was required\non cold and warm days",
            "not added to the program",
        ),
    },
}


def main() -> None:
    plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"]}
    for pictures, words in WORDS.items():
        for picture, look in zip(pictures, (LIGHT, DARK), strict=True):
            draw_flow(words, look)
            plt.savefig(ROOT / "docs" / picture, dpi=200, facecolor=look.surface)
            plt.close()


def draw_flow(words: dict, look: Look) -> None:
    axes = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100)).add_axes((0, 0, 1, 1))
    axes.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    axes.axis("off")

    for name, place in BANDS.items():
        left, top, width, _ = place
        frame(axes, place, facecolor=(look.grid, 0.4), edgecolor="none")
        write(axes, left + 15, top + 19, words[name], width - 30, ha="left", color=look.soft_text)
    for name, place in BOXES.items():
        frame(axes, place, facecolor=look.surface, edgecolor=look.baseline)
        fill(axes, place, words[name], look)

    for start, end, label in ARROWS:
        left, top, width, height = BOXES[start]
        right, middle = BOXES[end][0], top + height / 2
        arrow(axes, (left + width, middle), (right, middle), look)
        if label:
            room, center = right - left - width, (left + width + right) / 2
            write(axes, center, middle - 11, words[label], room, ha="center", color=look.soft_text)
    for (_, top, _, height), below in pairwise(BANDS.values()):
        arrow(axes, (MIDDLE, top + height), (MIDDLE, below[1]), look)
    between = BANDS["decision"][1] - 23
    write(axes, MIDDLE + 14, between, words["result"], 400, ha="left", color=look.soft_text)


def frame(axes: Axes, place: tuple[int, int, int, int], **style) -> None:
    left, top, width, height = place
    corners = "round,pad=0,rounding_size=8"
    axes.add_patch(FancyBboxPatch((left, top), width, height, boxstyle=corners, lw=1.2, **style))


def fill(axes: Axes, place: tuple[int, int, int, int], words: tuple[str, ...], look: Look) -> None:
    """Kutunun yazıları: kalın başlık, soluk açıklama, varsa kalın sonuç."""
    left, top, width, height = place
    bold = {"weight": "bold", "color": look.text}
    styles = (bold, {"color": look.soft_text}, bold)
    lines = [
        (line, style)
        for part, style in zip(words, styles, strict=False)
        for line in part.split("\n")
    ]
    first = top + (height - LINE * (len(lines) - 1)) / 2
    for row, (line, style) in enumerate(lines):
        write(axes, left + width / 2, first + LINE * row, line, width, ha="center", **style)


def write(axes: Axes, x: float, y: float, line: str, room: float, **style) -> None:
    """Yazar; iki yanında boşluk kalmıyorsa durur."""
    text = axes.text(x, y, line, size=10.5, va="center", **style)
    width = 100 * text.get_window_extent().width / axes.figure.dpi
    if width > room - 2 * GAP:
        raise ValueError(f"Yazı yerine sığmıyor ({width:.0f} birim, yer {room - 2 * GAP}): {line}")


def arrow(axes: Axes, start: tuple[float, float], end: tuple[float, float], look: Look) -> None:
    style = {"arrowstyle": "-|>", "color": look.soft_text, "shrinkA": 0, "shrinkB": 0}
    axes.annotate("", xy=end, xytext=start, arrowprops=style | {"mutation_scale": 11})


if __name__ == "__main__":
    main()
