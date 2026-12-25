"""README'lerdeki dört kareyi çizer: kayıt, sayım, harita, uygulama.

    uv run scripts/draw_overview.py

docs/adimlar.jpg ve İngilizcesi docs/steps.jpg yazılır. Önce scripts/walk_drawn.py çalışmış
olmalı. Kareler tanıtım videosundakilerle aynı: sahne günlerin
ortancası, kayıttaki insanlar nokta, yürüyen kişi çizim.
"""

import cv2
import numpy as np
from draw_video import (
    BACK,
    ENGLISH,
    SOFT,
    TEXT,
    TURKISH,
    Material,
    Words,
    add_dots,
    dimmed,
    frame_cell,
    gather,
    paint_map,
    paste,
    some_people,
    sprite,
    walk_picture,
)
from PIL import Image

from korsaat.runs import ROOT

WIDE, HIGH, GAP, BELOW = (
    880,
    606,
    40,
    122,
)  # bir karenin boyu, aradaki boşluk, altındaki yazının yeri
STEP = 66  # yürüyüşün gösterilen karesi; çizim yakında, uygulama onu buluyor
LANGUAGES = (
    (
        "adimlar.jpg",
        TURKISH,
        ("Kayıt", "181 gün, sabit kamera"),
        ("Sayım", "mavi bulundu, turuncu kaçtı"),
        ("Harita", "beyaz çerçeve: kör hücre"),
        ("Uygulama", "C++ ile, kamera hızında"),
    ),
    (
        "steps.jpg",
        ENGLISH,
        ("Footage", "181 days, fixed camera"),
        ("Count", "blue found, orange missed"),
        ("Map", "white frame: blind cell"),
        ("Program", "C++, at camera speed"),
    ),
)


def main() -> None:
    material = gather()
    for name, words, *captions in LANGUAGES:
        page = draw(pictures(material, words), captions)
        Image.fromarray(page).save(ROOT / "docs" / name, quality=88, subsampling=0, optimize=True)


def pictures(material: Material, words: Words) -> list[np.ndarray]:
    scene = dimmed(material.scenes["warm"])
    _, places, colors = some_people(material.people)
    painted, blind = paint_map(scene, material.numbers, "warm")
    for corner in blind:
        frame_cell(painted, corner, 6)
    return [
        cv2.convertScaleAbs(scene, alpha=1.35),
        add_dots(scene.copy(), places, colors),
        painted,
        walk_picture(material.walk, STEP, words),
    ]


def draw(shown: list[np.ndarray], captions: list[tuple[str, str]]) -> np.ndarray:
    """İkişerli iki sıra; her karenin altında numarası, adı ve kısa açıklaması."""
    page = np.full((2 * (HIGH + BELOW), 2 * WIDE + GAP, 3), BACK, np.uint8)
    for number, (picture, (name, note)) in enumerate(zip(shown, captions, strict=True)):
        row, column = divmod(number, 2)
        x, y = column * (WIDE + GAP), row * (HIGH + BELOW)
        small = cv2.resize(picture, (WIDE, HIGH), interpolation=cv2.INTER_AREA)
        page[y : y + HIGH, x : x + WIDE] = small
        title = sprite(f"{number + 1}  {name}", 50, TEXT, bold=True)
        paste(page, title, (x + 4, y + HIGH + 14))
        paste(page, sprite(note, 42, SOFT), (x + title.shape[1] + 34, y + HIGH + 20))
    return page


if __name__ == "__main__":
    main()
