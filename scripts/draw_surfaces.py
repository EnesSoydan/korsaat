"""docs/yuzeyler.png resmini çizer: sahne, piksellerin ısınmasına bakarak yüzeylere ayrılıyor.

    uv run scripts/draw_surfaces.py

Isınma eğrilerini scripts/measure_surfaces.py kaydının klasöründen okur. Arkadaki sahne günlerin
ortancasıdır, içinde insan yoktur; onun için data/ gerekir.
"""

import matplotlib.pyplot as plt
import numpy as np
from compose import people
from draw_map import median_scene, write
from draw_steps import plain_plot, sheet
from draw_summary import DARK, last_record

from korsaat.ltd import FRAME_SIZE
from korsaat.runs import ROOT
from korsaat.scene import SHAPE
from korsaat.surfaces import group_surfaces

VIEW = (22, 384, 288, 44)  # görüntünün çizilen kısmı: sol, sağ, alt, üst
GROUPS = 6
KINDS = {  # yüzeyin adı, üstündeki bir nokta, rengi, boyanıp boyanmadığı, eğride adının yeri
    "yol": ((285, 225), "#338ced", True, (15.5, 0.78)),
    "direk, duvar, çalı": ((184, 120), "#e76624", True, (0.3, 1.2)),
    "su": ((60, 215), "#00a888", True, (11.6, -1.45)),
    "çadır": ((330, 66), "#c9ced6", False, (10.4, 2.45)),
}
NAMES = {
    "yol": (285, 225),
    "su": (60, 215),
    "direk": (184, 120),
    "çadır": (330, 66),
    "çalılar": (357, 172),
    "duvar": (103, 262),
    "kutular": (146, 176),
}


def main() -> None:
    plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9}
    record = last_record("yuzeyler")
    curves = np.load(record.parent / "curves.npz")["curves"]
    surface = group_surfaces(curves.reshape(-1, *SHAPE), GROUPS)
    labels, _, _ = people()
    scene = median_scene(labels, np.ones(len(labels.names), bool))
    figure, (picture, lines) = sheet(
        "Sahneyi ısınmasından okumak",
        (
            (
                "Aynı renk, aynı ısınma",
                "Benzer ısınan pikseller aynı yüzey.\nSınırları kod buldu, adları biz yazdık.",
            ),
            (
                "Neden ayrılıyorlar?",
                "Sıcak günlerde saat saat ne kadar sıcak\n"
                "göründükleri. Her malzeme başka ısınıyor.",
            ),
        ),
        "Her pikselin 24 saatlik ısınma eğrisi kısaltıldı (PCA), benzeyenler toplandı"
        f" (k-means, {GROUPS} küme).\nVeri: LTDv2, CC BY-NC 4.0. Kayıt: runs/{record.parent.name}",
        columns=2,
        ratio=(VIEW[2] - VIEW[3]) / (VIEW[1] - VIEW[0]),
    )
    whole = {"extent": (0, *FRAME_SIZE, 0), "aspect": "auto"}
    picture.imshow(0.95 * scene, cmap="gray", vmin=0, vmax=1, **whole)
    paint = np.zeros((*SHAPE, 4))
    plot = plain_plot(lines, (0, 23), (-2.3, 3), "Saat")
    plot.axhline(0, color=DARK.baseline, linewidth=1)
    for name, ((x, y), color, painted, at) in KINDS.items():
        here = surface == surface[y, x]
        if painted:
            paint[here] = (*plt.matplotlib.colors.to_rgb(color), 0.62)
        plot.plot(range(24), curves[1][:, here].mean(axis=1), color=color, linewidth=2)
        plot.text(*at, name, color=DARK.text, size=8.5, va="center")
    picture.imshow(paint, interpolation="nearest", **whole)
    picture.set(xlim=VIEW[:2], ylim=VIEW[2:])
    for name, (x, y) in NAMES.items():
        write(picture, x, y, name, size=8.5, weight="bold")
    plot.set(xticks=(0, 6, 12, 18), yticks=())
    plot.set_ylabel("Ne kadar sıcak görünüyor", size=8, color=DARK.soft_text, labelpad=2)
    figure.savefig(ROOT / "docs/yuzeyler.png", dpi=200, facecolor=DARK.surface)


if __name__ == "__main__":
    main()
