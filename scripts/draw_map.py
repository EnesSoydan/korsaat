"""Harita ölçümünün son kaydından kör nokta haritalarını çizer.

    uv run scripts/draw_map.py

İki dilde ikişer resim yazar: hücrelerin yakalama oranı ve aynı uzaklıktaki öteki yerlere göre
farkı. Sayılar kayıttan, arkadaki sahne indirilen karelerden gelir; bu yüzden data/ gerekir.
"""

from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from draw_summary import DARK, last_record, metrics
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke

from korsaat.ltd import FRAME_SIZE, Labels, read_tables, read_temperatures
from korsaat.runs import ROOT
from korsaat.scene_map import CELL, COLUMNS, WARM

DATA = ROOT / "data/ltdv2"
WEATHERS = ("cold", "warm")
VIEW = (30, 384, 288, 44)  # görüntünün insan geçen kısmı: sol, sağ, alt, üst
MISSED = "#ff7a33"  # README'deki çizimde de kaçan insan turuncu
BETTER = "#4aa3ff"
DIM = 0.6  # sahne, üstündeki sayılar okunsun diye karartılır
GRAYS = 64  # sahnenin gri tonu; azı dosyayı küçültür, gözle fark edilmez
CLEAR_RATE = 0.8  # bundan iyi hücrelere sayı yazılmaz
CLEAR_GAP = 0.1  # projede önemli sayılan en küçük fark
FULL_GAP = 0.35  # farkın bu kadarında renk en koyu
OBSTACLES = ((178.5, 62), (262, 86))  # sahnedeki direğin ve halatların yanı, piksel
WORDS = {
    ("harita.png", "harita-esit-uzaklik.png"): {
        "panels": ("Soğuk günler, 10 derecenin altı", "Sıcak günler, 10 derece ve üstü"),
        "obstacles": ("direk", "halatlar"),
        "rate": (
            "Kamera nerede insan kaçırıyor?",
            "Sayı, o hücreden geçen insanların yüzde kaçının bulunduğu. Turuncu koyulaştıkça kaçan"
            " artıyor.\nBeyaz çerçeve kör hücre: %95 güvenle, yarısından çoğu kaçıyor. Sayı"
            " yazmayan hücrede en az %80'i bulundu.",
        ),
        "extra": (
            "Uzaklık aynıyken nerede daha çok kaçırıyor?",
            "Sayı, aynı uzaklıktaki öteki yerlere göre fark, puan. Turuncu daha kötü, mavi daha"
            " iyi.\n10 puanı bulan ve %95 güvenle sıfırdan farklı olan farklar yazıldı.",
        ),
        "notes": (
            "Oran tek kareye göre. Soğuk günlerin çoğu 2021'den, sıcak günlerin çoğu 2020'den: iki"
            " harita arasındaki fark yalnız havaya bağlanamaz.\nArkadaki sahne, o günlerin gündüz"
            " karelerinin ortancası. Veri: LTDv2, CC BY-NC 4.0. Kayıt: {}"
        ),
    },
    ("map.png", "map-equal-distance.png"): {
        "panels": ("Cold days, below 10 °C", "Warm days, 10 °C and above"),
        "obstacles": ("pole", "cables"),
        "rate": (
            "Where does the camera miss people?",
            "Each number is the share of people found in that cell, in percent. The stronger the"
            " orange, the more were missed.\nWhite frame: a blind cell; with 95% confidence, more"
            " than half are missed. Cells without a number found at least 80%.",
        ),
        "extra": (
            "Where does it miss more, at equal distance?",
            "Each number is the difference from other places at the same distance, in points."
            " Orange is worse, blue is better.\nWritten: differences of 10 points or more that are"
            " not zero with 95% confidence.",
        ),
        "notes": (
            "Rates are per frame. Most cold days are from 2021 and most warm days from 2020, so the"
            " maps do not differ by weather alone.\nThe scene behind is the median of daytime"
            " frames from those days. Data: LTDv2, CC BY-NC 4.0. Record: {}"
        ),
    },
}


def main() -> None:
    record = last_record("harita")
    numbers, source = metrics(record), f"runs/{record.parent.name}"
    if not (DATA / "frames").exists():
        raise FileNotFoundError("Arkadaki sahne için veri gerekir: uv run scripts/download.py")
    labels, _ = read_tables(DATA)
    warm = read_temperatures(DATA, labels.names) >= WARM
    scenes = [median_scene(labels, warm == wanted) for wanted in (False, True)]
    for pictures, words in WORDS.items():
        for picture, kind, paint in zip(
            pictures, ("rate", "extra"), (paint_rate, paint_extra), strict=True
        ):
            draw_maps(numbers, scenes, paint, *words[kind], words)
            notes = words["notes"].format(source)
            plt.gcf().text(0.012, 0.058, notes, size=8, va="center", color=DARK.soft_text)
            plt.savefig(ROOT / "docs" / picture, dpi=200, facecolor=DARK.surface)
            plt.close()


def median_scene(labels: Labels, wanted: np.ndarray) -> np.ndarray:
    """Her günden bir gündüz karesinin ortancası. Geçip giden insanlar ortancada kaybolur."""
    daytime = np.flatnonzero(wanted & (labels.hours >= 8) & (labels.hours <= 16))
    by_day = np.split(daytime, np.flatnonzero(np.diff(labels.days[daytime].astype(int))) + 1)
    frames = [plt.imread(DATA / labels.names[frames[len(frames) // 2]]) for frames in by_day]
    scene = np.median([frame if frame.ndim == 2 else frame[..., 0] for frame in frames], axis=0)
    low, high = np.percentile(scene, (1, 99))
    return np.clip((scene - low) / (high - low), 0, 1)


def draw_maps(
    numbers: dict[str, float],
    scenes: list[np.ndarray],
    paint: Callable[[Axes, tuple[int, int], dict[str, float], str], None],
    title: str,
    explanation: str,
    words: dict,
) -> None:
    """Soğuk ve sıcak günlerin haritasını yan yana çizer; hücreleri `paint` boyar."""
    plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9}
    figure = plt.figure(figsize=(9, 4.6))
    figure.text(0.012, 0.955, title, size=13, weight="bold", va="center", color=DARK.text)
    figure.text(0.012, 0.872, explanation, size=9, va="center", color=DARK.text)
    grays = plt.get_cmap("gray", GRAYS)
    sides = enumerate(zip(WEATHERS, scenes, words["panels"], strict=True))
    for side, (weather, scene, name) in sides:
        axes = figure.add_axes((0.012 + 0.495 * side, 0.12, 0.481, 0.645))
        axes.imshow(DIM * scene, cmap=grays, vmin=0, vmax=1, extent=(0, *FRAME_SIZE, 0))
        axes.set(xlim=VIEW[:2], ylim=VIEW[2:], xticks=[], yticks=[])
        axes.spines[:].set_visible(False)
        axes.set_title(name, loc="left", size=10, color=DARK.text)
        for cell in range(COLUMNS * FRAME_SIZE[1] // CELL):
            if f"{weather}_cell_{cell}" in numbers:
                paint(axes, divmod(cell, COLUMNS), numbers, f"{weather}_cell_{cell}")
        for (x, y), obstacle in zip(OBSTACLES, words["obstacles"], strict=True):
            write(axes, x, y, obstacle, size=8)


def paint_rate(axes: Axes, place: tuple[int, int], numbers: dict[str, float], name: str) -> None:
    """Kaçan insan arttıkça koyulaşan turuncu; kör hücrenin çerçevesi kalın."""
    rate, blind = numbers[name], numbers[f"{name}_high"] < 0.5
    text = f"{100 * rate:.0f}" if rate < CLEAR_RATE else ""
    paint_cell(axes, place, MISSED, 1 - rate, text, framed=blind)


def paint_extra(axes: Axes, place: tuple[int, int], numbers: dict[str, float], name: str) -> None:
    """Aynı uzaklıktaki öteki yerlerden kötüyse turuncu, iyiyse mavi."""
    gap, low, high = (numbers[f"{name}_extra{end}"] for end in ("", "_low", "_high"))
    sure = abs(gap) >= CLEAR_GAP and (high < 0 or low > 0)
    color = MISSED if gap < 0 else BETTER
    text = f"{100 * gap:+.0f}".replace("-", "−") if sure else ""
    paint_cell(axes, place, color, min(abs(gap) / FULL_GAP, 1), text)


def paint_cell(
    axes: Axes, place: tuple[int, int], color: str, strength: float, text: str, framed: bool = False
) -> None:
    row, column = place
    corner, size = (column * CELL + 0.8, row * CELL + 0.8), CELL - 1.6
    axes.add_patch(Rectangle(corner, size, size, facecolor=(color, 0.95 * strength), linewidth=0))
    edge = {"edgecolor": "white", "linewidth": 1.8} if framed else {"edgecolor": ("white", 0.28)}
    axes.add_patch(Rectangle(corner, size, size, fill=False, **({"linewidth": 0.5} | edge)))
    write(axes, (column + 0.5) * CELL, (row + 0.5) * CELL, text, weight="bold")


def write(axes: Axes, x: float, y: float, text: str, **style: str | float) -> None:
    """Açık sahnede de koyu turuncuda da okunan, ince koyu kenarlı beyaz yazı."""
    outline = [withStroke(linewidth=1.8, foreground="#1a0d06")]
    axes.text(
        x, y, text, ha="center", va="center_baseline", color="white", path_effects=outline, **style
    )


if __name__ == "__main__":
    main()
