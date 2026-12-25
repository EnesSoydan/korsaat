"""Son ölçüm kayıtlarından kör nokta haritalarını çizer.

    uv run scripts/draw_map.py

İki dilde ikişer resim yazar: hücrelerin yakalama oranı ve aynı uzaklıktaki öteki yerlere göre
farkı. Az geçilen hücreler, kapıları geçildiyse köşelerinde bir noktayla eklenir. Sayılar
kayıtlardan, arkadaki sahne indirilen karelerden gelir; bu yüzden data/ gerekir.
"""

import re
from collections.abc import Callable, Sequence
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from draw_summary import DARK, last_record, metrics
from gate_power import gate_thresholds
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke

from korsaat.ltd import FRAME_SIZE, Labels, read_tables, read_temperatures
from korsaat.runs import ROOT
from korsaat.scene_map import CELL, COLUMNS, WARM

DATA = ROOT / "data/ltdv2"
WEATHERS = ("cold", "warm")
VIEW = (30, 384, 288, 44)  # görüntünün insan geçen kısmı: sol, sağ, alt, üst
MISSED = "#ff7a33"  # docs/olcum.svg çiziminde de kaçan insan turuncu
BETTER = "#4aa3ff"
DIM = 0.6  # sahne, üstündeki sayılar okunsun diye karartılır
GRAYS = 64  # sahnenin gri tonu; azı dosyayı küçültür, gözle fark edilmez
CLEAR_RATE = 0.8  # bundan iyi hücrelere sayı yazılmaz
CLEAR_GAP = 0.1  # projede önemli sayılan en küçük fark
FULL_GAP = 0.35  # farkın bu kadarında renk en koyu
OBSTACLES = ((178.5, 62), (262, 86))  # sahnedeki direğin ve halatların yanı, piksel
WIDTH, MAP_SIZE = 9, (4.329, 2.967)  # resmin ve tek haritanın boyu, inç
TOP, BETWEEN, BOTTOM = 1.081, 0.35, 0.552  # başlık, iki sıra harita ve iki satır dipnot için pay
LINE = 0.145  # dipnotun her fazla satırı için pay, inç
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
            "Oran tek kareye göre. Köşesi noktalı hücreler az geçilen yerler; daha az insandan"
            " geldikleri için oranları daha belirsiz.\nSoğuk günlerin çoğu 2021'den, sıcak"
            " günlerin çoğu 2020'den: iki harita arasındaki fark yalnız havaya bağlanamaz.\n"
            "Arkadaki sahne, o günlerin gündüz karelerinin ortancası. Veri: LTDv2, CC BY-NC 4.0."
            " Kayıt: {}"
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
            "Rates are per frame. Cells with a dot in the corner are rarely walked; their rates"
            " come from fewer people and are less certain.\nMost cold days are from 2021 and most"
            " warm days from 2020, so the maps do not differ by weather alone.\nThe scene behind is"
            " the median of daytime frames from those days. Data: LTDv2, CC BY-NC 4.0. Record: {}"
        ),
    },
}


Paint = Callable[[Axes, tuple[int, int], dict[str, float], str], None]


class Map(NamedTuple):
    """Resimdeki tek bir harita; sayılar `{weather}_cell_{hücre}` adıyla okunur."""

    name: str
    scene: np.ndarray
    numbers: dict[str, float]
    weather: str
    added: frozenset[int] = frozenset()  # sonradan eklenen, az geçilen hücreler


def main() -> None:
    record, rare = last_record("harita"), last_record("seyrek-olcum")
    new = new_cells(metrics(rare))
    numbers, source = metrics(record) | new, f"runs/{record.parent.name}"
    added = frozenset(int(name.split("_")[2]) for name in new)
    if added:
        source += f", {rare.parent.name}"
    scenes = weather_scenes()
    for pictures, words in WORDS.items():
        maps = [
            Map(name, scene, numbers, weather, added)
            for name, scene, weather in zip(words["panels"], scenes, WEATHERS, strict=True)
        ]
        for picture, kind, paint in zip(
            pictures, ("rate", "extra"), (paint_rate, paint_extra), strict=True
        ):
            notes = words["notes"].format(source)
            draw_maps(maps, paint, *words[kind], notes, words["obstacles"])
            plt.savefig(ROOT / "docs" / picture, dpi=200, facecolor=DARK.surface)
            plt.close()


def new_cells(measured: dict[str, float]) -> dict[str, float]:
    """Az geçilen hücrelerin sayıları; kapıları geçilmediyse boş."""
    limits = gate_thresholds("seyrek-olcum")
    if any(measured[name] < limit for name, limit in limits.items()):
        return {}
    return {name: value for name, value in measured.items() if re.match(r"(cold|warm)_cell_", name)}


def weather_scenes() -> list[np.ndarray]:
    """Haritaların arkasına konacak insansız sahne: soğuk ve sıcak günler."""
    if not (DATA / "frames").exists():
        raise FileNotFoundError("Arkadaki sahne için veri gerekir: uv run scripts/download.py")
    labels, _ = read_tables(DATA)
    warm = read_temperatures(DATA, labels.names) >= WARM
    return [median_scene(labels, warm == wanted) for wanted in (False, True)]


def median_scene(labels: Labels, wanted: np.ndarray) -> np.ndarray:
    """Boş sahne, 0 ile 1 arasında; çok koyu ve çok açık pikseller kırpılır."""
    scene = median_frame(labels, wanted)
    low, high = np.percentile(scene, (1, 99))
    return np.clip((scene - low) / (high - low), 0, 1)


def median_frame(labels: Labels, wanted: np.ndarray) -> np.ndarray:
    """Her günden bir gündüz karesinin ortancası. Geçip giden insanlar ortancada kaybolur."""
    daytime = np.flatnonzero(wanted & (labels.hours >= 8) & (labels.hours <= 16))
    by_day = np.split(daytime, np.flatnonzero(np.diff(labels.days[daytime].astype(int))) + 1)
    frames = [plt.imread(DATA / labels.names[frames[len(frames) // 2]]) for frames in by_day]
    return np.median([frame if frame.ndim == 2 else frame[..., 0] for frame in frames], axis=0)


def draw_maps(
    maps: list[Map],
    paint: Paint,
    title: str,
    explanation: str,
    notes: str,
    obstacles: Sequence[str],
) -> None:
    """Haritaları ikişer ikişer yan yana çizer; hücreleri `paint` boyar."""
    rows = -(-len(maps) // 2)
    more = LINE * max(notes.count("\n") - 1, 0)
    height = TOP + rows * MAP_SIZE[1] + (rows - 1) * BETWEEN + BOTTOM + more
    plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9}
    figure = plt.figure(figsize=(WIDTH, height))
    for text, below, style in (
        (title, 0.207, {"size": 13, "weight": "bold", "color": DARK.text}),
        (explanation, 0.589, {"size": 9, "color": DARK.text}),
        (notes, height - 0.267 - more / 2, {"size": 8, "color": DARK.soft_text}),
    ):
        figure.text(0.012, 1 - below / height, text, va="center", **style)
    grays = plt.get_cmap("gray", GRAYS)
    for number, (name, scene, numbers, weather, added) in enumerate(maps):
        row, side = divmod(number, 2)
        bottom = BOTTOM + more + (rows - 1 - row) * (MAP_SIZE[1] + BETWEEN)
        size = MAP_SIZE[0] / WIDTH, MAP_SIZE[1] / height
        axes = figure.add_axes((0.012 + 0.495 * side, bottom / height, *size))
        axes.imshow(DIM * scene, cmap=grays, vmin=0, vmax=1, extent=(0, *FRAME_SIZE, 0))
        axes.set(xlim=VIEW[:2], ylim=VIEW[2:], xticks=[], yticks=[])
        axes.spines[:].set_visible(False)
        axes.set_title(name, loc="left", size=10, color=DARK.text)
        for cell in range(COLUMNS * FRAME_SIZE[1] // CELL):
            if f"{weather}_cell_{cell}" in numbers:
                paint(axes, divmod(cell, COLUMNS), numbers, f"{weather}_cell_{cell}")
            if cell in added:
                y, x = (CELL * place + 3.8 for place in divmod(cell, COLUMNS))
                axes.plot(x, y, "o", color="white", markersize=2.4)
        for (x, y), obstacle in zip(OBSTACLES, obstacles, strict=True):
            write(axes, x, y, obstacle, size=8)


def paint_rate(axes: Axes, place: tuple[int, int], numbers: dict[str, float], name: str) -> None:
    """Kaçan insan arttıkça koyulaşan turuncu; kör hücrenin çerçevesi kalın."""
    rate, blind = numbers[name], numbers[f"{name}_high"] < 0.5
    percent = round(100 * rate)
    text = str(percent) if percent < 100 * CLEAR_RATE else ""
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
