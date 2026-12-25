"""docs/nasil-calisiyor.md sayfasındaki büyüteç resmini çizer: yer, büyütme, güven, sonuç, neden.

    uv run scripts/draw_magnifier.py

Son büyüteç ölçümünden, incelemesinden ve saklanan kutulardan okur; data/ ile runs/ altındaki yerel
çıktılar gerekir. İkinci kutudaki insan çizimdir. Üçüncüdeki güvenler, A modelinin ölçtüğü gerçek
bir insanın.
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
from compose import saved_scene
from draw_map import BETTER, DIM, GRAYS, MISSED, VIEW, WEATHERS, median_scene
from draw_shrinking import ENDS, comma
from draw_steps import EMPTY_FRAMES, PARTS, drawn_person, plain_plot, sheet
from draw_summary import DARK, last_record, metrics
from draw_twice import outline
from explain_twice import GROUPS
from guesses import read_guesses
from look_twice import SCALE, ZOOM, weak_places
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from measure import DATA
from measure_shrunk import first_part, rare_part

from korsaat.ltd import FRAME_SIZE, read_tables, read_temperatures
from korsaat.recall import MIN_SCORE, frame_scores
from korsaat.runs import ROOT, Run
from korsaat.scene_map import CELL, COLUMNS, WARM
from korsaat.second_look import SMALL, Window, join

FOOT = (152, 127)  # çizilen insanın ayağı; pencerenin içinde, yolun üstünde
SHOWN = (36, 28)  # insanın çevresinden gösterilen parçanın eni ve boyu, piksel
WANTED = (0.20, 0.45)  # örnek insanın iki bakıştaki güveni bunlara yakın olsun
GAINS = (
    ("cold_gain", "Soğuk günler", BETTER),
    ("warm_gain", "Sıcak günler", MISSED),
    ("plain_weak_gain", "Büyütmeden", DARK.soft_text),
    ("elsewhere_weak_gain", "Yanlış yere", DARK.soft_text),
    ("whole_weak_gain", "Bütün kare", DARK.soft_text),
)
GAPS = {"faint": "az", "middle": "orta", "clear": "çok"}  # insan çevresinden ne kadar ayrılıyor?
SHADES = {"faint": "#3d4650", "middle": "#6f7a85", "clear": BETTER}


def main() -> None:
    plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9}
    records = last_record("buyutec"), last_record("buyutec-neden")
    source = ", ".join(record.parent.name for record in records)
    figure = draw_magnifier(*map(metrics, records), source)
    figure.savefig(ROOT / "docs/buyutec-adimlari.png", dpi=200, facecolor=DARK.surface)


def draw_magnifier(numbers: dict[str, float], reasons: dict[str, float], source: str) -> Figure:
    figure, (place, enlarged, scores, result, gains, shares) = sheet(
        "Büyüteç nasıl çalışıyor?",
        (
            (
                "1. Yeri harita söyler",
                "Turuncu: en az insan bulunan 19 hücre.\nSarı: kaçanların ortasına konan pencere.",
            ),
            (
                "2. Aynı insan daha çok piksel",
                "Modele giren görüntü: solda birinci,\nsağda ikinci bakış. İnsan çizim.",
            ),
            (
                "3. İki güvenin ortalaması alınır",
                "Kayıttan gerçek bir insan. Kesik çizgi\neşik: tek başına birinci bakış kaçırıyor.",
            ),
            (
                "4. Aynı insanlar yeniden sayılır",
                "Zayıf yerlerde bulunanların payı kaç\npuan arttı? Griler kontrol denemeleri.",
            ),
            (
                "5. Kazanç yalnız belirgin insanda",
                "İnsan çevresinden ne kadar ayrılıyor?\nFark azsa büyütmek işe yaramıyor.",
            ),
            (
                "6. Sıcakta belirgin insan az",
                "Zayıf yerlerden geçenlerin payı, %.\nMavi: çevresinden çok ayrılanlar.",
            ),
        ),
        "İlk üç kutu A modelinden, sonrası iki modelin 163 gününden. 5 ve 6 sonuçtan sonra yapılan"
        f"\ninceleme. Veri: LTDv2, CC BY-NC 4.0. Kayıtlar: {source}",
        columns=2,
        ratio=0.72,
    )
    parts = {"first": first_part(Unrecorded()), "rare": rare_part(Unrecorded())}
    cells, window = weak_places(parts)["A"]
    draw_place(place, cells, window)
    draw_enlarged(enlarged)
    draw_scores(scores, parts, window, numbers["score_a"])
    draw_gains(result, [(name, numbers, key, color) for key, name, color in GAINS])
    groups = [(GAPS[name], reasons, f"{name}_gain", SHADES[name]) for name in GROUPS]
    draw_gains(gains, groups)
    draw_shares(shares, reasons)
    return figure


class Unrecorded(Run):
    """Ölçüm betiklerinin okuma işlevleri kayıt ister; çizimde kayıt açılmaz."""

    def __init__(self) -> None:
        super().__init__("cizim")
        for name in ("frames.csv", "people.csv"):
            self.add_input(DATA / name)


def draw_place(axes: Axes, cells: np.ndarray, window: Window) -> None:
    labels, _ = read_tables(DATA)
    scene = median_scene(labels, read_temperatures(DATA, labels.names) >= WARM)
    axes.imshow(
        DIM * scene, cmap=plt.get_cmap("gray", GRAYS), vmin=0, vmax=1, extent=(0, *FRAME_SIZE, 0)
    )
    axes.set(xlim=VIEW[:2], ylim=VIEW[2:])
    for row, column in zip(*np.divmod(cells, COLUMNS), strict=True):
        corner, side = (column * CELL + 0.8, row * CELL + 0.8), CELL - 1.6
        axes.add_patch(Rectangle(corner, side, side, facecolor=(MISSED, 0.75), linewidth=0))
    outline(axes, window)


def draw_enlarged(axes: Axes) -> None:
    """Uzaktaki aynı insan, modelin iki bakışta gördüğü büyüklükte."""
    labels, _ = read_tables(DATA)
    ground, _ = saved_scene()
    height = float(ground.height_at(*FOOT))
    empty = cv2.imread(str(DATA / labels.names[EMPTY_FRAMES[1]]), cv2.IMREAD_GRAYSCALE)
    image = np.clip(empty + drawn_person(FOOT, height, PARTS[:-1]), 0, 255).astype(np.uint8)
    left, top = FOOT[0] - SHOWN[0] // 2, round(FOOT[1] - height / 2 - SHOWN[1] / 2)
    part = image[top : top + SHOWN[1], left : left + SHOWN[0]]
    limits = {"vmin": part.min(), "vmax": part.max()}
    gap, small, large = 22, SHOWN[0] * SCALE, SHOWN[0] * SCALE * ZOOM
    for x, scale in ((0, SCALE), (small + gap, SCALE * ZOOM)):
        size = [round(side * scale) for side in SHOWN]
        shown = cv2.resize(part, size, interpolation=cv2.INTER_LINEAR)
        extent = (x, x + size[0], 0, -size[1])
        axes.imshow(shown, cmap="gray", interpolation="nearest", extent=extent, **limits)
        text = f"{round(height * scale)} piksel"
        axes.text(x + size[0] / 2, 12, text, ha="center", size=8, color=DARK.text)
    axes.set(xlim=(0, small + gap + large), ylim=(26, -118))


def draw_scores(axes: Axes, parts: dict, window: Window, limit: float) -> None:
    """A modelinin zayıf bir yerde, ancak iki bakışla bulduğu gerçek bir insan."""
    part = parts["first"]
    labels, frames = part.labels, np.flatnonzero(part.groups == "B")
    few = labels.only(frames)
    first = [part.original[frame] for frame in frames]
    second = read_guesses(
        last_record("ikinci-bakis").parent / "guesses-window.npz", "first", frames
    )
    joined = [join(one, two, window) for one, two in zip(first, second, strict=True)]
    once, again, both = (
        frame_scores(few.person_frame, few.boxes, looks).person for looks in (first, second, joined)
    )
    fits = (few.boxes[:, 3] < SMALL) & (np.abs(both - (once + again) / 2) < 1e-6)
    fits &= (once > 0) & (once < MIN_SCORE) & (both >= limit)
    distance = np.hypot(once - WANTED[0], again - WANTED[1])
    chosen = np.flatnonzero(fits)[distance[fits].argmin()]
    print(
        f"örnek insan: {few.names[few.person_frame[chosen]]}, kutusu {few.boxes[chosen].round(1)}"
    )
    rows = (
        ("Birinci bakış", once[chosen], MISSED),
        ("İkinci bakış", again[chosen], DARK.soft_text),
        ("Ortalaması", both[chosen], BETTER),
    )
    plot = plain_plot(axes, (0, 0.62), (2.6, -0.6), "Modelin güveni", left=0.27)
    for row, (_, score, color) in enumerate(rows):
        plot.barh(row, score, 0.5, color=color)
        text = {"va": "center", "weight": "bold", "color": DARK.surface}
        plot.text(0.012, row, comma(score, 2), size=8.5, **text)
    plot.axvline(limit, color=DARK.text, linewidth=1, linestyle=(0, (4, 3)))
    plot.set(yticks=range(3), xticks=(0, limit, 0.5))
    plot.set_xticklabels(["0", comma(limit, 2), "0,5"])
    plot.set_yticklabels([name for name, _, _ in rows], color=DARK.text)
    plot.grid(visible=False)


def draw_gains(axes: Axes, rows: list[tuple[str, dict[str, float], str, str]]) -> None:
    """Alt alta kazançlar, aralığıyla. Satırlar: adı, sayıların kaydı, sayının adı ve rengi."""
    gains = [[100 * numbers[f"{key}{end}"] for end in ENDS] for _, numbers, key, _ in rows]
    low, high = min(gain[1] for gain in gains) - 0.8, max(gain[2] for gain in gains) + 0.8
    plot = plain_plot(axes, (low, high), (len(rows) - 0.5, -0.7), "Puan", left=0.27)
    plot.axvline(0, color=DARK.baseline, linewidth=1)
    for row, ((_, _, _, color), (gain, start, end)) in enumerate(zip(rows, gains, strict=True)):
        plot.plot((start, end), (row, row), color=color, linewidth=3)
        plot.scatter(gain, row, s=22, color=color, zorder=3)
        label = "0,0" if abs(gain) < 0.05 else comma(gain, 1) if gain < 0 else f"+{comma(gain, 1)}"
        behind = {"facecolor": DARK.surface, "edgecolor": "none", "pad": 0.6}
        plot.text(gain, row - 0.3, label, ha="center", size=8, color=DARK.text, bbox=behind)
    ticks = range(2 * int(low / 2), int(high) + 1, 2)
    plot.set(yticks=range(len(rows)), xticks=ticks)
    plot.set_xticklabels([str(tick).replace("-", "−") for tick in ticks])
    plot.set_yticklabels([name for name, *_ in rows], color=DARK.text)
    plot.grid(visible=False, axis="y")


def draw_shares(axes: Axes, reasons: dict[str, float]) -> None:
    """Çevresinden az, orta ve çok ayrılan insanların payı; soğukta ve sıcakta."""
    plot = plain_plot(axes, (0, 100), (1.6, -0.6), "Zayıf yerlerden geçenler, %", left=0.27)
    for row, weather in enumerate(WEATHERS):
        start = 0.0
        for name in GROUPS:
            share = 100 * reasons[f"{name}_share_{weather}"]
            plot.barh(row, share - 0.8, 0.5, left=start + 0.4, color=SHADES[name])
            text = f"{share:.0f}"
            plot.text(
                start + share / 2, row, text, ha="center", va="center", size=8.5, color="white"
            )
            if row == 0:
                x = start + share / 2
                plot.text(x, -0.36, GAPS[name], ha="center", size=8, color=DARK.soft_text)
            start += share
    plot.set(yticks=(0, 1), xticks=(0, 50, 100))
    plot.set_yticklabels(("Soğuk", "Sıcak"), color=DARK.text)
    plot.grid(visible=False)


if __name__ == "__main__":
    main()
