"""docs/nasil-calisiyor.md sayfasındaki resimleri çizer: harita, aralık, yerleştirme, sınavlar.

    uv run scripts/draw_steps.py

Kareler, gürültü ve sayılar gerçektir. İnsanlar çizimdir, çünkü insan görünen kare paylaşılmıyor;
çizilen insanı yerleştirmenin kendi kodu keser ve koyar. data/ ile runs/ altındaki yerel çıktılar
gerekir.
"""

from collections.abc import Sequence
from itertools import pairwise, product
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from compose import boxes_in, clips, open_clip, people, saved_scene
from draw_map import (
    BETTER,
    DIM,
    GRAYS,
    MISSED,
    VIEW,
    WEATHERS,
    median_scene,
    paint_cell,
    write,
)
from draw_summary import DARK, last_record, metrics
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy import ndimage

from korsaat.ltd import FRAME_SIZE, read_temperatures
from korsaat.placement import RAW, Spot, cut, place, shown_part
from korsaat.recall import compare_frames, enters_gate
from korsaat.runs import ROOT
from korsaat.scene import SHAPE, Ground
from korsaat.scene_map import CELL, COLUMNS, ROWS, WARM, foot_cell
from korsaat.stats import day_bootstrap, resample_days

DATA = ROOT / "data/ltdv2"
WIDTH, EDGE, GAP = 5.4, 0.12, 0.14  # inç; telefonda da okunsun diye dar
TOP, TEXT, BOTTOM = 0.44, 0.62, 0.66  # başlık, her sıranın yazısı ve dipnot için pay, inç
ADDED, REMOVED = "#f2c744", "#59626d"  # maskeye eklenen ve maskeden atılan pikseller
EMPTY_FRAMES = (171, 1348, 2750)  # üç ayrı günün, içinde insan olmayan kareleri
WALKERS = (((232, 205), (150, 135)), ((325, 232), (215, 150)), ((130, 200), (300, 160)))
PARTS = (  # çizilen insan: noktalar (yana, aşağı; boyu 1), kalınlık, zeminden kaç gri seviye sıcak
    (((-0.02, 0.50), (-0.06, 0.73), (-0.15, 0.95)), 0.04, 60),
    (((0.02, 0.50), (0.07, 0.73), (0.12, 0.96)), 0.04, 60),
    (((-0.07, 0.21), (-0.14, 0.35), (-0.12, 0.48)), 0.03, 50),
    (((0.0, 0.22), (0.0, 0.47)), 0.10, 45),
    (((0.07, 0.21), (0.15, 0.33), (0.10, 0.46)), 0.03, 50),
    (((0.01, 0.07), (0.01, 0.08)), 0.06, 80),
    (((0.03, 0.33), (0.03, 0.41)), 0.055, 0),  # çanta zeminle aynı sıcaklıkta
)
SOURCE, TARGET = (214, 251), (174, 176)  # çizilen insanın ayağı: kesildiği ve konduğu yer
WINDOW = (54, 66)  # yerleştirme resminde görünen parçanın eni ve boyu, piksel
ZOOM = ((4, 5), (3, 4, 5))  # yakından gösterilen hücreler: satırlar, sütunlar
DOTS = (3000, 260)  # çizilen nokta sayısı: bütün sahnede, yakından gösterilen her hücrede
EXAMPLE = 68  # aralığı adım adım gösterilen hücre: 4. satır, 4. sütun


class Measured(NamedTuple):
    """Ölçüme giren insanlar: günü, ayağının yeri, hücresi, gününün grubu, havası, bulundu mu."""

    days: np.ndarray
    feet: np.ndarray
    cells: np.ndarray
    halves: np.ndarray
    warm: np.ndarray
    found: np.ndarray


def main() -> None:
    plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9}
    ground, seen = saved_scene()
    measured = measured_people()
    for name, figure in (
        ("harita-adimlari", draw_map_steps(ground, measured)),
        ("aralik", draw_interval(measured)),
        ("yerlestirme-adimlari", draw_placing_steps(ground, seen)),
        ("sinavlar", draw_exams(measured)),
    ):
        figure.savefig(ROOT / f"docs/{name}.png", dpi=200, facecolor=DARK.surface)
        plt.close(figure)


def measured_people() -> Measured:
    """İlk ölçümün saklanan tahminlerinden, kimin bulunduğu."""
    labels, groups, _ = people()
    saved = np.load(last_record("saatler").parent / "guesses.npz")
    each_frame = np.searchsorted(saved["frame"], np.arange(1, len(labels.names)))
    found, _ = compare_frames(
        labels.person_frame, labels.boxes, np.split(saved["boxes"], each_frame)
    )
    gate = enters_gate(labels.person_frame, labels.boxes)
    frame, boxes = labels.person_frame[gate], labels.boxes[gate]
    warm = read_temperatures(DATA, labels.names) >= WARM
    feet = boxes[:, :2] + boxes[:, 2:] * (0.5, 1)
    cells, halves = foot_cell(boxes), groups[frame]
    return Measured(labels.days[frame], feet, cells, halves, warm[frame], found[gate])


def draw_map_steps(ground: Ground, measured: Measured) -> Figure:
    """Sahnenin ortancasından renkli haritaya, sıcak günlerle."""
    labels, _, _ = people()
    record = last_record("harita")
    numbers = metrics(record)
    scene = median_scene(labels, read_temperatures(DATA, labels.names) >= WARM)
    figure, (days, middle, dots, counts, rates, whole) = sheet(
        "Harita altı adımda nasıl çıktı?",
        (
            (
                "1. Her günden bir gündüz karesi",
                "Üçü örnek. Kayıttaki insanlar gerçek;\nonları göstermemek için çizim koyduk.",
            ),
            (
                "2. Her pikselin ortancası",
                "Yürüyen her gün başka yerde olduğu için\nsilinir, değişmeyen sahne kalır.",
            ),
            (
                "3. Her insan bir nokta",
                "Kayıttaki gerçek insanların ayak yeri.\nMavi: model buldu, turuncu: kaçırdı.",
            ),
            (
                "4. Hücreye böl, say",
                "Yakından altı hücre. Sayılar: bulunan ve\noradan geçen insan.",
            ),
            ("5. Oranı renge çevir", "Bulunan bölü geçen. Kaçan çoğaldıkça\nturuncu koyulaşır."),
            (
                "6. Sahnenin üstüne koy",
                "2 ile 5 birleşir. Beyaz çerçeve kör hücre:\n%95 güvenle, yarısından çoğu kaçıyor.",
            ),
        ),
        "Sıcak günler, 10 derece ve üstü. Aynı insan, göründüğü her karede yeniden sayılır."
        " Noktalar rastgele\nseçilmiş bir bölümü, sayılar hepsi. Veri: LTDv2, CC BY-NC 4.0. Kayıt:"
        f" runs/{record.parent.name}",
        columns=2,
        ratio=(VIEW[2] - VIEW[3]) / (VIEW[1] - VIEW[0]),
    )
    draw_days(days, ground)
    grays = plt.get_cmap("gray", GRAYS)
    rows, columns = ZOOM
    left, top = columns[0] * CELL, rows[0] * CELL
    close = (left, left + len(columns) * CELL, top + len(rows) * CELL, top)
    for axes, light, (x1, x2, y1, y2) in (
        (middle, 1, VIEW),
        (dots, DIM, VIEW),
        (whole, DIM, VIEW),
        (counts, DIM, close),
        (rates, DIM, close),
    ):
        axes.imshow(light * scene, cmap=grays, vmin=0, vmax=1, extent=(0, *FRAME_SIZE, 0))
        axes.set(xlim=(x1, x2), ylim=(y1, y2), aspect="auto")
    scatter(dots, measured, measured.warm, DOTS[0], size=1.6)
    for cell in range(ROWS * COLUMNS):
        if f"warm_cell_{cell}" in numbers:
            rate, high = numbers[f"warm_cell_{cell}"], numbers[f"warm_cell_{cell}_high"]
            paint_cell(whole, divmod(cell, COLUMNS), MISSED, 1 - rate, "", framed=high < 0.5)

    for row, column in product(rows, columns):
        cell = row * COLUMNS + column
        here = measured.warm & (measured.cells == cell)
        found, everyone = int(measured.found[here].sum()), int(here.sum())
        rate = numbers[f"warm_cell_{cell}"]
        if not np.isclose(found / everyone, rate):
            raise ValueError("Saklanan tahminler son harita kaydıyla uyuşmuyor.")
        scatter(counts, measured, here, DOTS[1], size=3)
        x, y = (column + 0.5) * CELL, (row + 0.5) * CELL
        paint_cell(counts, (row, column), MISSED, 0, "")
        counts.plot((x - 5, x + 5), (y, y), color="white", linewidth=1.2, zorder=3)
        write(counts, x, y - 2.6, thousands(found), weight="bold")
        write(counts, x, y + 2.6, thousands(everyone), weight="bold")
        paint_cell(rates, (row, column), MISSED, 1 - rate, f"%{round(100 * rate)}")
    return figure


def draw_days(axes: Axes, ground: Ground) -> None:
    """Üç günün karesini iskambil gibi üst üste dizer, içlerine yürüyen insan çizer."""
    left, right, bottom, top = VIEW
    labels, _, _ = people()
    size, step = 0.8, 0.1
    for number, (frame, feet) in enumerate(zip(EMPTY_FRAMES, WALKERS, strict=True)):
        if len(boxes_in(frame)):
            raise ValueError(f"{frame} numaralı karede insan var, resme konmaz.")
        image = plt.imread(DATA / labels.names[frame]).astype(float)
        image = image if image.ndim == 2 else image[..., 0]
        low, high = np.percentile(image, (1, 99))
        for foot in feet:
            image = image + 1.4 * drawn_person(foot, float(ground.height_at(*foot)))
        x, y = number * step, number * step
        axes.imshow(
            image[top:bottom, left:right],
            cmap=plt.get_cmap("gray", GRAYS),
            vmin=low,
            vmax=high + 40,
            extent=(x, x + size, y + size, y),
            zorder=number,
        )
        axes.add_patch(
            plt.Rectangle((x, y), size, size, fill=False, ec=DARK.surface, lw=2.5, zorder=number)
        )
    axes.set(xlim=(0, 1), ylim=(1, 0), aspect="auto")


def draw_interval(measured: Measured) -> Figure:
    """Tek bir hücrenin %95 aralığı: günler, çekilişler, güven düzeyi ve çekiliş sayısı."""
    here = measured.warm & (measured.cells == EXAMPLE)
    _, day = np.unique(measured.days[here], return_inverse=True)
    counts = np.column_stack([np.bincount(day, measured.found[here]), np.bincount(day)])
    record = last_record("harita")
    known = [metrics(record)[f"warm_cell_{EXAMPLE}{end}"] for end in ("", "_low", "_high")]
    levels = {level: day_bootstrap(counts, share, level) for level in (0.90, 0.95, 0.99)}
    if not np.allclose(levels[0.95], known):
        raise ValueError("Saklanan tahminler son harita kaydıyla uyuşmuyor.")
    rate, low, high = 100 * np.array(levels[0.95])
    found, passed = counts.sum(axis=0).astype(int)

    figure, (each_day, draws, level_rows, draw_rows) = sheet(
        "%95 güven aralığı nasıl çıkıyor?",
        (
            (
                "1. Her gün başka",
                "Her nokta bir gün: geçenlerin yüzde kaçı\nbulundu. Büyük nokta, çok insan demek.",
            ),
            (
                "2. Günleri 10.000 kez yeniden çek",
                "Her çekilişte oran baştan hesaplanır.\nMavi: ortadaki %95. Uçları aralığı verir.",
            ),
            (
                "3. %95 yerine başkası olsa?",
                "Daha emin olmak aralığı genişletir.\nKesik çizgi: insanların yarısı bulundu.",
            ),
            (
                "4. Daha çok çekiliş yapsak?",
                "Aralık daralmaz. Onu daha çok çekiliş\ndeğil, daha çok gün daraltır.",
            ),
        ),
        f"Örnek: sıcak havada tek bir hücre, {len(counts)} gün. {thousands(passed)} geçişin"
        f" {thousands(found)} tanesi bulundu, %{rate:.0f}. Model\nyeniden çalışmaz, yalnız günlerin"
        f" sayıları yeniden toplanır. Kayıt: runs/{record.parent.name}",
        columns=2,
        ratio=0.72,
    )
    plot = plain_plot(each_day, (-2, len(counts) + 1), (0, 104), f"{len(counts)} gün, sırayla")
    plot.axhline(rate, color=DARK.soft_text, linewidth=1, linestyle=(0, (4, 3)))
    plot.scatter(
        np.arange(len(counts)),
        100 * share(counts),
        s=4 + 0.6 * counts[:, 1],
        color=BETTER,
        ec=DARK.surface,
        lw=0.6,
    )
    plot.set(xticks=(), yticks=(0, 50, 100))
    plot.set_ylabel("Bulunan, %", size=8, color=DARK.soft_text, labelpad=0)

    span = (44, 65)
    step = (high - low) / 20
    edges = np.arange(low - 12 * step, high + 12.5 * step, step)
    tall, _ = np.histogram(100 * share(resample_days(counts)), edges)
    middle = edges[:-1] + step / 2
    inside = (middle > low) & (middle < high)
    plot = plain_plot(draws, span, (0, 1.04 * tall.max()), "Bulunan, %")
    plot.bar(middle, tall, 0.86 * step, color=np.where(inside, BETTER, DARK.soft_text))
    plot.set(xticks=(low, rate, high), yticks=())
    plot.set_xticklabels([f"{value:.0f}" for value in (low, rate, high)])

    plot = plain_plot(level_rows, span, (-0.6, 2.6), "Bulunan, %")
    ranges = [(f"%{100 * level:.0f}", *one[1:]) for level, one in levels.items()]
    draw_ranges(plot, ranges, bold="%95")
    plot = plain_plot(draw_rows, span, (-0.6, 3.6), "Bulunan, %")
    ranges = [
        (thousands(many), *day_bootstrap(counts, share, draws=many)[1:])
        for many in (100, 1000, 10_000, 100_000)
    ]
    draw_ranges(plot, ranges, bold="10.000")
    return figure


def share(counts: np.ndarray) -> np.ndarray:
    """[bulunan, geçen] sayılarından oran."""
    return counts[..., 0] / counts[..., 1]


def draw_ranges(axes: Axes, ranges: Sequence[tuple[str, float, float]], bold: str) -> None:
    """Alt alta aralıklar; projede kullanılan mavi, ötekiler gri."""
    axes.axvline(50, color=DARK.baseline, linewidth=1, linestyle=(0, (4, 3)))
    for row, (name, low, high) in enumerate(ranges):
        color = BETTER if name == bold else DARK.soft_text
        axes.plot((100 * low, 100 * high), (row, row), color=color, linewidth=3)
        for end, side, gap in ((low, "right", -0.5), (high, "left", 0.5)):
            text = f"{100 * end:.1f}".replace(".", ",")
            axes.text(100 * end + gap, row, text, ha=side, va="center", size=8, color=DARK.text)
    axes.set(yticks=range(len(ranges)), xticks=(45, 50, 55, 60, 65))
    axes.set_yticklabels([name for name, _, _ in ranges], color=DARK.text)
    axes.grid(visible=False, axis="y")
    axes.invert_yaxis()


def draw_placing_steps(ground: Ground, seen: np.ndarray) -> Figure:
    """Çizilen insanı kaydın gerçek bir karesinden keser, direğin yanına koyar."""
    frames = next(clip for clip in clips() if EMPTY_FRAMES[1] in clip)
    clip = open_clip(frames)
    at = int(np.searchsorted(frames, EMPTY_FRAMES[1]))
    empty, noise = clip.images[at], clip.noise[at]
    height, small = (float(ground.height_at(*foot)) for foot in (SOURCE, TARGET))
    image = empty + drawn_person(SOURCE, height)
    box = standing_box(SOURCE, height)
    difference = image - clip.scene
    person = cut(difference, clip.scene, box, noise)
    # silhouette() işlevindeki eşik ve disk; ara adımı göstermek için burada yeniden hesaplanır.
    mask = np.abs(ndimage.gaussian_filter(difference, 0.7)) > max(3 * noise, 5)
    reach = max(1, round(0.06 * height))
    disk = np.hypot(*np.mgrid[-reach : reach + 1, -reach : reach + 1]) <= reach
    opened = ndimage.binary_opening(mask, disk)

    whole = standing_box(TARGET, small)
    spot = Spot(whole, np.inf, shown_part(whole, np.inf, seen))
    in_front = place(empty, person, spot, np.ones(SHAPE), RAW)
    behind = place(empty, person, spot, seen, RAW)

    figure, panels = sheet(
        "İnsan nasıl kesilip başka yere kondu?",
        (
            ("1. Kare", "Ölçümde gerçek insan kestik,\nburadaki çizim."),
            ("2. Boş sahne", "Aynı klibin ortancası,\ninsanlar sayılmadan."),
            ("3. Fark", "1 eksi 2. Zemin kararır,\ninsan kalır."),
            ("4. Eşik", "Gürültüyü aşan fark beyaz.\nÇanta zemin kadar ılık: delik."),
            ("5. Kapama, doldurma", "Sarı: doldurulan. Gri: gövdeye\ndeğmediği için atılan."),
            ("Açma olsaydı", "Gri: silinen. Delik kalırdı.\nProjede kullanmadık."),
            ("6. Yeni yer", "Direğin hemen yanı, daha\nuzakta."),
            ("7. Küçült, koy", "Oradan geçenlerin boyuna\niner, sonra keskinleşir."),
            ("8. Direği öne al", "Direğin arkasına düşen\npiksel çizilmez."),
        ),
        "Kare LTDv2'den (CC BY-NC 4.0), içinde gerçek insan yok. Boş sahneyi, kesmeyi ve"
        " yerleştirmeyi, ölçümde\nkullandığımız kodun kendisi yaptı. Açma resmi yalnız"
        " karşılaştırma için.",
        columns=3,
        ratio=WINDOW[1] / WINDOW[0],
    )
    here, there = window(box), window(whole)
    limits = {"vmin": np.percentile(empty[here], 1) - 20, "vmax": image[here].max()}
    pictures = (
        (image[here], limits),
        (clip.scene[here], limits),
        (np.abs(difference[here]), {"vmin": 0, "vmax": 85}),
        (compare_masks(mask[here], mask[here]), {}),
        (compare_masks(mask[here], person.body[here]), {}),
        (compare_masks(mask[here], opened[here]), {}),
        (empty[there], limits),
        (in_front[there], limits),
        (behind[there], limits),
    )
    for axes, (picture, options) in zip(panels, pictures, strict=True):
        axes.imshow(picture, cmap="gray", interpolation="nearest", aspect="auto", **options)
    return figure


def draw_exams(measured: Measured) -> Figure:
    """Haritanın iki sınavı: günlerin iki yarısı ve gerçek insanlarla konan insanlar."""
    records = last_record("harita"), last_record("yerlestirme")
    real, placed = map(metrics, records)
    names = ("Soğuk günler", "Sıcak günler")
    panels = []
    for name, weather in zip(names, WEATHERS, strict=True):
        for numbers, key, question in (
            (real, f"{weather}_agreement", "Günlerin iki yarısı aynı yerleri mi\nzayıf buluyor?"),
            (placed, f"label_{weather}_agreement", "Konan insanlar da aynı yerlerde mi\nkaçıyor?"),
        ):
            agreement = f"{numbers[key]:.2f}".replace(".", ",")
            panels.append((f"{name}: uyum {agreement}", question))
    figure, axes = sheet(
        "Haritanın doğru olduğunu nasıl sınadık?",
        panels,
        "Her nokta bir hücre; kesik çizgiye değiyorsa iki oran eşit. Uyum: iki ölçümün hücreleri"
        " aynı sıraya\nkoyma derecesi (Spearman); 1 aynı sıra, 0 ilgisiz."
        f" Kayıtlar: {', '.join(record.parent.name for record in records)}",
        columns=2,
        ratio=1,
    )
    for row, weather in enumerate(WEATHERS):
        cells = [cell for cell in range(ROWS * COLUMNS) if f"{weather}_cell_{cell}" in real]
        here = measured.warm == (weather == "warm")
        halves = [cell_rates(measured, here & (measured.halves == half), cells) for half in "AB"]
        known = [real[f"{weather}_cell_{cell}"] for cell in cells]
        if not np.allclose(cell_rates(measured, here, cells), known):
            raise ValueError("Saklanan tahminler son harita kaydıyla uyuşmuyor.")
        ours = [placed[f"label_{weather}_cell_{cell}"] for cell in cells]
        draw_pairs(axes[2 * row], *halves, "A günlerinde bulunan, %", "B günlerinde bulunan, %")
        draw_pairs(
            axes[2 * row + 1], known, ours, "Gerçek insan: bulunan, %", "Konan insan: bulunan, %"
        )
    return figure


def draw_pairs(
    axes: Axes, across: Sequence[float], up: Sequence[float], x_name: str, y_name: str
) -> None:
    """Aynı hücrenin iki ayrı ölçümünü karşılaştıran noktalar."""
    plot = plain_plot(axes, (0, 102), (0, 102), x_name, bottom=0.17)
    plot.plot((0, 100), (0, 100), color=DARK.baseline, linewidth=1, linestyle=(0, (4, 3)))
    plot.scatter(
        100 * np.array(across), 100 * np.array(up), s=20, color=BETTER, ec=DARK.surface, lw=0.6
    )
    plot.set(xticks=(0, 50, 100), yticks=(0, 50, 100))
    plot.set_ylabel(y_name, size=8, color=DARK.soft_text, labelpad=0)


def plain_plot(
    axes: Axes,
    across: tuple[float, float],
    up: tuple[float, float],
    x_name: str,
    bottom: float = 0.22,
    left: float = 0.15,
) -> Axes:
    """Kutunun içinde, yazılarına yer bırakan sade bir grafik."""
    size = 0.98 - left, 0.98 - bottom
    plot = axes.inset_axes((left, bottom, *size), facecolor=DARK.surface)
    plot.set(xlim=across, ylim=up)
    plot.set_xlabel(x_name, size=8, color=DARK.soft_text, labelpad=2)
    plot.tick_params(colors=DARK.soft_text, labelsize=8, length=0)
    plot.grid(color=DARK.grid, linewidth=0.6)
    plot.set_axisbelow(True)
    plot.spines[:].set_visible(False)
    return plot


def sheet(
    title: str, panels: Sequence[tuple[str, str]], notes: str, columns: int, ratio: float
) -> tuple[Figure, list[Axes]]:
    """Başlık, her birinin üstünde adı ve açıklaması olan kutular, en altta dipnot.

    `ratio`, kutunun boyunun enine oranıdır.
    """
    side = (WIDTH - 2 * EDGE - (columns - 1) * GAP) / columns
    rows = -(-len(panels) // columns)
    height = TOP + rows * (TEXT + ratio * side) + BOTTOM
    figure = plt.figure(figsize=(WIDTH, height))

    def put(x: float, y: float, text: str, size: float, **style: str) -> None:
        for number, line in enumerate(text.split("\n")):
            below = y + 0.0178 * size * number
            figure.text(x / WIDTH, 1 - below / height, line, size=size, va="baseline", **style)

    put(EDGE, 0.28, title, 13, weight="bold", color=DARK.text)
    put(EDGE, height - BOTTOM + 0.28, notes, 7.5, color=DARK.soft_text)
    axes = []
    for number, (name, caption) in enumerate(panels):
        row, column = divmod(number, columns)
        x, y = EDGE + column * (side + GAP), TOP + row * (TEXT + ratio * side)
        put(x, y + 0.21, name, 9.5, weight="bold", color=DARK.text)
        put(x, y + 0.39, caption, 8, color=DARK.soft_text)
        bottom = height - y - TEXT - ratio * side
        one = figure.add_axes(
            (x / WIDTH, bottom / height, side / WIDTH, ratio * side / height),
        )
        one.set(xticks=[], yticks=[], facecolor=DARK.surface)
        one.spines[:].set_visible(False)
        axes.append(one)
    return figure, axes


def scatter(axes: Axes, measured: Measured, here: np.ndarray, most: int, size: float) -> None:
    """`here` ile seçilen insanlardan en çok `most` tanesini, bulunana göre renkli nokta yapar."""
    chosen = np.flatnonzero(here)
    if len(chosen) > most:
        chosen = np.random.default_rng(0).choice(chosen, most, replace=False)
    colors = np.where(measured.found[chosen], BETTER, MISSED)
    axes.scatter(*measured.feet[chosen].T, s=size, c=colors, linewidths=0, alpha=0.85, zorder=2)


def cell_rates(measured: Measured, here: np.ndarray, cells: Sequence[int]) -> np.ndarray:
    """`here` ile seçilen insanların hücre hücre bulunma oranı."""
    everyone = np.bincount(measured.cells[here], minlength=max(cells) + 1)
    found = np.bincount(measured.cells[here], measured.found[here], minlength=max(cells) + 1)
    return found[cells] / everyone[cells]


def drawn_person(
    foot: tuple[float, float], height: float, parts: Sequence[tuple] = PARTS
) -> np.ndarray:
    """Yürüyen, elinde çanta olan bir insanın zeminden kaç gri seviye sıcak olduğu."""
    rows, columns = np.indices(SHAPE) + 0.5
    x, y = (columns - foot[0]) / height, (rows - foot[1]) / height + 1
    heat = np.zeros(SHAPE)
    for points, thickness, warmth in parts:
        away = np.full(SHAPE, np.inf)
        for (x1, y1), (x2, y2) in pairwise(points):
            along = ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / np.hypot(x2 - x1, y2 - y1) ** 2
            along = np.clip(along, 0, 1)
            nearest = x1 + along * (x2 - x1), y1 + along * (y2 - y1)
            away = np.minimum(away, np.hypot(x - nearest[0], y - nearest[1]))
        heat += np.clip((thickness - away) * height + 0.5, 0, 1) * (warmth - heat)
    return ndimage.gaussian_filter(heat, 0.6)  # merceğin bulanıklığı


def standing_box(foot: tuple[float, float], height: float) -> np.ndarray:
    """Çizilen insanı saran kutu: x, y, en, boy."""
    return np.array([foot[0] - 0.19 * height, foot[1] - 0.99 * height, 0.37 * height, height])


def window(box: np.ndarray) -> tuple[slice, slice]:
    """Kutunun çevresindeki, bütün kutularda aynı büyüklükte olan parça."""
    x, y = (box[:2] + box[2:] / 2 - np.array(WINDOW) / 2).astype(int)
    return slice(y, y + WINDOW[1]), slice(x, x + WINDOW[0])


def compare_masks(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """İki maskenin ortağı beyaz, eklenen sarı, çıkarılan gri."""
    picture = np.zeros((*before.shape, 3))
    for where, color in (
        (before & after, "#ffffff"),
        (after & ~before, ADDED),
        (before & ~after, REMOVED),
    ):
        picture[where] = plt.matplotlib.colors.to_rgb(color)
    return picture


def thousands(number: int) -> str:
    return f"{number:,}".replace(",", ".")


if __name__ == "__main__":
    main()
