"""docs/nasil-calisiyor.md sayfasındaki küçültme resmini çizer: ağırlık, güven, eşik, sonuç.

    uv run scripts/draw_shrinking.py

Son küçük model ölçümünden ve saklanan kutulardan okur; data/ ile runs/ altındaki yerel çıktılar
gerekir. İlk üç kutudaki örnek A modelinden.
"""

import os
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"  # Ultralytics kullanım istatistiği göndermesin

import matplotlib.pyplot as plt
import numpy as np
from draw_map import BETTER, MISSED, WEATHERS
from draw_steps import plain_plot, sheet
from draw_summary import DARK, last_record, metrics
from gate_power import gate_thresholds
from guesses import by_frame, read_guesses
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from measure import DATA, trained_models
from measure_shrunk import own_scores
from ultralytics import YOLO

from korsaat.ltd import read_tables
from korsaat.recall import MIN_SCORE, enters_gate, frame_scores
from korsaat.runs import ROOT

LEVELS = 127  # 8 bitlik sayının iki yana gidebildiği adım
WEIGHT = 0  # örnek gösterilen ağırlık: ilk süzgecin ilk sayısı
DOTS = 2500  # çizilen insan sayısı
ENDS = ("", "_low", "_high")


def main() -> None:
    plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9}
    record, looked = last_record("kucuk-model"), last_record("kucuk-bakis").parent
    numbers = metrics(record)
    figure = draw_shrinking(numbers, looked, f"runs/{record.parent.name}")
    figure.savefig(ROOT / "docs/kucultme-adimlari.png", dpi=200, facecolor=DARK.surface)


def draw_shrinking(numbers: dict[str, float], looked: Path, source: str) -> Figure:
    figure, (rounding, shift, choice, result) = sheet(
        "Model 8 bite inince ne oluyor?",
        (
            (
                "1. Ağırlıklar yuvarlanır",
                "Modeldeki her sayı, bir adımın en yakın\nkatına çekilir. Biraz ayrıntı kaybolur.",
            ),
            (
                "2. Güvenler kayar",
                "Her nokta bir insan. Turuncu: eşik aynıysa\nartık kaçıyor. Mavi: yeni bulunuyor.",
            ),
            (
                "3. Eşik yeniden seçilir",
                "Yanlış alarm asıl modeldeki kadar olsun\ndiye; modelin ölçmediği günlerde.",
            ),
            (
                "4. Aynı insanlar yeniden sayılır",
                "Bulunanların payı kaç puan değişti?\nKesik çizgi: izin verdiğimiz en büyük kayıp.",
            ),
        ),
        "İlk üç kutu A modelinden, sonuncusu iki modelin bütün haritasından."
        f"\nVeri: LTDv2, CC BY-NC 4.0. Kayıt: {source}",
        columns=2,
        ratio=0.72,
    )
    draw_rounding(rounding)
    draw_shift(shift, looked)
    draw_choice(choice, looked, numbers["int8_score_a"])
    draw_result(result, numbers)
    return figure


def draw_rounding(axes: Axes) -> None:
    """İlk katmandaki gerçek bir ağırlık ve 8 bitte tutulabilen en yakın değerler."""
    network = YOLO(trained_models([])["A"]).model.fuse(verbose=False)
    weights = network.model[0].conv.weight[0].detach().numpy().ravel()
    step = np.abs(weights).max() / LEVELS
    weight, nearest = weights[WEIGHT], round(weights[WEIGHT] / step)
    near = np.arange(nearest - 2, nearest + 3)
    plot = plain_plot(axes, ((near[0] - 0.5) * step, (near[-1] + 0.5) * step), (0, 1), "Ağırlık")
    plot.grid(visible=False)
    plot.axhline(0.34, color=DARK.baseline, linewidth=1)
    plot.scatter(near * step, np.full(5, 0.34), s=26, color=DARK.soft_text, zorder=3)
    plot.scatter(nearest * step, 0.34, s=46, color=BETTER, zorder=4)
    plot.scatter(weight, 0.78, s=46, color=DARK.text, zorder=4)
    arrow = {"arrowstyle": "-|>", "color": BETTER, "shrinkA": 5, "shrinkB": 6}
    plot.annotate("", (nearest * step, 0.34), (weight, 0.78), arrowprops=arrow)
    for place, height, text in (
        (weight, 0.9, f"32 bit: {comma(weight, 3)}"),
        (nearest * step, 0.14, f"{sign(nearest)} adım: {comma(nearest * step, 3)}"),
    ):
        plot.text(place, height, text, ha="center", va="center", size=8.5, color=DARK.text)
    plot.set(yticks=(), xticks=near[[0, 4]] * step)
    plot.set_xticklabels([comma(value, 2) for value in near[[0, 4]] * step])


def draw_shift(axes: Axes, looked: Path) -> None:
    """A modelinin ölçtüğü insanların iki sürümdeki güveni."""
    labels, groups = read_tables(DATA)
    every = np.arange(len(groups))
    saved = np.load(last_record("saatler").parent / "guesses.npz")
    guesses = (
        by_frame(saved["frame"], saved["boxes"], every),
        read_guesses(looked / "guesses-8.npz", "first", every),
    )
    before, after = (frame_scores(labels.person_frame, labels.boxes, one).person for one in guesses)
    seen = enters_gate(labels.person_frame, labels.boxes) & (groups[labels.person_frame] == "B")
    chosen = np.random.default_rng(0).choice(np.flatnonzero(seen), DOTS, replace=False)
    before, after = before[chosen], after[chosen]
    lost, won = (
        (before >= MIN_SCORE) & (after < MIN_SCORE),
        (before < MIN_SCORE) & (after >= MIN_SCORE),
    )
    plot = plain_plot(axes, (-0.03, 1), (-0.03, 1), "Güven, asıl model")
    for line in (plot.axvline, plot.axhline):
        line(MIN_SCORE, color=DARK.soft_text, linewidth=1, linestyle=(0, (4, 3)))
    same = ~lost & ~won
    for which, color, size in ((same, DARK.soft_text, 3), (lost, MISSED, 9), (won, BETTER, 9)):
        plot.scatter(before[which], after[which], s=size, color=color, linewidths=0, zorder=3)
    plot.set(xticks=(0, 0.25, 0.5, 1), yticks=(0, 0.25, 0.5, 1))
    plot.set_xticklabels(("0", "0,25", "0,5", "1"))
    plot.set_yticklabels(("0", "0,25", "0,5", "1"))
    plot.set_ylabel("Güven, 8 bit", size=8, color=DARK.soft_text, labelpad=0)


def draw_choice(axes: Axes, looked: Path, chosen: float) -> None:
    """Eşik değiştikçe kare başına yanlış alarm, iki sürümde."""
    labels, groups = read_tables(DATA)
    frames = (groups[np.load(looked / "guesses-original.npz")["own_looked"]] == "A").sum()
    limits = np.linspace(0.1, 0.4, 61)
    curves = [
        (own_scores(labels, groups, looked, version, "A").alarm >= limits[:, None]).sum(axis=1)
        / frames
        for version in ("original", 8)
    ]
    level = np.interp(MIN_SCORE, limits, curves[0])
    top = 1.05 * max(curve.max() for curve in curves)
    plot = plain_plot(axes, (0.1, 0.4), (0, top), "Güven eşiği", left=0.17)
    plot.plot(limits, curves[0], color=DARK.soft_text, linewidth=2)
    plot.plot(limits, curves[1], color=BETTER, linewidth=2)
    plot.plot((0.1, MIN_SCORE), (level, level), color=DARK.text, linewidth=1, ls=(0, (4, 3)))
    for limit, color, side in ((MIN_SCORE, DARK.soft_text, "left"), (chosen, BETTER, "right")):
        plot.scatter(limit, level, s=40, color=color, zorder=4, ec=DARK.surface, lw=0.8)
        plot.plot((limit, limit), (0, level), color=color, linewidth=1)
        away = 0.006 if side == "left" else -0.006
        plot.text(limit + away, 0.05 * top, comma(limit, 2), ha=side, size=8, color=color)
    plot.set(xticks=(0.1, 0.4), yticks=(0, 1))
    plot.set_xticklabels(("0,10", "0,40"))
    plot.set_ylabel("Karede yanlış alarm", size=8, color=DARK.soft_text, labelpad=2)
    for curve, name, color, side in (
        (0, "asıl model", DARK.soft_text, 1),
        (1, "8 bit", BETTER, -1),
    ):
        height = np.interp(0.33, limits, curves[curve]) + 0.09 * side * top
        plot.text(0.33, height, name, ha="center", va="center", size=8, color=color)


def draw_result(axes: Axes, numbers: dict[str, float]) -> None:
    """Bulunan insan payının değişimi: eşik aynıyken ve yeniden seçilince."""
    allowed = 100 * gate_thresholds("kucuk-model")["int8_loss_low"]
    kinds = (("aynı eşik", "int8_untuned", MISSED), ("yeni eşik", "int8", BETTER))
    rows = [
        (f"{name}, {weather}", [100 * numbers[f"{key}_{which}_change{end}"] for end in ENDS], color)
        for name, key, color in kinds
        for weather, which in zip(("soğuk", "sıcak"), WEATHERS, strict=True)
    ]
    low = min(allowed, *(row[1][1] for row in rows)) - 0.6
    plot = plain_plot(axes, (low, 1), (-0.6, len(rows) - 0.4), "Puan", left=0.36)
    plot.axvline(0, color=DARK.baseline, linewidth=1)
    plot.axvline(allowed, color=DARK.soft_text, linewidth=1, linestyle=(0, (4, 3)))
    for row, (_, (change, start, end), color) in enumerate(rows):
        plot.plot((start, end), (row, row), color=color, linewidth=3)
        plot.scatter(change, row, s=22, color=color, zorder=3)
        behind = {"facecolor": DARK.surface, "edgecolor": "none", "pad": 0.8}
        label = comma(change, 1) if change < 0.05 else f"+{comma(change, 1)}"
        plot.text(change, row - 0.26, label, ha="center", size=8, color=DARK.text, bbox=behind)
    plot.set(yticks=range(len(rows)))
    plot.set_yticklabels([row[0] for row in rows], color=DARK.text)
    plot.grid(visible=False, axis="y")
    plot.invert_yaxis()


def comma(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def sign(value: int) -> str:
    return str(value).replace("-", "−")


if __name__ == "__main__":
    main()
