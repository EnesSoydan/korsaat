"""Saat ölçümünün son kaydından docs/saatler.png grafiğini çizer. Model ve veri gerekmez.

uv run scripts/draw_hours.py
"""

import json
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from korsaat.recall import HOURS
from korsaat.runs import ROOT

PICTURE = ROOT / "docs/saatler.png"


@dataclass(frozen=True)
class Look:
    """Bir grafiğin renkleri."""

    surface: str
    text: str
    soft_text: str
    grid: str
    baseline: str
    point: str
    quiet_point: str


LIGHT = Look("white", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#8c8c8c")


def main() -> None:
    records = sorted((ROOT / "runs").glob("*-saatler/run.json"))
    if not records:
        raise FileNotFoundError("Önce ölç: uv run scripts/measure.py")
    numbers = json.loads(records[-1].read_text(encoding="utf-8"))["metrics"]

    plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9}
    figure, (rates, alarms) = plt.subplots(
        2, 1, figsize=(9, 6), sharex=True, height_ratios=[3, 1], layout="constrained"
    )
    title = "Kamera günün hangi saatinde daha çok insan kaçırıyor?"
    figure.suptitle(title, x=0.01, ha="left", size=13, weight="bold", color=LIGHT.text)

    gap, low, high = (percent(numbers[f"hour_gap{end}"]) for end in ("", "_low", "_high"))
    # Kapı en uçtaki iki noktaya değil, farkından en emin olduğu iki saate bakar.
    best, worst = (int(numbers[which]) for which in ("best_hour", "worst_hour"))
    summary = f"Farkı en kesin olan saatler {best:02d} ile {worst:02d}: {gap} puan [{low}, {high}]"
    names = [f"hour_{hour:02d}" for hour in range(HOURS)]
    draw(rates, numbers, names, f"Bulunan insanların yüzdesi. {summary}")
    rates.set_ylim(0, 100)
    mark(rates, numbers, names, best, above=True)
    mark(rates, numbers, names, worst, above=False)

    draw(alarms, numbers, [f"{name}_alarms" for name in names], "100 karede yanlış alarm")
    alarms.set_ylim(0, 1.1 * alarms.get_ylim()[1])
    alarms.set_xticks(range(HOURS), [f"{hour:02d}" for hour in range(HOURS)])
    alarms.set_xlabel("Günün saati", color=LIGHT.soft_text)
    notes = (
        "Nokta ölçülen değer, çizgi %95 güven aralığı. Her günü, o günü eğitimde görmemiş model"
        f" ölçtü.\nVeri: LTDv2, CC BY-NC 4.0. Kayıt: runs/{records[-1].parent.name}"
    )
    figure.supxlabel(notes, x=0.01, ha="left", size=8, color=LIGHT.soft_text)
    figure.savefig(PICTURE, dpi=200, facecolor=LIGHT.surface)


def draw(
    axes: Axes,
    numbers: dict[str, float],
    names: Sequence[str],
    title: str,
    quiet: Collection[int] = (),
    look: Look = LIGHT,
) -> None:
    """Her ölçü için bir nokta ve aralığını gösteren dik bir çizgi. `quiet` sıradakiler gridir."""
    for place, name in enumerate(names):
        if name not in numbers:  # yeterince farklı günde insan görülmeyen saat
            continue
        value, low, high = (100 * numbers[name + end] for end in ("", "_low", "_high"))
        color = look.quiet_point if place in quiet else look.point
        axes.plot(place, value, "o", color=color, markersize=6, markeredgecolor=look.surface)
        axes.plot([place, place], [low, high], color=color, linewidth=1.6)
    axes.set_title(title, loc="left", size=10, color=look.text)
    axes.set_facecolor(look.surface)
    axes.set_axisbelow(True)
    axes.grid(axis="y", color=look.grid, linewidth=0.7)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(look.baseline)
    axes.tick_params(length=0, labelcolor=look.soft_text)


def percent(share: float) -> str:
    return f"{100 * share:.1f}".replace(".", ",")


def with_sign(share: float) -> str:
    return f"%{percent(share)}"


def mark(
    axes: Axes,
    numbers: dict[str, float],
    names: Sequence[str],
    place: int,
    above: bool,
    write: Callable[[float], str] = with_sign,
    look: Look = LIGHT,
) -> None:
    """Bir noktanın oranını, aralığını örtmeden yanına yazar."""
    name = names[place]
    axes.annotate(
        write(numbers[name]),
        (place, 100 * numbers[name + ("_high" if above else "_low")]),
        xytext=(0, 6 if above else -6),
        textcoords="offset points",
        ha="center",
        va="bottom" if above else "top",
        color=look.text,
        bbox={"facecolor": look.surface, "edgecolor": "none", "pad": 1},
    )


if __name__ == "__main__":
    main()
