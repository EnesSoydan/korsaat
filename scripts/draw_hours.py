"""Saat ölçümünün son kaydından docs/saatler.png grafiğini çizer. Model ve veri gerekmez.

uv run scripts/draw_hours.py
"""

import json

import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from korsaat.recall import HOURS
from korsaat.runs import ROOT

PICTURE = ROOT / "docs/saatler.png"
POINT, TEXT, SOFT_TEXT, GRID, BASELINE = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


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
    figure.suptitle(title, x=0.01, ha="left", size=13, weight="bold", color=TEXT)

    gap, low, high = (percent(numbers[f"hour_gap{end}"]) for end in ("", "_low", "_high"))
    # Kapı en uçtaki iki noktaya değil, farkından en emin olduğu iki saate bakar.
    best, worst = (f"{numbers[which]:02.0f}" for which in ("best_hour", "worst_hour"))
    summary = f"Farkı en kesin olan saatler {best} ile {worst}: {gap} puan [{low}, {high}]"
    draw(rates, numbers, "hour_{:02d}", f"Bulunan insanların yüzdesi. {summary}")
    rates.set_ylim(0, 100)
    mark(rates, numbers, best, above=True)
    mark(rates, numbers, worst, above=False)

    draw(alarms, numbers, "hour_{:02d}_alarms", "100 karede yanlış alarm")
    alarms.set_ylim(0, 1.1 * alarms.get_ylim()[1])
    alarms.set_xticks(range(HOURS), [f"{hour:02d}" for hour in range(HOURS)])
    alarms.set_xlabel("Günün saati", color=SOFT_TEXT)
    notes = (
        "Nokta ölçülen değer, çizgi %95 güven aralığı. Her günü, o günü eğitimde görmemiş model"
        f" ölçtü.\nVeri: LTDv2, CC BY-NC 4.0. Kayıt: runs/{records[-1].parent.name}"
    )
    figure.supxlabel(notes, x=0.01, ha="left", size=8, color=SOFT_TEXT)
    figure.savefig(PICTURE, dpi=200, facecolor="white")


def draw(axes: Axes, numbers: dict[str, float], name: str, title: str) -> None:
    """Her saat için bir nokta ve aralığını gösteren dik bir çizgi."""
    for hour in range(HOURS):
        key = name.format(hour)
        if key not in numbers:  # yeterince farklı günde insan görülmeyen saat
            continue
        value, low, high = (100 * numbers[key + end] for end in ("", "_low", "_high"))
        axes.plot([hour, hour], [low, high], color=POINT, linewidth=1.6)
        axes.plot(hour, value, "o", color=POINT, markersize=7, markeredgecolor="white")
    axes.set_title(title, loc="left", size=10, color=TEXT)
    axes.set_axisbelow(True)
    axes.grid(axis="y", color=GRID, linewidth=0.7)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(BASELINE)
    axes.tick_params(length=0, labelcolor=SOFT_TEXT)


def mark(axes: Axes, numbers: dict[str, float], hour: str, above: bool) -> None:
    """Bir saatin oranını, aralığını örtmeden yanına yazar."""
    end = numbers[f"hour_{hour}" + ("_high" if above else "_low")]
    axes.annotate(
        f"%{percent(numbers[f'hour_{hour}'])}",
        (int(hour), 100 * end),
        xytext=(0, 6 if above else -6),
        textcoords="offset points",
        ha="center",
        va="bottom" if above else "top",
        color=TEXT,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )


def percent(share: float) -> str:
    return f"{100 * share:.1f}".replace(".", ",")


if __name__ == "__main__":
    main()
