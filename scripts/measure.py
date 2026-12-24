"""Eğitilen iki modeli hiç görmedikleri günlerle ölçer ve ilk kapıya bakar.

    uv run scripts/measure.py

A modeli B günlerinin, B modeli A günlerinin karelerine bakar. Kurallar docs/tasarim.md dosyasında.
"""

import json
import os
from pathlib import Path
from typing import Any

os.environ["YOLO_OFFLINE"] = "true"  # Ultralytics kullanım istatistiği göndermesin

import numpy as np
from ultralytics import YOLO

from korsaat.ltd import Labels, read_tables
from korsaat.recall import (
    MIN_HEIGHT,
    compare_frames,
    crowded,
    enters_gate,
    hour_gap,
    rate_by_hour,
    size_group,
)
from korsaat.runs import ROOT, Run

DATA = ROOT / "data/ltdv2"
LOWEST_SCORE = 0.05  # ölçüm 0,25'in altına bakmaz; daha düşükler sonraki incelemeler için saklanır


def main() -> None:
    with Run("saatler", gate="ilk-adim", params={"lowest_score": LOWEST_SCORE}, seed=0) as run:
        for name in ("frames.csv", "people.csv"):
            run.add_input(DATA / name)
        models = trained_models(run.record["inputs"])
        labels, groups = read_tables(DATA)

        guesses = look(run, models, labels, groups)
        run.log(**measure(labels, groups, guesses))
        found = run.record["metrics"]
        print(
            f"Farkı en kesin olan saatler {found['best_hour']:02.0f} ile"
            f" {found['worst_hour']:02.0f}: {found['hour_gap']:.3f}"
            f" [{found['hour_gap_low']:.3f}, {found['hour_gap_high']:.3f}]"
        )


def look(run: Run, models: dict[str, Path], labels: Labels, groups: np.ndarray) -> list[np.ndarray]:
    """Her kareye, o günü eğitimde görmemiş model bakar. Kutular kaydın klasöründe saklanır."""
    guesses = [np.empty((0, 5))] * len(labels.names)
    for group, other in ("AB", "BA"):
        run.add_input(models[group])
        frames = np.flatnonzero(groups == other)
        seen = predict(models[group], labels.names[frames], run.folder / f"{other}.txt")
        for frame, boxes in zip(frames, seen, strict=True):
            guesses[frame] = boxes
    np.savez_compressed(
        run.folder / "guesses.npz",
        frame=np.repeat(np.arange(len(guesses)), [len(boxes) for boxes in guesses]),
        boxes=np.concatenate(guesses),
    )
    return guesses


def trained_models(tables: list[dict[str, Any]]) -> dict[str, Path]:
    """Her grubun en yeni modeli. İkisi de bu günlerle ve aynı ayarlarla eğitilmiş olmalı."""
    models, settings = {}, []
    for group in "AB":
        records = sorted((ROOT / "runs").glob(f"*-egitim-{group.lower()}/run.json"))
        if not records:
            raise FileNotFoundError(f"Önce modeli eğit: uv run scripts/train.py {group}")
        record = json.loads(records[-1].read_text(encoding="utf-8"))
        if record["status"] != "ok":
            raise ValueError(f"{group} modelinin son eğitimi yarıda kalmış.")
        if record["inputs"][: len(tables)] != tables:  # yoksa model gördüğü bir günü ölçebilir
            raise ValueError(f"Günler {group} modeli eğitildikten sonra yeniden bölünmüş.")
        settings.append(record["params"] | {"group": None})
        models[group] = records[-1].parent / "yolo/weights/best.pt"
    if settings[0] != settings[1]:
        raise ValueError("İki model aynı ayarlarla eğitilmemiş.")
    return models


def predict(weights: Path, names: np.ndarray, listing: Path, **settings: Any) -> list[np.ndarray]:
    """Modelin her karede çizdiği kutular: x1, y1, x2, y2, güven."""
    paths = [str(DATA / name) for name in names]
    listing.write_text("\n".join(paths), encoding="utf-8")
    settings = {"batch": 32} | settings
    results = YOLO(weights, task="detect").predict(
        str(listing), stream=True, conf=LOWEST_SCORE, verbose=False, **settings
    )
    boxes = {result.path: result.boxes.data[:, :5].cpu().numpy() for result in results}
    return [boxes[path] for path in paths]  # okunamayıp atlanan kare varsa burada durur


def measure(labels: Labels, groups: np.ndarray, guesses: list[np.ndarray]) -> dict[str, float]:
    """Kuralların istediği sayılar; hepsi aralığıyla."""
    found, alarms = compare_frames(labels.person_frame, labels.boxes, guesses)
    days, hours = labels.days[labels.person_frame], labels.hours[labels.person_frame]
    sizes, measured_by_a = size_group(labels.boxes), groups[labels.person_frame] == "B"
    gate = enters_gate(labels.person_frame, labels.boxes)

    people = days[gate], hours[gate], sizes[gate], found[gate]
    best, worst, gap = hour_gap(*people)
    numbers = gap.named("hour_gap") | {"best_hour": best, "worst_hour": worst}
    numbers |= {"days": len(np.unique(people[0])), "boxes": gate.sum()}
    for hour, rate in rate_by_hour(*people).items():
        numbers |= rate.named(f"hour_{hour:02d}")
    # Kare başına yanlış alarmın hesabı da aynı; insan yerine kareler, bulunan yerine alarm sayılır.
    for hour, rate in rate_by_hour(labels.days, labels.hours, 0 * alarms, alarms).items():
        numbers |= rate.named(f"hour_{hour:02d}_alarms")

    parts = {
        "far": gate & (sizes == 0),
        "middle": gate & (sizes == 1),
        "near": gate & (sizes == 2),
        "model_a": gate & measured_by_a,
        "model_b": gate & ~measured_by_a,
        "tiny": labels.boxes[:, 3] < MIN_HEIGHT,
        "crowded": crowded(labels.person_frame, labels.boxes),
    }
    for name, part in parts.items():
        together = np.zeros(part.sum(), int)  # saat ve boy ayrımı yok
        numbers |= rate_by_hour(days[part], together, together, found[part])[0].named(name)
    return numbers


if __name__ == "__main__":
    main()
