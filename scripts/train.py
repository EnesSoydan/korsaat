"""Hazır YOLO'yu bir grubun günleriyle eğitir. Eğitilen model sonra öteki grubu ölçer.

    uv run scripts/train.py A
    uv run scripts/train.py B

Ağırlıklar runs/<zaman>-egitim-<grup>/yolo/weights/best.pt dosyasına yazılır.
"""

import argparse
import csv
import os
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"  # Ultralytics kullanım istatistiği göndermesin

import numpy as np
from ultralytics import YOLO

from korsaat.ltd import Labels, read_tables, training_frames, yolo_boxes
from korsaat.runs import ROOT, Run

DATA = ROOT / "data/ltdv2"
WEIGHTS = ROOT / "data/weights/yolo26n.pt"
SETTINGS = {  # iki modelde de aynı
    "epochs": 30,
    "imgsz": 640,
    "batch": 32,
    "workers": 4,
    "seed": 0,
    # Otomatik seçim kare sayısına baktığı için iki modele ayrı yöntem verebilir. Aşağıdakiler, bu
    # uzunlukta bir eğitim için otomatik seçimin vereceği değerlerdir; elle yazılınca ikisi de alır.
    "optimizer": "AdamW",
    "lr0": 0.002,
    "momentum": 0.9,
    "warmup_bias_lr": 0.0,
}


def main(group: str) -> None:
    params = {"group": group} | SETTINGS
    with Run(f"egitim-{group.lower()}", params=params, seed=SETTINGS["seed"]) as run:
        for path in (DATA / "frames.csv", DATA / "people.csv", WEIGHTS):
            run.add_input(path)
        labels, groups = read_tables(DATA)
        train, validation = training_frames(labels, groups, group)
        run.log(**describe(labels, train, validation))

        write_labels(labels)
        dataset = write_dataset(run.folder, labels, train, validation)
        model = YOLO(WEIGHTS)
        model.train(data=dataset, project=str(run.folder), name="yolo", plots=False, **SETTINGS)
        run.log(**scores(run.folder / "yolo/results.csv"))


def describe(labels: Labels, train: np.ndarray, validation: np.ndarray) -> dict[str, int]:
    """Modelin bir turda gördükleri. Saatlerin kare sayısı eşit, insan sayısı değildir."""
    people = np.bincount(labels.person_frame, minlength=len(labels.names))
    by_hour = np.bincount(labels.hours[train], weights=people[train])
    return {
        "train_days": len(np.unique(labels.days[train])),
        "train_frames": len(np.unique(train)),
        "train_frames_with_repeats": len(train),
        "validation_days": len(np.unique(labels.days[validation])),
        "validation_frames": len(validation),
        "fewest_people_hour": by_hour.argmin(),
        "fewest_people": by_hour.min(),
        "most_people_hour": by_hour.argmax(),
        "most_people": by_hour.max(),
    }


def write_labels(labels: Labels) -> None:
    """Her karenin yanına, YOLO'nun okuduğu etiket dosyasını yazar; satır başına bir insan."""
    lines = [f"0 {' '.join(f'{value:.6f}' for value in box)}\n" for box in yolo_boxes(labels.boxes)]
    starts = np.searchsorted(labels.person_frame, np.arange(1, len(labels.names)))
    for name, own in zip(labels.names, np.split(lines, starts), strict=True):
        (DATA / name).with_suffix(".txt").write_text("".join(own), encoding="utf-8")


def write_dataset(folder: Path, labels: Labels, train: np.ndarray, validation: np.ndarray) -> str:
    """Kare listelerini ve YOLO'nun bunları bulduğu küçük ayar dosyasını yazar."""
    for name, frames in {"train": train, "val": validation}.items():
        paths = [str(DATA / labels.names[frame]) for frame in frames]
        (folder / f"{name}.txt").write_text("\n".join(paths), encoding="utf-8")
    config = folder / "data.yaml"
    config.write_text(
        f"path: {folder.as_posix()}\ntrain: train.txt\nval: val.txt\nnames: [person]\n",
        encoding="utf-8",
    )
    return str(config)


def scores(table: Path) -> dict[str, float]:
    """Doğrulama günlerindeki başarı: en iyi turun ayrıntısı ve bütün turların puanı."""
    with table.open(encoding="utf-8", newline="") as file:
        rounds = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]
    score = "metrics/mAP50-95(B)"  # Ultralytics en iyi turu bu puanla seçer
    best = max(rounds, key=lambda row: row[score])
    return {
        "best_round": best["epoch"],
        "validation_recall": best["metrics/recall(B)"],
        "validation_precision": best["metrics/precision(B)"],
    } | {f"round_{row['epoch']:.0f}_score": row[score] for row in rounds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hazır YOLO'yu bir grubun günleriyle eğitir.")
    parser.add_argument("group", choices=["A", "B"], help="modelin göreceği günler")
    main(parser.parse_args().group)
