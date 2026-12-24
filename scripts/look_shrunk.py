"""Küçültülmüş sürümleri ölçümün karelerine baktırır, çizdikleri kutuları saklar.

    <TensorRT ortamı>\\python scripts/look_shrunk.py

Önce scripts/shrink.py çalışmış olmalı. Her sürüm, kendi modelinin hiç görmediği günlere bakar.
Güven eşiği için ayrıca kendi grubunun eğitime girmeyen günlerine bakılır; asıl model de o günlere
bakar.
"""

import os
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"  # Ultralytics kullanım istatistiği göndermesin
os.environ["PATH"] = f"{Path(os.environ['TENSORRT_DIR']) / 'bin'};{os.environ['PATH']}"

import json

import numpy as np
from measure import DATA, predict, trained_models
from shrink import BITS, SIZE

from korsaat.ltd import read_tables, training_frames
from korsaat.runs import ROOT, Run

RARE = DATA / "seyrek"
FOLDERS = {"first": DATA, "rare": RARE, "own": DATA}  # üç kare listesi ve tablolarının yeri


def main() -> None:
    record = sorted((ROOT / "runs").glob("*-kucultme/run.json"))[-1]
    if json.loads(record.read_text(encoding="utf-8"))["status"] != "ok":
        raise ValueError("Son küçültme yarıda kalmış.")
    with Run("kucuk-bakis", params={"bits": BITS, "size": SIZE}, seed=0) as run:
        for name in ("frames.csv", "people.csv"):
            run.add_input(DATA / name)
        models = trained_models(run.record["inputs"])
        for name in ("frames.csv", "people.csv"):
            run.add_input(RARE / name)
        run.add_input(record)
        lists = {group: frame_lists(group) for group in models}

        for version in ("original", *BITS):
            kept: dict[str, list[tuple[int, np.ndarray]]] = {name: [] for name in FOLDERS}
            for group, weights in models.items():
                path = weights
                if version != "original":
                    path = record.parent / group.lower() / f"model-{version}.engine"
                run.add_input(path)
                for name, (names, frames) in lists[group].items():
                    if version == "original" and name != "own":
                        continue  # asıl modelin bu karelerdeki kutuları önceki ölçümlerde saklandı
                    listing = run.folder / f"{group}-{version}-{name}.txt"
                    settings = {} if version == "original" else {"batch": 1, "imgsz": SIZE}
                    seen = predict(path, names[frames], listing, **settings)
                    kept[name] += zip(frames.tolist(), seen, strict=True)
                    print(f"{version} {group} {name}: {len(frames)} kare", flush=True)
            save(run.folder / f"guesses-{version}.npz", kept)


def frame_lists(group: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Bir grubun modelinin bakacağı kareler: öteki grubun günleri ve kendi doğrulama günleri."""
    lists = {}
    for name in ("first", "rare"):
        labels, groups = read_tables(FOLDERS[name])
        lists[name] = labels.names, np.flatnonzero(groups != group)
    labels, groups = read_tables(DATA)
    lists["own"] = labels.names, training_frames(labels, groups, group)[1]
    return lists


def save(path: Path, kept: dict[str, list[tuple[int, np.ndarray]]]) -> None:
    """Her listenin karelerini sırayla, kutularıyla birlikte yazar."""
    columns = {}
    for name, seen in kept.items():
        if seen:
            seen = sorted(seen, key=lambda pair: pair[0])
            frames, boxes = zip(*seen, strict=True)
            columns[f"{name}_looked"] = np.array(frames)
            columns[f"{name}_frame"] = np.repeat(frames, [len(one) for one in boxes])
            columns[f"{name}_boxes"] = np.concatenate(boxes)
    np.savez_compressed(path, **columns)


if __name__ == "__main__":
    main()
