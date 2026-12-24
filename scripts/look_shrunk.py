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
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from measure import DATA, predict, trained_models
from shrink import BITS, SIZE

from korsaat.ltd import read_tables, training_frames
from korsaat.runs import ROOT, Run

RARE = DATA / "seyrek"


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

        jobs = []
        for version in ("original", *BITS):
            for group, weights in models.items():
                path = record.parent / group.lower() / f"model-{version}.engine"
                jobs.append((version, group, weights if version == "original" else path))
                run.add_input(jobs[-1][-1])
        kept: dict[str | int, dict] = {version: {} for version, _, _ in jobs}
        with ProcessPoolExecutor(2) as pool:  # işlemcinin işi çok, kartınki az; ikisi birden sığar
            waiting = {pool.submit(look, *job, run.folder): job for job in jobs}
            for done in as_completed(waiting):
                version, group, _ = waiting[done]
                for name, seen in done.result().items():
                    kept[version].setdefault(name, []).extend(seen)
                print(f"{version} {group} bitti", flush=True)
        for version, seen in kept.items():
            save(run.folder / f"guesses-{version}.npz", seen)


def look(version: str | int, group: str, path: Path, folder: Path) -> dict[str, list]:
    """Bir modelin bir sürümünün, bakması gereken her karede çizdiği kutular."""
    seen = {}
    for name, (names, frames) in frame_lists(group).items():
        if version == "original" and name != "own":
            continue  # asıl modelin bu karelerdeki kutuları önceki ölçümlerde saklandı
        listing = folder / f"{group}-{version}-{name}.txt"
        settings = {} if version == "original" else {"batch": 1, "imgsz": SIZE}
        boxes = predict(path, names[frames], listing, **settings)
        seen[name] = list(zip(frames.tolist(), boxes, strict=True))
    return seen


def frame_lists(group: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Bir grubun modelinin bakacağı kareler: öteki grubun günleri ve kendi doğrulama günleri."""
    lists = {}
    for name, folder in (("first", DATA), ("rare", RARE)):
        labels, groups = read_tables(folder)
        lists[name] = labels.names, np.flatnonzero(groups != group)
    labels, groups = read_tables(DATA)
    lists["own"] = labels.names, training_frames(labels, groups, group)[1]
    return lists


def save(path: Path, kept: dict[str, list[tuple[int, np.ndarray]]]) -> None:
    """Her listenin karelerini sırayla, kutularıyla birlikte yazar."""
    columns = {}
    for name, seen in kept.items():
        frames, boxes = zip(*sorted(seen, key=lambda pair: pair[0]), strict=True)
        columns[f"{name}_looked"] = np.array(frames)
        columns[f"{name}_frame"] = np.repeat(frames, [len(one) for one in boxes])
        columns[f"{name}_boxes"] = np.concatenate(boxes)
    np.savez_compressed(path, **columns)


if __name__ == "__main__":
    main()
