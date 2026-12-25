"""Eğitilen iki modelin TensorRT sürümlerini üretir: 32, 16 ve 8 bit.

    $env:TENSORRT_DIR = "...\\TensorRT-11.5.0.63"
    <TensorRT ortamı>\\python scripts/shrink.py

TensorRT ve ModelOpt eğitimden ayrı bir ortama kurulur; nasıl olduğu docs/kurulum.md sayfasında.
Çıkan dosyalar yalnız üretildikleri ekran kartı modelinde çalışır ve depoya girmez. Kurallar
docs/tasarim.md dosyasında.
"""

import os
import shutil
from importlib.metadata import version
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"  # Ultralytics kullanım istatistiği göndermesin
os.environ["PATH"] = f"{Path(os.environ['TENSORRT_DIR']) / 'bin'};{os.environ['PATH']}"

import numpy as np
from measure import DATA, trained_models
from ultralytics import YOLO

from korsaat.ltd import Labels, calibration_frames, read_tables, training_frames
from korsaat.runs import Run

SIZE = (480, 640)  # karenin modele giren boyu ve eni; eğitimdeki ve ilk ölçümdeki gibi
BITS = (32, 16, 8)
CALIBRATION = 512  # NVIDIA en az 500 örnek öneriyor


def main() -> None:
    tools = {name: version(name) for name in ("tensorrt", "nvidia-modelopt", "ultralytics")}
    params = {"size": SIZE, "bits": BITS, "calibration": CALIBRATION, "tools": tools}
    with Run("kucultme", params=params, seed=0) as run:
        for name in ("frames.csv", "people.csv"):
            run.add_input(DATA / name)
        models = trained_models(run.record["inputs"])
        labels, groups = read_tables(DATA)
        for group, weights in models.items():
            run.add_input(weights)
            train, _ = training_frames(labels, groups, group)
            samples = write_samples(
                run.folder / group.lower(), labels, calibration_frames(labels, train, CALIBRATION)
            )
            for bits in BITS:
                engine = shrink(weights, samples, bits)
                run.log(**{f"{group.lower()}_{bits}_mb": engine.stat().st_size / 1e6})


def write_samples(folder: Path, labels: Labels, frames: np.ndarray) -> Path:
    """Ayar karelerinin listesi ve YOLO'nun bunları bulduğu küçük ayar dosyası."""
    folder.mkdir()
    paths = [str(DATA / labels.names[frame]) for frame in frames]
    (folder / "samples.txt").write_text("\n".join(paths), encoding="utf-8")
    config = folder / "samples.yaml"
    lists = "train: samples.txt\nval: samples.txt\nnames: [person]\n"
    config.write_text(f"path: {folder.as_posix()}\n{lists}", encoding="utf-8")
    return config


def shrink(weights: Path, samples: Path, bits: int) -> Path:
    """Modelin `bits` bitlik sürümü. Ara dosyalar da yanında kalır."""
    copy = samples.parent / f"model-{bits}.pt"
    shutil.copy2(weights, copy)
    settings = {} if bits == 32 else {"quantize": bits}
    if bits == 8:
        settings |= {"data": str(samples), "split": "val"}
    path = YOLO(copy).export(format="engine", imgsz=SIZE, batch=1, device=0, **settings)
    return Path(path)


if __name__ == "__main__":
    main()
