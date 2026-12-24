"""Yerleştirme betiklerinin ortak kısmı: klipleri açar, yapıştırılmış kareleri modele verir."""

import json
import os
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path
from typing import NamedTuple

os.environ["YOLO_OFFLINE"] = "true"  # Ultralytics kullanım istatistiği göndermesin

import numpy as np
from matplotlib.image import imread

from korsaat.ltd import Labels, read_tables
from korsaat.placement import Cut, cut, cuttable
from korsaat.runs import ROOT, Run
from korsaat.scene import Ground, empty_scene, known_ground, person_area

DATA = ROOT / "data/ltdv2"
LOWEST_SCORE = 0.05  # scripts/measure.py ile aynı
BATCH = 32
MIN_FRAMES = 5  # daha kısa klipte insanların arkasındaki zemin görünmüyor


class Clip(NamedTuple):
    """Bir klibin kareleri ve insansız hali.

    Kamera parlaklığı kareden kareye az da olsa oynar. `images` bu oynama (`shifts`) çıkarılmış
    karelerdir; `finish` geri ekler.
    """

    frames: np.ndarray
    images: np.ndarray
    shifts: np.ndarray
    noise: np.ndarray  # her karede boş zeminin gürültüsü
    scene: np.ndarray


@cache
def people() -> tuple[Labels, np.ndarray, np.ndarray]:
    """Etiketler, karelerin gün grubu ve her karenin insanlarının tabloda başladığı yer."""
    labels, groups = read_tables(DATA)
    starts = np.searchsorted(labels.person_frame, np.arange(len(labels.names) + 1))
    return labels, groups, starts


def boxes_in(frame: int) -> np.ndarray:
    labels, _, starts = people()
    return labels.boxes[starts[frame] : starts[frame + 1]]


@cache
def clips() -> list[np.ndarray]:
    """Kareler klip klip; insanın arkasını göremeyecek kadar kısa klipler atılır."""
    labels, _, _ = people()
    names = np.array([name.rsplit("/", 1)[0] for name in labels.names])
    parts = np.split(np.arange(len(names)), np.flatnonzero(names[1:] != names[:-1]) + 1)
    return [part for part in parts if len(part) >= MIN_FRAMES]


def hidden_ground(frames: np.ndarray) -> np.ndarray:
    """Klibin her karesinde insanların örttüğü pikseller."""
    return np.stack([person_area(boxes_in(frame)) for frame in frames])


def open_clip(frames: np.ndarray) -> Clip:
    labels, _, _ = people()
    read = [imread(DATA / name) for name in labels.names[frames]]
    images = np.stack([image if image.ndim == 2 else image[..., 0] for image in read]).astype(float)
    hidden = hidden_ground(frames)
    scene, known = empty_scene(images, hidden), known_ground(hidden)
    shifts, noise = [], []
    for image, covered in zip(images, hidden, strict=True):
        rest = (image - scene)[known & ~covered]
        shifts.append(np.median(rest))
        noise.append(1.4826 * np.median(np.abs(rest - shifts[-1])))
    shifts = np.array(shifts)
    return Clip(frames, images - shifts[:, None, None], shifts, np.array(noise), scene)


def cuttable_people(frames: np.ndarray, ground: Ground, seen: np.ndarray) -> np.ndarray:
    """Klipte temiz kesilebilen insanların tablodaki sırası."""
    _, _, starts = people()
    clear = np.where(known_ground(hidden_ground(frames)), seen, 0)
    good = (starts[f] + np.flatnonzero(cuttable(boxes_in(f), ground, clear)) for f in frames)
    return np.concatenate(list(good))


def cut_person(clip: Clip, person: int) -> Cut:
    labels, _, _ = people()
    at = np.searchsorted(clip.frames, labels.person_frame[person])
    difference = clip.images[at] - clip.scene
    return cut(difference, clip.scene, labels.boxes[person], clip.noise[at])


def finish(clip: Clip, at: int, image: np.ndarray) -> np.ndarray:
    """Kareyi modele verilecek biçime çevirir."""
    return np.clip(np.rint(image + clip.shifts[at]), 0, 255).astype(np.uint8)


def saved_scene(run: Run | None = None) -> tuple[Ground, np.ndarray]:
    """scripts/calibrate_scene.py ile ölçülen zemin eğimi ve engellerin görünme payı.

    Ölçüm yapan betik `run` verir, dosya kaydına yazılır. Çizim yapan betiğin kaydı yoktur.
    """
    records = sorted((ROOT / "runs").glob("*-sahne/run.json"))
    if not records:
        raise FileNotFoundError("Önce sahneyi ayarla: uv run scripts/calibrate_scene.py")
    if json.loads(records[-1].read_text(encoding="utf-8"))["status"] != "ok":
        raise ValueError("Son sahne ayarı yarıda kalmış.")
    path = records[-1].parent / "scene.npz"
    if run:
        run.add_input(path)
    saved = np.load(path)
    return Ground(*saved["ground"].tolist()), saved["seen"]


def guess(
    models: dict[str, Path], composed: Iterable[tuple[int, np.ndarray]]
) -> Iterator[tuple[int, np.ndarray]]:
    """Her kareye, o günü eğitimde görmemiş model bakar. Kutular x1, y1, x2, y2, güven sırasında."""
    from ultralytics import YOLO  # yavaş açılıyor; yan süreçlerin ona ihtiyacı yok

    _, groups, _ = people()
    loaded = {group: YOLO(path) for group, path in models.items()}
    waiting: dict[str, list[tuple[int, np.ndarray]]] = {"A": [], "B": []}

    def look(group: str) -> Iterator[tuple[int, np.ndarray]]:
        batch, waiting[group] = waiting[group], []
        colored = [np.repeat(image[..., None], 3, axis=2) for _, image in batch]
        unseen = loaded["B" if group == "A" else "A"]
        results = unseen.predict(colored, conf=LOWEST_SCORE, verbose=False)
        for (key, _), result in zip(batch, results, strict=True):
            yield key, result.boxes.data[:, :5].cpu().numpy()

    for key, image in composed:
        group = groups[key]
        waiting[group].append((key, image))
        if len(waiting[group]) == BATCH:
            yield from look(group)
    for group, left in waiting.items():
        if left:
            yield from look(group)
