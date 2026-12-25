"""Ölçümün karelerine ikinci kez baktırır: haritanın gösterdiği yer büyütülür.

    uv run scripts/look_twice.py

Pencerenin yerini haritadan hesaplar, iki modele kendi penceresini gösterir. Karara girmeyen üç
kontrol de aynı karelerde çalışır: aynı pencere büyütmeden, yanlış yer ve bütün kare. Burada yalnız
kutular saklanır, sayımı scripts/measure_twice.py yapar. Kurallar docs/tasarim.md dosyasında.
"""

import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["YOLO_OFFLINE"] = "true"  # Ultralytics kullanım istatistiği göndermesin

import cv2
import numpy as np
from guesses import RARE, frame_lists, save_guesses
from measure import DATA, LOWEST_SCORE, trained_models
from measure_rare import People
from measure_shrunk import Part, first_part, joined, rare_part
from ultralytics import YOLO

from korsaat.ltd import FRAME_SIZE
from korsaat.runs import Run
from korsaat.scene_map import weakest_cells
from korsaat.second_look import Window, choose_window

SCALE = 640 / FRAME_SIZE[0]  # kare birinci bakışta modele bu kadar büyüyerek girer
ZOOM = 2  # ikinci bakışta bunun kaç katı
ELSEWHERE = Window(96, 184)  # karenin sağ altı: insanların çoğunun zaten bulunduğu yer
WHOLE = Window(0, 0, *FRAME_SIZE)
BATCH = 16


def main() -> None:
    params = {"zoom": ZOOM, "elsewhere": ELSEWHERE, "lowest_score": LOWEST_SCORE}
    with Run("ikinci-bakis", params=params, seed=0) as run:
        for name in ("frames.csv", "people.csv"):
            run.add_input(DATA / name)
        models = trained_models(run.record["inputs"])
        for path in (RARE / "frames.csv", RARE / "people.csv", *models.values()):
            run.add_input(path)
        parts = {"first": first_part(run), "rare": rare_part(run)}
        windows = {half: window for half, (_, window) in weak_places(parts).items()}
        for half, window in windows.items():
            run.log(**{f"{half.lower()}_left": window.left, f"{half.lower()}_top": window.top})
            print(f"{half} modelinin penceresi: {tuple(window)}", flush=True)

        kept: dict[str, dict] = {name: {} for name in views(windows["A"])}
        with ProcessPoolExecutor(2) as pool:
            waiting = [pool.submit(look, models[half], half, windows[half]) for half in "AB"]
            for done in as_completed(waiting):
                for view, lists in done.result().items():
                    for name, seen in lists.items():
                        kept[view].setdefault(name, []).extend(seen)
        for view, seen in kept.items():
            save_guesses(run.folder / f"guesses-{view}.npz", seen)


def weak_places(parts: dict[str, Part]) -> dict[str, tuple[np.ndarray, Window]]:
    """Haritanın her yarısının söylediği zayıf hücreler ve pencere.

    A yarısının söylediğini A modeli kullanır; o model B yarısının günlerinde sınanır.
    """
    people: People = joined(parts)
    boxes = np.concatenate([part.labels.boxes[part.chosen] for part in parts.values()])
    places = {}
    for half in "AB":
        here = people.half == half
        weak = weakest_cells(people.cell[here], people.found[here])
        missed = here & np.isin(people.cell, weak) & (people.found == 0)
        places[half] = weak, choose_window(boxes[missed])
    return places


def views(window: Window) -> dict[str, tuple[Window, int]]:
    """İkinci bakış ve üç kontrolü: karenin hangi parçası, birinci bakışın kaç katı büyütülüyor?"""
    return {
        "window": (window, ZOOM),
        "plain": (window, 1),
        "elsewhere": (ELSEWHERE, ZOOM),
        "whole": (WHOLE, ZOOM),
    }


def look(weights: Path, group: str, window: Window) -> dict[str, dict[str, list]]:
    """Bir modelin, bakması gereken her karede dört ikinci bakışta çizdiği kutular."""
    model = YOLO(weights, task="detect")
    kept: dict[str, dict[str, list]] = {view: {} for view in views(window)}
    with ThreadPoolExecutor(8) as pool:
        for name, (names, frames) in frame_lists(group).items():
            for start in range(0, len(frames), BATCH):
                batch = frames[start : start + BATCH]
                images = list(pool.map(read_frame, names[batch]))
                for view, (part, zoom) in views(window).items():
                    boxes = look_at(model, images, part, zoom)
                    kept[view].setdefault(name, []).extend(zip(batch.tolist(), boxes, strict=True))
            print(f"{group} modeli: {name}, {len(frames)} kare bitti", flush=True)
    return kept


def look_at(model: YOLO, images: list[np.ndarray], window: Window, zoom: int) -> list[np.ndarray]:
    """Karelerin bir parçası büyütülünce modelin çizdiği kutular; köşeler bütün karenin pikseli."""
    left, top, width, height = window
    parts = [
        np.ascontiguousarray(image[top : top + height, left : left + width]) for image in images
    ]
    size = [round(SCALE * zoom * side) for side in (height, width)]
    results = model.predict(parts, imgsz=size, conf=LOWEST_SCORE, verbose=False)
    shift = np.array([left, top, left, top, 0], np.float32)
    return [result.boxes.data[:, :5].cpu().numpy() + shift for result in results]


def read_frame(name: str) -> np.ndarray:
    image = cv2.imread(str(DATA / name))
    if image is None:
        raise FileNotFoundError(name)
    return image


if __name__ == "__main__":
    main()
