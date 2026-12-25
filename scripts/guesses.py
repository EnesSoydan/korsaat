"""Modellerin hangi karelere baktığı ve çizdikleri kutuların saklanması.

Üç kare listesi var: `first` ilk seçim, `rare` az geçilen yerler, `own` ise modelin kendi grubunda
eğitime girmeyen günler. İlk ikisi ölçülür, güven eşiği üçüncüsünde seçilir. Kutular bütün kareler
için art arda saklanır; her kutunun yanında karesinin sırası yazar.
"""

from pathlib import Path

import numpy as np
from measure import DATA

from korsaat.ltd import read_tables, training_frames

RARE = DATA / "seyrek"


def frame_lists(group: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Bir grubun modelinin bakacağı kareler: öteki grubun günleri ve kendi doğrulama günleri."""
    lists = {}
    for name, folder in (("first", DATA), ("rare", RARE)):
        labels, groups = read_tables(folder)
        lists[name] = labels.names, np.flatnonzero(groups != group)
    labels, groups = read_tables(DATA)
    lists["own"] = labels.names, training_frames(labels, groups, group)[1]
    return lists


def save_guesses(path: Path, kept: dict[str, list[tuple[int, np.ndarray]]]) -> None:
    """Her listenin karelerini sırayla, kutularıyla birlikte yazar."""
    columns = {}
    for name, seen in kept.items():
        frames, boxes = zip(*sorted(seen, key=lambda pair: pair[0]), strict=True)
        columns[f"{name}_looked"] = np.array(frames)
        columns[f"{name}_frame"] = np.repeat(frames, [len(one) for one in boxes])
        columns[f"{name}_boxes"] = np.concatenate(boxes)
    np.savez_compressed(path, **columns)


def read_guesses(path: Path, name: str, frames: np.ndarray) -> list[np.ndarray]:
    """Bir listenin istenen karelerindeki kutular."""
    saved = np.load(path)
    if not np.isin(frames, saved[f"{name}_looked"]).all():
        raise ValueError(f"{path.name} içinde bakılmamış kareler var.")
    return by_frame(saved[f"{name}_frame"], saved[f"{name}_boxes"], frames)


def by_frame(frame: np.ndarray, boxes: np.ndarray, frames: np.ndarray) -> list[np.ndarray]:
    """Art arda saklanan kutular, istenen kareler için kare kare."""
    starts, ends = np.searchsorted(frame, frames), np.searchsorted(frame, frames + 1)
    return [boxes[start:end] for start, end in zip(starts, ends, strict=True)]
