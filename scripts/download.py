"""İlk ölçüme gereken dosyaları indirir: LTDv2 etiketleri, seçilen kareler, hazır YOLO ağırlığı.

    uv run scripts/download.py

Toplam yaklaşık 2,7 GB. Yarıda kalırsa yeniden çalıştır; inenler atlanır.
"""

import csv
import hashlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import requests

from korsaat.ltd import Labels, RemoteFile, choose_frames, fetch_frames, read_labels, split_days
from korsaat.runs import ROOT, Run

DATA = ROOT / "data"
LTD = (  # adresteki uzun sayı veri setinin sürümü; yazarlar dosyaları değiştirse de aynısı iner
    "https://huggingface.co/datasets/vapaau/LTDv2/resolve/4431e6229f60e934843f2780b4829ec6939f3b9b"
)
YOLO = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
FILES = {  # dosya: adresi ve içeriğinin SHA-256 özeti
    "ltdv2/Train.json": (
        f"{LTD}/data/Train.json",
        "9a197d91cb2f86a4ddede6abaab1ceeeb07b1b53fa3e649350fd283e7d403096",
    ),
    "ltdv2/Valid.json": (
        f"{LTD}/data/Valid.json",
        "69dcb2841a429819ecec642848fb9c8cbccdb6314177bf2411fa5d0152acb9fa",
    ),
    "weights/yolo26n.pt": (
        f"{YOLO}/yolo26n.pt",
        "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    ),
}
FRAMES_PER_HOUR = 1290  # 24 saatte 31 bin kare, yaklaşık 1,4 GB


def main() -> None:
    with Run("ltd-indirme", params={"frames_per_hour": FRAMES_PER_HOUR}) as run:
        for name, (url, sha256) in FILES.items():
            fetch_file(url, DATA / name, sha256)
            run.add_input(DATA / name)

        labels = read_labels([DATA / "ltdv2/Train.json", DATA / "ltdv2/Valid.json"])
        chosen = labels.only(choose_frames(labels.hours, FRAMES_PER_HOUR))
        groups = split_days(chosen.days)
        fetch_frames(RemoteFile(f"{LTD}/data/frames.zip"), chosen.names.tolist(), DATA / "ltdv2")

        # Sonraki adımlar 1 GB'lık etiket dosyasını değil bu iki küçük tabloyu okur.
        frames = zip(chosen.names, chosen.days, chosen.hours, groups, strict=True)
        people = zip(chosen.person_frame, *chosen.boxes.T, strict=True)
        write_table(DATA / "ltdv2/frames.csv", ["name", "day", "hour", "group"], frames)
        write_table(DATA / "ltdv2/people.csv", ["frame", "x", "y", "width", "height"], people)
        run.add_input(DATA / "ltdv2/frames.csv")
        run.add_input(DATA / "ltdv2/people.csv")

        run.log(**summary(labels, "labelled"), **summary(chosen, "chosen"))
        days = days_with_people(chosen)
        run.log(sparsest_hour=int(days.argmin()), sparsest_hour_days=int(days.min()))
        run.log(group_a_days=len(np.unique(chosen.days[groups == "A"])))
        run.log(group_b_days=len(np.unique(chosen.days[groups == "B"])))


def fetch_file(url: str, path: Path, sha256: str) -> None:
    """Dosyayı indirir ve içeriğin beklenen dosya olduğunu özetinden anlar."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=60) as answer, part.open("wb") as file:
        answer.raise_for_status()
        for block in answer.iter_content(1 << 20):
            file.write(block)
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise OSError(f"{path.name} beklenen dosya değil.")
    part.replace(path)


def write_table(path: Path, header: list[str], rows: Iterable[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def summary(labels: Labels, prefix: str) -> dict[str, int]:
    clips = {name.rsplit("/", 1)[0] for name in labels.names}
    return {
        f"{prefix}_days": len(np.unique(labels.days)),
        f"{prefix}_clips": len(clips),
        f"{prefix}_frames": len(labels.names),
        f"{prefix}_people": len(labels.boxes),
    }


def days_with_people(labels: Labels) -> np.ndarray:
    """Her saatte kaç farklı günde insan görüldüğü."""
    seen = {
        (int(labels.hours[frame]), labels.days[frame]) for frame in np.unique(labels.person_frame)
    }
    return np.bincount([hour for hour, _ in seen], minlength=24)


if __name__ == "__main__":
    main()
