"""LTDv2 veri seti: etiketleri okur, kare seçer, seçilen kareleri indirir.

Kareler 48 GB'lık tek bir zip'te duruyor. Zip'in sonunda, hangi karenin hangi baytta başladığını
yazan bir dizin var. Önce yalnız o dizin okunur, sonra seçilen karelerin baytları istenir.
"""

from __future__ import annotations

import csv
import io
import json
import re
import struct
import zipfile
import zlib
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import requests
from numpy.typing import ArrayLike
from requests.adapters import HTTPAdapter, Retry

PERSON = 1  # etiket dosyasındaki sınıf numarası
FRAME_SIZE = (384, 288)  # karelerin eni ve boyu, piksel
NAME = re.compile(r"frames/(\d{8})/clip_\d+_(\d\d)\d\d/image_\d{4}\.jpg")
COLUMNS = {
    "frames.csv": ("name", "day", "hour", "group"),
    "people.csv": ("frame", "person", "x", "y", "width", "height"),
}
LABEL_FILES = ("Train.json", "Valid.json")
CONNECTIONS = 32  # sunucu yarım saniyede yanıt veriyor; hızı aynı anda soran sayısı belirliyor


class Labels(NamedTuple):
    """Kareler ve içlerindeki insanlar. Kareler klip klip, klip içinde saniye sırasındadır."""

    names: np.ndarray  # frames/20200514/clip_22_2307/image_0015.jpg
    days: np.ndarray  # 20200514
    hours: np.ndarray  # 23
    person_frame: np.ndarray  # her kutunun hangi karede olduğu
    person_id: np.ndarray  # kutudaki insan; kimlik klip boyunca aynı kalır
    boxes: np.ndarray  # x, y, en, boy

    def only(self, frames: np.ndarray) -> Labels:
        """Yalnız verilen kareleri ve içlerindeki insanları bırakır."""
        place = np.full(len(self.names), -1)
        place[frames] = np.arange(len(frames))
        person_frame = place[self.person_frame]
        kept = person_frame >= 0
        return Labels(
            self.names[frames],
            self.days[frames],
            self.hours[frames],
            person_frame[kept],
            self.person_id[kept],
            self.boxes[kept],
        )


def read_labels(paths: Iterable[Path]) -> Labels:
    """Etiket dosyalarını birleştirir. Yalnız insanlar alınır; eni veya boyu sıfır kutu atılır."""
    people: dict[str, list[list[float]]] = {}
    for path in paths:
        content = json.loads(path.read_text(encoding="utf-8"))
        names = {image["id"]: image["file_name"] for image in content["images"]}
        people |= {name: [] for name in names.values()}
        for label in content["annotations"]:
            if label["category_id"] == PERSON and min(label["bbox"][2:]) > 0:
                people[names[label["image_id"]]].append([label["uid"], *label["bbox"]])

    ordered = sorted(people)
    parsed = [NAME.fullmatch(name) for name in ordered]
    if None in parsed:  # ad aynı zamanda diske yazılacak yol; tanınmayan bir yola yazılmaz
        raise ValueError(f"Beklenmeyen kare adı: {ordered[parsed.index(None)]}")
    table = np.array([row for name in ordered for row in people[name]], float).reshape(-1, 5)
    return Labels(
        names=np.array(ordered),
        days=np.array([match[1] for match in parsed]),
        hours=np.array([int(match[2]) for match in parsed]),
        person_frame=np.repeat(np.arange(len(ordered)), [len(people[name]) for name in ordered]),
        person_id=table[:, 0].astype(int),
        boxes=table[:, 1:],
    )


def choose_frames(hours: ArrayLike, per_hour: int) -> np.ndarray:
    """Her saatten eşit sayıda kare seçer.

    Kareler klip klip dizili olduğu için eşit aralıkla almak, seçimi saatin kliplerine yayar ve
    neredeyse aynı olan komşu kareleri atlar. Çok kısa bir klibe hiç sıra gelmeyebilir.
    """
    hours = np.asarray(hours)
    chosen = []
    for hour in np.unique(hours):
        here = np.flatnonzero(hours == hour)
        steps = np.linspace(0, len(here) - 1, min(per_hour, len(here)))
        chosen.append(here[steps.round().astype(int)])
    return np.sort(np.concatenate(chosen))


def split_days(days: ArrayLike) -> np.ndarray:
    """Günleri sırayla A ve B grubuna dağıtır; böylece iki grup da her mevsimi görür."""
    _, order = np.unique(np.asarray(days), return_inverse=True)
    return np.where(order % 2 == 0, "A", "B")


def training_frames(
    labels: Labels, groups: np.ndarray, group: str
) -> tuple[np.ndarray, np.ndarray]:
    """Bir grubun eğitim ve doğrulama karelerini seçer; öteki gruptan hiç kare almaz.

    Karesi az olan saatlerin kareleri eğitimde yinelenir, model her saati eşit sayıda görür.
    """
    days = np.unique(labels.days[groups == group])
    held_out = np.isin(labels.days, days[4::10])  # grubun her onuncu günü doğrulamaya ayrılır
    train = np.flatnonzero((groups == group) & ~held_out)
    by_hour = [train[labels.hours[train] == hour] for hour in np.unique(labels.hours[train])]
    most = max(map(len, by_hour))
    # Yinelenenler listeye eşit aralıkla dağılır; hepsi aynı günden gelmez.
    equal = [frames[np.arange(most) * len(frames) // most] for frames in by_hour]
    return np.concatenate(equal), np.flatnonzero((groups == group) & held_out)


def calibration_frames(labels: Labels, train: np.ndarray, count: int) -> np.ndarray:
    """Küçültmenin ayarında bakılacak kareler: eğitim karelerinden, her saatten eşit sayıda.

    `train` içinde yinelenen kareler olabilir; seçilenler yinelenmez.
    """
    train = np.unique(train)
    hours = np.unique(labels.hours[train])
    shares = [count // len(hours) + (place < count % len(hours)) for place in range(len(hours))]
    chosen = []
    for hour, share in zip(hours, shares, strict=True):
        here = train[labels.hours[train] == hour]
        chosen.append(here[np.linspace(0, len(here) - 1, share).round().astype(int)])
    return np.concatenate(chosen)


def yolo_boxes(boxes: np.ndarray) -> np.ndarray:
    """Kutuları YOLO'nun okuduğu biçime çevirir: merkez, en ve boy, karenin boyutuna oranla."""
    corner, size = boxes[:, :2], boxes[:, 2:]
    return np.hstack([corner + size / 2, size]) / np.tile(FRAME_SIZE, 2)


def write_tables(folder: Path, labels: Labels, groups: np.ndarray) -> list[Path]:
    """Seçimi iki küçük tabloya yazar; sonraki adımlar 1 GB'lık etiketleri yeniden okumaz."""
    tables = {
        "frames.csv": (labels.names, labels.days, labels.hours, groups),
        "people.csv": (labels.person_frame, labels.person_id, *labels.boxes.T),
    }
    for name, columns in tables.items():
        with (folder / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS[name])
            writer.writerows(zip(*columns, strict=True))
    return [folder / name for name in tables]


def read_tables(folder: Path) -> tuple[Labels, np.ndarray]:
    """`write_tables` ile yazılan seçimi ve her karenin gün grubunu okur."""
    columns = []
    for name, header in COLUMNS.items():
        with (folder / name).open(encoding="utf-8", newline="") as file:
            first, *rows = csv.reader(file)
        if tuple(first) != header:
            raise ValueError(f"{name} eski biçimde. scripts/download.py ile yeniden yaz.")
        columns.append(np.array(rows).reshape(-1, len(header)).T)
    (names, days, hours, groups), (frame, person, *box) = columns
    boxes = np.array(box, float).T
    labels = Labels(names, days, hours.astype(int), frame.astype(int), person.astype(int), boxes)
    return labels, groups


def read_temperatures(
    folder: Path, names: np.ndarray, label_folder: Path | None = None
) -> np.ndarray:
    """Karelerin çekildiği andaki hava sıcaklığı, derece.

    İlk çağrıda etiketlerden küçük bir tabloya alınır; 1 GB'lık dosyalar bir daha okunmaz. Etiketler
    tablodan başka bir klasördeyse yeri `label_folder` ile verilir.
    """
    table = folder / "temperatures.csv"
    if not table.exists():
        measured = {}
        for file in LABEL_FILES:
            path = (label_folder or folder) / file
            images = json.loads(path.read_text(encoding="utf-8"))["images"]
            measured |= {image["file_name"]: image["meta"]["Temperature"] for image in images}
        lines = [f"{name},{float(measured[name])}" for name in names]
        table.write_text("\n".join(["name,celsius", *lines, ""]), encoding="utf-8", newline="\n")
    with table.open(encoding="utf-8", newline="") as file:
        rows = np.array(list(csv.reader(file))[1:]).reshape(-1, 2)
    if not np.array_equal(rows[:, 0], names):
        raise ValueError("temperatures.csv başka karelere ait. Dosyayı sil, yeniden yazılır.")
    celsius = rows[:, 1].astype(float)
    if np.isnan(celsius).any():  # eksik değer sessizce en sıcak parçaya düşerdi
        raise ValueError("Bazı karelerin hava sıcaklığı eksik.")
    return celsius


class RemoteFile(io.RawIOBase):
    """İnternetteki bir dosya. Ondan okundukça yalnız istenen baytlar iner."""

    def __init__(self, url: str) -> None:
        self.session = requests.Session()
        retry = Retry(total=6, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        self.session.mount("https://", HTTPAdapter(pool_maxsize=CONNECTIONS, max_retries=retry))
        first_byte = {"Range": "bytes=0-0"}
        with self.session.get(url, headers=first_byte, stream=True, timeout=60) as answer:
            answer.raise_for_status()
            self.url = answer.url  # yönlendirmenin vardığı adres; her istekte yeniden sorulmaz
            self.size = int(answer.headers["Content-Range"].rsplit("/", 1)[1])
        self.position = 0

    def bytes_at(self, start: int, length: int) -> bytes:
        asked = {"Range": f"bytes={start}-{start + length - 1}"}
        with self.session.get(self.url, headers=asked, stream=True, timeout=60) as answer:
            if answer.status_code != 206:  # sunucu aralığı tanımazsa dosyanın tamamı inmesin
                raise OSError(f"Sunucu istenen baytları vermedi, durum kodu {answer.status_code}.")
            return answer.content

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = start + offset
        return self.position

    def readinto(self, buffer: Any) -> int:
        length = max(0, min(len(buffer), self.size - self.position))
        if length:
            buffer[:length] = self.bytes_at(self.position, length)
        self.position += length
        return length


def fetch_frames(remote: RemoteFile, names: Iterable[str], folder: Path) -> None:
    """Seçilen kareleri zip'in içinden indirir. Yarıda kalırsa yeniden çağır; inenler atlanır."""
    missing = [name for name in names if not (folder / name).exists()]
    if not missing:
        return
    with zipfile.ZipFile(remote) as archive:
        members = [archive.getinfo(name) for name in missing]

    def save(member: zipfile.ZipInfo) -> None:
        target = folder / member.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")  # yarım kalan dosya tam sanılmasın
        part.write_bytes(_member_bytes(remote, member))
        part.replace(target)

    with ThreadPoolExecutor(CONNECTIONS) as pool:
        for done, _ in enumerate(pool.map(save, members), start=1):
            if done % 5000 == 0 or done == len(members):
                print(f"{done}/{len(members)} kare indi", flush=True)


def _member_bytes(remote: RemoteFile, member: zipfile.ZipInfo) -> bytes:
    """Zip'teki tek bir dosyayı indirir, açar ve bozulmadığını denetler."""
    # Dosyanın önünde 30 baytlık başlık, dosyanın adı ve kısa bir ek alan durur. Ek alanın boyu
    # dizinde yazmadığı için biraz fazla istenir, gerçek boy başlıktan okunur.
    before = 30 + len(member.filename) + 300
    block = remote.bytes_at(member.header_offset, before + member.compress_size)
    name_length, extra_length = struct.unpack_from("<HH", block, 26)
    start = 30 + name_length + extra_length
    content = zlib.decompress(block[start : start + member.compress_size], -zlib.MAX_WBITS)
    if zlib.crc32(content) != member.CRC:
        raise OSError(f"{member.filename} bozuk indi.")
    return content
