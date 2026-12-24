import json
import zipfile

import numpy as np
import pytest

from korsaat.ltd import (
    Labels,
    RemoteFile,
    calibration_frames,
    choose_frames,
    fetch_frames,
    read_labels,
    read_tables,
    read_temperatures,
    split_days,
    training_frames,
    write_tables,
    yolo_boxes,
)


class LocalFile(RemoteFile):
    """Sunucu yerine diskteki dosyadan okur ve kaç bayt istendiğini sayar."""

    def __init__(self, path):
        self.path, self.size = path, path.stat().st_size
        self.position = self.served = 0

    def bytes_at(self, start, length):
        self.served += length
        with self.path.open("rb") as file:
            file.seek(start)
            return file.read(length)


def frame_name(second, day="20200514", clip="clip_22_2307"):
    return f"frames/{day}/{clip}/image_{second:04d}.jpg"


def write_labels(path, names, labels):
    images = [{"id": number, "file_name": name} for number, name in enumerate(names)]
    notes = [
        {"image_id": i, "category_id": kind, "bbox": box, "uid": 700 + n}
        for n, (i, kind, box) in enumerate(labels)
    ]
    path.write_text(json.dumps({"images": images, "annotations": notes}), encoding="utf-8")


def test_only_real_people_are_read(tmp_path):
    person, vehicle, flat = [10, 20, 8, 20], [50, 60, 40, 30], [10, 20, 0, 20]
    write_labels(tmp_path / "a.json", [frame_name(7)], [(0, 1, person), (0, 4, vehicle)])
    write_labels(tmp_path / "b.json", [frame_name(3, clip="clip_4_0152")], [(0, 1, flat)])
    labels = read_labels([tmp_path / "a.json", tmp_path / "b.json"])
    assert labels.days.tolist() == ["20200514", "20200514"]
    assert labels.hours.tolist() == [23, 1]
    assert labels.person_frame.tolist() == [0]
    assert labels.boxes.tolist() == [person]


def test_a_name_outside_the_data_folder_is_refused(tmp_path):
    write_labels(tmp_path / "a.json", ["frames/../../notes.txt"], [])
    with pytest.raises(ValueError, match="Beklenmeyen"):
        read_labels([tmp_path / "a.json"])


def test_people_stay_with_their_frame(tmp_path):
    boxes = [[second, 0, 8, 20] for second in range(5)]
    labels = [(second, 1, box) for second, box in enumerate(boxes)]
    write_labels(tmp_path / "a.json", [frame_name(second) for second in range(5)], labels)
    kept = read_labels([tmp_path / "a.json"]).only(np.array([1, 4]))
    assert kept.names.tolist() == [frame_name(1), frame_name(4)]
    assert kept.person_frame.tolist() == [0, 1]
    assert kept.person_id.tolist() == [701, 704]
    assert kept.boxes.tolist() == [boxes[1], boxes[4]]


def test_tables_give_back_what_was_written(tmp_path):
    names = [frame_name(1), frame_name(1, day="20200515"), frame_name(2, day="20200515")]
    write_labels(tmp_path / "a.json", names, [(0, 1, [10, 20, 8, 20]), (2, 1, [30, 40, 6, 9.5])])
    labels = read_labels([tmp_path / "a.json"])
    write_tables(tmp_path, labels, split_days(labels.days))
    again, groups = read_tables(tmp_path)
    assert groups.tolist() == ["A", "B", "B"]
    for before, after in zip(labels, again, strict=True):
        assert after.tolist() == before.tolist()


def test_old_tables_are_refused(tmp_path):
    (tmp_path / "frames.csv").write_text("name,day,hour,group\n", encoding="utf-8")
    (tmp_path / "people.csv").write_text("frame,x,y,width,height\n", encoding="utf-8")
    with pytest.raises(ValueError, match="eski biçimde"):
        read_tables(tmp_path)


def test_each_frame_gets_its_own_temperature(tmp_path):
    names = [frame_name(second) for second in range(4)]
    weather = {names[2]: 21, names[0]: -3.5, names[3]: 8.0, names[1]: 14.2}
    for file, own in (("Train.json", names[:3]), ("Valid.json", names[3:])):
        images = [
            {"file_name": n, "meta": {"Temperature": t}} for n, t in weather.items() if n in own
        ]
        (tmp_path / file).write_text(json.dumps({"images": images}), encoding="utf-8")
    chosen = np.array([names[0], names[2], names[3]])
    assert read_temperatures(tmp_path, chosen).tolist() == [-3.5, 21, 8]

    (tmp_path / "part").mkdir()  # tablo başka klasöre de yazılabilir
    assert read_temperatures(tmp_path / "part", chosen[:2], tmp_path).tolist() == [-3.5, 21]

    for file in ("Train.json", "Valid.json"):
        (tmp_path / file).unlink()
    assert read_temperatures(tmp_path, chosen).tolist() == [-3.5, 21, 8]  # tablodan okunur
    with pytest.raises(ValueError, match="başka karelere"):
        read_temperatures(tmp_path, np.array(names[:3]))


def test_a_frame_without_a_temperature_is_refused(tmp_path):
    names = np.array([frame_name(1), frame_name(2)])
    lines = ["name,celsius", f"{names[0]},4.0", f"{names[1]},nan", ""]
    (tmp_path / "temperatures.csv").write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError, match="eksik"):
        read_temperatures(tmp_path, names)


def test_calibration_sees_every_hour_and_only_training_frames():
    hours = np.repeat(np.arange(24), 50)
    labels = Labels(hours, hours, hours, *np.empty((3, 0)))
    train = np.flatnonzero(np.arange(len(hours)) % 3 > 0)
    chosen = calibration_frames(labels, np.concatenate([train, train]), 100)
    assert len(np.unique(chosen)) == 100
    assert np.isin(chosen, train).all()
    assert set(np.bincount(hours[chosen])) == {4, 5}
    # Kareler saatin bütün günlerine yayılır; ilk ve son kare de içindedir.
    assert np.isin([train[hours[train] == 7].min(), train[hours[train] == 7].max()], chosen).all()


def test_quiet_and_busy_hours_get_the_same_share():
    clip = np.repeat(np.arange(30), 120)  # 30 klip, her biri 120 kare
    hours = np.where(clip < 5, 4, 15)  # 5 klip gece, 25 klip öğleden sonra
    chosen = choose_frames(hours, per_hour=100)
    assert np.bincount(hours[chosen])[[4, 15]].tolist() == [100, 100]
    assert set(clip[chosen]) == set(range(30))
    assert np.diff(chosen[hours[chosen] == 4]).min() > 1  # art arda iki saniye alınmaz


def test_neighbouring_days_go_to_different_groups():
    days = ["20200516", "20200514", "20200515", "20200514", "20210101"]
    assert split_days(days).tolist() == ["A", "A", "B", "A", "B"]


def test_a_model_sees_every_hour_equally_and_never_the_other_group():
    days = np.repeat([f"202005{day:02d}" for day in range(1, 41)], 5)
    hours = np.tile([4, 4, 15, 15, 15], 40)  # gece günde iki, öğleden sonra üç kare
    labels = Labels(days, days, hours, *np.empty((3, 0)))
    groups = split_days(days)
    for group in "AB":
        train, validation = training_frames(labels, groups, group)
        assert set(groups[train]) == set(groups[validation]) == {group}
        assert not set(days[train]) & set(days[validation])
        assert len(set(days[train])) == 18
        assert len(set(days[validation])) == 2
        assert len(validation) == len(set(validation)) == 2 * 5  # doğrulamada kare yinelenmez
        assert np.bincount(hours[train])[[4, 15]].tolist() == [18 * 3, 18 * 3]
        repeated = np.flatnonzero(np.bincount(train) > 1)
        assert set(days[repeated]) == set(days[train])  # yinelenenler bütün günlere yayılır


def test_boxes_are_given_in_the_form_yolo_reads():
    whole_frame, small = [0, 0, 384, 288], [96, 72, 192, 72]
    boxes = yolo_boxes(np.array([whole_frame, small], float))
    assert boxes.tolist() == [[0.5, 0.5, 1, 1], [0.5, 0.375, 0.5, 0.25]]


@pytest.fixture
def archive(tmp_path):
    """İçinde 50 kare olan bir zip ve karelerin asıl içeriği."""
    rng = np.random.default_rng(0)
    pictures = {frame_name(second): rng.bytes(20_000) for second in range(50)}
    path = tmp_path / "frames.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target:
        for name, picture in pictures.items():
            target.writestr(name, picture)
    return path, pictures


def test_only_the_chosen_frames_are_downloaded(archive, tmp_path):
    path, pictures = archive
    chosen = [frame_name(second) for second in range(0, 50, 10)]
    remote = LocalFile(path)
    fetch_frames(remote, chosen, tmp_path)
    saved = {
        file.relative_to(tmp_path).as_posix(): file.read_bytes() for file in tmp_path.rglob("*.jpg")
    }
    assert saved == {name: pictures[name] for name in chosen}
    assert remote.served < remote.size / 5

    served = remote.served
    fetch_frames(remote, chosen, tmp_path)
    assert remote.served == served  # inenler ikinci kez istenmez


def test_damaged_frame_is_refused(archive, tmp_path):
    path, _ = archive
    content = bytearray(path.read_bytes())
    content[10_000] ^= 1  # ilk karenin ortasında tek bir bit değişsin
    path.write_bytes(content)
    with pytest.raises(OSError, match="bozuk"):
        fetch_frames(LocalFile(path), [frame_name(0)], tmp_path)
    assert not list(tmp_path.rglob("*.jpg"))
