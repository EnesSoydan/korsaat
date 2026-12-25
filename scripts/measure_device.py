"""C++ uygulaması Python'daki ölçümle aynı kararları veriyor mu, kamera hızına yetişiyor mu?

    $env:TENSORRT_DIR = "...\\TensorRT-11.5.0.63"
    $env:CUDA_DIR = "...\\CUDA\\v12.9"
    uv run scripts/measure_device.py

Önce scripts/measure_shrunk.py çalışmış ve cpp/ derlenmiş olmalı. Kurallar docs/tasarim.md
dosyasında.
"""

import json
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from draw_summary import last_record
from gate_power import gate_thresholds
from guesses import RARE, read_guesses
from measure import DATA, LOWEST_SCORE, trained_models
from measure_shrunk import VERSIONS, model_limit
from ultralytics import YOLO

from korsaat.ltd import Labels, read_tables
from korsaat.recall import frame_scores
from korsaat.runs import ROOT, Run

APP = ROOT / "cpp/build/Release/korsaat.exe"
STEPS = ("read", "prepare", "model", "boxes", "total")  # uygulamanın ölçtüğü süreler
ROUNDS = 5  # sürümler sırayla çalıştırılır; bilgisayarın ısınması tek bir sürüme yazılmasın
ROUND_FRAMES = 500
WARM_UP = 50  # Python'da ölçülmeyen ilk kareler; uygulama da önce 50 boş kareyle ısınır
CAMERA_RATE = 30  # saniyede kare
CAMERA_FRAMES = 2000


def main() -> None:
    params = {"rounds": ROUNDS, "round_frames": ROUND_FRAMES}
    params |= {"camera_rate": CAMERA_RATE, "camera_frames": CAMERA_FRAMES}
    with Run("cihaz", gate="cihaz", params=params, seed=0) as run:
        shrunk, looked = last_record("kucuk-model"), last_record("kucuk-bakis")
        engines = last_record("kucultme").parent
        for name in ("frames.csv", "people.csv"):
            run.add_input(DATA / name)
        original = trained_models(run.record["inputs"])["A"]
        for path in (APP, shrunk, looked, original):
            run.add_input(path)
        labels, groups = read_tables(DATA)
        rare, rare_groups = read_tables(RARE)
        # Hız, A modelinin gördüğü ilk karelerde ölçülür.
        names = [str(DATA / name) for name in labels.names[groups == "B"]]

        run.log(**speeds(engines, original, names[:ROUND_FRAMES], run.folder))
        chosen = choose(shrunk, run.record["metrics"])
        run.log(chosen_bits=VERSIONS[chosen])
        for group in "ab":
            run.add_input(engines / group / f"model-{VERSIONS[chosen]}.engine")

        numbers = json.loads(shrunk.read_text(encoding="utf-8"))["metrics"]
        limits = {group: numbers[f"{chosen}_score_{group.lower()}"] for group in "AB"}
        sets = {"first": (labels, groups), "rare": (rare, rare_groups)}
        with card_clock(run.folder / "full-speed.mhz") as clock:
            times = same_decisions(run, engines, looked.parent, chosen, sets, limits)
        run.log(full_speed_p95_ms=np.quantile(times[:, -1], 0.95))
        run.log(full_speed_clock_mhz=np.median(np.loadtxt(clock)))

        engine = engines / "a" / f"model-{VERSIONS[chosen]}.engine"
        with card_clock(run.folder / "camera.mhz") as clock:
            _, times = look(engine, names[:CAMERA_FRAMES], run.folder / "camera", CAMERA_RATE)
        run.log(camera_clock_mhz=np.median(np.loadtxt(clock)))
        run.log(**{f"camera_{step}_ms": np.median(times[:, i]) for i, step in enumerate(STEPS)})
        run.log(camera_p95_ms=np.quantile(times[:, -1], 0.95), camera_max_ms=times[:, -1].max())
        found = run.record["metrics"]
        run.log(p95_ms=max(found["full_speed_p95_ms"], found["camera_p95_ms"]))
        report(chosen, run.record["metrics"])


@contextmanager
def card_clock(output: Path) -> Iterator[Path]:
    """Ekran kartının saatini saniyede bir yazar. Kart az işte yavaşlar, süreler buna bağlıdır."""
    query = ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits", "-l", "1"]
    with output.open("w") as file, subprocess.Popen(query, stdout=file) as watch:
        try:
            yield output
        finally:
            watch.terminate()


def speeds(engines: Path, original: Path, names: list[str], folder: Path) -> dict[str, float]:
    """Sürümlerin hızı: aynı kareler, art arda. Her turda her sürüm bir kez çalışır.

    Asıl modelin Python'daki hızı yalnız kıyas için, karara girmez.
    """
    times = {version: [] for version in VERSIONS}
    in_python = []
    for turn in range(ROUNDS):
        in_python += python_times(original, names, folder / "speed-python.txt")
        for version, bits in VERSIONS.items():
            engine = engines / "a" / f"model-{bits}.engine"
            times[version].append(look(engine, names, folder / f"speed-{version}-{turn}")[1])
    numbers = {"python_total_ms": np.median(in_python)}
    model = STEPS.index("model")
    for version, turns in times.items():
        together = np.concatenate(turns)
        numbers[f"{version}_model_ms"] = np.median(together[:, model])
        numbers[f"{version}_total_ms"] = np.median(together[:, -1])
    pairs = zip(times["int8"], times["fp16"], strict=True)
    numbers["int8_faster_rounds"] = sum(
        np.median(small[:, model]) < np.median(half[:, model]) for small, half in pairs
    )
    return numbers


def python_times(weights: Path, names: list[str], listing: Path) -> list[float]:
    """Asıl modelin Python'da kare başına süresi: okuma, model ve kutular.

    Kareler dosyadan okunan bir listeyle verilir; Ultralytics Python listesini tek seferde işler.
    """
    listing.write_text("\n".join(names), encoding="utf-8")
    results = YOLO(weights).predict(
        str(listing), stream=True, batch=1, conf=LOWEST_SCORE, verbose=False, device=0
    )
    ends = []
    for result in results:
        result.boxes.data.cpu()
        ends.append(1000 * time.perf_counter())
    return np.diff(ends)[WARM_UP:].tolist()


def choose(shrunk: Path, speed: dict[str, float]) -> str:
    """Cihaza konacak sürüm: INT8 kapıyı geçtiyse ve her turda daha hızlıysa o, yoksa FP16."""
    numbers = json.loads(shrunk.read_text(encoding="utf-8"))["metrics"]
    limits = gate_thresholds("kucuk-model")
    passed = (
        numbers["int8_loss_low"] >= limits["int8_loss_low"]
        and numbers["int8_lost_cells"] <= limits["int8_lost_cells"]
    )
    return "int8" if passed and speed["int8_faster_rounds"] == ROUNDS else "fp16"


def look(
    engine: Path, names: list[str], output: Path, rate: int = 0
) -> tuple[list[np.ndarray], np.ndarray]:
    """Uygulamayı çalıştırır; kare kare kutuları ve adımların süresini verir."""
    listing, boxes, times = (output.with_name(output.name + end) for end in (".txt", ".csv", ".ms"))
    listing.write_text("\n".join(names), encoding="utf-8")
    libraries = f"{os.environ['TENSORRT_DIR']}/bin;{os.environ['CUDA_DIR']}/bin"
    command = [str(part) for part in (APP, engine, listing, boxes, times, rate)]
    subprocess.run(
        command, check=True, env=os.environ | {"PATH": f"{libraries};{os.environ['PATH']}"}
    )
    table = np.loadtxt(boxes, delimiter=",", skiprows=1, ndmin=2)
    starts = np.searchsorted(table[:, 0], np.arange(1, len(names)))
    return np.split(table[:, 1:], starts), np.loadtxt(times, delimiter=",", skiprows=1)


def same_decisions(
    run: Run,
    engines: Path,
    looked: Path,
    version: str,
    sets: dict[str, tuple[Labels, np.ndarray]],
    limits: dict[str, float],
) -> np.ndarray:
    """Uygulama ile Python, haritanın bütün karelerinde aynı insanları mı buluyor?"""
    bits = VERSIONS[version]
    saved = looked / f"guesses-{bits}.npz"
    run.add_input(saved)
    same, people, alarms, all_times = 0, 0, np.zeros(2), []
    for name, (labels, groups) in sets.items():
        guesses: list[np.ndarray] = [np.empty((0, 5))] * len(groups)
        for group, other in ("AB", "BA"):
            frames = np.flatnonzero(groups == other)
            paths = [str(DATA / labels.names[frame]) for frame in frames]
            engine = engines / group.lower() / f"model-{bits}.engine"
            seen, times = look(engine, paths, run.folder / f"{name}-{other}")
            all_times.append(times)
            for frame, boxes in zip(frames, seen, strict=True):
                guesses[frame] = boxes
        python = read_guesses(saved, name, np.arange(len(groups)))
        limit = model_limit(groups[labels.person_frame], limits)
        by_app, by_python = (
            frame_scores(labels.person_frame, labels.boxes, one) for one in (guesses, python)
        )
        same += ((by_app.person >= limit) == (by_python.person >= limit)).sum()
        people += len(limit)
        alarms += [
            (one.alarm >= model_limit(groups[one.alarm_frame], limits)).sum()
            for one in (by_app, by_python)
        ]
    run.log(cpp_same_share=same / people, people=people)
    run.log(cpp_alarms=alarms[0], python_alarms=alarms[1])
    return np.concatenate(all_times)


def report(chosen: str, numbers: dict[str, float]) -> None:
    print(f"asıl model, Python'da: toplam {numbers['python_total_ms']:.2f} ms")
    for version in VERSIONS:
        print(
            f"{version}: model {numbers[f'{version}_model_ms']:.2f} ms,"
            f" toplam {numbers[f'{version}_total_ms']:.2f} ms"
        )
    print(f"INT8 {numbers['int8_faster_rounds']:.0f}/{ROUNDS} turda daha hızlı, seçilen: {chosen}")
    print(f"aynı karar %{100 * numbers['cpp_same_share']:.2f}, {numbers['people']:.0f} insan")
    print(f"100 karenin 95'i {numbers['p95_ms']:.1f} ms'den kısa", end="; ")
    print(f"kartın saati art arda {numbers['full_speed_clock_mhz']:.0f} MHz", end=", ")
    print(f"kamera hızında {numbers['camera_clock_mhz']:.0f} MHz")


if __name__ == "__main__":
    main()
