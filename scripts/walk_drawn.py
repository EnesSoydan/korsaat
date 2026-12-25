"""Tanıtım videosu için çizilmiş bir insanı boş sahnede yürütür; kutuyu C++ uygulaması çizer.

    $env:TENSORRT_DIR = "...\\TensorRT-11.5.0.63"
    $env:CUDA_DIR = "...\\CUDA\\v12.9"
    uv run scripts/walk_drawn.py

Bir gösterim, ölçüm değil: tek çizim, tek yol. Arkadaki sahne soğuk günlerin ortancasıdır, içinde
insan yoktur. Çizim zeminden, o günlerdeki gerçek insanların ortancası kadar ayrılır. Sahneye
kameranınki kadar gürültü eklenir; her karede aynı kalır ki video küçük olsun. Önce
scripts/measure_shrunk.py çalışmış, cpp/ derlenmiş olmalı.
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from compose import clips, open_clip, people, saved_scene
from draw_map import median_frame
from draw_steps import PARTS, drawn_person
from draw_summary import last_record, metrics
from explain_twice import frame_gaps, gaps_in
from measure import DATA
from measure_device import APP, look

from korsaat.ltd import read_temperatures
from korsaat.recall import MIN_IOU, enters_gate, iou
from korsaat.runs import Run
from korsaat.scene import Ground
from korsaat.scene_map import WARM

RATE, SECONDS = 30, 15  # saniyede kare, yürüyüşün süresi
WAY = (  # ayağın geçtiği noktalar, piksel; gerçek insanların en çok yürüdüğü kuşak
    *((372, 252), (332, 208), (282, 174), (232, 153), (190, 140)),
    *((150, 124), (128, 111), (119, 100), (112, 91), (100, 86)),
)
STEP = 17  # bir adımın sürdüğü kare
SWING, LIFT, REACH = 0.15, 0.05, 0.14  # ayağın öne ve yukarı, elin öne oynaması; insanın boyu 1
NOISE_CLIPS = 40  # kameranın gürültüsü bu kadar klipten ölçülür
GAP_PEOPLE = 6000  # insanın zeminden farkı bu kadar etiketten ölçülür
EDGE = 8  # çizimin sınırı: zeminden bu kadar gri seviye ayrılan pikseller


def main() -> None:
    params = {"rate": RATE, "seconds": SECONDS, "way": WAY, "step": STEP}
    with Run("yuruyen-cizim", params=params, seed=0) as run:
        for table in ("frames.csv", "people.csv", "temperatures.csv"):
            run.add_input(DATA / table)
        labels, _, _ = people()
        cold = read_temperatures(DATA, labels.names) < WARM
        ground, seen = saved_scene(run)
        shrunk = last_record("kucuk-model")
        engine = last_record("kucultme").parent / "a/model-16.engine"
        for path in (APP, engine, shrunk):
            run.add_input(path)
        limit = metrics(shrunk)["fp16_score_a"]
        noise, gap = camera_noise(), usual_gap(cold)
        scene = median_frame(labels, cold)

        feet = walk(ground, RATE * SECONDS)
        heights = ground.height_at(*feet.T)
        grain = np.random.default_rng(0).normal(0, noise, scene.shape)
        folder = run.folder / "frames"
        folder.mkdir()
        names, bodies = [], []
        for number, (foot, height) in enumerate(zip(feet, heights, strict=True)):
            heat = drawn_person(tuple(foot), height, walking(np.pi * number / STEP))
            left, top, right, bottom = body = outline(heat)
            heat *= gap / gaps_in(heat, np.array([[left, top, right - left, bottom - top]]))[0]
            frame = scene + heat * seen + grain
            names.append(str(folder / f"{number:04d}.png"))
            cv2.imwrite(names[-1], np.clip(np.rint(frame), 0, 255).astype(np.uint8))
            bodies.append(body)
        bodies = np.array(bodies)

        looked, _ = look(engine, names, run.folder / "app")
        scores = np.array([best(body, one) for body, one in zip(bodies, looked, strict=True)])
        found = scores >= limit
        drawn = np.concatenate(looked)
        frame = np.repeat(np.arange(len(names)), [len(one) for one in looked])
        kept = drawn[:, 4] >= limit
        np.savez_compressed(
            run.folder / "walk.npz",
            **{"scene": scene, "feet": feet, "heights": heights, "bodies": bodies},
            **{"scores": scores, "found": found, "box_frame": frame[kept], "boxes": drawn[kept]},
        )
        last = np.flatnonzero(found)[-1]
        run.log(frames=len(names), limit=limit, noise=noise, usual_gap=gap, found=found.sum())
        run.log(near_height=heights[0], near_score=np.median(scores[:RATE]))
        run.log(lost_on_the_way=(~found[:last]).sum(), last_found=last)
        run.log(last_found_height=heights[last], far_height=heights[-1])
        run.log(stray_boxes=kept.sum() - found.sum())
        report(run.record["metrics"])


def camera_noise() -> float:
    """Boş zeminin kareden kareye oynaması, gri seviye; kliplerin ortancası."""
    every = clips()
    chosen = np.random.default_rng(0).choice(len(every), NOISE_CLIPS, replace=False)
    return float(np.median([np.median(open_clip(every[clip]).noise) for clip in chosen]))


def usual_gap(wanted: np.ndarray) -> float:
    """Seçilen karelerdeki gerçek insanların çevresinden kaç gri seviye ayrıldığı; ortanca."""
    labels, _, _ = people()
    counts = enters_gate(labels.person_frame, labels.boxes) & wanted[labels.person_frame]
    chosen = np.random.default_rng(0).choice(np.flatnonzero(counts), GAP_PEOPLE, replace=False)
    chosen.sort()
    frame = labels.person_frame[chosen]
    cuts = np.flatnonzero(np.diff(frame)) + 1
    paths = [DATA / labels.names[one] for one in frame[np.concatenate([[0], cuts])]]
    with ThreadPoolExecutor(12) as pool:
        gaps = pool.map(frame_gaps, paths, np.split(labels.boxes[chosen], cuts))
        return float(np.median(np.concatenate(list(gaps))))


def walk(ground: Ground, frames: int) -> np.ndarray:
    """Her karede ayağın yeri. Uzaklaştıkça ekranda aldığı yol, boyu kadar küçülür."""
    way = np.array(WAY, float)
    fine = np.linspace(0, len(way) - 1, 4000)
    points = np.stack([np.interp(fine, np.arange(len(way)), side) for side in way.T], axis=1)
    steps = np.hypot(*np.diff(points, axis=0).T) / ground.height_at(*points[1:].T)
    done = np.concatenate([[0], np.cumsum(steps)])
    now = np.linspace(0, done[-1], frames)
    return np.stack([np.interp(now, done, side) for side in points.T], axis=1)


def walking(phase: float) -> Sequence[tuple]:
    """Çizilmiş insan, adımın bu anında. 0 ile π arası bir adımdır; kollar bacakların tersine."""
    (left, right), arms, (body, head) = PARTS[:2], (PARTS[2], PARTS[4]), (PARTS[3], PARTS[5])
    moved = []
    for side, ((hip, knee, foot), thickness, warmth) in ((1, left), (-1, right)):
        ahead, up = -side * np.cos(phase), LIFT * max(-side * np.sin(phase), 0)
        bent = (0.45 * SWING * ahead + up, knee[1] - up / 2)
        moved.append(((hip, bent, (SWING * ahead, foot[1] - up)), thickness, warmth))
    for side, ((shoulder, elbow, hand), thickness, warmth) in zip((1, -1), arms, strict=True):
        ahead = side * np.cos(phase)
        joints = ((0, shoulder[1]), (0.5 * REACH * ahead, elbow[1]), (REACH * ahead, hand[1]))
        moved.append((joints, thickness, warmth))
    return *moved, body, head


def outline(heat: np.ndarray) -> list[float]:
    """Çizimi saran kutu: x1, y1, x2, y2. Önünü bir şey kapatsa da bütün insan sayılır."""
    rows, columns = np.nonzero(np.abs(heat) > min(EDGE, heat.max() / 3))
    return [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]


def best(body: np.ndarray, boxes: np.ndarray) -> float:
    """Çizimle yeterince örtüşen kutuların en güvenlisi; yoksa 0."""
    fits = iou(body[None].astype(float), boxes[:, :4])[0] >= MIN_IOU
    return boxes[fits, 4].max(initial=0)


def report(numbers: dict[str, float]) -> None:
    print(
        f"{numbers['frames']:.0f} karenin {numbers['found']:.0f} tanesinde bulundu; yakında güven"
        f" {numbers['near_score']:.2f}, zeminden farkı {numbers['usual_gap']:.0f} gri seviye"
    )
    print(
        f"en son {numbers['last_found_height']:.1f} pikselken bulundu; ondan önce"
        f" {numbers['lost_on_the_way']:.0f} karede kayboldu, boşa {numbers['stray_boxes']:.0f} kutu"
    )


if __name__ == "__main__":
    main()
