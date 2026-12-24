"""Sahnenin ayarını hazırlık günlerinden ölçer: zeminin eğimi, direk ve halatların ne kadar örttüğü.

    uv run scripts/calibrate_scene.py

Modeli çalıştırmaz. Yerleştirme betikleri sonucu bu kaydın klasöründen okur.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from compose import DATA, boxes_in, clips, open_clip, people

from korsaat.placement import EDGE, FULL_SHARE, cuttable, preparation
from korsaat.recall import MIN_HEIGHT, enters_gate
from korsaat.runs import Run
from korsaat.scene import SHAPE, Cable, fit_ground, region, seen_beside, seen_map

# Direk ve halatlar kameranın hemen önünde. Yerleri, insan arkalarından geçerken değişmeyen
# piksellere en iyi oturan doğrularla bulundu: satır, sütun, satır, sütun.
CABLES = (
    Cable(102, 220.5, 283, 250.5),
    Cable(102, 241.5, 283, 265.5),
    Cable(102, 246.5, 283, 285.0),
    Cable(102, 250.0, 283, 275.0),
    Cable(102, 256.5, 283, 299.5),
    Cable(78, 108.0, 160, 95.5),
    Cable(78, 103.5, 160, 89.5),
    Cable(78, 99.0, 160, 85.0),
    Cable(95, 192.0, 205, 197.0),
)
POLE = ((10, 171, 185.5), (110, 174.6, 189), (190, 176.8, 192.1), (266, 180.5, 195.2))
FAINT = 6  # gri seviye; zeminden bundan az ayrılan insan engelin örtüp örtmediğini göstermez


def main() -> None:
    params = {"cables": [list(cable) for cable in CABLES], "pole": POLE, "faint": FAINT}
    with Run("sahne", params=params, seed=0) as run:
        for name in ("frames.csv", "people.csv"):
            run.add_input(DATA / name)
        labels, _, _ = people()
        prepare = preparation(labels.days)
        ground = fit_ground(standing_people(prepare))
        chosen = [frames for frames in clips() if prepare[frames[0]]]
        with ProcessPoolExecutor() as pool:
            shown, passes = map(sum, zip(*pool.map(look_behind, chosen, chunksize=4), strict=True))
        measured = [(cable, *seen_beside(cable, shown, passes)) for cable in CABLES]
        seen = seen_map(POLE, measured)
        np.savez_compressed(run.folder / "scene.npz", ground=np.array(ground), seen=seen)

        run.log(preparation_days=len(np.unique(labels.days[prepare])), clips=len(chosen))
        run.log(**{f"ground_{name}": value for name, value in ground._asdict().items()})
        for number, (_, _, shares) in enumerate(measured, start=1):
            run.log(**{f"cable_{number}_seen": shares.min()})
        good = [cuttable(boxes_in(frame), ground, seen) for frame in range(len(labels.names))]
        run.log(cuttable_people=sum(map(sum, good)), cuttable_frames=sum(map(any, good)))
        print(f"Zemin: boy = {ground.base:.2f} + {ground.down:.4f} y + {ground.right:.4f} x")
        print("Halatların ortasında görünen pay:", *(f"{one[2].min():.2f}" for one in measured))
        print(f"Kesilebilecek insan: {sum(map(sum, good))}")


def standing_people(chosen: np.ndarray) -> np.ndarray:
    """Ayağı kadrajın içinde olan insanların kutuları."""
    labels, _, _ = people()
    boxes = labels.boxes
    whole = (boxes[:, 0] > EDGE) & (boxes[:, 0] + boxes[:, 2] < SHAPE[1] - EDGE)
    whole &= boxes[:, 1] + boxes[:, 3] < SHAPE[0] - EDGE
    return boxes[whole & enters_gate(labels.person_frame, boxes) & chosen[labels.person_frame]]


def look_behind(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bir klipte her pikselin arkasından kaç insanın geçtiği ve bunların görünme payları."""
    shown, passes = np.zeros(SHAPE), np.zeros(SHAPE)
    clip = open_clip(frames)
    for frame, image in zip(frames, clip.images, strict=True):
        for x, y, width, height in boxes_in(frame):
            if height < MIN_HEIGHT:
                continue
            trunk = region((x + width / 4, y + height / 10, width / 2, FULL_SHARE * height))
            difference = (image - clip.scene)[trunk]
            usual = np.median(difference)
            if abs(usual) >= FAINT:
                shown[trunk] += np.clip(difference / usual, -3, 3)
                passes[trunk] += 1
    return shown, passes


if __name__ == "__main__":
    main()
