"""docs/sahne-adimlari.png resmini çizer: direk, halatlar ve yolun eğimi nereden geldi?

    uv run scripts/draw_scene.py

İnsanların nerede örtüldüğünü bütün kliplerde yeniden saydığı için bir dakika kadar sürer.
Sahne günlerin ortancasıdır, içinde insan yoktur. data/ ve runs/ altındaki yerel çıktılar gerekir.
"""

from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from calibrate_scene import look_behind
from compose import clips, people, saved_scene
from draw_map import DIM, GRAYS, MISSED, VIEW, median_scene, write
from draw_steps import sheet
from draw_summary import DARK, last_record
from matplotlib.axes import Axes

from korsaat.ltd import FRAME_SIZE
from korsaat.runs import ROOT

FEWEST = 25  # arkasından bundan az insan geçen piksel boyanmaz
LEAST = 0.15  # örtülen payı bundan az olan yer gürültüden ayrılmıyor
STANDING = ((118, 113), (235, 150), (299, 201), (345, 265))  # boyu gösterilen insanların ayağı


def main() -> None:
    plt.rcParams |= {"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9}
    ground, seen = saved_scene()
    labels, _, _ = people()
    scene = median_scene(labels, np.ones(len(labels.names), bool))
    with ProcessPoolExecutor() as pool:
        shown, passes = map(sum, zip(*pool.map(look_behind, clips(), chunksize=16), strict=True))
    hidden = np.where(passes >= FEWEST, 1 - shown / np.maximum(passes, 1), 0)

    figure, (plain, measured, obstacles, heights) = sheet(
        "Direk, halatlar ve yol nereden geldi?",
        (
            (
                "1. Sahne",
                "Günlerin ortancası. Direk, yol ve çevre\ngörüntünün kendisi, biz çizmedik.",
            ),
            (
                "2. İnsan nerede örtülüyor?",
                "Turuncu: arkadan geçenin görünmeyen\npayı. Halatlar kendiliğinden çıkıyor.",
            ),
            (
                "3. Direk ve dokuz halat",
                "Halatları kod aradı, dokuzunu seçtik.\nDireği elle okuyup ölçümle düzelttik.",
            ),
            (
                "4. Yolun eğimi",
                "Çubuk, orada duran insanın boyu, piksel.\nYürüyenlerin etiketlerinden bulduk.",
            ),
        ),
        "Haritanın hesabına girmez; konan insanı doğru boyda ve direğin arkasında tutmak için"
        " kullandık.\n2. resimde %15'ten az örtülen yerler boyanmadı. Veri: LTDv2, CC BY-NC 4.0."
        f" Kayıt: {last_record('sahne').parent.name}",
        columns=2,
        ratio=(VIEW[2] - VIEW[3]) / (VIEW[1] - VIEW[0]),
    )
    for axes, light in ((plain, 1), (measured, DIM), (obstacles, DIM), (heights, DIM)):
        grays = plt.get_cmap("gray", GRAYS)
        axes.imshow(light * scene, cmap=grays, vmin=0, vmax=1, extent=(0, *FRAME_SIZE, 0))
        axes.set(xlim=VIEW[:2], ylim=VIEW[2:], aspect="auto")
    paint(measured, (hidden - LEAST) / (1 - LEAST))
    paint(obstacles, 1 - seen)
    for x, y in STANDING:
        height = float(ground.height_at(x, y))
        heights.plot((x, x), (y, y - height), color="white", linewidth=2.2, solid_capstyle="butt")
        heights.plot(x, y, "o", color="white", markersize=4)
        write(heights, x, y - height - 8, f"{height:.0f}", size=9, weight="bold")
    figure.savefig(ROOT / "docs/sahne-adimlari.png", dpi=200, facecolor=DARK.surface)


def paint(axes: Axes, share: np.ndarray) -> None:
    """Payı büyük olan pikseli daha koyu turuncu yapar."""
    color = np.empty((*share.shape, 4))
    color[..., :3], color[..., 3] = plt.matplotlib.colors.to_rgb(MISSED), np.clip(share, 0, 1)
    axes.imshow(color, extent=(0, *FRAME_SIZE, 0), interpolation="nearest", aspect="auto")


if __name__ == "__main__":
    main()
