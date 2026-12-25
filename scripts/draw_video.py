"""Tanıtım videosunu çizer: iki dilde tam video, README'ler için birer kısa hareketli parça.

    uv run scripts/draw_video.py

Önce scripts/walk_drawn.py çalışmış olmalı, bir de ffmpeg gerekir. Yürüyen kişi çizimdir, kutusu
C++ uygulamasının kararı. Kayıttaki gerçek insanlar yalnız nokta olarak görünür; arkadaki sahne
günlerin ortancasıdır, içinde insan yoktur. Sayılar run.json kayıtlarından okunur.
"""

import shutil
import subprocess
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from draw_map import BETTER, DIM, MISSED, VIEW, WEATHERS, median_scene, new_cells
from draw_steps import Measured, measured_people
from draw_summary import DARK, last_record, metrics
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties, findfont
from measure import DATA
from PIL import Image, ImageDraw, ImageFont

from korsaat.ltd import read_tables, read_temperatures
from korsaat.runs import ROOT
from korsaat.scene_map import CELL, COLUMNS, ROWS, WARM

RATE = 30  # saniyede kare
SIDE, SCENE = 1080, 744  # videonun kenarı ve üstteki sahnenin boyu, piksel; altı yazının yeri
EDGE = 48  # yazının kenardan uzaklığı
FADE = 12  # sahneler ve yazılar bu kadar karede birbirine karışır
ASK, DAYS, REST, MAP, RESULT = 135, 250, 50, 165, 285  # sahnelerin süresi, kare
LOST = 75  # çizim gözden kaybolduktan sonra son kare bu kadar durur
STILL = 6  # değişen sayılar okunsun diye bu kadar karede bir yenilenir
DOTS = 9000  # çizilen nokta sayısı; kayıttaki etiketlerin rastgele bir bölümü
CLOSE, INSET = 24, (560, 296, 384)  # yakından gösterilen parça ve videodaki yeri: sol, üst, kenar
CLOSE_FROM = 17  # insan bu kadar pikselden kısayken yakından da gösterilir
SHORT = (640, 64, 12)  # README'deki parçanın eni, yazısının boyu ve saniyedeki karesi
AROUND = np.array(((-1, -1), (1, 1)))  # kesikli çerçeve çizimin bir piksel dışından geçer
WHITE = (255, 255, 255)
Color = tuple[int, int, int]


def rgb(name: str) -> Color:
    return tuple(round(255 * part) for part in to_rgb(name))


BLUE, ORANGE, TEXT, SOFT, BACK = map(rgb, (BETTER, MISSED, DARK.text, "#a9b1ba", DARK.surface))


class Words(NamedTuple):
    """Bir dildeki bütün yazılar. Köşeli yerlere kayıttaki sayılar girer."""

    files: tuple[str, str]
    ask: tuple[str, str]
    walk: tuple[tuple[str, str], ...]  # yakında, direğin arkasında, uzaklaşırken, uzakta
    dots: tuple[str, str]
    maps: tuple[tuple[str, str, str], ...]  # soğuk, sıcak: adı, kör hücre sayısı, açıklama
    result: str
    findings: tuple[tuple[bool, str], ...]  # tuttu mu, cümlesi
    ending: tuple[str, str, str]
    readings: tuple[str, str, str, str, str]  # güven, model, görmüyor, boy, gün
    close: str
    months: Sequence[str]
    short: tuple[str, str, str]
    comma: bool = False


TURKISH = Words(
    files=("tanitim.mp4", "tanitim.gif"),
    ask=(
        "Bu termal kamera\ninsanları nerede kaçırıyor?",
        "KörSaat. Danimarka'da bir liman, {days} günlük kayıt.",
    ),
    walk=(
        (
            "Çizilmiş bir insan yürüyor",
            "Mavi kutu C++ uygulamasından geliyor:\nmodel onu buldu.",
        ),
        ("Direğin arkasında kaybediyor", "Turuncu: insan orada,\nmodel görmüyor."),
        ("Uzaklaştıkça küçülüyor", "Model hâlâ buluyor, ama\ngüveni azalıyor."),
        (
            "Uzakta artık görmüyor",
            "Boyu {height} pikselin altında.\nBu tek bir çizim; ölçüm şimdi.",
        ),
    ),
    dots=(
        "Kayıttaki gerçek insanlar",
        "Her nokta, bir karedeki bir insan.\nMavi: bulundu. Turuncu: kaçtı.",
    ),
    maps=(
        (
            "Soğuk günler",
            "{blind} kör hücre",
            "Sayı, bulunanların yüzdesi. Beyaz çerçeve:\noradan geçenlerin yarısından çoğu"
            " kaçıyor.",
        ),
        (
            "Sıcak günler",
            "{blind} kör hücre",
            "Biri kameranın yakınında, direğin dibinde.\nOrada insanların yalnız %{pole}'i"
            " bulundu.",
        ),
    ),
    result="Ne tuttu, ne tutmadı?",
    findings=(
        (True, "Harita, görmediği günlerde de tuttu."),
        (True, "C++ uygulaması kamera hızında çalışıyor:\n100 karenin 95'i {p95} ms'den kısa."),
        (False, "En zayıf yeri büyütüp yeniden bakmak\nyalnız soğuk günlerde işe yaradı."),
        (False, "Kaybın saate göre yeterince değiştiğini\ngösteremedim."),
    ),
    ending=(
        "Şartları ölçümden önce yazdım; sonradan\ngevşettiğim tek şartın nedeni de depoda.",
        "github.com/EnesSoydan/korsaat",
        "Veri: LTDv2 (Parola ve ark., 2025), CC BY-NC 4.0. Yürüyen kişi çizim.",
    ),
    readings=("güven", "model", "görmüyor", "boy {} piksel", "gün"),
    close="yakından",
    months=(
        *("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran"),
        *("Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"),
    ),
    short=(
        "Yürüyen kişi çizim. Mavi kutu: model buldu",
        "Uzakta aynı kişiyi görmüyor",
        "Beyaz çerçeve: insanların yarısından çoğu kaçıyor",
    ),
    comma=True,
)
ENGLISH = Words(
    files=("demo.mp4", "demo.gif"),
    ask=(
        "Where does this thermal\ncamera miss people?",
        "KörSaat. A harbour in Denmark, {days} days of footage.",
    ),
    walk=(
        (
            "A drawn person walks away",
            "The blue box comes from the\nC++ program: the model found them.",
        ),
        ("Lost behind the pole", "Orange: a person is there,\nthe model does not see them."),
        ("Smaller with every step", "Still found, but with\nless confidence."),
        (
            "Far away, no longer seen",
            "Under {height} pixels tall. This is one\ndrawing; the measurement is next.",
        ),
    ),
    dots=(
        "The real people in the footage",
        "Each dot is one person in one frame.\nBlue: found. Orange: missed.",
    ),
    maps=(
        (
            "Cold days",
            "{blind} blind cells",
            "The number is the percentage found. White\nframe: more than half of the people are"
            " missed.",
        ),
        (
            "Warm days",
            "{blind} blind cells",
            "One is close to the camera, at the foot of\nthe pole. Only {pole}% of the people"
            " were found there.",
        ),
    ),
    result="What held up, and what did not?",
    findings=(
        (True, "The map held on days it had not seen."),
        (True, "The C++ program keeps up with the camera:\n95 of 100 frames take under {p95} ms."),
        (False, "Enlarging the weakest area and looking\nagain helped only on cold days."),
        (False, "I could not show that the misses change\nenough with the hour."),
    ),
    ending=(
        "I wrote the conditions before measuring;\nthe repository explains the one I loosened.",
        "github.com/EnesSoydan/korsaat",
        "Data: LTDv2 (Parola et al., 2025), CC BY-NC 4.0. The walking person is drawn.",
    ),
    readings=("confidence", "the model", "misses them", "{} pixels tall", "day"),
    close="close-up",
    months=(
        *("January", "February", "March", "April", "May", "June"),
        *("July", "August", "September", "October", "November", "December"),
    ),
    short=(
        "The walker is drawn. Blue box: the model found them",
        "Far away, it misses the same person",
        "White frame: more than half of the people are missed",
    ),
)


class Walk(NamedTuple):
    """scripts/walk_drawn.py kaydı: kareler, çizimin yeri ve uygulamanın kutuları."""

    folder: Path
    scene: np.ndarray
    heights: np.ndarray
    bodies: np.ndarray
    scores: np.ndarray
    found: np.ndarray
    box_frame: np.ndarray
    boxes: np.ndarray


class Material(NamedTuple):
    """Videonun her iki dilde de kullandığı veri."""

    walk: Walk
    people: Measured
    scenes: dict[str, np.ndarray]  # soğuk ve sıcak günlerin boş sahnesi, 0 ile 1 arasında
    numbers: dict[str, float]  # haritanın hücreleri
    facts: dict[str, float]


def main() -> None:
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("ffmpeg bulunamadı; kurup PATH'e ekle")
    with ProcessPoolExecutor(2) as pool:
        for files in pool.map(draw, (TURKISH, ENGLISH)):
            print(", ".join(f"{file.name} {file.stat().st_size / 1e6:.1f} MB" for file in files))


def draw(words: Words) -> tuple[Path, Path]:
    material = gather()
    video, short = (ROOT / "docs" / name for name in words.files)
    encode(blend(scenes(material, words)), video, RATE, VIDEO)
    encode(short_part(material, words), short, SHORT[2], GIF)
    return video, short


def gather() -> Material:
    record = last_record("yuruyen-cizim")
    saved = np.load(record.parent / "walk.npz")
    names = ("scene", "heights", "bodies", "scores", "found", "box_frame", "boxes")
    labels, _ = read_tables(DATA)
    warm = read_temperatures(DATA, labels.names) >= WARM
    rare = metrics(last_record("seyrek-olcum"))
    numbers = metrics(last_record("harita")) | new_cells(rare)
    facts = {
        "days": round(metrics(last_record("ltd-indirme"))["chosen_days"]),
        "height": round(metrics(record)["last_found_height"]),
        "pole": round(100 * rare["warm_cell_167"]),
        "p95": metrics(last_record("cihaz"))["p95_ms"],
    }
    return Material(
        Walk(record.parent / "frames", *(saved[name] for name in names)),
        measured_people(),
        {
            name: median_scene(labels, warm == hot)
            for name, hot in zip(WEATHERS, (False, True), strict=True)
        },
        numbers,
        facts,
    )


# --- Sahneler. Her biri (sahne, altındaki yazı) çiftleri verir.

Shot = tuple[np.ndarray, np.ndarray]


def scenes(material: Material, words: Words) -> list[Iterator[Shot]]:
    return [
        ask(material, words),
        walk_away(material, words),
        real_people(material, words),
        *(blind_map(material, words, weather) for weather in WEATHERS),
        results(material, words),
    ]


def ask(material: Material, words: Words) -> Iterator[Shot]:
    empty = tone(material.walk, material.walk.scene)
    for _ in range(ASK):
        yield empty, caption(*filled(words.ask, material.facts, words))


def walk_away(material: Material, words: Words) -> Iterator[Shot]:
    """Çizim uzaklaşır. Yazı, uygulamanın onu nerede kaybettiğine göre değişir."""
    walk = material.walk
    texts = [caption(*filled(pair, material.facts, words)) for pair in words.walk]
    steps = story_steps(walk)
    for number in (*range(len(steps)), *[len(steps) - 1] * LOST):
        step = steps[number]
        text = texts[step]
        if step:
            text = mix(texts[step - 1], text, (number - steps.index(step)) / FADE)
        text = text.copy()
        confidence, model, missing, tall, _ = words.readings
        now = number - number % STILL
        height = tall.format(round(walk.heights[now]))
        if walk.found[now]:
            side_note(text, confidence, decimal(walk.scores[now], 2, words), height, BLUE)
        else:
            side_note(text, model, missing, height, ORANGE)
        yield walk_picture(walk, number, words), text


def real_people(material: Material, words: Words) -> Iterator[Shot]:
    """Günler geçtikçe o gün etiketlenen insanlar nokta olarak eklenir."""
    picture, text = dimmed(material.scenes["cold"]), caption(*words.dots)
    names = np.unique(material.people.days)
    day, places, colors = some_people(material.people)
    added = 0
    for number in range(DAYS + REST):
        now = min(int((number + 1) / DAYS * len(names)), len(names))
        until = np.searchsorted(day, now)
        add_dots(picture, places[added:until], colors[added:until])
        added, shown = until, picture
        if number < DAYS:  # yeni gelenler bir an iri görünür
            newest = slice(max(until - 60, 0), until)
            shown = add_dots(picture.copy(), places[newest], colors[newest], 5.5)
        page, date = text.copy(), names[max(now - 1, 0)]
        month = words.months[int(date[4:6]) - 1]
        note = f"{int(date[6:])} {month} {date[:4]}"
        side_note(page, words.readings[4], f"{now} / {len(names)}", note, TEXT)
        yield shown, page


def blind_map(material: Material, words: Words, weather: str) -> Iterator[Shot]:
    """Hücreler yakından uzağa boyanır, sonra kör olanlar birer birer çerçevelenir."""
    scene = dimmed(material.scenes[weather])
    painted, blind = paint_map(scene, material.numbers, weather)
    if weather == "cold":  # ilk harita noktaların üstüne gelir
        add_dots(scene, *some_people(material.people)[1:])
    name, count, explanation = words.maps[WEATHERS.index(weather)]
    for number in range(MAP):
        front = round(SCENE * (1 - ease((number - FADE) / RATE)))
        picture = np.concatenate([scene[:front], painted[front:]])
        since = number - FADE - RATE
        shown = int(np.clip(since // 5, 0, len(blind)))
        for order, corner in enumerate(blind[:shown], start=1):
            frame_cell(picture, corner, 5 + max(6 - (since - 5 * order), 0))
        facts = material.facts | {"blind": shown}
        heading = f"{name}: {count}" if shown else name
        yield picture, caption(*filled((heading, explanation), facts, words))


def results(material: Material, words: Words) -> Iterator[Shot]:
    """Tutan mavi, tutmayan turuncu; satırlar sırayla gelir."""
    starts = [20 + 26 * order for order in range(len(words.findings) + 1)]
    for number in range(RESULT):
        if number <= starts[-1] + FADE:  # sonrasında sayfa değişmiyor
            page = solid(SIDE)
            title = sprite(words.result, 58, TEXT, bold=True)
            paste(page, title, (EDGE, 72), ease(number / FADE))
            below = 200
            for start, (held, sentence) in zip(starts, words.findings, strict=False):
                share = ease((number - start) / FADE)
                line = sprite(*filled((sentence,), material.facts, words), 40, TEXT)
                marked = page.copy()
                dot(marked, (EDGE + 12, below + 28), 11, BLUE if held else ORANGE)
                page = mix(page, marked, share)
                paste(page, line, (EDGE + 48, below), share)
                below += line.shape[0] + 34
            share = ease((number - starts[-1]) / FADE)
            styles = ((776, 36, SOFT), (896, 46, BLUE), (1012, 25, SOFT))
            for sentence, (place, size, color) in zip(words.ending, styles, strict=True):
                line = sprite(sentence, size, color, bold=color == BLUE)
                paste(page, line, (EDGE, place), share)
        yield page[:SCENE], page[SCENE:]


def short_part(material: Material, words: Words) -> Iterator[np.ndarray]:
    """README'nin başındaki parça: çizim uzakta kaybolur, sonra sıcak günlerin haritası."""
    width, below, _ = SHORT
    size = width, round(width * SCENE / SIDE)
    walk = material.walk
    lost = int(np.flatnonzero(walk.found)[-1])

    def page(picture: np.ndarray, text: str) -> np.ndarray:
        sheet = solid(size[1] + below, width)
        sheet[: size[1]] = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
        line = sprite(text, 23, TEXT, bold=True)
        top = size[1] + (below - line.shape[0]) // 2
        paste(sheet, line, ((width - line.shape[1]) // 2, top))
        return sheet

    for number in range(40, len(walk.found), 5):
        yield page(walk_picture(walk, number, words), words.short[int(number > lost)])
    last = walk_picture(walk, len(walk.found) - 1, words)
    scene = dimmed(material.scenes["warm"])
    painted, blind = paint_map(scene, material.numbers, "warm")
    for corner in blind:
        frame_cell(painted, corner, 5)
    for share in (0.25, 0.5, 0.75, *[1] * 40):
        yield page(mix(last, painted, share), words.short[2])


# --- Sahnenin içindekiler


def story_steps(walk: Walk) -> list[int]:
    """Her karede hikâyenin neresindeyiz: yakında, direğin arkasında, uzaklaşırken, uzakta."""
    lost = np.flatnonzero(~walk.found)
    runs = np.split(lost, np.flatnonzero(np.diff(lost) > 1) + 1)
    behind = max(runs[:-1], key=len)  # yoldaki en uzun kayıp, direğin arkası
    last = np.flatnonzero(walk.found)[-1]
    numbers = np.arange(len(walk.found))
    after = behind[0] + 2 * RATE + FADE  # yazı okunacak kadar kalsın
    marks = np.array([behind[0], after, last + 5])
    return np.searchsorted(marks, numbers, side="right").tolist()


def walk_picture(walk: Walk, number: int, words: Words) -> np.ndarray:
    """Uygulamanın gördüğü kare ve çizdiği kutular; göremediği çizim kesikli çerçevede."""
    gray = cv2.imread(str(walk.folder / f"{number:04d}.png"), cv2.IMREAD_GRAYSCALE)
    picture = tone(walk, gray)
    boxes = walk.boxes[walk.box_frame == number]
    corners = [position(box[:4].reshape(2, 2)) for box in boxes]
    now = number - number % STILL
    for corner, box in zip(corners, boxes, strict=True):
        frame(picture, corner, BLUE)
        score = walk.scores[now] if walk.found[now] else box[4]
        text = sprite(decimal(score, 2, words), 32, WHITE, bold=True, outline=5)
        middle = corner[:, 0].mean() - text.shape[1] / 2
        paste(picture, text, (middle, corner[0, 1] - text.shape[0] - 6))
    body = position(walk.bodies[number].reshape(2, 2) + AROUND)
    hidden = missing_for(walk, number)
    if hidden:
        marked = picture.copy()
        frame(marked, body, ORANGE, dashed=True)
        picture = mix(picture, marked, hidden / 6)
    close = np.searchsorted(-walk.heights, -CLOSE_FROM)
    if number >= close:
        shown = add_close_up(picture.copy(), walk, number, gray, words)
        picture = mix(picture, shown, (number - close) / FADE)
    return picture


def missing_for(walk: Walk, number: int) -> int:
    """Uygulamanın çizimi kaç karedir hiçbir kutuyla göstermediği; en çok 6 sayılır."""
    here = np.arange(max(number - 5, 0), number + 1)
    drawn = walk.found[here] | np.isin(here, walk.box_frame)
    return int(np.cumprod(~drawn[::-1]).sum())


def add_close_up(
    picture: np.ndarray, walk: Walk, number: int, gray: np.ndarray, words: Words
) -> np.ndarray:
    """Çizimin çevresindeki birkaç piksel, iri iri."""
    left, top, side = INSET
    body = walk.bodies[number]
    x, y = np.rint((body[:2] + body[2:]) / 2 - CLOSE / 2).astype(int)
    part = tone_levels(walk, gray[y : y + CLOSE, x : x + CLOSE])
    big = cv2.resize(part, (side, side), interpolation=cv2.INTER_NEAREST)
    around = position(np.array([[x, y], [x + CLOSE, y + CLOSE]]))
    for corner, end in (((1, 0), (left, top)), ((0, 1), (left, top + side))):
        start = around[corner[0], 0], around[corner[1], 1]
        cv2.line(picture, whole(start), whole(end), WHITE, 1, cv2.LINE_AA)
    cv2.rectangle(picture, whole(around[0]), whole(around[1]), WHITE, 1, cv2.LINE_AA)
    picture[top : top + side, left : left + side] = cv2.cvtColor(big, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(picture, (left, top), (left + side, top + side), WHITE, 3)
    zoom, corner = side / CLOSE, np.array([x, y])
    boxes = walk.boxes[walk.box_frame == number, :4].reshape(-1, 2, 2)
    for box in boxes:
        frame(picture, (box - corner) * zoom + (left, top), BLUE)
    if not len(boxes):
        grown = body.reshape(2, 2) + AROUND
        frame(picture, (grown - corner) * zoom + (left, top), ORANGE, dashed=True)
    text = sprite(words.close, 30, WHITE, bold=True, outline=5)
    paste(picture, text, (left + (side - text.shape[1]) / 2, top - text.shape[0] - 8))
    return picture


def paint_map(
    scene: np.ndarray, numbers: dict[str, float], weather: str
) -> tuple[np.ndarray, list[np.ndarray]]:
    """docs/harita.png ile aynı renk ve sayılar. İkinci dönen, kör hücrelerin köşeleri."""
    picture, blind = scene.copy(), []
    for cell in range(ROWS * COLUMNS):
        name = f"{weather}_cell_{cell}"
        if name not in numbers:
            continue
        row, column = divmod(cell, COLUMNS)
        corner = position(np.array([[column, row], [column + 1, row + 1]]) * CELL)
        (left, top), (right, bottom) = (whole(point) for point in (corner[0] + 2, corner[1] - 2))
        inside = picture[max(top, 0) : bottom, left:right]
        inside[:] = mix(inside, np.full_like(inside, ORANGE), 0.95 * (1 - numbers[name]))
        edge = picture.copy()
        cv2.rectangle(edge, (left, top), (right, bottom), WHITE, 1)
        picture = mix(picture, edge, 0.3)
        percent = round(100 * numbers[name])
        if percent < 80:
            text = sprite(str(percent), 30, WHITE, bold=True, outline=4)
            middle = (corner[0] + corner[1] - text.shape[1::-1]) / 2
            paste(picture, text, middle)
        if numbers[f"{name}_high"] < 0.5:
            blind.append(corner)
    return picture, blind


def frame_cell(picture: np.ndarray, corner: np.ndarray, thickness: int) -> None:
    cv2.rectangle(picture, whole(corner[0] + 2), whole(corner[1] - 2), WHITE, thickness)


def frame(picture: np.ndarray, corner: np.ndarray, color: Color, dashed: bool = False) -> None:
    (left, top), (right, bottom) = (whole(point) for point in corner)
    if not dashed:
        cv2.rectangle(picture, (left, top), (right, bottom), color, 4, cv2.LINE_AA)
        return
    for start, end in (
        ((left, top), (right, top)),
        ((right, top), (right, bottom)),
        ((right, bottom), (left, bottom)),
        ((left, bottom), (left, top)),
    ):
        start, end = np.array(start), np.array(end)
        length = np.abs(end - start).sum()
        pieces = max(round(length / 11) // 2 * 2 + 1, 1)  # çizgi, boşluk, çizgi
        cuts = start + (end - start) * np.linspace(0, 1, pieces + 1)[:, None]
        for one, two in zip(cuts[::2], cuts[1::2], strict=True):
            cv2.line(picture, whole(one), whole(two), color, 4, cv2.LINE_AA)


def some_people(people: Measured) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Etiketlerin rastgele bir bölümü, gün sırasıyla: kaçıncı gün, sahnedeki yeri, rengi."""
    _, day = np.unique(people.days, return_inverse=True)
    chosen = np.random.default_rng(0).choice(len(day), DOTS, replace=False)
    chosen = chosen[np.argsort(day[chosen], kind="stable")]
    colors = np.where(people.found[chosen, None], BLUE, ORANGE)
    return day[chosen], position(people.feet[chosen]), colors


def add_dots(
    picture: np.ndarray, places: np.ndarray, colors: np.ndarray, radius: float = 2.8
) -> np.ndarray:
    for place, color in zip(places, colors, strict=True):
        dot(picture, place, radius, color)
    return picture


def dot(picture: np.ndarray, place: Sequence[float], radius: float, color: Sequence[int]) -> None:
    fine = 8  # yer ve yarıçap pikselin sekizde birine kadar ince
    center = whole(np.asarray(place) * fine)
    color = tuple(int(part) for part in color)
    cv2.circle(picture, center, round(radius * fine), color, -1, cv2.LINE_AA, shift=3)


def tone(walk: Walk, gray: np.ndarray) -> np.ndarray:
    """Karenin insan geçen kısmı, videonun eninde."""
    left, right, bottom, top = VIEW
    return enlarge(tone_levels(walk, gray[top:bottom, left:right]))


def tone_levels(walk: Walk, gray: np.ndarray) -> np.ndarray:
    """Kameranın gri seviyesi ekranınkine; insan parlak kalsın diye üstte pay bırakılır."""
    low, high = np.percentile(walk.scene, (1, 99))
    return (255 * np.clip((gray - low) / (high + 40 - low), 0, 1)).astype(np.uint8)


def dimmed(scene: np.ndarray) -> np.ndarray:
    left, right, bottom, top = VIEW
    return enlarge((255 * DIM * scene[top:bottom, left:right]).astype(np.uint8))


def enlarge(part: np.ndarray) -> np.ndarray:
    big = cv2.resize(part, (SIDE, SCENE), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(big, cv2.COLOR_GRAY2RGB)


def position(points: np.ndarray) -> np.ndarray:
    """Karenin pikselinden videodaki sahnenin pikseline."""
    left, right, bottom, top = VIEW
    return (np.asarray(points, float) - (left, top)) * (
        SIDE / (right - left),
        SCENE / (bottom - top),
    )


def whole(point: Sequence[float]) -> tuple[int, int]:
    return round(float(point[0])), round(float(point[1]))


# --- Yazı


@cache
def caption(heading: str, explanation: str) -> np.ndarray:
    """Sahnenin altındaki yazı: başlık ve bir iki satır açıklama."""
    page = solid(SIDE - SCENE)
    title = sprite(heading, 52, TEXT, bold=True)
    paste(page, title, (EDGE, 34))
    paste(page, sprite(explanation, 36, SOFT), (EDGE, 34 + title.shape[0] + 18))
    return page


def side_note(page: np.ndarray, name: str, value: str, note: str, color: Color) -> None:
    """Yazının sağında değişen sayı; altında ve üstünde ne olduğu."""
    for text, size, tint, bold, place in (
        (name, 30, SOFT, False, 128),
        (value, 56, color, True, 164),
        (note, 30, SOFT, False, 242),
    ):
        image = sprite(text, size, tint, bold=bold)
        paste(page, image, (SIDE - EDGE - image.shape[1], place))


def filled(texts: Sequence[str], facts: dict[str, float], words: Words) -> list[str]:
    """Yazıdaki boş yerlere kayıttaki sayıları koyar."""
    shown = {
        name: decimal(value, 1, words) if isinstance(value, float) else value
        for name, value in facts.items()
    }
    return [text.format(**shown) for text in texts]


def decimal(value: float, places: int, words: Words) -> str:
    text = f"{value:.{places}f}"
    return text.replace(".", ",") if words.comma else text


@cache
def sprite(text: str, size: int, color: Color, bold: bool = False, outline: int = 0) -> np.ndarray:
    """Yazının saydam zeminli resmi. `outline`, açık sahnede de okunsun diye koyu kenar."""
    font = ImageFont.truetype(font_file(bold), size)
    ruler = ImageDraw.Draw(Image.new("L", (1, 1)))
    style = {"font": font, "spacing": round(0.28 * size), "stroke_width": outline}
    left, _, right, _ = ruler.multiline_textbbox((0, 0), text, **style)
    lines = "\n".join("Ğg" for _ in text.split("\n"))  # boyu harfe göre oynamasın
    bottom = ruler.multiline_textbbox((0, 0), lines, **style)[3]
    size = round(right - min(left, 0)) + 2 * outline, round(bottom) + 2 * outline
    image = Image.new("RGBA", size, (*color, 0))
    ImageDraw.Draw(image).multiline_text(
        (outline, outline), text, fill=(*color, 255), stroke_fill=(26, 13, 6, 255), **style
    )
    return np.asarray(image)


@cache
def font_file(bold: bool) -> str:
    weight = "bold" if bold else "normal"
    return findfont(FontProperties(family=["Segoe UI", "DejaVu Sans"], weight=weight))


def paste(page: np.ndarray, image: np.ndarray, place: Sequence[float], share: float = 1) -> None:
    """Saydam zeminli resmi sayfaya koyar; taşan kısmı atılır."""
    x, y = whole(place)
    top, left = max(-y, 0), max(-x, 0)
    part = page[max(y, 0) : y + image.shape[0], max(x, 0) : x + image.shape[1]]
    image = image[top : top + part.shape[0], left : left + part.shape[1]]
    weight = np.clip(share, 0, 1) * image[..., 3:] / 255
    part[:] = np.rint(part * (1 - weight) + image[..., :3] * weight)


# --- Kareleri birleştirme ve dosyaya yazma


def solid(height: int, width: int = SIDE) -> np.ndarray:
    return np.full((height, width, 3), BACK, np.uint8)


def mix(first: np.ndarray, second: np.ndarray, share: float) -> np.ndarray:
    share = float(np.clip(share, 0, 1))
    return cv2.addWeighted(first, 1 - share, second, share, 0)


def ease(share: float) -> float:
    """0 ile 1 arasında yumuşak başlayıp yumuşak duran hareket."""
    share = np.clip(share, 0, 1)
    return float(share * share * (3 - 2 * share))


def blend(parts: list[Iterator[Shot]]) -> Iterator[np.ndarray]:
    """Sahneleri art arda verir; her yeni sahne bir öncekinin son karesinden belirir."""
    before = None
    for part in parts:
        for number, shot in enumerate(part):
            page = np.concatenate(shot)
            yield page if before is None else mix(before, page, (number + 1) / FADE)
            last = page
        before = last


VIDEO = (
    *("-c:v", "libx264", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p"),
    *("-movflags", "+faststart", "-an"),
)
GIF = (
    "-filter_complex",
    "split[a][b];[a]palettegen=max_colors=192:stats_mode=diff[p];"
    "[b][p]paletteuse=dither=none:diff_mode=rectangle",
    *("-loop", "0"),
)


def encode(pages: Iterator[np.ndarray], path: Path, rate: int, options: Sequence[str]) -> None:
    """Kareleri ffmpeg'e tek tek verir."""
    first = next(pages)
    height, width = first.shape[:2]
    source = ("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(rate))
    command = ["ffmpeg", "-y", "-loglevel", "error", *source, "-i", "-", *options, str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        process.stdin.write(first.tobytes())
        for page in pages:
            process.stdin.write(page.tobytes())
    if process.returncode:
        raise RuntimeError("ffmpeg videoyu yazamadı")


if __name__ == "__main__":
    main()
