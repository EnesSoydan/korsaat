"""Az geçilen hücrelerden insan geçen kareleri indirir; harita oralara da genişlesin diye.

    uv run scripts/download_rare.py

Seçim kuralı scripts/download.py ile aynı, yalnız sekiz kat sık. Seyrek hücrelerden hiçbirinde insan
olmayan kare inmez. Yaklaşık 10 bin kare, 470 MB; zip'in dizini de yeniden okunur. Yarıda kalırsa
yeniden çalıştır; inenler atlanır.
"""

import numpy as np
from download import DATA, FRAMES_PER_HOUR, LTD, summary

from korsaat.ltd import (
    LABEL_FILES,
    RemoteFile,
    choose_frames,
    fetch_frames,
    read_labels,
    read_tables,
    read_temperatures,
    write_tables,
)
from korsaat.recall import enters_gate
from korsaat.runs import Run
from korsaat.scene_map import RARE_CELLS, foot_cell, frames_with_people_in

TIMES = 8  # ilk seçimden kaç kat sık
FOLDER = DATA / "ltdv2"
RARE = FOLDER / "seyrek"  # yeni seçimin tabloları; kareler ötekilerle aynı yerde durur


def main() -> None:
    params = {"frames_per_hour": TIMES * FRAMES_PER_HOUR, "rare_cells": RARE_CELLS.tolist()}
    with Run("seyrek-indirme", params=params) as run:
        for file in LABEL_FILES:
            run.add_input(FOLDER / file)
        labels = read_labels([FOLDER / file for file in LABEL_FILES])
        denser = labels.only(choose_frames(labels.hours, TIMES * FRAMES_PER_HOUR))
        chosen = denser.only(frames_with_people_in(RARE_CELLS, denser.person_frame, denser.boxes))

        first, groups = read_tables(FOLDER)  # günlerin A ve B ayrımı ilk seçimdekiyle aynı kalır
        group_of = dict(zip(first.days, groups, strict=True))
        new = ~np.isin(chosen.names, first.names)
        print(f"{len(new)} kare seçildi, {new.sum()} tanesi inecek", flush=True)
        fetch_frames(RemoteFile(f"{LTD}/data/frames.zip"), chosen.names.tolist(), FOLDER)

        RARE.mkdir(exist_ok=True)
        for table in write_tables(RARE, chosen, np.array([group_of[day] for day in chosen.days])):
            run.add_input(table)
        read_temperatures(RARE, chosen.names, FOLDER)
        run.add_input(RARE / "temperatures.csv")

        there = enters_gate(chosen.person_frame, chosen.boxes)
        there &= np.isin(foot_cell(chosen.boxes), RARE_CELLS)
        run.log(**summary(chosen, "chosen"), new_frames=new.sum(), rare_boxes=there.sum())
        run.log(rare_people=len(np.unique(chosen.person_id[there])))
        run.log(rare_days=len(np.unique(chosen.days[chosen.person_frame[there]])))


if __name__ == "__main__":
    main()
