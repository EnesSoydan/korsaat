# KörSaat

How much does person detection on a thermal security camera change with the hour, the weather and the distance? I measured it on 181 days of footage.

[Türkçe](README.md) | **English**

> [!NOTE]
> **The project stopped after its first phase.** I wanted to build a map of the hours and places where a camera misses people. Before starting on the map, I had to show that such hours really exist. I measured it, the conditions I had written down in advance were not met, and I did not start the map. This repository holds the code, the records and the result of that measurement.

"Kör saat" is Turkish for "blind hour". The design notes, the diary and the code comments are in Turkish; names in the code are in English.

## The idea

Security cameras are checked with a [walk test](https://www.farsight.co.uk/blog/the-walk-test-why-cctv-testing-matters/): someone walks through the scene and you see whether the alarm goes off. That only tells you about that hour and that weather.

A thermal camera sees heat, not light. When the sun warms the ground, a person may stand out less from their surroundings. If that is true, the camera should have blind hours: it should miss in the afternoon the person it finds at night. KörSaat was going to map those hours without sending anyone to the site.

So the first question was: **what share of the people who are really there does the model find, and what does that share depend on?**

![Sketch: near and middle people are boxed as found, two of the four far people are missed, and a warm engine triggers a false alarm](docs/measure.svg)

The share of people found is called **recall**.

## How it works

```mermaid
flowchart TD
    accTitle: How KörSaat works
    accDescr: Frames are chosen from the labels and downloaded. The days are split in two, two models are trained, and each model measures the other group's days. The result does not pass either gate and the project stops.
    subgraph data["1. Data"]
        direction LR
        labels["<b>Labels</b><br>181 days, 373,149 frames"]
        chosen["<b>Frame selection</b><br>1,290 per hour of day,<br>30,960 in total"]
        frames["<b>Partial download</b><br>only the chosen frames<br>from a 48 GB zip"]
        labels --> chosen --> frames
    end
    subgraph model["2. Training and measuring"]
        direction LR
        daysA["<b>A days</b><br>91 days"] -- trains --> modelA["<b>Model A</b><br>YOLO26n"]
        daysB["<b>B days</b><br>90 days"] -- trains --> modelB["<b>Model B</b><br>YOLO26n"]
        modelA -- "measures B days" --> match["<b>Compare with labels</b><br>found, missed, false alarm"]
        modelB -- "measures A days" --> match
    end
    subgraph decision["3. Decision"]
        direction LR
        hours{{"<b>Gate 1: hour</b><br>at least 10 points apart?"}}
        weather{{"<b>Gate 2: temperature</b><br>at least 10 points apart,<br>and not due to the year?"}}
        hours -- "not shown" --> weather
        hours -. "if passed" .-> map["<b>Blind-spot map</b><br>never started"]
        weather -. "if passed" .-> map
    end
    data --> model -- "recall and<br>confidence intervals" --> decision -- "neither gate passed" --> stop(["<b>Project stopped</b>"])
    classDef stopped stroke:#ec4647,stroke-width:3px
    classDef planned stroke-dasharray:5 5
    classDef band fill:none,stroke:#8c959f
    class stop stopped
    class map planned
    class data,model,decision band
```

1. **Frame selection.** The data comes from a fixed thermal camera that watched a harbour in Denmark for eight months ([LTDv2](https://huggingface.co/datasets/vapaau/LTDv2)). There is little footage between 01:00 and 05:00. If the model saw less of those hours, I would mistake a training problem for a camera problem, so I took the same number of frames from every hour.
2. **Partial download.** The frames sit in a single 48 GB zip. The script reads the index at the end of the zip first, then asks only for the chosen frames. With the labels, that is about 2.6 GB.
3. **Two-fold cross-validation.** Frames from the same day look very much alike, so a model that saw a day in training knows it by heart. I split the days into A and B and trained two models with the same settings. Every day was measured by the model that had never seen it.
4. **Comparison with the labels.** A person counts as found when the model's box overlaps the label's box enough (IoU of at least 0.5). The model's confidence threshold is 0.25 everywhere.
5. **Equal terms.** A distant person is small in the image and hard to find. To keep an hour from looking bad only because more people passed far away, I held the mix of near, middle and far people constant across hours.
6. **Confidence intervals.** Frames from the same day are not independent trials, so the intervals come from resampling days, not frames (bootstrap).
7. **Gate.** I wrote the numbers needed to continue into [kapi.toml](kapi.toml) before measuring. If they are not met, the project stops.

## Results

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/summary-dark.png">
  <img src="docs/summary.png" alt="Share of people found. It falls from 94.3 to 54.5 percent with distance and from 85.3 to 70.4 percent with air temperature; the hours are closer together">
</picture>
</p>

Square brackets are 95% confidence intervals: the range where the true value may lie.

- **Distance matters most.** The model finds 94.3% [93.1, 95.3] of near people and 54.5% [52.1, 56.9] of far ones.
- **It finds fewer people on warm days.** Recall is 85.3% [83.6, 87.1] below 1 °C and 70.4% [68.4, 72.5] at 15 °C and above. I cannot tell how much of that comes from temperature; the next section explains why.
- **The hours are closer together.** The two hours whose difference is most certain are 22:00 and 09:00: 83.3% [81.1, 85.5] and 74.5% [70.9, 77.9].

More detailed charts, in Turkish: [by hour](docs/saatler.png), [by temperature](docs/sicaklik.png). Records: [hours](runs/20261223-224701-saatler/run.json), [temperature](runs/20261223-233549-sicaklik/run.json).

## Why it stopped

I had written the conditions for continuing before seeing any result. When the first gate failed, I asked one last question before closing the project: maybe what matters is not the hour but the air temperature. I wrote its conditions before measuring too.

| Gate | Condition | Result | Outcome |
|---|---|---|---|
| 1. Hour | Lower end of the gap between two hours is at least 10 points | 8.8 points [1.7, 15.9] | Not met |
| 2. Temperature | Lower end of the gap between the coldest and warmest weather is at least 10 points | 14.9 points [11.2, 18.6] | Met |
| 2. Temperature | At the same temperature, 2020 and 2021 differ by at most 7.5 points | 7.85 points [-1.4, 17.1] | Not met |

Gate 2 needed both of its conditions. Its intervals are 97.5%, because I was looking at the same data a second time.

**Hour.** The lower end of the interval is 1.7 points, so the true gap may be very small. This does not mean "the hours are the same". It means "I could not show that the gap is large enough".

**Temperature.** The gap is large, but all 67 of the coldest days are from 2021 and 61 of the 64 warmest days are from 2020. When the temperature changes, the year changes with it, and I cannot tell which one causes the gap. This is called a confounder. To check it, I compared the two years at the same temperature, and the gap was there too.

**The gap between the years broke its limit by only 0.35 points. Why not let it pass?** If I move a threshold after seeing the result, no threshold means anything.

**Could this measurement have seen a large gap?** Yes. I tried the gates on made-up data with a known answer. If the hours were really 20 points apart, the first gate would have seen it with 88.5% [83, 93] probability. For 15 points that drops to 16% [11, 22], so I may have missed a medium-sized gap.

**What would it take to continue?** Footage from the same camera in which cold and warm days repeat over more than one year. LTDv2 covers eight months; no season appears twice.

## What I used

| Tool | What for |
|---|---|
| Python 3.12, [uv](https://docs.astral.sh/uv/) | Code and environment |
| PyTorch 2.11, [Ultralytics](https://github.com/ultralytics/ultralytics) | Training a pretrained YOLO26n on a single class (person). The two runs took 2 hours 42 minutes in total on an 8 GB RTX 4060 Laptop GPU |
| NumPy, SciPy | Matching boxes, recall and confidence intervals |
| requests | Downloading only the needed frames from inside the zip |
| Matplotlib | Charts |
| pytest, Ruff, GitHub Actions | Tests and code checks on every push |
| `kapi.toml`, `run.json` | Conditions are written before measuring; every result is stored with the commit that produced it |

**Methods:** two-fold cross-validation, day-level bootstrap, simultaneous confidence intervals when comparing many hours at once, power analysis on made-up data (how small a gap the gates can see), and a check for a confounder.

## What remains

- **A finding.** Describing a camera with a single number is misleading. The same model finds nearly all near people and only a little more than half of the far ones. Distance should be reported separately.
- **Reusable parts.** The measurement record (`runs.py`) and the confidence intervals (`stats.py`) moved on to my next projects.
- **A way of working.** With the condition written before the measurement, the decision was not open to debate. I could stop before writing a single line of the map.

## Limits

- One camera, one harbour, one small model. The result does not generalise to other scenes or larger models.
- The camera is long-wave infrared (LWIR). The result says nothing about mid-wave (MWIR) or ordinary cameras.
- The labels are incomplete; some very distant people are not labelled. A person the annotator could not see never enters the measurement.
- People overlapping in a crowd (56.9% [55.0, 58.8]) and people shorter than 8 pixels (15.1% [12.9, 17.5]) are left out of the numbers above and were measured separately.
- I did not measure the cause. I can say "it finds fewer people on warm days", not "because of the temperature".

## Try it

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.12 itself. The tests and charts need neither the data nor a GPU:

```bash
git clone https://github.com/EnesSoydan/korsaat
cd korsaat
uv sync
uv run pytest
uv run scripts/draw_summary.py   # draws the chart above from the records
```

Repeating the measurement takes hours and needs an NVIDIA GPU:

```bash
uv sync --extra train                   # PyTorch (CUDA 12.8) and Ultralytics, a few GB
uv run scripts/download.py              # labels, chosen frames, pretrained YOLO
uv run scripts/train.py A               # train on A days
uv run scripts/train.py B               # train on B days
uv run scripts/measure.py               # first question: hour
uv run scripts/measure_temperature.py   # second question: temperature
```

## Folders

| Path | Contents |
|---|---|
| `src/korsaat/` | `ltd.py` dataset and partial download, `recall.py` recall by hour, `temperature.py` recall by temperature, `stats.py` confidence intervals, `runs.py` measurement records |
| `scripts/` | Download, training, measuring and drawing. `gate_power.py` and `temperature_power.py` compute how small a gap the gates can see |
| `tests/` | Tests |
| `kapi.toml` | Conditions for continuing |
| `runs/` | The record of every measurement (`run.json`) |
| `docs/` | Diary and measuring rules, in Turkish |

## Data and sources

- **Data:** [LTDv2](https://huggingface.co/datasets/vapaau/LTDv2), Parola et al., 2025 ([paper](https://doi.org/10.36227/techrxiv.175339329.95323969/v1)). Licensed CC BY-NC 4.0, so no commercial use. This repository contains no frames or labels from the dataset; the script downloads them from the source.
- **Model:** YOLO26n, Ultralytics, AGPL-3.0. The trained weights are not in the repository.
- **Code:** AGPL-3.0, see [LICENSE](LICENSE). The training and measuring scripts use Ultralytics, which has the same license.
