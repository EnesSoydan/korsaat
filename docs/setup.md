# Setup

[Türkçe](kurulum.md) | **English**

## Tests

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.12 itself. The tests and the summary chart need neither the data nor a GPU:

```bash
git clone https://github.com/EnesSoydan/korsaat
cd korsaat
uv sync
uv run pytest
uv run scripts/draw_summary.py   # draws the distance, temperature and hour chart
```

## Repeating the measurement

It takes hours and needs an NVIDIA GPU:

```bash
uv sync --extra train                   # PyTorch (CUDA 12.8) and Ultralytics, a few GB
uv run scripts/download.py              # labels, chosen frames, pretrained YOLO
uv run scripts/train.py A               # train on A days
uv run scripts/train.py B               # train on B days
uv run scripts/measure.py               # first question: hour
uv run scripts/measure_temperature.py   # second question: temperature
uv run scripts/measure_map.py           # the map and its test
uv run scripts/download_rare.py         # frames of the rarely walked places, 511 MB
uv run scripts/measure_rare.py          # the rarely walked cells and their control
uv run scripts/draw_map.py              # draws the map over the scene
uv run scripts/calibrate_scene.py       # slope of the ground, pole and cables
uv run scripts/measure_control.py       # tests the pasting itself
uv run scripts/measure_placed_map.py    # the map from placed people and its test
uv run scripts/draw_placed_map.py       # draws the two maps side by side
uv run scripts/draw_steps.py            # draws the step-by-step pictures
uv run scripts/draw_scene.py            # draws the pole, cable and ground picture
uv run scripts/measure_surfaces.py      # splits the scene into surfaces by how they warm
uv run scripts/draw_surfaces.py         # draws the surfaces
```

## Shrinking, the magnifier and the video

To shrink the model you need the [TensorRT 11.5](https://developer.nvidia.com/tensorrt) zip from NVIDIA. Its tools go into an environment of their own, apart from training (PowerShell):

```powershell
$env:TENSORRT_DIR = "...\TensorRT-11.5.0.63"
$env:UV_PROJECT_ENVIRONMENT = ".venv-trt"
uv sync --extra train --extra tensorrt
uv pip install --python .venv-trt "$env:TENSORRT_DIR\python\tensorrt-11.5.0.63-cp312-none-win_amd64.whl"
uv run --no-sync scripts/shrink.py          # 32, 16 and 8-bit versions, half an hour
uv run --no-sync scripts/look_shrunk.py     # the versions look at the measured frames
uv run --no-sync scripts/measure_shrunk.py  # how the map changes
uv run --no-sync scripts/draw_shrunk.py     # draws the change on the map
uv run --no-sync scripts/measure_device.py  # the C++ program; build it first
uv run --no-sync scripts/look_twice.py      # shows the weakest area to the model again, enlarged
uv run --no-sync scripts/measure_twice.py   # the magnifier's gain and its controls
uv run --no-sync scripts/explain_twice.py   # why it did not help on warm days
uv run --no-sync scripts/draw_twice.py      # the map before and after
uv run --no-sync scripts/walk_drawn.py      # the person walking in the video; the C++ program draws the boxes
uv run --no-sync scripts/draw_video.py      # the video; needs ffmpeg
uv run --no-sync scripts/draw_overview.py   # the four pictures in the README
```

The four with `twice` in their names are for the magnifier. They do not need TensorRT, but they use the boxes saved while shrinking. The last three make the video and the picture in the README.

## The C++ program

How to build and run it is described in [cpp/README.md](../cpp/README.md) (in Turkish).

## What I used

| Tool | What for |
|---|---|
| Python 3.12, [uv](https://docs.astral.sh/uv/) | Code and environment |
| PyTorch 2.11, [Ultralytics](https://github.com/ultralytics/ultralytics) | Training a pretrained YOLO26n on a single class (person). The two runs took 2 hours 42 minutes in total on an 8 GB RTX 4060 Laptop GPU |
| NumPy, SciPy | Matching boxes, recall and confidence intervals, cutting people out and placing them |
| requests | Downloading only the needed frames from inside the zip |
| TensorRT 11.5, NVIDIA ModelOpt | Shrinking the model to 16 and 8 bits and compiling it for the GPU |
| C++20, CUDA, CMake | The [program](../cpp/README.md) that runs the model without Python |
| Matplotlib | Charts |
| OpenCV, Pillow, [ffmpeg](https://ffmpeg.org/) | The video |
| pytest, Ruff, GitHub Actions | Tests and code checks on every push |
| `kapi.toml`, `run.json` | Conditions are written before measuring; every result is stored with the commit that produced it |

**Methods:** two-fold cross-validation, day-level bootstrap, simultaneous confidence intervals when comparing many hours at once, power analysis on made-up data (how small a gap the gates can see), a check for a confounder, a simple distance-only guess as the baseline the map has to beat, a control test for the pasting itself, INT8 quantization, a paired comparison of the same people in two versions of the model, a second look at the enlarged weakest area (crop and zoom), and keeping the days used for tuning out of the measurement.

## Folders

| Path | Contents |
|---|---|
| `src/korsaat/` | `ltd.py` dataset and partial download, `recall.py` recall by hour, `temperature.py` recall by temperature, `scene_map.py` the map and its test, `surfaces.py` the scene split by how it warms, `scene.py` the empty scene and what stands in front, `placement.py` cutting a person out and placing them, `shrunk.py` comparing two versions on the same people, `second_look.py` where to zoom in and how to join two looks, `stats.py` confidence intervals, `runs.py` measurement records |
| `scripts/` | Download, training, measuring and drawing. `gate_power.py`, `temperature_power.py`, `map_power.py` and `placement_power.py` compute how small a gap the gates can see |
| `cpp/` | The C++ program that runs the model with TensorRT, without Python; under its own MIT license |
| `tests/` | Tests |
| `kapi.toml` | Conditions for continuing |
| `runs/` | The record of every measurement (`run.json`) |
| `docs/` | [results.md](results.md): all the numbers, conditions and limits. In Turkish: how the map and the placement work, in pictures; the diary; the measuring rules; one page on who this is for |

## Data and sources

- **Data:** [LTDv2](https://huggingface.co/datasets/vapaau/LTDv2), Parola et al., 2025 ([paper](https://doi.org/10.36227/techrxiv.175339329.95323969/v1)). Licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), so no commercial use. The dataset's files are not in this repository; the script downloads them from the source. The scene behind the maps was made from those frames: the median of one daytime frame per day, with no people in it. The step-by-step pictures also show three real frames; there are no real people in them either, the ones you see are drawn. The video shows no real frame: its scene is again the median of the days, the walking person is drawn, and the people in the footage appear only as dots. For that reason neither the pictures nor the video can be used commercially.
- **Model:** YOLO26n, Ultralytics, AGPL-3.0. The trained weights are not in the repository.
- **Code:** AGPL-3.0, see [LICENSE](../LICENSE). The training and measuring scripts use Ultralytics, which has the same license. The `cpp/` folder is separate, under the [MIT](../cpp/LICENSE) license.
- **TensorRT and CUDA:** NVIDIA's proprietary software. None of its files are in this repository.
