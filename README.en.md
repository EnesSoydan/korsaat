# KörSaat

Where does a thermal security camera miss people? I mapped its blind spots from 181 days of footage.

[Türkçe](README.md) | **English**

[![Short animation. A drawn person walks away from the camera through the empty harbour. Up close the model finds them with a blue box; far away it does not. Then the blind-spot map appears](docs/demo.gif)](https://enessoydan.github.io/assets/projects/korsaat_demo.mp4)

[▶ Watch the video](https://enessoydan.github.io/assets/projects/korsaat_demo.mp4) (52 seconds, no sound). The walking person is drawn; the boxes are the decisions of the C++ program.

## How I did it

![Four pictures. 1, footage: the empty harbour scene, 181 days, fixed camera. 2, count: the people in the footage as dots, blue found, orange missed. 3, map: the percentage found in each cell, blind cells in white frames. 4, program: the C++ program has boxed the drawn person](docs/steps.jpg)

1. **Footage.** A fixed thermal camera that watched a harbour in Denmark for eight months. Every day was measured by a model that had never seen it in training.
2. **Count.** One question for each person: did the model find them or miss them?
3. **Map.** I split the image into cells and turned the share of people found into colour.
4. **Program.** I shrank the model and ran it without Python, with C++ and TensorRT.

**Tools:** Python, PyTorch, YOLO26n, TensorRT, C++20, CUDA, NumPy, SciPy, OpenCV, GitHub Actions

## What I found

- **5 of 97 cells are blind on cold days, 10 on warm days.** More than half of the people passing there are missed ([both maps side by side](docs/map.png)).
- **Distance matters most.** The model finds 94.3% of near people and 54.5% of far ones.
- **But it is not only distance.** One of the blind cells is close to the camera, at the foot of the pole.

| Held up | Did not |
|---|---|
| The map made from half of the days holds on the other half | I could not show that the misses change enough with the hour |
| People I placed into the image show mostly the same weak spots | I could not separate the effect of temperature from the year; I loosened that condition and went on |
| Shrinking the model to 8 bits did not break the map | I could not find blind spots without looking at the labels |
| The C++ program keeps up with the camera: 95 of 100 frames take under 17.9 ms | Enlarging the weakest area helped only on cold days |

I wrote the conditions before measuring. The reasons, all the numbers, the confidence intervals and the limits are on the [results page](docs/results.md).

## Try it

You need [uv](https://docs.astral.sh/uv/). The tests need neither the data nor a GPU.

```bash
git clone https://github.com/EnesSoydan/korsaat
cd korsaat
uv sync
uv run pytest
```

To repeat the measurement and build the C++ program, see the [setup page](docs/setup.md).

## More

[Results](docs/results.md) · [Setup](docs/setup.md) · in Turkish: [the steps in pictures](docs/nasil-calisiyor.md), [diary](docs/gunluk.md), [measuring rules](docs/tasarim.md), [C++ program](cpp/README.md)

"Kör saat" is Turkish for "blind hour".

**Data:** [LTDv2](https://huggingface.co/datasets/vapaau/LTDv2) (Parola et al., 2025), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); the pictures and the video cannot be used commercially either. None of them shows a real person. **Code:** [AGPL-3.0](LICENSE), the `cpp/` folder is [MIT](cpp/LICENSE).
