# KörSaat

Where does a thermal security camera miss people? I mapped it from 181 days of footage. People I placed into the image myself show mostly the same spots.

[Türkçe](README.md) | **English**

![Short animation. A drawn person walks away from the camera through the empty harbour. Up close the model finds them with a blue box; behind the pole and at the far end of the scene it does not. Then the map for warm days appears: ten blind cells, most of them at the far end](docs/demo.gif)

[Download the full video](docs/demo.mp4?raw=true) (52 seconds, no sound, 3.4 MB). The walking person is drawn; the boxes are the decisions of the C++ program. The numbers on the map are the share of real people found among those who passed through a cell.

> [!NOTE]
> **The work on this scene is finished.** I wanted a map that shows where a camera misses people, without sending anyone to the site. The map is there, and it holds on days it has not seen; people I placed into the image show mostly the same weak spots. Shrinking the model to 8 bits did not break the map. A C++ program makes the same decisions as Python at camera speed.
>
> **What did not work is here too.** I could not show that the misses change enough with the hour. The temperature gate was missed narrowly; I loosened one of its conditions and went on, and the reason is [below](#were-the-conditions-met). I could not tell whether a place is weak without looking at its labels. Enlarging the weakest area and showing it to the model again helped on cold days, not on warm days.
>
> To try the method on another scene I need footage of my own, from a place where I have permission to film.

![Two maps over the same scene, for cold and warm days. The numbers are the share of people found among those who passed through a cell. The lowest are at the top left, the far end of the scene: 18 to 41 percent in the blind cells on cold days, 9 to 34 percent on warm days. On warm days one of the blind cells is close to the camera, at the foot of the pole: 25 percent. The other cells around the pole are also lower than their neighbours. At the bottom right most people are found](docs/map.png)

"Kör saat" is Turkish for "blind hour". The design notes, the diary and the code comments are in Turkish; names in the code are in English.

## The idea

Security cameras are checked with a [walk test](https://www.farsight.co.uk/blog/the-walk-test-why-cctv-testing-matters/): someone walks through the scene and you see whether the alarm goes off. That only tells you about that hour and that weather.

A thermal camera sees heat, not light. When the sun warms the ground, a person may stand out less from their surroundings. If that is true, the camera should have blind hours: it should miss in the afternoon the person it finds at night. KörSaat aims to map those hours and places without sending anyone to the site.

So the first question was: **what share of the people who are really there does the model find, and what does that share depend on?**

![Sketch: near and middle people are boxed as found, two of the four far people are missed, and a warm engine triggers a false alarm](docs/measure.svg)

The share of people found is called **recall**.

## How it works

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/flow-dark.png">
  <img src="docs/flow.png" alt="Flow. 1, data: from the labels (181 days, 373,149 frames), 1,290 frames per hour of day are chosen, 30,960 in total, and only those are downloaded from a 48 GB zip. 2, training and measuring: model A is trained on the A days, model B on the B days; each measures the other group's days and the result is compared with the labels. 3, decision: neither the hour gate nor the temperature gate is passed; the limit on the year gap is raised from 7.5 to 10 points and the project goes on. 4, map: the image is split into 86 cells, the maps for cold and warm days are tested on days they have not seen, and the gate is passed; 4 cells are blind on cold days and 8 on warm days. 5, placed people and rarely walked places: a person cut from the footage is put somewhere else and the control test is passed; placed people give the same weak spots, and the gate is passed; with 10,454 more frames 11 cells join the map, 97 in all. 6, device: the model's numbers are rounded to 16 and 8 bits, the map stays the same, and the gate is passed; the C++ program makes the same decisions as Python at camera speed, and the gate is passed. 7, magnifier: the weakest area, chosen by the map, is enlarged twice and shown to the model again; in the weak places more people are found on cold days but not on warm days, and the gate is not passed.">
</picture>
</p>

1. **Frame selection.** The data comes from a fixed thermal camera that watched a harbour in Denmark for eight months ([LTDv2](https://huggingface.co/datasets/vapaau/LTDv2)). There is little footage between 01:00 and 05:00. If the model saw less of those hours, I would mistake a training problem for a camera problem, so I took the same number of frames from every hour.
2. **Partial download.** The frames sit in a single 48 GB zip. The script reads the index at the end of the zip first, then asks only for the chosen frames. With the labels, that is about 2.6 GB; the frames of the rarely walked places add 511 MB.
3. **Two-fold cross-validation.** Frames from the same day look very much alike, so a model that saw a day in training knows it by heart. I split the days into A and B and trained two models with the same settings. Every day was measured by the model that had never seen it.
4. **Comparison with the labels.** A person counts as found when the model's box overlaps the label's box enough (IoU of at least 0.5). The model's confidence threshold is 0.25 everywhere.
5. **Equal terms.** A distant person is small in the image and hard to find. To keep an hour from looking bad only because more people passed far away, I held the mix of near, middle and far people constant across hours.
6. **Confidence intervals.** Frames from the same day are not independent trials, so the intervals come from resampling days, not frames (bootstrap).
7. **Map.** I split the image into cells of 24×24 pixels and counted each person in the cell where their feet are. 86 cells had people on enough separate days. I tested the map made from half of the days on the other half, and had it compete there with a guess that knows only distance. For rarely walked places I later downloaded 10,454 more frames with the same rule; 11 more cells joined that way. They have a dot in the corner.
8. **Placement.** I cut a person out of the footage, put them somewhere else in a frame from the same minute, and looked at whether the model finds them. The pole and the cables stay in front of placed people too. To make sure a loss does not come from the pasting itself, I ran a control test first: I shrank the near view of a person and put it in place of the same person's far view. The model found it 2.1 points [1.5, 2.7] more often than the real one; my limit was 5 points.
9. **Shrinking.** I rounded the model's numbers from 32 bits to 16 and 8 and compiled it for the GPU with TensorRT. Every version looked at all the frames of the map, and I counted the same people in each. In each version I chose the confidence threshold again so that false alarms stay equal.
10. **Magnifier.** I enlarged the weakest area of the map twice and showed it to the same model again. For far people I took the mean of the two confidence scores. I chose the area from one half of the days and tested it on the other half. The 18 days on which I tuned the method are left out of the measurement.
11. **Gate.** I wrote the numbers needed to continue into [kapi.toml](kapi.toml) before measuring. I loosened one of them after seeing the result; which one and why is [below](#were-the-conditions-met).

Every step of the map and the placement, with the operations applied to the images, is shown in pictures in [docs/nasil-calisiyor.md](docs/nasil-calisiyor.md). All the rules and the reasons for them are in [docs/tasarim.md](docs/tasarim.md). Both are in Turkish.

## Results

Square brackets are 95% confidence intervals: the range where the true value may lie.

### Where does it miss people?

- **Most blind spots are at the far end of the scene.** More than half of the people are missed in 5 cells on cold days and in 10 cells on warm days. The five cells that are blind on cold days are blind on warm days too. All of them have a white frame on the [map above](docs/map.png).
- **One is close to the camera.** In the cell at the foot of the pole only 25% [15, 39] of the people are found on warm days. People who look equally tall are found 69 points [54, 79] more often elsewhere.
- **The map holds on days it has not seen.** I tested this with the first 86 cells. I took the worst fifth of the cells on one half of the days and looked at them on the other half. There, 59.3% [56.6, 62.0] of the people were found on cold days and 42.4% [39.4, 45.6] on warm days. In the best fifth it was 96.9% [95.5, 98.0] and 94.9% [92.8, 96.5].
- **Distance does not explain everything.** Some cells are worse than other places at the same distance. I chose these on one half of the days and measured them on the other half too: they are 13.2 points [10.7, 15.7] behind on cold days and 15.6 points [12.7, 18.6] behind on warm days. Most are around the pole, and some are behind the cables.

![Two maps with the share of distance removed, for cold and warm days. The numbers say how many points a cell differs from other places at the same distance. On both maps it is worse around the pole and behind the cables, by 11 to 69 points, the most at the foot of the pole on warm days. A few cells are 10 to 14 points better](docs/map-equal-distance.png)

### Do placed people show the same places?

![Four maps over the same scene: real people on the left, placed people on the right; cold days on top, warm days below. In all four the lowest numbers are at the top left, the far end of the scene. In the blind cells, 30 to 41 percent of real people and 20 to 40 percent of placed people are found on cold days, 10 to 34 and 2 to 40 percent on warm days](docs/placed.png)

- **Mostly, yes.** I placed 66,758 people over 86 cells. 3 of the 4 cells that are blind on cold days and 7 of the 8 that are blind on warm days came out blind with placed people too.
- **Trust the order, not the single percentages.** In most cells placed people are a few points easier to find than real ones; in the farthest row of the scene they are harder.
- **Guessing without labels did not work.** I took each person's place and height from the labels of people who really walked there. Where nobody walks, there are no labels. When I took the place and height from the slope of the ground alone, I could not show that the map beats a guess that knows only distance. What is missing is how much of a person would be visible at each spot. I also tried to read this from how the scene warms up during the day: road, walls and pole separated well, but it was not enough to tell where a person would be hidden ([log, in Turkish](docs/gunluk.md)). So I did not guess the rarely walked places; I downloaded more frames and measured them with the real people who passed there.

### Does the map change when the model shrinks?

On small devices the numbers inside a model are rounded from 32 bits to 8 (INT8). The model gets smaller but loses some detail. Usually only the average loss is reported. I looked at where on the map the loss gathers: I counted the people who pass through the 97 cells of the map with the original model and with the 8-bit version.

![Four maps over the same scene; the numbers are the change, in points, in the share of people the 8-bit model finds. Top row, same threshold: on warm days the losses gather at the far end of the scene, between 1 and 4 points. Bottom row, threshold chosen again: losses are 1 or 2 points and scattered; the largest change is a gain of 7 points in a single cell on cold days](docs/small-model.png)

- **The map stayed the same.** The share of people found changed by 0.2 points [0.0, 0.4] on cold days and 0.0 points [-0.2, 0.2] on warm days. The cell that lost the most lost 2.4 points [0.6, 5.2]. The blind spots are the same too; in one cell the interval moved just past the 50% limit while the rate stayed the same.
- **The people it finds are not exactly the same.** Out of every 100 people about 1 is now missed and about 1 is newly found; the two cancel out.
- **The confidence threshold had to be chosen again.** Shrinking lowers the model's confidence scores a little. With the threshold left at 0.25, warm days would have shown a loss of 0.6 points [0.4, 0.7], and 1.0 points [0.6, 1.4] more in the places that were already weak. I chose the threshold again so that false alarms match the original model, on days that model does not measure.
- **The C++ program makes the same decisions as Python.** I wrote a small [program](cpp/README.md) that runs the model without Python. It made the same decision as the measurement in Python for all but 3 of 314,779 person labels. It finished 95 out of 100 frames, from reading the image to writing the boxes, in under 17.9 milliseconds; 30 frames per second needs 33.
- **On this GPU 16 bits are faster.** The model step took 6.7 milliseconds in 8 bits and 5.3 in 16 bits. 8 bits are expected to pay off on small devices, which I have not tried. On this card the program runs the 16-bit version.

### Can zooming in close the blind spots?

In the weakest places a missed person is often only 4×10 pixels. So I took the weakest area of the map, a quarter of the frame, enlarged it twice and showed it to the same model again. There is no new training. I measured the result on the 163 days I had not used for tuning the method.

![Four maps over the same scene: one look on the left, with the magnifier on the right; cold days on top, warm days below. On cold days the four blind cells at the top left recover by 4 to 10 points and the number of blind cells drops from 5 to 3. On warm days the cells at the top left gain a few points while those to the right of the pole lose some, and the number of blind cells rises from 10 to 13](docs/second-look.png)

- **On cold days, partly.** The share of people found in the weakest cells rose from 54.5% to 59.7%, by 5.1 points [4.0, 6.2]. The number of blind cells fell from 5 to 3.
- **On warm days, no.** The same share fell from 37.7% to 36.6%, by 1.1 points; the change is -1.1 [-2.5, 0.2]. The number of blind cells rose from 10 to 13. My condition was a gain in both; it was not met, so I did not add the magnifier to the program.
- **What is missing is heat difference, not pixels.** Only people who stand out clearly from their surroundings (by at least 40 of 255 gray levels) gain: 5.2 points [4.1, 6.4]. For the others the gain is close to zero. In the weak places 65% of the people stand out clearly on cold days and 42% on warm days. Zooming in adds pixels, not heat difference; enlarging the whole frame did not clearly help on warm days either.
- **The gain comes from enlarging.** A second look at the same area without enlarging gave 0.3 points [-0.1, 0.8]; enlarging the wrong area gave 0.0 [-0.1, 0.0].
- **One confidence threshold does not suit both kinds of weather.** While the total stayed about the same, false alarms rose by 8% on cold days and fell by 12% on warm days. With false alarms held equal within each, the gain would have been 3.7 points [2.6, 4.8] on cold days and 1.4 points [0.0, 2.8] on warm days.
- **Switching it on only in the cold is not enough either.** With the threshold chosen from the cold frames of the preparation days, the gain on cold days is 2.7 points [1.5, 3.8]; its lower end is below the 2 points I asked for. I have used all the labelled days, so there are no new ones to test this on.

I looked at the heat difference, the single threshold and the cold-only idea after seeing the result; none of them entered the decision.

### Distance, temperature, hour

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/summary-dark.png">
  <img src="docs/summary.png" alt="Share of people found. It falls from 94.3 to 54.5 percent with distance and from 85.3 to 70.4 percent with air temperature; the hours are closer together">
</picture>
</p>

- **Distance matters most.** The model finds 94.3% [93.1, 95.3] of near people and 54.5% [52.1, 56.9] of far ones.
- **It finds fewer people on warm days.** Recall is 85.3% [83.6, 87.1] below 1 °C and 70.4% [68.4, 72.5] at 15 °C and above. I cannot tell how much of that comes from temperature; the next section explains why.
- **The hours are closer together.** The two hours whose difference is most certain are 22:00 and 09:00: 83.3% [81.1, 85.5] and 74.5% [70.9, 77.9].

More detailed charts, in Turkish: [by hour](docs/saatler.png), [by temperature](docs/sicaklik.png). Records: [map](runs/20261224-014514-harita/run.json), [rarely walked places](runs/20261224-205033-seyrek-olcum/run.json), [small model](runs/20261224-233743-kucuk-model/run.json), [C++ program](runs/20261224-235533-cihaz/run.json), [magnifier](runs/20261225-071921-buyutec/run.json), [why it failed on warm days](runs/20261225-111532-buyutec-neden/run.json), [the drawing in the video](runs/20261225-120005-yuruyen-cizim/run.json), [placement](runs/20261224-025921-yerlestirme/run.json), [control test](runs/20261224-025345-kontrol/run.json), [hours](runs/20261223-224701-saatler/run.json), [temperature](runs/20261223-233549-sicaklik/run.json).

## Were the conditions met?

I had written the conditions for continuing before seeing any result. When the first gate failed, I asked one more question before closing the project: maybe what matters is not the hour but the air temperature. The third gate is for the map itself, the fourth for people placed into the image, the fifth and sixth for rarely walked places, the seventh and eighth for the smaller model and the C++ program, the last one for the magnifier. I wrote their conditions before measuring too.

| Gate | Condition | Result |
|---|---|---|
| 1.&nbsp;Hour | Lower end of the gap between two hours is at least 10 points | 8.8 points [1.7, 15.9]. **Not met** |
| 2.&nbsp;Temperature | Lower end of the gap between the coldest and warmest weather is at least 10 points | 14.9 points [11.2, 18.6]. **Met** |
| 2.&nbsp;Temperature | At the same temperature, 2020 and 2021 differ by at most 7.5 points | 7.85 points [-1.4, 17.1]. **Not met** |
| 3.&nbsp;Map | The two halves of the days must rank the cells alike, with an agreement of at least 0.6 | Cold 0.83 [0.73, 0.89], warm 0.87 [0.79, 0.92]. **Met** |
| 3.&nbsp;Map | The map must agree better than a guess that knows only distance; the lower end of the difference is above zero | Cold 0.12 [0.02, 0.22], warm 0.17 [0.09, 0.25]. **Met** |
| 4.&nbsp;Placement | The map from placed people must rank the cells like the real map, with an agreement of at least 0.6 | Cold 0.83 [0.77, 0.87], warm 0.91 [0.87, 0.94]. **Met** |
| 4.&nbsp;Placement | This map too must agree better than a guess that knows only distance; the lower end of the difference is above zero | Cold 0.086 [0.008, 0.164], warm 0.147 [0.072, 0.223]. **Met** |
| 5. No labels | F1 of at least 0.7 for finding the cells where legs are hidden, from the scene alone | 0.63. **Not met**; the rest was not tried |
| 6. Rarely walked | At least 10 of 20 rarely walked cells must join the map under the old rule, with an interval of at most 40 points | 11 cells. **Met** |
| 6. Rarely walked | The new frames must repeat the old map in the known cells, with an agreement of at least 0.75 | Cold 0.82, warm 0.91. **Met** |
| 7. Small model | In 8 bits the share of people found may drop by at most 2 points; the lower end of the difference is at least -2 | Lower end 0.0 points on cold days, -0.2 on warm days. **Met** |
| 7. Small model | No cell may lose more than 5 points for certain | 0 cells. **Met** |
| 8.&nbsp;Device | The C++ program must make the same decision as Python for at least 99.5% of the people | All but 3 labels. **Met** |
| 8.&nbsp;Device | 95 out of 100 frames must take at most 33 ms | 17.9 ms. **Met** |
| 9. Magnifier | More people must be found in the weak cells; the lower end of the gain is at least 2 points | 2.8 points [1.7, 3.9]. **Not met** |
| 9. Magnifier | A gain on cold and on warm days; both lower ends are above zero | Cold 5.1 [4.0, 6.2], warm -1.1 [-2.5, 0.2]. **Not met** |
| 9. Magnifier | The other cells must not get worse; the lower end of the change is at least -1 point | -0.3 points [-0.5, -0.2]. **Met** |
| 9. Magnifier | False alarms may rise by at most 5% | They fell by 1.3%. **Met** |

A gate is passed only when all of its conditions are met. The intervals in gates 2, 3 and 4 are 97.5%, because I was looking at the same data again.

**Hour.** The lower end of the interval is 1.7 points, so the true gap may be very small. This does not mean "the hours are the same". It means "I could not show that the gap is large enough".

**Temperature.** The gap is large, but all 67 of the coldest days are from 2021 and 61 of the 64 warmest days are from 2020. When the temperature changes, the year changes with it, and I cannot tell which one causes the gap. This is called a confounder. To check it, I compared the two years at the same temperature, and the gap was there too.

**Why did I go on?** The gap between cold and warm weather was large. The only condition missing for gate 2 was the gap between the years, and it broke its limit by 0.35 points. I raised that limit from 7.5 to 10 points, the smallest gap I had counted as important from the start. Because I changed the threshold after seeing the result, passing the second gate now is not evidence but a risk I take knowingly. That is why the map says "on cold and warm days", not "because of the temperature".

**Map.** The agreement says how similarly the two halves rank the cells (Spearman): 1 is the same order, 0 is no relation. The first condition says little on its own, because far people are missed on both halves of the days. In 1,000 made-up trials where the place had no effect at all, it was still met 75% [72, 78] of the time, but the whole gate was never passed. The second condition is the one that tells them apart; the warm map met it easily, the cold map only narrowly. I did not change the conditions of this gate afterwards.

**Placement.** The cold map met the second condition only just: the lower end of the difference is 0.008. I added that condition after gate 3 and before this measurement. In 1,000 made-up trials, a placement that knows only distance never passed this gate. But the gate does not show that I captured the whole effect of place; a placement that captures a quarter of it would still pass with 82% [76, 87] probability.

**Magnifier.** I tuned the method on 18 preparation days. There the gain was 4.5 points [1.5, 8.0], and even on warm days 2.0 [-0.8, 4.4]. On the 163 days where I had never tried it, it fell to 2.8 points and vanished on warm days. A method can look better than it is on the days it was tuned on; that is why I left those days out. I did not change the conditions afterwards: a small loosening would have met the first one, but for the second I would have had to accept the loss on warm days.

**Could this measurement have seen a large gap?** Yes. I tried the gates on made-up data with a known answer. If the hours were really 20 points apart, the first gate would have seen it with 88.5% [83, 93] probability. For 15 points that drops to 16% [11, 22], so I may have missed a medium-sized gap.

**What would it take to separate the effect of temperature?** Footage from the same camera in which cold and warm days repeat over more than one year. LTDv2 covers eight months; no season appears twice.

## What I used

| Tool | What for |
|---|---|
| Python 3.12, [uv](https://docs.astral.sh/uv/) | Code and environment |
| PyTorch 2.11, [Ultralytics](https://github.com/ultralytics/ultralytics) | Training a pretrained YOLO26n on a single class (person). The two runs took 2 hours 42 minutes in total on an 8 GB RTX 4060 Laptop GPU |
| NumPy, SciPy | Matching boxes, recall and confidence intervals, cutting people out and placing them |
| requests | Downloading only the needed frames from inside the zip |
| TensorRT 11.5, NVIDIA ModelOpt | Shrinking the model to 16 and 8 bits and compiling it for the GPU |
| C++20, CUDA, CMake | The [program](cpp/README.md) that runs the model without Python |
| Matplotlib | Charts |
| OpenCV, Pillow, [ffmpeg](https://ffmpeg.org/) | The video |
| pytest, Ruff, GitHub Actions | Tests and code checks on every push |
| `kapi.toml`, `run.json` | Conditions are written before measuring; every result is stored with the commit that produced it |

**Methods:** two-fold cross-validation, day-level bootstrap, simultaneous confidence intervals when comparing many hours at once, power analysis on made-up data (how small a gap the gates can see), a check for a confounder, a simple distance-only guess as the baseline the map has to beat, a control test for the pasting itself, INT8 quantization, a paired comparison of the same people in two versions of the model, a second look at the enlarged weakest area (crop and zoom), and keeping the days used for tuning out of the measurement.

## What there is so far

- **A map.** It shows where this camera misses people, and it holds beyond the days it was made from.
- **A way of testing.** I can find the camera's weak spots with people cut from the footage, without sending anyone to the site. So far only in places where people have walked.
- **Three findings.** Describing a camera with a single number is misleading: the same model finds nearly all near people and only a little more than half of the far ones. Place matters at equal distance too: more people are missed around the pole and behind the cables. One of the worst places is close to the camera, at the foot of the pole. And enlarging a far person only helps if their heat sets them apart from their surroundings.
- **A program that needs no Python.** It runs the model with C++ and TensorRT and makes the same decisions as the measurement in Python, at camera speed.
- **Reusable parts.** The measurement record (`runs.py`) and the confidence intervals (`stats.py`) moved on to my next projects.
- **A way of working.** Conditions are written before measuring, and every result is stored with the code that produced it. The one threshold that changed later is recorded with its old value and the reason.

## Limits

- One camera, one harbour, one small model. The result does not generalise to other scenes or larger models.
- The camera is long-wave infrared (LWIR). The result says nothing about mid-wave (MWIR) or ordinary cameras.
- The labels are incomplete; some very distant people are not labelled. A person the annotator could not see never enters the measurement.
- People overlapping in a crowd (56.9% [55.0, 58.8]) and people shorter than 8 pixels (15.1% [12.9, 17.5]) are left out of the numbers above and were measured separately.
- The rates on the map are per frame. A person crossing a cell appears in many frames; a blind cell does not mean that nobody passing there is ever noticed.
- Each cell on the map has its own 95% interval. A few cells may be off by chance; what I tested is the map as a whole, not single cells.
- People I place into the image have no shadow and no reflection on wet ground. Someone who should be behind a box on the quay appears in front of it.
- I measured the times on this computer's GPU (RTX 4060 Laptop) and did not try a small device. This card slows down when it has little to do; times will differ on another card.
- I measured the heat difference in gray levels of the image. It is not a difference in degrees.
- I did not measure the cause. I can say "it finds fewer people on warm days", not "because of the temperature". In sample frames I saw the pole and the cables covering people, but I do not know how much of the loss comes from that.

## Try it

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.12 itself. The tests and the summary chart need neither the data nor a GPU:

```bash
git clone https://github.com/EnesSoydan/korsaat
cd korsaat
uv sync
uv run pytest
uv run scripts/draw_summary.py   # draws the distance, temperature and hour chart
```

Repeating the measurement takes hours and needs an NVIDIA GPU:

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
```

The four with `twice` in their names are for the magnifier. They do not need TensorRT, but they use the boxes saved while shrinking. The last two make the video.

Building the C++ program is described in [cpp/README.md](cpp/README.md) (in Turkish).

## Folders

| Path | Contents |
|---|---|
| `src/korsaat/` | `ltd.py` dataset and partial download, `recall.py` recall by hour, `temperature.py` recall by temperature, `scene_map.py` the map and its test, `surfaces.py` the scene split by how it warms, `scene.py` the empty scene and what stands in front, `placement.py` cutting a person out and placing them, `shrunk.py` comparing two versions on the same people, `second_look.py` where to zoom in and how to join two looks, `stats.py` confidence intervals, `runs.py` measurement records |
| `scripts/` | Download, training, measuring and drawing. `gate_power.py`, `temperature_power.py`, `map_power.py` and `placement_power.py` compute how small a gap the gates can see |
| `cpp/` | The C++ program that runs the model with TensorRT, without Python; under its own MIT license |
| `tests/` | Tests |
| `kapi.toml` | Conditions for continuing |
| `runs/` | The record of every measurement (`run.json`) |
| `docs/` | How the map and the placement work, in pictures; diary; measuring rules; one page on who this is for. All in Turkish |

## Data and sources

- **Data:** [LTDv2](https://huggingface.co/datasets/vapaau/LTDv2), Parola et al., 2025 ([paper](https://doi.org/10.36227/techrxiv.175339329.95323969/v1)). Licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), so no commercial use. The dataset's files are not in this repository; the script downloads them from the source. The scene behind the maps was made from those frames: the median of one daytime frame per day, with no people in it. The step-by-step pictures also show three real frames; there are no real people in them either, the ones you see are drawn. The video shows no real frame: its scene is again the median of the days, the walking person is drawn, and the people in the footage appear only as dots. For that reason neither the pictures nor the video can be used commercially.
- **Model:** YOLO26n, Ultralytics, AGPL-3.0. The trained weights are not in the repository.
- **Code:** AGPL-3.0, see [LICENSE](LICENSE). The training and measuring scripts use Ultralytics, which has the same license. The `cpp/` folder is separate, under the [MIT](cpp/LICENSE) license.
- **TensorRT and CUDA:** NVIDIA's proprietary software. None of its files are in this repository.
