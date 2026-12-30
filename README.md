# match-vision

Football video analysis that says how often it is wrong. Three tools share one Python package:

- **Attack clips.** Give it the video of a whole match from a fixed panoramic camera. It finds the
  attacks and cuts each one into a clip, with a virtual camera that follows the play. A review page
  keeps, drops and trims the clips.
- **Offside from one picture.** Tap the attacker. It finds the pitch, the two teams and the last
  defender, and answers *offside*, *not offside*, or *too close to call*, with the margin of error.
  It also runs inside the browser, without a server: <https://offside-line.vercel.app>
- **Vehicle counting.** Counts vehicles that cross a line in a traffic video, with a live dashboard.

The pages for football are in Arabic.

![An attack followed by the virtual camera](docs/clip.gif)

*An attack that was found and cut from the panorama. Colours are reduced for the GIF.*

![The offside check](web/example/card.jpg)

*The offside check: the line of the last defender and the line of the attacker.*

Pictures: SoccerTrack v2, Scott et al., CC BY 4.0, cropped and drawn on.

## Results
Nothing was trained: the detector is YOLO11n as published ([model card](docs/model.md)). Every number
below comes from the command next to it, on the data described in [docs/data.md](docs/data.md).

| What | Result | Conditions | `python tools/...` |
|---|---|---|---|
| Players found within 3 m of their true place | 89.2% of 316,140 | 14,370 images, one half (118575) | `evaluate_video.py --video ...` |
| Shots, goals and crosses inside the clips | 26 of 31; 27% by chance | the same half; the rule was tuned on it | the same |
| The same with 5 s or more of build-up | 24 of 31 | the same; 13.2 of 47.9 minutes to watch | the same |
| Attack rule on a match not used for tuning | 72 of 73; 45% by chance | 117093, **true positions, not video**, fixed limits | `evaluate_attacks.py` |
| Pitch found by itself in one picture | 51 of 70, none over 5 m off | views cut from one match, 40 of them moved to TV places | `evaluate_camera.py tv 40 13` and `here 30 13` |
| Mistake in the offside gap in those 51 | 0.11 to 0.12 m, median | places on the ground, not parts of the body | the same |
| Vehicles counted | 118 of 142 at imgsz 640; 134 at 960 | one 20 s clip; 960 was chosen on it | `evaluate_count.py` |
| The same as precision, recall, F1 | 100%, 83.1%, 90.8% at 640; 100%, 94.4%, 97.1% at 960 | the same; the class may be wrong. By chance F1 is 65% and 68% | the same |
| Counting speed, from the file to the saved video | 37.6 to 40.2 FPS at 640; 35.1 to 37.8 at 960 | the same clip, 720p; four runs each on a GTX 1650, other programs open but quiet | `benchmark.py --source data/raw/city.mp4` |

*By chance* means the same clips, or the same count, at wrong times. For the vehicles it is high because the road is
busy: seven cross every second, and a pair may be 0.3 s apart.

### What these numbers do not say
- Almost everything is from **one match and one camera**. The video part has not been measured on a
  second match. It is sensitive: moving the crop of the picture by 3 rows changed 26 of 31 to 28.
- Only 20 of the 84 times that the ball was in the last third for 2 seconds or more are found. It is
  made for the ones that end in a shot or a cross.
- The offside check was not compared with decisions of referees or VAR. One camera does not replace VAR.
- The reference count of the vehicles was made by an AI assistant from the frames, and nobody has
  checked it yet. The six wrong classes at 640 are all between car, bus and truck.

More on the offside check, and where it fails: [web/README.md](web/README.md).

## Install
Needs [uv](https://docs.astral.sh/uv/) and Python 3.12. Developed on Windows with a GTX 1650 (4 GB).
```bash
uv sync --extra cu128          # NVIDIA GPU; without one: uv sync --extra cpu
.venv/Scripts/python tools/download.py    # the detector, 5.6 MB
```
On Linux and macOS write `.venv/bin/python`. Do not use a plain `uv run`: it leaves the extra out and
replaces PyTorch.

## Use
```bash
.venv/Scripts/python -m uvicorn match_vision.api:app
```
| Page | |
|---|---|
| <http://127.0.0.1:8000/new> | upload a match, mark the pitch on one picture, get the clips |
| <http://127.0.0.1:8000/review> | keep, drop and trim the clips, and download them |
| <http://127.0.0.1:8000/offside> | offside from a picture or a video |
| <http://127.0.0.1:8000/> | vehicle counting |

The server has no login. It answers only to this computer; do not put it on the internet.

### Without the server
One command, `predict`; what it does follows from the file:
```bash
.venv/Scripts/python -m match_vision predict web/example/now.jpg                      # a picture: numbers everybody
.venv/Scripts/python -m match_vision predict web/example/now.jpg --attacker 3         # offside or not
.venv/Scripts/python -m match_vision predict traffic.mp4                              # a video: counts vehicles
.venv/Scripts/python -m match_vision predict match.mp4 --keypoints keypoints.json     # a match: cuts the attacks out
```
The second one prints, for the picture that is in this repository:
```
offside: the attacker is 2.9 m nearer to the goal than the last defender, give or take 0.99 m
  attacker 3, defender 12
  runs/predict/now/offside.jpg; look whether the drawn pitch lies on the real lines
```
Results go to `runs/predict/NAME`: `result.json`, and a drawn picture, or a drawn video with `events.csv`. The clips
of a match go to `runs/clips/NAME`, where the review page finds them.

`keypoints.json` holds marked points of the pitch, `{"(x metres, y metres)": [x pixel, y pixel], ...}`, with y from the
far touchline; the page `/new` makes the same file by clicking. `tools/count_vehicles.py` counts with every setting as an option, and from a webcam.

### Settings
[configs/default.yaml](configs/default.yaml) lists every setting with its usual value. Put the ones you want
to change in a file of your own:
```bash
.venv/Scripts/python tools/count_vehicles.py --source traffic.mp4 --config my.yaml --imgsz 960
```
An option on the command line wins over the file, and a misspelled or impossible value stops the program.
The server reads the file named in the variable `MATCH_VISION_CONFIG`; the counting page still sends its own line.
The results above are for the usual values.

## Measure again
Get the data first: [docs/data.md](docs/data.md).
```bash
.venv/Scripts/python tools/evaluate_video.py --video data/raw/soccertrack_v2/videos/118575/118575_panorama_1st_half.mp4
.venv/Scripts/python tools/evaluate_attacks.py --tune 118575 --test 117093
.venv/Scripts/python tools/evaluate_camera.py tv 40 13
.venv/Scripts/python tools/evaluate_camera.py here 30 13
.venv/Scripts/python tools/count_vehicles.py --source data/raw/city.mp4 --config configs/city.yaml --out runs/city
.venv/Scripts/python tools/evaluate_count.py --truth eval/city_truth.csv --pred runs/city/events.csv --until 19.6 --tolerance 0.3
```
The first run on the video took 18 minutes on a GTX 1650 that was also busy with other programs; the detections are then kept in `runs/`.

Every `evaluate_` tool takes `--json FILE`, which saves the numbers with what they were made with: the
command, all settings, the commit, the versions of the packages, the GPU, and a fingerprint of each input
file. `count_vehicles.py` always writes the same into its `summary.json`.

## How the clips are found
1. **Detect.** YOLO11n on 5 images per second, 4096 pixels wide: far players are small.
2. **Place.** The pixels of the feet become metres. A panorama bends straight lines, so the bend is
   fitted together with a homography, on marked points of the pitch.
3. **Decide.** The signal is the average place of all players along the pitch. The 14% of the match in
   which it is nearest to a goal are attacks. A second, lower limit ends an attack, so that one attack
   is not cut into pieces.
4. **Cut.** The virtual camera follows the players nearest to the goal, and zooms in on the far side.

## Code
`src/match_vision` is the package, with a folder for each program (`clips`, `offside`, `counting`) and
`detection` for the detector they share. `tools` are the commands, `tests` the tests, `web` the parts of the
static offside page. [CLAUDE.md](CLAUDE.md) says what each module does; [CONTRIBUTING.md](CONTRIBUTING.md)
how to change something.

## Licence
[AGPL-3.0](LICENSE), as the detector is [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics),
also AGPL-3.0. The match data is SoccerTrack v2 (CC BY 4.0) and is not part of this repository, except for
the pictures above and in `web/example`.
