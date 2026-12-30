# Data card

No data set is in this repository. Everything goes to `data/`, which git ignores.

## SoccerTrack v2: football
- **What:** ten full matches of university teams, filmed by a fixed panoramic camera, with player
  positions and events. The players agreed to be filmed, and are not named.
- **Source:** [atomscott/soccertrack-v2](https://huggingface.co/datasets/atomscott/soccertrack-v2) on
  Hugging Face. You have to sign in and accept the conditions there. Revision `325bd4c` was the
  latest when it was downloaded on 2026-12-27.
- **Licence:** CC BY 4.0. Cite Scott et al., *SoccerTrack v2*, [arXiv:2508.01802](https://arxiv.org/abs/2508.01802).

Put these files under `data/raw/soccertrack_v2/`, with the same paths as in the data set (7.7 GB):

| Files | For |
|---|---|
| `bas/<match>/*_12_class_events.json`, `raw/<match>/*_tracker_box_data.xml`, `ball/<match>_*.npz` of 118575 and 117093 | `evaluate_attacks.py` |
| all of `raw/118575/` and `videos/118575/118575_panorama_1st_half.mp4` | the video, pitch and offside measurements |
| `raw/117093/117093_keypoints.json` and `videos/117093/117093_panorama_1st_half.mp4` | `evaluate_video.py --match 117093`, the second match |
| `mot/clips/118575.mp4` | `evaluate_video.py` without `--video`, a clip of 4 minutes |

### How the matches are used
| Match | Use |
|---|---|
| 118575 | limits and settings are chosen on it, so its results are optimistic |
| 117093 | no number is chosen on it, but its first result led to leaving out people at the far touchline, so it is no clean test of that |
| 128057, 132831 | the official test matches: not used for anything |

The pictures of `evaluate_camera.py` are all cut from the first half of 118575 with one calibration,
which is itself about 0.5 m off at the marked points (median).

## City clip: counting
- **Video:** `data/raw/city.mp4`, clip 34265 of [Mixkit](https://mixkit.co/free-stock-video/): 720p, 24 images per
  second, 19.8 s, fixed camera. Read the licence there; the video is not redistributed here.
- **Reference count:** `eval/city_truth.csv`, 142 vehicles crossing the line `0 0.65 1 0.65`: time, class
  and direction. An AI assistant counted them from the frames before the detector was run. Nobody has
  checked it yet; `tools/label_count.py` makes a new one by hand.
- imgsz 960 was chosen on this same clip.

## Sample traffic video
The count test in `CLAUDE.md` uses `vehicles.mp4` of the `supervision` package. Its licence was not
found, so no picture of it is published here. From inside `data/raw`:
```bash
uv run --no-project --with supervision python -c "from supervision.assets import VideoAssets, download_assets; download_assets(VideoAssets.VEHICLES)"
```
