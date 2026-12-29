"""How well does camera.py find the pitch by itself? Pictures where the right answer is known.

    .venv\\Scripts\\python tools\\evaluate_camera.py [here | tv] [how many] [seed] [--json FILE]

The pictures are cut from the panorama of match 118575 (SoccerTrack v2, CC BY 4.0). `here`: a camera
that turns and zooms at the place of the panorama. `tv`: the grass as seen from the usual places of
TV cameras, higher and further back; only the grass is right in those, people are smeared.
The calibration that gives the right answer is itself about 0.5 m off at the marked points (median).

A gap is how much nearer to the goal one place is than another; offside is a gap. For each picture:
the mistake in the gap of pairs of places up to 5 m apart along the pitch and 30 m across it.

Close calls: pairs less than CLOSE apart. A side is named for all of them, with the share of the tries
on that side; the table tells how often such a side is right. The place of a foot is known here, so
the mistake of finding the nearest part of a body is not in it.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one thread per picture, several pictures at once
    os.environ[name] = "1"
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from match_vision.clips.players import read_pitch  # noqa: E402
from match_vision.offside import camera, scene  # noqa: E402
from match_vision.pitch import turn_y  # noqa: E402
from record import add_json, save  # noqa: E402

ROOT = Path("data/raw/soccertrack_v2")
VIDEO = ROOT / "videos/118575/118575_panorama_1st_half.mp4"
KEYPOINTS = ROOT / "raw/118575/118575_keypoints.json"
W, H = 1280, 720
OUT = Path("runs/camera_views")
CLOSE = 1.  # metres


def same_fit(saved: Path, fit: np.ndarray) -> bool:
    """A picture made with another calibration has another right answer, so it is made again."""
    z = np.load(saved)
    return "fit" in z and np.allclose(z["fit"], fit, atol=.5)  # pixels of the panorama


def views(kind: str, n: int, seed: int):
    """n pictures and, for each, the place on the grass of a grid of its pixels."""
    saved = [OUT / f"{kind}{seed}_{i:03d}.npz" for i in range(n)]
    pano = read_pitch(KEYPOINTS)
    fit = pano.pixels(np.array([[10., 10], [95, 10], [52.5, 34], [10, 58], [95, 58]]))
    if all(f.exists() and same_fit(f, fit) for f in saved):
        for f in saved:
            z = np.load(f)
            yield cv2.imread(str(f.with_suffix(".png"))), z["h"], z["people"]
        return
    from match_vision.detection.yolo import people_in_picture as find_people
    video, rng = cv2.VideoCapture(str(VIDEO)), np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    pixels, made = np.stack([x, y], -1).reshape(-1, 2), 0
    ways = {"here": ((51.2, 51.3), (-16.1, -16), (7.8, 7.9), (1, 2.4)),
            "tv": ((42, 63), (-60, -22), (10, 24), (1.2, 4.5))}[kind]
    while made < n:
        place = [rng.uniform(*w) for w in ways[:3]]
        aim = rng.uniform(4, 101), rng.uniform(22, 52)
        numbers = [np.exp(rng.uniform(*np.log(ways[3]))), *aim, *place, rng.normal(0, .008)]
        h = camera.to_picture(np.array([numbers]), W, H)[0]
        ground = np.linalg.inv(h) @ np.c_[pixels, np.ones(len(pixels))].T
        front = ground[2] * np.sign((np.linalg.inv(h) @ [W / 2, H / 2, 1])[2]) > 1e-9
        metres = np.where(front, ground[:2] / ground[2], 1e4).T
        on = (metres[:, 0] > -8) & (metres[:, 0] < 113) & (metres[:, 1] > -3) & (metres[:, 1] < 78)
        if on.mean() < .55:
            continue
        source = np.full((len(pixels), 2), -1, np.float32)
        source[on] = pano.pixels(turn_y(metres[on]))
        video.set(cv2.CAP_PROP_POS_FRAMES, int(rng.uniform(200, 60000)))
        maps = source.reshape(H, W, 2)
        image = cv2.remap(video.read()[1], maps[..., 0], maps[..., 1], cv2.INTER_CUBIC)
        people = find_people(image)
        cv2.imwrite(str(saved[made].with_suffix(".png")), image)
        np.savez(saved[made], h=h, people=people, fit=fit)
        made += 1
        yield image, h, people


def look(job: tuple) -> tuple:
    cv2.setNumThreads(1)
    image, h, people = job
    found = camera.locate(image, people)
    if found is None:
        return None, None, None, None, None, None
    p = np.stack(np.meshgrid(np.linspace(60, W - 60, 14), np.linspace(130, H - 20, 12)), -1).reshape(-1, 2)
    truth = cv2.perspectiveTransform(p[None], np.linalg.inv(h))[0]
    on = (truth > 0).all(1) & (truth < [camera.LENGTH, camera.WIDTH]).all(1)
    truth, mine = truth[on], found.metres(p[on])
    a, b = np.random.default_rng(1).integers(0, len(truth), (2, 5000))
    near = (abs(truth[a] - truth[b]) < [5, 30]).all(1)
    a, b = a[near][:600], b[near][:600]
    gap = abs((mine[a] - mine[b])[:, 0] - (truth[a] - truth[b])[:, 0])
    x = np.stack([cv2.perspectiveTransform(p[on][None], np.linalg.inv(o))[0, :, 0] for o in found.others])
    sure = np.quantile(abs((x[:, a] - x[:, b]) - (x[0, a] - x[0, b])), .95, axis=0)  # the margin given to the user
    real = (truth[a] - truth[b])[:, 0]
    some = np.flatnonzero((abs(real) < CLOSE) & (abs(real) > .001))[:150]
    rng = np.random.default_rng(2)
    ways = np.arange(scene.TRIES) % len(x)
    share = np.array([((x[ways, a[i]] - x[ways, b[i]] + scene.GRASS * rng.normal(0, 1, scene.TRIES)) > 0).mean() for i in some])
    calls = np.c_[np.maximum(share, 1 - share), (share > .5) == (real[some] > 0), abs(real[some])]
    return found.miss, found.lead, np.median(np.hypot(*(mine - truth).T)), np.quantile(gap, [.5, .95]), (
        [(gap < np.hypot(sure, 2 * scene.GRASS) * k).mean() for k in (.5, .7, 1, 1.4, 2)] + [np.median(np.hypot(sure, 2 * scene.GRASS)), found.shown]), calls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", nargs="?", choices=("here", "tv"), default="tv")
    parser.add_argument("n", nargs="?", type=int, default=40, help="how many pictures")
    parser.add_argument("seed", nargs="?", type=int, default=3)
    add_json(parser)
    args = parser.parse_args()
    kind, n, seed = args.kind, args.n, args.seed
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = list(views(kind, n, seed))
    print(" #   miss   lead   place   gap: median   95%   margin given, and how often it holds; pitch line in view")
    rows, calls = [], []
    with ProcessPoolExecutor(4) as pool:
        for i, (miss, lead, place, gap, held, called) in enumerate(pool.map(look, jobs)):
            if miss is None:
                print(f"{i:2d}   not enough paint")
                continue
            rows.append((miss, lead, place, *gap, *held))
            calls.append(called)
            print(f"{i:2d}  {miss:5.2f}  {lead:5.2f}  {place:5.1f} m      {gap[0]:5.2f} m {gap[1]:5.2f} m   {held[-2]:5.2f} m  {held[2]:4.0%}   {held[-1]:4.0f} m")
    r = np.array(rows)
    good = ((r[:, 0] < scene.MISS) & (r[:, 1] > scene.LEAD) & (r[:, 10] < np.hypot(scene.PLAY, 2 * scene.GRASS))
            & (r[:, 11] > scene.SHOWN))
    s = r[good]
    result = {"accepted": len(s), "pictures": n, "wrong_place": (s[:, 2] > 5).sum(), "gap_error_m": np.median(s[:, 3]),
              "margin_m": np.median(s[:, 10]), "margin_holds": s[:, 7].mean(), "margin_holds_worst": s[:, 7].min()}
    print(f"accepted {len(s)} of {n}, in a wrong place (over 5 m) {result['wrong_place']}, "
          f"gap median {result['gap_error_m']:.2f} m; margin given {result['margin_m']:.2f} m, "
          f"holds for {result['margin_holds']:.0%} of pairs, worst picture {result['margin_holds_worst']:.0%}")
    print("the margin times .5 .7 1 1.4 2 holds for", s[:, 5:10].mean(0).round(3))
    c = np.concatenate([x for x, ok in zip(calls, good) if ok])
    np.save(OUT / f"calls_{kind}{seed}.npy", c)
    print(f"close calls, under {CLOSE:.0f} m, in the accepted pictures: {len(c)}, right {c[:, 1].mean():.0%}")
    save(args, result | {"close_calls": len(c), "close_calls_right": c[:, 1].mean()}, VIDEO, KEYPOINTS)
    for column, name, steps in ((0, "share of the tries", (.5, .6, .7, .8, .9, .99, 1.01)), (2, "metres apart", (0, .1, .25, .5, 1))):
        for low, high in zip(steps, steps[1:]):
            these = c[(c[:, column] >= low) & (c[:, column] < high)]
            if len(these):
                print(f"  {name} {low:.2f}-{min(high, 1):.2f}: {len(these):4d}, right {these[:, 1].mean():.0%}")
    for low, high in ((0, .5), (.5, .65), (.65, .8), (.8, .95), (.95, 9)):
        s = r[(r[:, 0] >= low) & (r[:, 0] < high)]
        if len(s):
            print(f"miss {low}-{high}: {len(s)} pictures, wrong place (over 5 m) {(s[:, 2] > 5).sum()}, "
                  f"gap median {np.median(s[:, 3]):.2f} m, 95% within {np.median(s[:, 4]):.2f} m, worst {s[:, 4].max():.2f} m")


if __name__ == "__main__":
    main()
