import ast
import re
from pathlib import Path

import numpy as np

import build_site
from match_vision.clips.panorama import Panorama
from match_vision.offside import camera
from match_vision.pitch import LANDMARKS, LENGTH, markings, turn_y

ROOT = Path(__file__).resolve().parents[1]


def away(places, step=.05):
    """Metres from each place to the nearest painted line."""
    lines = np.concatenate(markings(step))
    return np.array([np.hypot(*(lines - p).T).min() for p in np.asarray(places, float)])


def test_the_sizes_are_those_of_the_laws():
    spots = {k: np.array(xy) for k, (_, xy) in LANDMARKS.items()}
    size = {(a, b): np.hypot(*(spots[a] - spots[b])).round(2) for a, b in (
        ("corner_far_left", "corner_far_right"), ("corner_far_left", "corner_near_left"),
        ("left_box_far", "left_box_near"), ("right_goal_line_far", "right_box_far"), ("circle_far", "circle_near"))}
    assert list(size.values()) == [105, 68, 40.32, 16.5, 18.3]
    # 7.32 m between the posts, and 5.5 m more on each side for the goal area
    assert away([(5.5, 34 - 3.66 - 5.5), (99.5, 34 + 3.66 + 5.5)]).max() < .03


def test_every_place_to_mark_is_on_a_line():
    assert away([xy for _, xy in LANDMARKS.values()]).max() < .05


def test_the_lines_are_the_same_from_both_touchlines_and_both_goals():
    lines = np.concatenate(markings(.5))
    assert away(turn_y(lines)).max() < .05
    assert away(np.c_[LENGTH - lines[:, 0], lines[:, 1]]).max() < .05


def test_y_is_counted_from_the_other_side():
    assert turn_y([(16.5, 0), (3, 54.16)]).round(2).tolist() == [[16.5, 68], [3, 13.84]]
    np.testing.assert_allclose(turn_y(turn_y([[1, 2.5]])), [[1, 2.5]])


def test_both_ways_to_find_the_pitch_agree_on_one_picture():
    """Marked by hand as a panorama, and known as a camera: one place on the grass for each pixel."""
    known = np.array([xy for _, xy in LANDMARKS.values()], float)
    # high, far away and looking at the middle: nearly without the bend that a panorama has
    seen = camera.Camera(camera.to_picture(np.array([[1.2, 52.5, 34, 52.5, -60, 25, 0]]), 1920, 1080)[0], 0, 9, [], None)
    marked = Panorama(seen.pixels(turn_y(known)), known, (1920, 1080))
    places = np.array([(x, y) for x in (20, 52.5, 85) for y in (10, 34, 60)], float)
    pixels = seen.pixels(turn_y(places))
    np.testing.assert_allclose(turn_y(seen.metres(pixels)), places, atol=1e-6)
    np.testing.assert_allclose(marked(pixels), places, atol=1)


def test_the_browser_gets_every_module_it_needs():
    """A module that is missing there breaks only the public page, which no other test opens."""
    asked = re.search(r"const FILES = \[(.*?)\]", (ROOT / "web/worker.js").read_text(encoding="utf8"), re.S)[1]
    sent = set(re.findall(r'"([\w./]+)"', asked))
    assert sent == {*build_site.MODULES, "bridge.py"}
    for name in sent:
        path = ROOT / ("web" if name == "bridge.py" else "src/match_vision") / name
        for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("match_vision"):
                place = node.module.replace(".", "/").removeprefix("match_vision").strip("/")
                wanted = {f"{place}.py"} if (ROOT / f"src/match_vision/{place}.py").is_file() else {
                    f"{place}/{a.name}.py".strip("/") for a in node.names}
                assert wanted <= sent, (name, wanted - sent)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [node.module] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                assert not {n.split(".")[0] for n in names} & {"scipy", "torch", "ultralytics", "fastapi", "av"}, name
