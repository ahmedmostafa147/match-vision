"""The search for the pitch: lines that all touch, a goal net, and cameras worked out from four lines."""
import cv2
import numpy as np
import pytest

from etv import camera

W, H = 1080, 608
NEAR_GOAL = np.array([[2.6, 13, 28.5, 14, -43, 25.5, 0]])  # high, close to the penalty area


def drawn(net: bool, numbers=NEAR_GOAL) -> tuple[np.ndarray, np.ndarray]:
    rng, h = np.random.default_rng(0), camera.to_picture(numbers, W, H)[0]
    image = np.clip(np.array([50, 120, 60]) + rng.normal(0, 5, (H, W, 1)), 0, 255).astype(np.uint8)
    for line in camera.pitch(.5):
        q = np.c_[line, np.ones(len(line))] @ h.T
        cv2.polylines(image, [np.int32(q[:, :2] / q[:, 2:])], False, (225, 235, 230), 3, cv2.LINE_AA)
    if net:  # white threads over the goal line, from post to post
        a, b = np.int32(cv2.perspectiveTransform(np.float64([[(0, 30.3), (0, 37.7)]]), h)[0])
        for i in range(0, 91, 7):
            cv2.line(image, a - [i, i // 3], b - [i, i // 3], (225, 235, 230), 2, cv2.LINE_AA)
        for t in np.linspace(0, 1, 14):
            p = np.int32(a + t * (b - a))
            cv2.line(image, p, p - [91, 30], (225, 235, 230), 2, cv2.LINE_AA)
    return image, h


@pytest.mark.parametrize("net", [False, True])
def test_lines_that_touch_each_other_or_a_net_are_kept(net):
    image, h = drawn(net)
    mask = camera.paint(image, np.zeros((0, 4)), np.ones((H, W), np.uint8))
    line = np.float64([[(0, y) for y in np.arange(16, 24, .5)]])  # of the goal line, away from the net
    x, y = cv2.perspectiveTransform(line, h)[0].round().astype(int).T
    inside = (x > 5) & (x < W - 5) & (y > 8) & (y < H - 8)
    near = cv2.dilate(mask, np.ones((5, 5)))
    assert inside.sum() > 5 and near[y[inside], x[inside]].mean() > .8


def test_finds_a_close_view_with_a_net():
    image, h = drawn(True)
    found = camera.locate(image, np.zeros((0, 4)))
    places = np.array([(5.5, 24.8), (16.5, 13.8), (16.5, 54.2), (20, 34)])
    assert found.miss < .8 and np.abs(found.metres(found.pixels(places)) - places).max() < 1e-6
    assert np.abs(found.metres(cv2.perspectiveTransform(places[None], h)[0]) - places).max() < .5


def test_four_lines_give_the_camera():
    c = np.array([1.8, 14, 33, 40, -45, 17, 0.])
    back = np.linalg.inv(camera.to_picture(c[None], W, H)[0])
    lines = np.array([[1, 0, 0], [1, 0, -16.5], [0, 1, -13.84], [0, 1, -54.16]]) @ back  # x = 0, x = 16.5, ...
    lines /= np.hypot(lines[:, 0], lines[:, 1])[:, None]
    found = camera.from_lines(lines, W, H)
    assert np.abs((found - c) / camera.STEP).max(1).min() < .05
    assert len(camera.from_lines(lines[:3], W, H)) == 0


def test_three_lines_give_the_camera_of_a_close_view():
    c = np.array([6.3, 96, 29, 100, -45, 19.5, 0.])
    back = np.linalg.inv(camera.to_picture(c[None], W, H)[0])
    lines = np.array([[1, 0, -99.5], [0, 1, -24.84], [0, 1, -43.16]]) @ back  # the 6-yard box
    lines /= np.hypot(lines[:, 0], lines[:, 1])[:, None]
    found = camera.from_three(lines, W, H)
    assert np.abs((found - c) / camera.STEP).max(1).min() < .1
    assert len(camera.from_three(lines[:2], W, H)) == 0


@pytest.mark.parametrize("numbers", [[6.5, 97, 33, 85, -42, 14, 0], [5.8, 100.3, 34.9, 104.6, -38.9, 13.2, 0]])
def test_finds_the_6_yard_box_filling_the_picture(numbers):
    image, h = drawn(False, np.array([numbers], float))
    found = camera.locate(image, np.zeros((0, 4)))
    pixels = np.array([(300, 300), (540, 420), (700, 250)], float)
    true = cv2.perspectiveTransform(pixels[None], np.linalg.inv(h))[0]
    assert found.miss < .8 and np.abs(found.metres(pixels) - true).max() < .5


def test_little_paint_is_loose():
    image, h = drawn(False)
    good = camera.locate(image, np.zeros((0, 4)))
    wide = camera.Camera(good.h, 0, 9, good.numbers, np.stack([good.h @ np.diag([s, 1, 1]) for s in np.linspace(1, 4, 20)]))
    assert good.play(W, H) < 1.4 < wide.play(W, H)
