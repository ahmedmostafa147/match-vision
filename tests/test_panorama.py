import numpy as np

from match_vision.clips.panorama import Panorama
from match_vision.pitch import LANDMARKS

SIZE = (4096, 1080)


def panorama(metres):
    """A made-up panoramic camera, 15 m high and 20 m behind the near touchline."""
    x, back = metres[:, 0] - 52.5, 88 - metres[:, 1]
    angle, distance = np.arctan2(x, back), np.hypot(x, back)
    return np.stack([0.5 + 0.4 * angle, 0.05 + 0.4 * 15 / distance], 1) * SIZE[0]


def grid(xs, ys):
    return np.array([(x, y) for x in xs for y in ys], float)


def test_finds_places_it_was_not_fitted_on():
    known = grid(np.linspace(0, 105, 8), np.linspace(0, 68, 5))
    pitch = Panorama(panorama(known), known, SIZE)
    new = grid((7, 33, 60, 98), (5, 40, 63))
    np.testing.assert_allclose(pitch(panorama(new)), new, atol=0.05)


def test_no_detections_gives_no_places():
    known = grid(np.linspace(0, 105, 8), np.linspace(0, 68, 5))
    assert Panorama(panorama(known), known, SIZE)(np.empty((0, 2))).shape == (0, 2)


def lens(metres):
    """An ordinary wide camera, 1920 x 1080, 15 m high and 25 m behind the near touchline."""
    x, back, tilt = metres[:, 0] - 52.5, 93 - metres[:, 1], np.arctan2(15, 45)
    deep, down = back * np.cos(tilt) + 15 * np.sin(tilt), 15 * np.cos(tilt) - back * np.sin(tilt)
    return 672 * np.stack([x / deep, down / deep], 1) + (960, 540)


def test_works_for_an_ordinary_camera_from_a_few_marked_points():
    known = np.array([xy for _, xy in LANDMARKS.values()], float)
    pitch = Panorama(lens(known), known, (1920, 1080))
    new = grid((7, 33, 60, 98), (5, 40, 63))
    np.testing.assert_allclose(pitch(lens(new)), new, atol=2)


def test_metres_go_back_to_the_same_pixels():
    known = np.array([xy for _, xy in LANDMARKS.values()], float)
    pitch = Panorama(panorama(known), known, SIZE)
    new = grid((7, 33, 60, 98), (5, 40, 63))
    np.testing.assert_allclose(pitch(pitch.pixels(new)), new, atol=1e-6)


def test_looks_for_players_a_little_above_the_far_line():
    pitch = Panorama(panorama(np.array([xy for _, xy in LANDMARKS.values()], float)),
                  np.array([xy for _, xy in LANDMARKS.values()], float), (4096, 1440))
    (first, last), (top, bottom) = pitch.rows(), pitch.crop()
    assert 90 < first - top < 110 and 0 < bottom - last < 40  # a far player is about 60 rows tall
    assert bottom <= 1440 and isinstance(top, int) and isinstance(bottom, int)


def test_a_move_too_small_to_see_does_not_move_the_pitch():
    known = np.array([xy for _, xy in LANDMARKS.values()], float)
    new, rng = grid((7, 33, 60, 98), (5, 40, 63)), np.random.default_rng(1)
    for _ in range(25):  # what another processor or NumPy may give for the same clicks
        pixels = panorama(known) + rng.normal(0, 1e-9, (len(known), 2))
        np.testing.assert_allclose(Panorama(pixels, known, SIZE)(panorama(new)), new, atol=0.05)
