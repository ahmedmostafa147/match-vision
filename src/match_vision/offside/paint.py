"""Find the white paint next to a line the user marked, and move the line onto it.

A hand is about 2 pixels wrong; the middle of a painted line can be found to a fraction of a
pixel. If there is no paint there, the user marked the wrong place, and that is worth saying.
"""
from typing import NamedTuple

import cv2
import numpy as np

REACH = 0.005  # how far from the marks paint is looked for, as a share of the picture's width
HALF = (0.0008, 0.0016, 0.0032)  # half the width of the paint: far lines are thin, near ones thick
CONTRAST = 10  # paint is this much brighter than the grass on both sides (0-255) at each place
CLEAR = 25  # and this much along the whole line; stripes of mown grass reach 14, paint 50
NEAR = 1.2  # pixels: a point this near to the fitted line belongs to it
BEND = 6  # pixels: painted lines are straight, and no usable picture bends them more than this
COVER = 0.4  # share of the line where the paint must be visible; players hide some of it
STEP = 0.25


def snap(image: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The two points moved sideways onto the middle of the paint, or None if there is none.

    Also how far the paint bends away from a straight line, in pixels: the lens does that.
    """
    points = np.asarray(points, float)
    along = points[1] - points[0]
    length = np.hypot(*along)
    if length < 20:
        return None
    side = np.array([-along[1], along[0]]) / length
    white = image.min(axis=2) if image.ndim == 3 else image  # grass is green: low red and blue
    reach = max(5.0, REACH * image.shape[1])
    t = np.linspace(0, 1, int(np.clip(length / 2, 20, 400)))

    best = None
    for half in HALF:
        found = trace(white, points[0] + t[:, None] * along, side, reach, max(1.2, half * image.shape[1]))
        if found is not None and (best is None or found[0] > best[0]):
            best = found
    if best is None:
        return None
    _, keep, offset = best
    t, offset = t[keep], offset[keep]
    bend = abs(np.polyfit(t, offset, 2)[0]) / 4 * np.ptp(t) ** 2
    slope, start = np.polyfit(t, offset, 1)
    moved = np.array([start, start + slope])
    if (abs(moved) > reach).any():
        return None
    return points + moved[:, None] * side, float(bend)


def trace(white: np.ndarray, places: np.ndarray, side: np.ndarray, reach: float,
          half: float) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Paint of one width along the places: its score, where it is visible, and its offsets."""
    # A straightened strip of the picture: one row per place on the line, one column per offset
    far = round(2.5 * half / STEP)  # columns from the middle of the paint to clear grass
    columns = (np.arange(-round(reach / STEP) - far, round(reach / STEP) + far + 1)) * STEP
    at = (places[:, None] + columns[None, :, None] * side).astype(np.float32)
    strip = cv2.remap(white, at[..., 0], at[..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    strip = cv2.blur(strip, (round(half / STEP) | 1, max(3, len(places) // 40) | 1))
    ridge = strip[:, far:-far] - np.maximum(strip[:, :-2 * far], strip[:, 2 * far:])
    columns = columns[far:-far]
    best = ridge.argmax(axis=1)
    height = ridge[np.arange(len(best)), best]
    good = (best > 0) & (best < len(columns) - 1) & (height > CONTRAST)
    if good.mean() < COVER:
        return None

    # RANSAC: the gentle curve that most of the bright points agree on. A lens bends lines a
    # little, so a straight line would fit only a part of a long one and point the wrong way.
    t, offset = np.linspace(0, 1, len(best)), columns[best]
    s, o = t[good], offset[good]
    picks = np.random.default_rng(0).integers(0, len(s), (300, 3))
    picks = picks[np.diff(np.sort(s[picks], axis=1), axis=1).min(axis=1) > 0.1]
    if not len(picks):
        return None
    curves = np.linalg.solve(s[picks][..., None] ** [2, 1, 0], o[picks][..., None])[..., 0]
    curves = curves[abs(curves[:, 0]) / 4 < BEND]
    near = abs(curves @ (s ** np.array([[2], [1], [0]])) - o) < NEAR
    if not len(near):
        return None
    keep = good.copy()
    keep[good] = near[near.sum(axis=1).argmax()]
    clear = float(np.median(height[keep]))
    if keep.mean() < COVER or np.ptp(t[keep]) < 0.5 or clear < CLEAR:
        return None
    return keep.mean() * clear, keep, offset


def brightness(white: np.ndarray, places: np.ndarray, side: np.ndarray, offsets: np.ndarray,
               half: float) -> np.ndarray:
    """How much brighter than the grass on both sides: a row per place, a column per offset."""
    def light(shift: float) -> np.ndarray:
        at = (places[:, None] + (offsets + shift)[None, :, None] * side).astype(np.float32)
        return cv2.remap(white, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return light(0) - np.maximum(light(-2.5 * half), light(2.5 * half))


class Piece(NamedTuple):
    light: float  # how much brighter than the grass
    start: np.ndarray  # a point in the middle of the paint
    along: np.ndarray  # direction of the line, and the one to its side
    side: np.ndarray
    half: float  # half the width of the paint


def best_piece(white: np.ndarray, point: np.ndarray, near: float, size: float) -> Piece | None:
    """The best direction and width of paint around a tap, on `size` pixels to both sides."""
    t, offsets = np.linspace(-size, size, 40)[:, None], np.arange(-near, near + 0.5)
    best = None
    for half in [max(1.2, h * white.shape[1]) for h in HALF]:
        for angle in np.deg2rad(np.arange(0, 180, 1.0)):
            along = np.array([np.cos(angle), np.sin(angle)])
            side = np.array([-along[1], along[0]])
            light = brightness(white, point + t * along, side, offsets, half).clip(0, 60).mean(0)
            light = light * (1 - 0.3 * abs(offsets) / near)  # of two lines, the one that was tapped
            if best is None or light.max() > best.light:
                best = Piece(float(light.max()), point + offsets[light.argmax()] * side, along, side, half)
    return best if best.light >= CONTRAST else None


def grow(white: np.ndarray, piece: Piece, size: float) -> np.ndarray:
    """Follow the paint from a piece of it both ways. Returns the two ends."""
    tall, wide = white.shape
    _, start, along, side, half = piece
    step, reach = max(4.0, 0.01 * wide), np.arange(-3, 3.25, 0.5)
    seen_t, seen_o = np.linspace(-size, size, 9), np.zeros(9)  # the paint found so far
    enough = max(CONTRAST, piece.light / 2)  # where the paint ends, the grass is still a little uneven
    ends = {}
    for way in (1, -1):
        last, at = way * size, way * size
        while abs(at - last) < 0.04 * wide:  # a player may hide this much of it
            at += way * step
            fit = np.polyfit(seen_t, seen_o, 2 if np.ptp(seen_t) > 6 * size else 1)
            t = at + np.linspace(-step, step, 21)
            places = start + t[:, None] * along + np.polyval(fit, t)[:, None] * side
            if (places < 0).any() or (places >= [wide, tall]).any():
                break
            light = brightness(white, places, side, reach, half)
            here = light.mean(0)
            if here.max() > enough and (light[:, here.argmax()] > enough / 2).mean() > 0.7:
                seen_t, seen_o = np.append(seen_t, at), np.append(seen_o, np.polyval(fit, at) + reach[here.argmax()])
                last = at
        ends[way] = last
    fit = np.polyfit(seen_t, seen_o, 2 if len(seen_t) > 20 else 1)
    return np.array([start + e * along + np.polyval(fit, e) * side for e in (ends[-1], ends[1])])


def find_line(image: np.ndarray, point: tuple[float, float], near: float) -> np.ndarray | None:
    """The painted line under one tap, as two far points on it, or None.

    near: how far from the tap the paint may be, in pixels. First the best direction through
    the tap is looked for on a short piece, then the piece grows along the paint both ways. The
    longer the line, the better it tells where the parallel lines meet.
    """
    white = (image.min(axis=2) if image.ndim == 3 else image).astype(np.float32)
    size = max(30.0, 0.04 * image.shape[1])  # half of the first piece
    piece = best_piece(white, np.asarray(point, float), near, size)
    snapped = None if piece is None else snap(image, grow(white, piece, size))
    return None if snapped is None else snapped[0]
