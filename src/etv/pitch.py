"""Turn a pixel in a panoramic image into a place on the pitch, in metres."""
import cv2
import numpy as np
from scipy.optimize import least_squares

# Places that anyone can find on a pitch, in the order they are asked for: (name, metres).
# "Left" and "near" are as seen in the picture. A penalty area is 16.5 m deep, 40.32 m wide.
LANDMARKS = {
    "corner_near_left": ("الركن القريب الشمال", (0, 68)),
    "halfway_near": ("خط النص عند الخط القريب", (52.5, 68)),
    "corner_near_right": ("الركن القريب اليمين", (105, 68)),
    "corner_far_right": ("الركن البعيد اليمين", (105, 0)),
    "halfway_far": ("خط النص عند الخط البعيد", (52.5, 0)),
    "corner_far_left": ("الركن البعيد الشمال", (0, 0)),
    "left_goal_line_near": ("المنطقة الشمال: خط المرمى، القريبة", (0, 54.16)),
    "left_box_near": ("المنطقة الشمال: الركن اللي جوه، القريب", (16.5, 54.16)),
    "left_box_far": ("المنطقة الشمال: الركن اللي جوه، البعيد", (16.5, 13.84)),
    "left_goal_line_far": ("المنطقة الشمال: خط المرمى، البعيدة", (0, 13.84)),
    "right_goal_line_near": ("المنطقة اليمين: خط المرمى، القريبة", (105, 54.16)),
    "right_box_near": ("المنطقة اليمين: الركن اللي جوه، القريب", (88.5, 54.16)),
    "right_box_far": ("المنطقة اليمين: الركن اللي جوه، البعيد", (88.5, 13.84)),
    "right_goal_line_far": ("المنطقة اليمين: خط المرمى، البعيدة", (105, 13.84)),
    "circle_near": ("دايرة النص مع خط النص، القريبة", (52.5, 43.15)),
    "centre": ("نقطة السنتر", (52.5, 34)),
    "circle_far": ("دايرة النص مع خط النص، البعيدة", (52.5, 24.85)),
}


def _markings() -> list[np.ndarray]:
    """The white lines of a pitch in metres, with many points each: they bend in a panorama."""
    def path(*corners: tuple[float, float]) -> np.ndarray:
        c, at = np.array(corners, float), np.linspace(0, len(corners) - 1, 60 * len(corners))
        return np.stack([np.interp(at, np.arange(len(c)), v) for v in c.T], 1)

    turn = np.linspace(0, 2 * np.pi, 90)
    lines = [path((0, 0), (105, 0), (105, 68), (0, 68), (0, 0)), path((52.5, 0), (52.5, 68)),
             np.stack([52.5 + 9.15 * np.cos(turn), 34 + 9.15 * np.sin(turn)], 1)]
    for depth, side in ((16.5, 13.84), (5.5, 24.84)):
        for goal, inner in ((0, depth), (105, 105 - depth)):
            lines.append(path((goal, side), (inner, side), (inner, 68 - side), (goal, 68 - side)))
    return lines


MARKINGS = _markings()


class Pitch:
    """Panorama -> pitch, fitted on points whose real place is known.

    A panorama bends straight lines, so a plain homography does not fit. Columns are
    angles around the camera: undo that bend first, and a homography works again.
    Only the bend (3 numbers) is searched for; the homography follows from it directly.

    `refine` then moves all 11 numbers to the smallest error in pixels. That follows the
    marked points closer, so it is right for finding a wrong click. It is not for placing
    players: against their true places it was worse (1.36 m, not 1.13, with 14 clicks).
    """

    def __init__(self, pixels: np.ndarray, metres: np.ndarray, size: tuple[int, int],
                 refine: bool = False) -> None:
        pixels, metres = np.asarray(pixels, float), np.asarray(metres, float)
        w, h = size
        self.scale, self.height, self.marked = w, h, pixels

        def error(lens: np.ndarray) -> np.ndarray:
            flat = self._flatten(pixels, lens)
            return (self._project(flat, self._homography(flat, metres)) - metres).ravel()

        # diff_step: findHomography() works in float32, so it does not feel the usual step of 1e-8. The
        # slope was then noise, and the same clicks could give a pitch metres away on another computer.
        fits = [least_squares(error, [f, 0.5, h / w / 2], loss="soft_l1", max_nfev=300, diff_step=1e-4,
                              bounds=([0.33, 0.3, -0.5], [3, 0.7, 0.8]))
                for f in (0.4, 0.6, 1.0)]  # several starts, to avoid a bad local fit
        self.lens = min(fits, key=lambda r: r.cost).x
        self.h = self._homography(self._flatten(pixels, self.lens), metres)
        if refine:
            self._refine(pixels, metres)

    def _refine(self, pixels: np.ndarray, metres: np.ndarray) -> None:
        way_back = np.linalg.pinv(self.h)
        first = np.r_[self.lens, (way_back / way_back[2, 2]).ravel()[:8]]

        def error(p: np.ndarray) -> np.ndarray:
            return (self._to_pixels(metres, p[:3], np.r_[p[3:], 1].reshape(3, 3)) - pixels).ravel()

        found = least_squares(error, first, x_scale=np.maximum(abs(first), 1e-4),
                              loss="soft_l1", f_scale=5, max_nfev=200)
        self.lens, self.h = found.x[:3], np.linalg.pinv(np.r_[found.x[3:], 1].reshape(3, 3))

    def _flatten(self, pixels: np.ndarray, lens: np.ndarray) -> np.ndarray:
        f, cx, cy = lens
        angle = np.clip((pixels[:, 0] / self.scale - cx) / f, -1.55, 1.55)
        return np.stack([np.tan(angle), (pixels[:, 1] / self.scale - cy) / f / np.cos(angle)], 1)

    @staticmethod
    def _homography(flat: np.ndarray, metres: np.ndarray) -> np.ndarray:
        h, _ = cv2.findHomography(flat, metres)
        return h if h is not None else np.eye(3)

    @staticmethod
    def _project(flat: np.ndarray, h: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(flat[None], h)[0]

    def __call__(self, pixels: np.ndarray) -> np.ndarray:
        """Pixels of shape (n, 2) -> metres of shape (n, 2)."""
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        return self._project(self._flatten(pixels, self.lens), self.h) if len(pixels) else pixels

    def pixels(self, metres: np.ndarray) -> np.ndarray:
        """The way back: metres of shape (n, 2) -> pixels of shape (n, 2)."""
        return self._to_pixels(np.asarray(metres, float).reshape(-1, 2), self.lens,
                               np.linalg.pinv(self.h))

    def _to_pixels(self, metres: np.ndarray, lens: np.ndarray, way_back: np.ndarray) -> np.ndarray:
        f, cx, cy = lens
        flat = self._project(metres, way_back)
        angle = np.arctan(flat[:, 0])
        return self.scale * np.stack([cx + f * angle, cy + f * flat[:, 1] * np.cos(angle)], 1)

    def rows(self) -> tuple[float, float]:
        """The first and the last image row of the pitch, by its lines and the known points."""
        y = np.r_[self.pixels(MARKINGS[0])[:, 1], self.marked[:, 1]].clip(0, self.height)
        return float(y.min()), float(y.max())

    def crop(self) -> tuple[int, int]:
        """The image rows to look for players in, with room for the bodies on the far line.

        Everything that detects players must use these: 3 rows more or less moved the clips of one
        half from 25 to 30, so a measurement on other rows is not about the program.
        """
        first, last = self.rows()
        return max(0, int(first - 0.07 * self.height)), min(self.height, int(last + 0.02 * self.height))
