"""The football pitch itself: its sizes, its lines and the places that can be marked, in metres.

x runs along the pitch from the left goal line. y runs across it, and there are two ways to count it:
- the match clips count from the far touchline, like the data set and like the rows of an image
- the offside check counts from the near touchline, so that x, y and height are a right-handed system
turn_y() goes from one to the other. The lines are the same in both, because the two halves of a pitch
on each side of its long middle line are alike.

Only numpy: the public offside page runs this inside the browser.
"""
import numpy as np

LENGTH, WIDTH = 105.0, 68.0  # the laws allow others; professional pitches are nearly all this size
CIRCLE = 9.15  # radius of the centre circle, and of the arc at the penalty area
AREA, AREA_HALF = 16.5, 20.16  # penalty area: how deep, and from the middle of the goal to its side
SIX, SIX_HALF = 5.5, 9.16  # the same for the goal area
SPOT = 11.0  # penalty spot, from the goal line
ARC = .927  # radians: the part of the circle around the spot that is outside the penalty area


def turn_y(metres: np.ndarray) -> np.ndarray:
    """Places counted from one touchline -> the same places counted from the other."""
    return np.asarray(metres, float) * [1, -1] + [0, WIDTH]


def markings(step: float = .5) -> list[np.ndarray]:
    """The painted lines as rows of points, step metres apart."""
    def line(*ends) -> np.ndarray:
        a, b = np.array(ends, float)
        return np.linspace(a, b, max(2, int(np.hypot(*(b - a)) / step)))

    def round_(x: float, half: float) -> np.ndarray:
        t = np.arange(-half, half, step / CIRCLE)
        return np.stack([x + CIRCLE * np.cos(t), WIDTH / 2 + CIRCLE * np.sin(t)], 1)

    m, lines = WIDTH / 2, [line((0, 0), (LENGTH, 0)), line((0, WIDTH), (LENGTH, WIDTH)),
                           line((LENGTH / 2, 0), (LENGTH / 2, WIDTH)), round_(LENGTH / 2, np.pi)]
    end = [line((0, 0), (0, WIDTH)), round_(SPOT, ARC)]
    for deep, half in ((AREA, AREA_HALF), (SIX, SIX_HALF)):
        end += [line((deep, m - half), (deep, m + half)),
                line((0, m - half), (deep, m - half)), line((0, m + half), (deep, m + half))]
    return lines + end + [np.stack([LENGTH - p[:, 0], p[:, 1]], 1) for p in end]


_MIDDLE, _FAR, _NEAR = LENGTH / 2, WIDTH / 2 - AREA_HALF, WIDTH / 2 + AREA_HALF
# Places that anyone can find on a pitch, in the order they are asked for: (name, metres), y from the
# far touchline. "Left" and "near" are as seen in the picture.
LANDMARKS = {key: (name, (round(x, 2), round(y, 2))) for key, name, x, y in (
    ("corner_near_left", "الركن القريب الشمال", 0, WIDTH),
    ("halfway_near", "خط النص عند الخط القريب", _MIDDLE, WIDTH),
    ("corner_near_right", "الركن القريب اليمين", LENGTH, WIDTH),
    ("corner_far_right", "الركن البعيد اليمين", LENGTH, 0),
    ("halfway_far", "خط النص عند الخط البعيد", _MIDDLE, 0),
    ("corner_far_left", "الركن البعيد الشمال", 0, 0),
    ("left_goal_line_near", "المنطقة الشمال: خط المرمى، القريبة", 0, _NEAR),
    ("left_box_near", "المنطقة الشمال: الركن اللي جوه، القريب", AREA, _NEAR),
    ("left_box_far", "المنطقة الشمال: الركن اللي جوه، البعيد", AREA, _FAR),
    ("left_goal_line_far", "المنطقة الشمال: خط المرمى، البعيدة", 0, _FAR),
    ("right_goal_line_near", "المنطقة اليمين: خط المرمى، القريبة", LENGTH, _NEAR),
    ("right_box_near", "المنطقة اليمين: الركن اللي جوه، القريب", LENGTH - AREA, _NEAR),
    ("right_box_far", "المنطقة اليمين: الركن اللي جوه، البعيد", LENGTH - AREA, _FAR),
    ("right_goal_line_far", "المنطقة اليمين: خط المرمى، البعيدة", LENGTH, _FAR),
    ("circle_near", "دايرة النص مع خط النص، القريبة", _MIDDLE, WIDTH / 2 + CIRCLE),
    ("centre", "نقطة السنتر", _MIDDLE, WIDTH / 2),
    ("circle_far", "دايرة النص مع خط النص، البعيدة", _MIDDLE, WIDTH / 2 - CIRCLE),
)}
