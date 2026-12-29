"""Count tracked objects when they cross a line, once per track ID."""
from collections import Counter

Point = tuple[float, float]


def side(p: Point, a: Point, b: Point) -> float:
    """Sign tells which side of the line a->b the point is on (cross product)."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def crosses(p: Point, q: Point, a: Point, b: Point) -> bool:
    """True if moving p->q goes through the segment a-b."""
    return side(p, a, b) * side(q, a, b) < 0 and side(a, p, q) * side(b, p, q) <= 0


class LineCounter:
    def __init__(self, start: Point, end: Point) -> None:
        self.start, self.end = start, end
        self.last: dict[int, Point] = {}
        self.counted: set[int] = set()
        self.counts = {"in": Counter(), "out": Counter()}

    def update(self, track_id: int, cls: str, point: Point) -> str | None:
        """Return "in" or "out" if this object has just crossed, else None."""
        if side(point, self.start, self.end) == 0:
            return None  # exactly on the line: wait until it picks a side
        prev = self.last.get(track_id)
        self.last[track_id] = point
        if prev is None or track_id in self.counted:
            return None
        if not crosses(prev, point, self.start, self.end):
            return None
        direction = "in" if side(point, self.start, self.end) > 0 else "out"
        self.counted.add(track_id)
        self.counts[direction][cls] += 1
        return direction
