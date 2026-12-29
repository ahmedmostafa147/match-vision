"""YOLO without its library: what goes into the exported network, and what comes out of it.

The public page runs the network inside the browser (ONNX), where Ultralytics does not exist.
These are the same two steps that library does around the network, and yolo.py looks with the same settings.
"""
import cv2
import numpy as np

SIDE = 1920  # far players are only about 60 pixels tall, so the picture is not made smaller
SURE = 0.15  # low, because a person who is missed is worse than one box too many
MOST = 100  # people in one picture
SAME = 0.5  # boxes that overlap more than this are one person; the same as the library


def prepare(image: np.ndarray) -> tuple[np.ndarray, float, tuple[int, int]]:
    """BGR picture -> network input 1x3xHxW, its scale, and the grey border on the left and top."""
    h, w = image.shape[:2]
    scale = SIDE / max(h, w)
    size = round(w * scale), round(h * scale)
    if size != (w, h):
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    dx, dy = (-size[0] % 32) / 2, (-size[1] % 32) / 2  # both sides must be a multiple of 32
    left, top = round(dx - 0.1), round(dy - 0.1)
    image = cv2.copyMakeBorder(image, top, round(dy + 0.1), left, round(dx + 0.1),
                               cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1)[None], np.float32) / 255, scale, (left, top)


def boxes(output: np.ndarray, scale: float, border: tuple[int, int], shape: tuple[int, ...]) -> np.ndarray:
    """Network output 1x84xN -> people as x1 y1 x2 y2 in the picture, the surest first."""
    x, y, w, h, person = output[0, :5]
    keep = (person > SURE) & (output[0, 4:].argmax(0) == 0)  # class 0 is a person
    if not keep.any():
        return np.zeros((0, 4))
    x, y, w, h, person = (v[keep].astype(float) for v in (x, y, w, h, person))
    chosen = cv2.dnn.NMSBoxes(np.stack([x - w / 2, y - h / 2, w, h], 1).tolist(), person.tolist(), SURE, SAME)
    found = np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)[np.ravel(chosen).astype(int)][:MOST]
    found = (found - [*border, *border]) / scale
    return found.clip(0, [shape[1], shape[0]] * 2)
