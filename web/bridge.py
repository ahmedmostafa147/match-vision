"""Between the browser (worker.js) and the checks: the part that offside/page.py plays on a server."""
import json
from collections import OrderedDict

import cv2
import numpy as np
from pydantic import ValidationError

from match_vision.detection import onnx
from match_vision.offside.paint import find_line
from match_vision.offside.referee import Case, Picture, decide
from match_vision.offside.scene import Question, answer, report, scene_of

KEEP = 6  # pictures in memory; a phone has little of it
pictures: OrderedDict[str, Picture] = OrderedDict()
inputs: dict[str, tuple] = {}


def add(key: str, pixels, width: int, height: int) -> None:
    rgba = np.asarray(pixels.to_py(), np.uint8).reshape(height, width, 4)
    pictures[key] = Picture(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR), np.zeros((0, 4)))
    while len(pictures) > KEEP:
        pictures.popitem(last=False)


def network_input(key: str) -> np.ndarray:
    tensor, *inputs[key] = onnx.prepare(pictures[key].image)
    return tensor


def network_output(key: str, output, rows: int, columns: int) -> None:
    found = np.asarray(output.to_py(), np.float32).reshape(1, rows, columns)
    pictures[key].people = onnx.boxes(found, *inputs.pop(key), pictures[key].image.shape)


def judge(text: str) -> str:
    try:
        case = Case.model_validate_json(text)
        found = [pictures.get(i) if i else None for i in (case.picture, case.before, case.after)]
        if found[0] is None:
            return json.dumps({"ok": False, "data": {"detail": "الصورة مش موجودة. حطها تاني"}})
        return json.dumps({"ok": True, "data": decide(case, found[0], *(p.image if p else None for p in found[1:]))})
    except ValidationError:
        return json.dumps({"ok": False, "data": {"detail": None}})
    except ValueError as exc:
        return json.dumps({"ok": False, "data": {"detail": str(exc)}})


def scene(text: str) -> str:
    return json.dumps(report(scene_of(pictures[json.loads(text)["picture"]])))


def tap(text: str) -> str:
    q = Question.model_validate_json(text)
    return json.dumps(answer(scene_of(pictures[q.picture]), q.attacker, q.defender))


def line(text: str) -> str:
    tap = json.loads(text)
    found = find_line(pictures[tap["picture"]].image, tap["point"], tap["near"])
    return json.dumps(None if found is None else found.tolist())
