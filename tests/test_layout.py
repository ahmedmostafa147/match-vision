"""The rules that keep the parts of the package apart."""
import re
from pathlib import Path

import pytest

CODE = Path(__file__).resolve().parents[1] / "src/match_vision"
PROGRAMS = {"clips", "offside", "counting"}


@pytest.mark.parametrize("folder", sorted(PROGRAMS | {"detection"}))
def test_programs_do_not_need_each_other(folder):
    text = "".join(f.read_text(encoding="utf8") for f in (CODE / folder).glob("*.py"))
    asked = set(re.findall(r"^\s*from match_vision\.(\w+)", text, re.M)) | set(
        re.findall(r"^\s*from match_vision import (\w+)", text, re.M))
    assert asked and not asked & (PROGRAMS - {folder})


def test_only_one_module_calls_the_detector():
    users = [f.name for f in CODE.rglob("*.py") if re.search(r"^\s*(from|import) (ultralytics|torch)", f.read_text(encoding="utf8"), re.M)]
    assert users == ["yolo.py"]
