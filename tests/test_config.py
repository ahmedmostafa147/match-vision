import argparse
import json
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from match_vision import api, config
from match_vision.clips import matches
from match_vision.config import USUAL, Counting, Players, load, parse
from match_vision.counting import page

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def write(folder: Path, text: str) -> str:
    (folder / "c.yaml").write_text(text, encoding="utf8")
    return str(folder / "c.yaml")


def run(monkeypatch, section, *words: str, only=None):
    monkeypatch.setattr("sys.argv", ["tool.py", *words])
    return parse(argparse.ArgumentParser(), section, only)


def test_the_file_with_everything_says_what_the_code_does():
    path = CONFIGS / "default.yaml"
    assert load(path) == USUAL
    # and names every setting, so that a new one is not forgotten there
    listed = yaml.safe_load(path.read_text(encoding="utf8"))
    assert {k: set(v) for k, v in listed.items()} == {k: set(v) for k, v in USUAL.model_dump().items()}


def test_every_other_file_can_be_read():
    assert [load(f) for f in CONFIGS.glob("*.yaml")]
    assert load(CONFIGS / "city.yaml").counting == Counting(line=(0, .65, 1, .65))


@pytest.mark.parametrize("text", ["", "# only words\n", "counting:\n"])
def test_an_empty_file_changes_nothing(tmp_path, text):
    assert load(write(tmp_path, text)) == USUAL


@pytest.mark.parametrize("text, named", [
    ("counting: {imgzs: 960}", "counting.imgzs"),  # misspelled
    ("countin: {imgsz: 960}", "countin"),
    ("counting: {imgsz: large}", "counting.imgsz"),
    ("counting: {conf: 30}", "counting.conf"),
    ("counting: {conf: .nan}", "counting.conf"),
    ("counting: {precision: 8}", "counting.precision"),
    ("counting: {line: [0, 0.6, 1]}", "counting.line"),
    ("counting: {line: [0, 400, 1, 400]}", "fractions"),  # pixels
    ("counting: {line: [0.5, 0.5, 0.5, 0.5]}", "two different points"),
    ("players: {conf: 0.05}", "players.conf"),  # under it nothing was saved
    ("- a\n- b", "Settings"),
    ("counting: [", "cannot read")])
def test_a_mistake_is_named(tmp_path, text, named):
    with pytest.raises(ValueError, match=named):
        load(write(tmp_path, text))


def test_a_file_cannot_run_code(tmp_path):
    with pytest.raises(ValueError, match="cannot read"):
        load(write(tmp_path, "counting: !!python/object/apply:os.getcwd []"))


def test_the_command_line_wins_over_the_file_and_the_file_over_the_usual(tmp_path, monkeypatch):
    path = write(tmp_path, "counting: {imgsz: 960, conf: 0.5}")
    args, settings = run(monkeypatch, Counting, "--config", path, "--conf", ".4", "--line", "0", ".5", "1", "0.5")
    assert (settings.imgsz, settings.conf, settings.line, settings.width) == (960, .4, (0, .5, 1, .5), 1280)
    assert args.imgsz == 960 and args.width == 1280  # what record.py writes down


@pytest.mark.parametrize("words, named", [
    (("--conf", "2"), "conf"), (("--imgsz", "big"), "imgsz"), (("--imgsz", "["), "imgsz"),
    (("--precision", "8"), "precision"), (("--config", "missing.yaml"), "missing.yaml")])
def test_a_wrong_option_stops_with_its_name(monkeypatch, capsys, words, named):
    with pytest.raises(SystemExit):
        run(monkeypatch, Counting, *words)
    assert named in capsys.readouterr().err


def test_a_tool_can_take_some_settings_only(monkeypatch):
    args, settings = run(monkeypatch, Counting, "--config", str(CONFIGS / "city.yaml"), only=("line",))
    assert settings.line == (0, .65, 1, .65) and not hasattr(args, "imgsz")


def test_the_server_uses_the_file_but_the_line_of_the_page(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setenv("MATCH_VISION_CONFIG", write(tmp_path, "counting: {imgsz: 960}"))
    monkeypatch.setattr(page.pipeline, "process", lambda _, settings: asked.append(settings) or iter(()))
    config.current.cache_clear()
    try:
        page.run(page.Job("a", "v.mp4"), tmp_path / "v.mp4", (0, .2, 1, .2))
    finally:
        config.current.cache_clear()
    assert asked == [Counting(imgsz=960, line=(0, .2, 1, .2))]


def test_a_mistake_in_the_file_stops_the_start_of_the_server(tmp_path, monkeypatch):
    monkeypatch.setenv("MATCH_VISION_CONFIG", write(tmp_path, "counting: {imgzs: 960}"))
    config.current.cache_clear()
    try:
        with pytest.raises(ValueError, match="imgzs"), TestClient(api.app, base_url="http://127.0.0.1"):
            pass
    finally:
        config.current.cache_clear()


def test_a_match_keeps_the_settings_it_was_made_with(tmp_path):
    match = matches.Match(tmp_path, tmp_path / "v.mp4", tmp_path / "k.json", 10, [], settings=Players(conf=.4))
    match.save()
    assert matches.Match.load(tmp_path).settings == Players(conf=.4)
    old = json.loads((tmp_path / "clips.json").read_text(encoding="utf8"))
    del old["players"]
    (tmp_path / "clips.json").write_text(json.dumps(old), encoding="utf8")
    assert matches.Match.load(tmp_path).settings == USUAL.players
