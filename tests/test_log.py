import logging

import pytest
from fastapi.testclient import TestClient

from match_vision import api, log
from match_vision.counting import page


@pytest.fixture
def logger():
    logger = logging.getLogger("match_vision")
    before = logger.handlers[:], logger.level
    logger.handlers.clear()
    yield logger
    logger.handlers[:], logger.level = before


def test_setup_twice_prints_a_line_once(logger, capsys):
    log.setup()
    log.setup()
    logging.getLogger("match_vision.clips.players").info("looking for players")
    logging.getLogger("other").info("not ours")
    out, err = capsys.readouterr()
    assert out == "" and err.count("looking for players") == 1 and "match_vision.clips.players" in err and "not ours" not in err


def test_the_server_turns_the_log_on(logger):
    with TestClient(api.app, base_url="http://127.0.0.1"):
        assert len(logger.handlers) == 1


def test_a_failed_job_leaves_the_place_of_the_error(tmp_path, monkeypatch, caplog):
    def broken(*_):
        raise ValueError("bad video")
        yield

    monkeypatch.setattr(page.pipeline, "process", broken)
    job = page.Job("abc", "v.mp4")
    page.run(job, tmp_path / "v.mp4", (0, .6, 1, .6))
    assert (job.status, job.error) == ("failed", "bad video")
    (record,) = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "abc" in record.message and "in broken" in caplog.text


def test_a_request_of_another_site_is_logged(caplog):
    client = TestClient(api.app, base_url="http://127.0.0.1")
    client.post("/api/jobs/abc/cancel", headers={"Origin": "http://evil.example"})
    assert "refused POST" in caplog.text and "evil.example" in caplog.text
