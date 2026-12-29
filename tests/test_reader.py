import threading
import time

import pytest

from match_vision.counting.reader import prefetch


def test_keeps_order_and_every_frame():
    assert list(prefetch(iter(range(1, 51)), maxsize=2)) == list(range(1, 51))


def test_queue_is_bounded():
    made = []

    def source():
        for i in range(1, 100):
            made.append(i)
            yield i

    frames = prefetch(source(), maxsize=3)
    next(frames)
    time.sleep(0.2)
    assert len(made) <= 5  # 1 consumed + 3 queued + 1 waiting for a place
    frames.close()


def test_stopping_early_ends_the_thread():
    before = threading.active_count()
    frames = prefetch(iter(range(1, 1000)), maxsize=2)
    next(frames)
    frames.close()
    assert threading.active_count() == before


def test_reader_error_reaches_the_consumer():
    def broken():
        yield 1
        raise ValueError("bad file")

    with pytest.raises(ValueError, match="bad file"):
        list(prefetch(broken()))
