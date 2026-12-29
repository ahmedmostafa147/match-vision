from fractions import Fraction

import av
import numpy as np
import pytest

from match_vision.clips.attacks import Attack
from match_vision.clips.cutting import camera_path, cut


def crowd(*xs, y=400.0):
    return np.array([[x, y] for x in xs])


def test_camera_follows_the_front_players():
    players = [crowd(1000, 1100, 2000, 2100, 2200, 2300)] * 20
    assert camera_path(players, "left", 4096)[:, 0] == pytest.approx(np.full(20, 300))
    assert camera_path(players, "right", 4096)[:, 0] == pytest.approx(np.full(20, 1400))


def test_camera_zooms_in_only_on_far_play():
    near = camera_path([crowd(2000, 2100, y=400)] * 5, "left", 4096)
    far = camera_path([crowd(2000, 2100, y=190)] * 5, "left", 4096)
    assert near[0] == pytest.approx([1220, 40, 1600])
    assert far[0] == pytest.approx([1520, 40, 1000])


def test_camera_stays_inside_the_image():
    for x, y in ((10, 100), (4090, 100), (10, 900), (4090, 900)):
        left, top, width = camera_path([crowd(x, y=y)] * 5, "left", 4096)[0]
        assert left >= 0 and left + width <= 4096
        assert top >= 40 and top + width * 0.45 <= 760


def test_camera_survives_samples_without_players():
    nobody = np.empty((0, 2))
    assert not np.isnan(camera_path([nobody, crowd(2000), nobody], "left", 4096)).any()
    assert camera_path([nobody] * 3, "left", 4096)[0] == pytest.approx([1248, 40, 1600])


@pytest.fixture
def video(tmp_path):
    """4 seconds. Brightness = frame number, + 100 on the right half. A beep from 2.5 to 2.6 s."""
    path, rate = tmp_path / "in.mp4", 48000
    with av.open(str(path), "w") as f:
        s = f.add_stream("libx264", rate=25, options={"crf": "1", "g": "40"})
        s.cctx.width, s.cctx.height, s.cctx.pix_fmt = 320, 96, "yuv420p"
        a = f.add_stream("aac", rate=rate, layout="mono")
        for n in range(100):
            picture = np.full((144, 320), 128, np.uint8)
            picture[:96, :160], picture[:96, 160:] = 20 + n, 120 + n
            frame = av.VideoFrame.from_ndarray(picture, "yuv420p")
            frame.pts, frame.time_base = n, Fraction(1, 25)
            f.mux(s.encode(frame))
        t = np.arange(4 * rate) / rate
        wave = (np.sin(2 * np.pi * 1000 * t) * ((t >= 2.5) & (t < 2.6))).astype(np.float32)
        for n in range(0, len(wave), 1024):
            piece = av.AudioFrame.from_ndarray(wave[None, n:n + 1024], "fltp", "mono")
            piece.sample_rate, piece.pts, piece.time_base = rate, n, Fraction(1, rate)
            f.mux(a.encode(piece))
        f.mux(a.encode(None))
        f.mux(s.encode(None))
    return path


def test_cut_starts_and_moves_as_asked(video, tmp_path):
    # Second 2 to 3, the camera jumps from the left half to the right one half way.
    views = np.array([[0, 16, 128]] * 3 + [[160, 16, 128]] * 3)
    out = tmp_path / "out.mp4"
    frames = cut(video, Attack(2, 3, "left"), views, 5, out, size=(128, 64))
    with av.open(str(out)) as f:
        shown = [p.to_ndarray(format="yuv420p")[:64, 8:120].mean() for p in f.decode(video=0)]
    assert frames == len(shown) == 25
    assert shown[0] == pytest.approx(20 + 50, abs=3)  # frame 50, although 40 is the keyframe
    assert shown[-1] == pytest.approx(120 + 74, abs=3)


def test_zoom_magnifies_the_right_place(video, tmp_path):
    # A view 64 wide around the edge between the halves (x = 160), shown at double size.
    out = tmp_path / "out.mp4"
    cut(video, Attack(2, 3, "left"), np.array([[144, 16, 64]] * 6), 5, out, size=(128, 64))
    with av.open(str(out)) as f:
        row = next(f.decode(video=0)).to_ndarray(format="yuv420p")[32, :128]
    assert abs(int(np.argmax(np.diff(row.astype(int)))) - 31) <= 1  # (160 - 144) * 2


def test_sound_stays_with_the_picture(video, tmp_path):
    out = tmp_path / "out.mp4"
    cut(video, Attack(2, 3, "left"), np.array([[0, 16, 128]] * 6), 5, out, size=(128, 64))
    with av.open(str(out)) as f:
        assert f.streams.audio[0].cctx.sample_rate == 48000
        frames = [(p.time, p.to_ndarray()[0]) for p in f.decode(audio=0)]
    loud = [t + i / 48000 for t, w in frames for i in np.flatnonzero(abs(w) > 0.5)]
    assert min(loud) == pytest.approx(0.5, abs=0.02)
    assert max(loud) == pytest.approx(0.6, abs=0.02)
