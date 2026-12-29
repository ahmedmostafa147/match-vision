"""Cut attacks out of a panoramic video, with a virtual camera that follows the play."""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from match_vision.clips.attacks import Attack

SIZE = (1600, 720)  # size of a clip, 20:9 like a phone held sideways
# These numbers are for the camera they were chosen on: an image 4096 wide, with the pitch in
# rows 154 to 718. camera_path() scales them to other cameras.
WIDTH, PITCH = 4096, (154, 718)
ROWS = (40, 760)  # the camera never looks above or below these image rows
# Far away the same metres take fewer pixels, so a narrower view shows as much of the pitch.
FAR, NEAR = (200, 1000), (320, 1600)  # (image row of the players' feet, width of the view)


def camera_path(pixels: list[np.ndarray], side: str, image_width: int,
                pitch_rows: tuple[float, float] = PITCH, image_height: float = np.inf,
                front: float = 0.2, smooth: int = 11) -> np.ndarray:
    """Left, top and width of the camera's view, one row for every sample of one clip.

    It follows the players nearest to the attacked goal, not the average player: the ball is
    in front of the crowd. `front` is the share of players ahead of the point it centres on.
    """
    def row(y: float) -> float:
        share = (y - PITCH[0]) / (PITCH[1] - PITCH[0])  # 0 at the far line, 1 at the near one
        return pitch_rows[0] + share * (pitch_rows[1] - pitch_rows[0])

    top, bottom = max(0, row(ROWS[0])), min(image_height, row(ROWS[1]))
    scale, shape = image_width / WIDTH, SIZE[1] / SIZE[0]
    aim = np.full((len(pixels), 2), np.nan)
    for i, p in enumerate(pixels):
        if len(p):
            to_goal = p[:, 0] if side == "left" else -p[:, 0]
            half = p[to_goal <= np.median(to_goal)]  # the half of the players near the goal
            aim[i] = abs(np.quantile(to_goal, front)), np.median(half[:, 1])
    known = np.flatnonzero(~np.isnan(aim[:, 0]))
    if not len(known):  # nobody found: the middle of the pitch, as wide as possible
        aim[:], known = (image_width / 2, row(NEAR[0])), np.arange(len(aim))
    x, y = (np.interp(np.arange(len(aim)), known, a[known]) for a in aim.T)
    x, y = (np.convolve(np.pad(a, smooth // 2, mode="edge"), np.ones(smooth) / smooth,
                        mode="valid") for a in (x, y))
    width = np.interp(y, (row(FAR[0]), row(NEAR[0])), (FAR[1] * scale, NEAR[1] * scale))
    width = np.minimum(width, (bottom - top) / shape)
    height = width * shape
    return np.stack([np.clip(x - width / 2, 0, image_width - width),
                     np.clip(y - height / 2, top, bottom - height), width], axis=1)


def cut(video: Path, clip: Attack, views: np.ndarray, hz: float, out: Path,
        size: tuple[int, int] = SIZE) -> int:
    """Write one clip with its sound and return its number of frames. `views`: camera_path().

    Decoding, moving the camera and encoding run at the same time: this thread decodes,
    `cameras` make the pictures, and the single `encoder` writes them in order.
    """
    with av.open(str(video)) as source, \
            av.open(str(out), "w", options={"movflags": "faststart"}) as target, \
            ThreadPoolExecutor(3) as cameras, ThreadPoolExecutor(1) as encoder:
        stream = source.streams.video[0]
        stream.cctx.thread_type = "AUTO"
        rate = stream.average_rate
        zero = float((stream.start_time or 0) * stream.time_base)
        writer = target.add_stream("libx264", rate=rate,
                                   options={"preset": "veryfast", "crf": "23"})
        c = writer.cctx
        c.width, c.height, c.pix_fmt = *size, "yuv420p"
        sound = read_sound(source, target, zero + clip.start, zero + clip.end)

        def write(n: int, picture: Future) -> None:
            frame = av.VideoFrame.from_ndarray(picture.result(), "yuv420p")
            frame.pts, frame.time_base = n, 1 / rate
            target.mux(writer.encode(frame))
            while sound and sound[0].pts * sound[0].time_base <= n / rate:
                target.mux(sound.pop(0))  # sound next to its picture, so the clip can stream

        # A video can only be entered at a keyframe, so go to the one before and skip ahead.
        source.seek(int((zero + clip.start) / stream.time_base), stream=stream)
        done, waiting = 0, deque()
        for frame in source.decode(stream):
            t = float(frame.pts * stream.time_base) - zero
            if t < clip.start - 1e-6:
                continue
            if t >= clip.end:
                break
            at = (t - clip.start) * hz
            view = [np.interp(at, np.arange(len(views)), v) for v in views.T]
            waiting.append(encoder.submit(write, done, cameras.submit(look, frame, *view, size)))
            done += 1
            if len(waiting) > 12:  # a frame takes 7 MB: do not decode far ahead
                waiting.popleft().result()
        for w in waiting:
            w.result()
        target.mux(writer.encode(None))
        target.mux(sound)
    return done


def look(frame: av.VideoFrame, left: float, top: float, width: float,
         size: tuple[int, int]) -> np.ndarray:
    """The camera's view, scaled to `size`, without going through RGB.

    Positions are not rounded to whole pixels: that would make a slow camera shake.
    """
    whole = frame.to_ndarray(format="yuv420p")
    h, w = frame.height, frame.width
    s = width / size[0]

    def warp(plane: np.ndarray, shrink: int) -> np.ndarray:
        # Pixel n covers n to n + 1, so centres are at + 0.5.
        shift = [v / shrink + s / 2 - 0.5 for v in (left, top)]
        return cv2.warpAffine(plane, np.array([[s, 0, shift[0]], [0, s, shift[1]]]),
                              (size[0] // shrink, size[1] // shrink),
                              flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    # The two colour planes have half the size of the brightness plane.
    colour = [warp(p, 2) for p in whole[h:].reshape(2, h // 2, w // 2)]
    return np.concatenate([warp(whole[:h], 1), np.stack(colour).reshape(-1, size[0])])


def read_sound(source, target, start: float, end: float) -> list[av.Packet]:
    """The sound from `start` to `end` as AAC packets of a new stream. Empty without sound."""
    if not source.streams.audio:
        return []
    stream = source.streams.audio[0]
    rate, parts, first = stream.cctx.sample_rate, [], None
    source.seek(int(start / stream.time_base), stream=stream)
    to_float = av.AudioResampler(format="fltp", layout="stereo", rate=rate)
    for frame in source.decode(stream):
        t = float(frame.pts * stream.time_base)
        if t >= end:
            break
        first = t if first is None else first
        parts += [f.to_ndarray() for f in to_float.resample(frame)]
    if not parts:
        return []
    skip = round((start - first) * rate)
    samples = np.concatenate(parts, axis=1)
    samples = np.pad(samples, ((0, 0), (max(0, -skip), 0)))  # the sound may start late
    samples = samples[:, max(0, skip):][:, :round((end - start) * rate)]

    writer = target.add_stream("aac", rate=rate, layout="stereo")
    writer.cctx.bit_rate = 128_000
    packets = []
    for n in range(0, samples.shape[1], 1024):
        piece = av.AudioFrame.from_ndarray(np.ascontiguousarray(samples[:, n:n + 1024]),
                                           "fltp", "stereo")
        piece.sample_rate, piece.pts, piece.time_base = rate, n, Fraction(1, rate)
        packets += writer.encode(piece)
    return packets + writer.encode(None)
