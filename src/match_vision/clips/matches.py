"""One analysed match on disk: its clips, and what the analyst decided about each.

A match is a folder with the clip files and clips.json. clips.json always describes files
that exist: it is written after a clip is cut, never before.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import av
import numpy as np

from match_vision.clips.attacks import Attack, find_attacks, limits
from match_vision.clips.cutting import camera_path, cut
from match_vision.clips.players import HZ, Progress, average_x, detect_once, log_progress, on_pitch, read_pitch
from match_vision.config import USUAL, Players, Settings


@dataclass
class Clip:
    id: int
    start: float  # seconds in the match video
    end: float
    side: str
    found: tuple[float, float]  # the times the detector chose, to go back to
    file: str = ""
    status: str = "new"  # new, keep, drop


@dataclass
class Match:
    folder: Path
    video: Path
    keypoints: Path
    length: float  # seconds
    clips: list[Clip]
    title: str = ""
    limits: dict[str, float] = field(default_factory=dict)  # what find_attacks() was given
    # Kept with the match: with others a clip cut again later would wait for a new look at the whole video.
    settings: Players = USUAL.players

    @classmethod
    def analyse(cls, folder: Path, video: Path, keypoints: Path, title: str = "",
                progress: Progress = log_progress, settings: Settings = USUAL) -> "Match":
        """Find the attacks. The clip files do not exist yet: call cut_all()."""
        metres = find_players(video, keypoints, settings.players, progress).metres
        x = average_x(metres)
        used = limits(x, HZ, settings.attacks.share)
        attacks = find_attacks(x, HZ, **used)
        clips = [Clip(n, round(a.start, 1), round(a.end, 1), a.side,
                      (round(a.start, 1), round(a.end, 1))) for n, a in enumerate(attacks, 1)]
        return cls(folder, video, keypoints, len(metres) / HZ, clips, title, used, settings.players)

    @classmethod
    def load(cls, folder: Path) -> "Match":
        d = json.loads((folder / "clips.json").read_text(encoding="utf8"))
        return cls(folder, Path(d["video"]), Path(d["keypoints"]), d["length"],
                   [Clip(**c) for c in d["clips"]], d.get("title", ""), d.get("limits", {}),
                   Players(**d.get("players", {})))

    def save(self) -> None:
        d = {"video": str(self.video.resolve()), "keypoints": str(self.keypoints.resolve()),
             "title": self.title, "length": self.length, "limits": self.limits,
             "players": self.settings.model_dump(),
             "clips": [asdict(c) for c in self.clips]}
        part = self.folder / "clips.json.part"
        part.write_text(json.dumps(d, indent=1), encoding="utf8")
        os.replace(part, self.folder / "clips.json")  # all or nothing, even if we crash

    def clip(self, clip_id: int) -> Clip:
        return next(c for c in self.clips if c.id == clip_id)

    def cut(self, clip: Clip, start: float, end: float) -> str:
        """Write the clip with these times to a new file and return its name.

        Never over the old file: the browser may be playing it.
        """
        seen = players(self.video, self.keypoints, self.settings)
        views = camera_path(seen.pixels[int(start * HZ):int(end * HZ) + 1], clip.side,
                            seen.size[0], seen.pitch_rows, seen.size[1])
        name = f"{clip.id:02}_{int(start // 60):02}-{int(start % 60):02}_{clip.side}"
        n = 1
        while (out := self.folder / (f"{name}_{n}.mp4" if n > 1 else f"{name}.mp4")).exists():
            n += 1
        try:
            cut(self.video, Attack(start, end, clip.side), views, HZ, out)
        except BaseException:
            out.unlink(missing_ok=True)
            raise
        return out.name

    def cut_all(self, progress: Progress = log_progress) -> None:
        """Write the file of every clip. Two at a time: decoding already uses every core."""
        with ThreadPoolExecutor(2) as pool:
            files = pool.map(lambda c: self.cut(c, c.start, c.end), self.clips)
            try:
                for n, (clip, clip.file) in enumerate(zip(self.clips, files), 1):  # noqa: B007
                    progress(n, len(self.clips))
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise


class Seen(NamedTuple):
    pixels: list[np.ndarray]  # the players of every image
    metres: list[np.ndarray]
    size: tuple[int, int]  # of the image
    pitch_rows: tuple[float, float]


def find_players(video: Path, keypoints: Path, settings: Players = USUAL.players,
                 progress: Progress = log_progress) -> Seen:
    with av.open(str(video)) as v:
        size = w, _ = v.streams.video[0].cctx.width, v.streams.video[0].cctx.height
    pitch = read_pitch(keypoints, size)
    rows = detect_once(video, pitch.crop(), settings.model, min(settings.imgsz, -(-w // 32) * 32),
                       progress=progress)
    return Seen(*on_pitch(rows, pitch, settings.conf), size, pitch.rows())


players = lru_cache(2)(find_players)
