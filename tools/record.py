"""Save the result of a measurement with everything it was made with, so it can be made again.

Every measuring tool takes --json FILE. The file holds "result" and "made_with": the command, its
settings with the ones nobody typed, the commit, the versions, the processor, and which input files.
"""
import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from match_vision.clips.players import fingerprint

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("numpy", "scipy", "opencv-python", "torch", "ultralytics")


def add_json(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", type=Path, metavar="FILE", help="also save the result and its settings here")


def git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None  # a copy without git


def installed(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def made_with(args: argparse.Namespace, *inputs: str | Path) -> dict:
    """`inputs` are the files that change the result. Streams and missing files are left out."""
    torch = sys.modules.get("torch")  # not imported only to ask: it takes seconds
    return {
        "command": subprocess.list2cmdline([Path(sys.argv[0]).name, *sys.argv[1:]]),
        "settings": {k: v for k, v in vars(args).items() if k != "json"},
        "inputs": {Path(f).as_posix(): fingerprint(f) for f in inputs if Path(f).is_file()},
        "commit": git("rev-parse", "HEAD"),
        "changed_since_commit": bool(git("status", "--porcelain", "--", "src", "tools", "uv.lock")),
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "system": platform.system(),
        "packages": {p: installed(p) for p in PACKAGES},
        "gpu": torch.cuda.get_device_name() if torch and torch.cuda.is_available() else None,
    }


def plain(value: object) -> object:
    """NumPy numbers and paths, for JSON."""
    if isinstance(value, Path):
        return value.as_posix()
    return value.tolist() if hasattr(value, "tolist") else str(value)


def write(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1, ensure_ascii=False, default=plain), encoding="utf8")


def save(args: argparse.Namespace, result: dict, *inputs: str | Path) -> None:
    """Does nothing without --json."""
    if args.json:
        write(args.json, {"result": result, "made_with": made_with(args, *inputs)})
