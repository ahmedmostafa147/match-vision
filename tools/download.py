"""Get the detector: models/yolo11n.pt, the official weights of Ultralytics (AGPL-3.0, 5.6 MB).

    python tools/download.py

A .pt file can run code when it is loaded, so a file that is not the expected one is refused.
"""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt"
SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
MODEL = Path(__file__).resolve().parents[1] / "models/yolo11n.pt"


def fetch(url: str = URL, path: Path = MODEL, sha256: str = SHA256) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(url) as source:
            content = source.read()
        if hashlib.sha256(content).hexdigest() != sha256:
            sys.exit(f"{url} is not the expected file; nothing was saved")
        part.write_bytes(content)
        os.replace(part, path)
    elif hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        sys.exit(f"{path} is another file than the one these tools were measured with")
    print(f"{path} is ready")


if __name__ == "__main__":
    fetch()
