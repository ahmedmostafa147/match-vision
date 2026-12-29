"""Build the public offside page into site/: static files, no server, nothing leaves the visitor.

    .venv\\Scripts\\python tools\\build_site.py            # build
    .venv\\Scripts\\python tools\\build_site.py --serve    # build, and open http://127.0.0.1:8100
"""
import argparse
import hashlib
import http.server
import json
import shutil
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE, WEB, CODE = ROOT / "site", ROOT / "web", ROOT / "src/match_vision"
MODULES = ("pitch.py", "detection/onnx.py",
           *(f"offside/{name}.py" for name in ("marks", "paint", "referee", "camera", "scene")))
MODEL = ROOT / "models/yolo11n.onnx"
HOME = "https://offside-line.vercel.app"  # link previews need the full address
TITLE = "خط التسلل: حكم من صورة، وهامش الغلط معاه"
ABOUT = "ارفع لقطة ودوس على المهاجم. البرنامج يلاقي الملعب والفريقين وآخر مدافع، ويقول تسلل ولا لأ، أو يقول إن اللقطة ما تكفيش."
FOOT = """
  <footer class="soft" style="margin-top:32px;padding-top:16px;border-top:1px solid var(--line)">
    <p>كل الحساب بيحصل على جهازك: صورتك ما بتتبعتش لأي سيرفر.</p>
    <p>اللاعيبة بيلاقيهم YOLO11 من Ultralytics (AGPL-3.0). اللقطة الجاهزة من SoccerTrack v2 (CC BY 4.0).</p>
    <p><a href="https://github.com/ahmedmostafa147/match-vision">الكود كله مفتوح (AGPL-3.0)</a></p>
  </footer>
</main>"""


def swap(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"offside.html changed, not found once: {old}")
    return text.replace(old, new)


def build() -> None:
    if not MODEL.exists():
        raise SystemExit("models/yolo11n.onnx is missing: yolo export model=models/yolo11n.pt format=onnx dynamic=True")
    shutil.rmtree(SITE, ignore_errors=True)
    shutil.copytree(WEB, SITE, ignore=shutil.ignore_patterns("bridge.py"))
    for name in MODULES:
        (SITE / "match_vision" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(CODE / name, SITE / "match_vision" / name)
    shutil.copy(WEB / "bridge.py", SITE / "match_vision")
    shutil.copy(MODEL, SITE)
    shutil.copy(next((ROOT / ".venv").rglob("ultralytics-*.dist-info/licenses/LICENSE")), SITE)  # AGPL-3.0
    page = (CODE / "offside/offside.html").read_text(encoding="utf8")
    page = swap(page, '    <a class="button" href="/review">مراجعة المقاطع</a>\n', "")
    page = swap(page, "<title>خط التسلل</title>", f"""<title>{TITLE}</title>
<meta name="description" content="{ABOUT}">
<meta property="og:title" content="{TITLE}">
<meta property="og:description" content="{ABOUT}">
<meta property="og:image" content="{HOME}/example/card.jpg">
<meta property="og:url" content="{HOME}/">
<meta name="twitter:card" content="summary_large_image">""")
    page = swap(page, "</main>", FOOT.lstrip("\n"))
    page = swap(page, "<script>\n{\n", '<script src="engine.js"></script>\n<script>\n{\n')
    (SITE / "index.html").write_text(page, encoding="utf8", newline="\n")
    program = [SITE / "worker.js", *sorted((SITE / "match_vision").rglob("*.py"))]
    version = hashlib.sha256(b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in program)).hexdigest()[:12]
    (SITE / "version.txt").write_text(version)  # engine.js looks here for a newer program
    size = sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file())
    print(f"{SITE}: {size / 1e6:.1f} MB")


class Handler(http.server.SimpleHTTPRequestHandler):
    """The same headers as the public host, so that the threads of ONNX Runtime also work here."""
    headers_wanted = json.loads((WEB / "vercel.json").read_text(encoding="utf8"))["headers"][0]["headers"]

    def end_headers(self) -> None:
        for h in self.headers_wanted:
            self.send_header(h["key"], h["value"])
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", action="store_true")
    build()
    if parser.parse_args().serve:
        http.server.ThreadingHTTPServer(("127.0.0.1", 8100), partial(Handler, directory=str(SITE))).serve_forever()
