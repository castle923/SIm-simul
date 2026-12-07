"""Local server for the dashboard + dataset collection.

Serves ../dashboard at http://127.0.0.1:8765/ and accepts POST /upload from the
dashboard's dataset mode (index.html?dataset=N), writing YOLO-format samples to
train/dataset/{images,labels}/{train,val}/.
"""
import base64
import json
import os
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
NAME = re.compile(r"^[a-z0-9_]{1,40}$")
PNG_PREFIX = "data:image/png;base64,"


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive: one socket for thousands of uploads instead of one each

    def do_POST(self):
        if self.path != "/upload":
            return self.send_error(404)
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            name, split, png = body["name"], body["split"], body["png"]
            # the page is the only client, but never let a request choose a path
            if not NAME.match(name) or split not in ("train", "val") or not png.startswith(PNG_PREFIX):
                raise ValueError("bad field")
            for kind in ("images", "labels"):
                (DATASET / kind / split).mkdir(parents=True, exist_ok=True)
            (DATASET / "images" / split / f"{name}.png").write_bytes(base64.b64decode(png[len(PNG_PREFIX):]))
            (DATASET / "labels" / split / f"{name}.txt").write_text(str(body["label"]), encoding="utf-8")
        except (KeyError, ValueError, TypeError) as e:
            return self.send_error(400, str(e))
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def end_headers(self):  # the page and model change often: never let the browser serve a stale copy
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):  # keep the console quiet during 1000 uploads
        pass


if __name__ == "__main__":
    handler = partial(Handler, directory=str(ROOT.parent / "dashboard"))
    port = int(os.environ.get("PORT", 8765))  # the app's preview passes PORT when 8765 is already taken
    # On Windows SO_REUSEADDR lets a second server bind a port that is in use; requests then land on either one at random.
    ThreadingHTTPServer.allow_reuse_address = False
    print(f"serving http://127.0.0.1:{port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()
