"""Serve the battery-binder workbench on the local machine."""

import argparse
import json
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from model import DATA, DEFAULT_LAB_DATA, ROOT, ScreeningModels


class AppHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, models, **kwargs):
        self.models = models
        super().__init__(*args, directory=str(ROOT / "web"), **kwargs)

    def send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/catalog":
            self.send_json(self.models.catalog())
            return
        if path == "/lab-template.csv":
            body = (DATA / "lab-template.csv").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="lab-template.csv"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path.startswith("/api/"):
            self.send_json({"error": "找不到接口。"}, HTTPStatus.NOT_FOUND)
            return
        super().do_GET()

    def do_POST(self):
        if urlsplit(self.path).path != "/api/predict":
            self.send_json({"error": "找不到接口。"}, HTTPStatus.NOT_FOUND)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                raise ValueError("请求为空或超过大小限制。")
            try:
                payload = json.loads(self.rfile.read(size))
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise ValueError("请求需为 UTF-8 JSON。") from error
            self.send_json(self.models.predict(payload))
        except ValueError as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)


def serve(port, lab_path):
    models = ScreeningModels(lab_path=lab_path)
    handler = partial(AppHandler, models=models)
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        print(f"本地网页 http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="启动电极粘结剂配方网页。")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--lab-data", type=Path, default=DEFAULT_LAB_DATA)
    args = parser.parse_args()
    try:
        serve(args.port, args.lab_data)
    except (OSError, ValueError) as error:
        parser.exit(1, f"启动失败：{error}\n")
