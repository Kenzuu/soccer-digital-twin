"""
レビューサーバー（Phase 2 Day 13-14）

ブラウザのレビューツールからの評価を受け取り、
output/review/latest_review.json に保存するローカル HTTP サーバー。

起動方法:
    cd soccer_digital_twin
    python3 scripts/review_server.py

アクセス先:
    http://localhost:8765/

保存先:
    output/review/latest_review.json
"""
from __future__ import annotations

import json
import os
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

# ── パス設定 ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REVIEW_DIR   = PROJECT_ROOT / "output" / "review"
SAVE_PATH    = REVIEW_DIR / "latest_review.json"
PORT = 8765


class ReviewHandler(SimpleHTTPRequestHandler):
    """静的ファイル配信（Range 対応）+ /save_review POST エンドポイント"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(REVIEW_DIR), **kwargs)

    # ── GET: Range リクエスト対応の静的ファイル配信 ──
    def do_GET(self):
        # Range ヘッダーがある場合（動画ストリーミング）は手動処理
        range_header = self.headers.get("Range")
        if range_header and not self.path.startswith("/save_review"):
            self._serve_range(range_header)
        else:
            super().do_GET()

    def _serve_range(self, range_header: str):
        """HTTP Range リクエストを処理してファイルの一部を返す"""
        # パスを解決してローカルファイルを特定
        path = self.translate_path(self.path)
        try:
            file_size = os.path.getsize(path)
        except OSError:
            self.send_error(404, "File not found")
            return

        # "bytes=start-end" を解析
        try:
            range_spec = range_header.split("=", 1)[1]
            start_str, end_str = range_spec.split("-", 1)
            start = int(start_str) if start_str else 0
            end   = int(end_str)   if end_str   else file_size - 1
        except (ValueError, IndexError):
            self.send_error(400, "Bad Range header")
            return

        end = min(end, file_size - 1)
        length = end - start + 1

        import mimetypes
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"

        try:
            with open(path, "rb") as f:
                f.seek(start)
                data = f.read(length)
        except OSError:
            self.send_error(500, "Read error")
            return

        self.send_response(206)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(data)

    # ── POST: 評価 JSON 保存 ──
    def do_POST(self):
        if self.path == "/save_review":
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                data = json.loads(body.decode("utf-8"))

                SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
                with open(SAVE_PATH, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)

                print(f"[Review] ✅ 評価を保存しました: {SAVE_PATH}")
                self._json_response(200, {"ok": True, "path": str(SAVE_PATH)})
            except Exception as e:
                print(f"[Review] ❌ 保存失敗: {e}", file=sys.stderr)
                self._json_response(500, {"ok": False, "error": str(e)})
        else:
            self.send_response(404)
            self.end_headers()

    # ── OPTIONS: CORS プリフライト ──
    def do_OPTIONS(self):
        self.send_response(200)
        self._cors_headers()
        self.end_headers()

    # ── ヘルパー ──
    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json_response(self, code: int, data: dict):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        # 画像・JS などのアセットリクエストは表示しない
        url = str(args[0]) if args else ""
        if any(url.endswith(ext) for ext in (".jpg", ".png", ".ico", ".css", ".js")):
            return
        super().log_message(fmt, *args)


if __name__ == "__main__":
    if not REVIEW_DIR.exists():
        print(f"[Review] エラー: {REVIEW_DIR} が存在しません。先にパイプラインを実行してください。")
        sys.exit(1)

    url = f"http://localhost:{PORT}/index.html"
    print(f"[Review Server] 起動中: {url}")
    print(f"[Review Server] 評価保存先: {SAVE_PATH}")
    print(f"[Review Server] 終了: Ctrl+C")
    print("-" * 60)

    server = HTTPServer(("localhost", PORT), ReviewHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Review Server] 停止しました")
