#!/usr/bin/env python3
"""Lightweight local HTTP server for viewing GeoJSON files on an interactive map."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import sys
import threading
import webbrowser
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote, urlparse
from urllib.request import Request, urlopen

VIEWER_DIR = Path(__file__).resolve().parent
REPO_ROOT = VIEWER_DIR.parent
DEFAULT_GEOJSON_PATH = str(REPO_ROOT / "test.geojson")
STATIC_DIR = VIEWER_DIR / "static"
DEFAULT_DOTENV_PATHS = (VIEWER_DIR / ".env", REPO_ROOT / ".env")

CARTO_STYLES = {
    "positron": "light_all",
    "voyager": "rastertiles/voyager",
    "dark": "dark_all",
}
CARTO_SUBDOMAINS = ("a", "b", "c", "d")
CARTO_TILE_RE = re.compile(
    r"^/api/tiles/carto/(?P<style>[a-z]+)/(?P<z>\d+)/(?P<x>\d+)/(?P<y>\d+)(?P<retina>@2x)?\.png$"
)


def parse_dotenv_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a local .env file without external dependencies."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


def resolve_carto_api_key(
    key_file: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    dotenv_paths: Sequence[Path] = DEFAULT_DOTENV_PATHS,
) -> str | None:
    """Resolve CARTO_API_KEY from --carto-key-file, env var, or gitignored .env files."""
    if key_file:
        resolved_key_file = Path(os.path.expanduser(str(key_file))).resolve()
        if not resolved_key_file.is_file():
            raise FileNotFoundError(f"CARTO key file not found: {resolved_key_file}")
        token = resolved_key_file.read_text(encoding="utf-8").strip()
        return token or None

    environ = os.environ if env is None else env
    env_key = environ.get("CARTO_API_KEY", "").strip()
    if env_key:
        return env_key

    for dotenv_path in dotenv_paths:
        parsed = parse_dotenv_file(dotenv_path)
        file_key = parsed.get("CARTO_API_KEY", "").strip()
        if file_key:
            return file_key

    return None


def fetch_carto_tile(url: str, timeout: float = 10.0) -> tuple[int, str, bytes]:
    """Fetch an upstream CARTO raster tile."""
    req = Request(url, headers={"User-Agent": "jarrett-geojson-viewer/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        content_type = resp.headers.get("Content-Type", "image/png")
        return resp.status, content_type, resp.read()


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address,
        handler_cls,
        geojson_path: Path,
        static_dir: Path,
        carto_api_key: str | None = None,
    ):
        self.geojson_path = geojson_path
        self.static_dir = static_dir.resolve()
        self.carto_api_key = carto_api_key
        super().__init__(server_address, handler_cls)


class GeoJSONViewerHandler(BaseHTTPRequestHandler):
    """Serves static map assets, the target GeoJSON file, and proxied CARTO tiles."""

    server: ReusableThreadingHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        sys.stderr.write(f"[{self.log_date_time_string()}] {self.address_string()} - {format % args}\n")

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
        cache_control: str = "no-store",
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def _serve_static(self, rel_path: str) -> None:
        clean_rel = unquote(rel_path).lstrip("/")
        target = (self.server.static_dir / clean_rel).resolve()
        try:
            target.relative_to(self.server.static_dir)
        except ValueError:
            self._send_json({"error": "Forbidden"}, status=HTTPStatus.FORBIDDEN)
            return

        if not target.is_file():
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        mime_type, _ = mimetypes.guess_type(str(target))
        if mime_type is None:
            mime_type = "application/octet-stream"
        if mime_type.startswith("text/") or mime_type in ("application/javascript", "application/json"):
            content_type = f"{mime_type}; charset=utf-8"
        else:
            content_type = mime_type

        self._send_bytes(target.read_bytes(), content_type)

    def _serve_meta(self) -> None:
        path = self.server.geojson_path
        exists = path.is_file()
        stat = path.stat() if exists else None
        self._send_json(
            {
                "path": str(path),
                "name": path.name,
                "exists": exists,
                "size_bytes": stat.st_size if stat else 0,
                "mtime": stat.st_mtime if stat else None,
                "carto_key_configured": bool(self.server.carto_api_key),
            }
        )

    def _serve_geojson(self) -> None:
        path = self.server.geojson_path
        if not path.is_file():
            self._send_json(
                {"error": f"GeoJSON file not found: {path}"},
                status=HTTPStatus.NOT_FOUND,
            )
            return

        try:
            stat = path.stat()
            data = path.read_bytes()
        except OSError as exc:
            self._send_json(
                {"error": f"Failed to read GeoJSON file: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        self._send_bytes(
            data,
            "application/geo+json; charset=utf-8",
            extra_headers={
                "X-GeoJSON-Name": path.name,
                "X-GeoJSON-Mtime": str(stat.st_mtime),
            },
        )

    def _serve_carto_tile(self, route: str) -> None:
        match = CARTO_TILE_RE.match(route)
        if not match:
            self._send_json({"error": "Invalid tile request"}, status=HTTPStatus.BAD_REQUEST)
            return

        style = match.group("style")
        carto_path = CARTO_STYLES.get(style)
        if not carto_path:
            self._send_json({"error": f"Unknown CARTO style: {style}"}, status=HTTPStatus.NOT_FOUND)
            return

        api_key = self.server.carto_api_key
        if not api_key:
            self._send_json(
                {"error": "CARTO_API_KEY is not configured on the server"},
                status=HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return

        z = int(match.group("z"))
        x = int(match.group("x"))
        y = int(match.group("y"))
        retina = match.group("retina") or ""
        if z > 22:
            self._send_json({"error": "Invalid zoom level"}, status=HTTPStatus.BAD_REQUEST)
            return

        sub = CARTO_SUBDOMAINS[(x + y) % len(CARTO_SUBDOMAINS)]
        upstream_url = (
            f"https://{sub}.basemaps.cartocdn.com/{carto_path}/{z}/{x}/{y}{retina}.png"
            f"?key={quote(api_key, safe='')}"
        )

        try:
            status_code, content_type, body = fetch_carto_tile(upstream_url)
        except HTTPError as exc:
            self._send_json(
                {"error": f"Upstream CARTO tile error: HTTP {exc.code}"},
                status=HTTPStatus.BAD_GATEWAY,
            )
            return
        except URLError:
            self._send_json(
                {"error": "Failed to reach CARTO tile server"},
                status=HTTPStatus.BAD_GATEWAY,
            )
            return

        self._send_bytes(
            body,
            content_type,
            status=HTTPStatus(status_code),
            cache_control="public, max-age=86400",
        )

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path

        if route == "/" or route == "/index.html":
            self._serve_static("index.html")
        elif route.startswith("/static/"):
            self._serve_static(route[len("/static/"):])
        elif route == "/api/meta":
            self._serve_meta()
        elif route == "/api/geojson":
            self._serve_geojson()
        elif route.startswith("/api/tiles/carto/"):
            self._serve_carto_tile(route)
        else:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def resolve_geojson_path(raw_path: str) -> Path:
    return Path(os.path.expanduser(raw_path)).resolve()


def create_server(
    geojson_path: str | Path = DEFAULT_GEOJSON_PATH,
    host: str = "127.0.0.1",
    port: int = 8000,
    static_dir: Path = STATIC_DIR,
    carto_api_key: str | None = None,
) -> ReusableThreadingHTTPServer:
    resolved = resolve_geojson_path(str(geojson_path))
    return ReusableThreadingHTTPServer(
        (host, port),
        GeoJSONViewerHandler,
        geojson_path=resolved,
        static_dir=static_dir,
        carto_api_key=carto_api_key,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a local interactive map viewer for a GeoJSON file."
    )
    parser.add_argument(
        "file",
        nargs="?",
        default=DEFAULT_GEOJSON_PATH,
        help=f"Path to GeoJSON file to view (default: {DEFAULT_GEOJSON_PATH}).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000).",
    )
    parser.add_argument(
        "--carto-key-file",
        default=None,
        help=(
            "Optional path to a file containing your CARTO Basemaps API key "
            "(overrides CARTO_API_KEY env var and gitignored .env files)."
        ),
    )
    parser.add_argument(
        "--open",
        action="store_true",
        dest="open_browser",
        help="Automatically open the viewer in the default web browser.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        carto_api_key = resolve_carto_api_key(key_file=args.carto_key_file)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    server = create_server(
        args.file,
        host=args.host,
        port=args.port,
        carto_api_key=carto_api_key,
    )
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"

    print(f"GeoJSON Map Viewer listening on {url}")
    print(f"Serving file: {server.geojson_path}")
    if carto_api_key:
        print("CARTO basemaps: enabled (key proxied server-side)")
    else:
        print(
            "CARTO basemaps: no key configured (defaulting to OpenStreetMap; "
            "set CARTO_API_KEY, viewer/.env, or --carto-key-file to enable CARTO)"
        )
    if not server.geojson_path.is_file():
        print("Warning: target file does not currently exist; reload once created.", file=sys.stderr)
    print("Press Ctrl+C to stop.")

    if args.open_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
