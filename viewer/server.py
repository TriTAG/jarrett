#!/usr/bin/env python3
"""Lightweight local HTTP server for viewing PMTiles archives and GeoJSON files with MapLibre GL JS."""

from __future__ import annotations

import argparse
import json
import math
import mimetypes
import os
import re
import sys
import tempfile
import threading
import tomllib
import uuid
import webbrowser
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import formatdate
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote, unquote, urlparse
from urllib.request import Request, urlopen

VIEWER_DIR = Path(__file__).resolve().parent
REPO_ROOT = VIEWER_DIR.parent
DEFAULT_GEOJSON_PATH = str(REPO_ROOT / "test.geojson")
DEFAULT_ISSUES_DIR = REPO_ROOT / "map_issues"
STATIC_DIR = VIEWER_DIR / "static"
DEFAULT_DOTENV_PATHS = (VIEWER_DIR / ".env", REPO_ROOT / ".env")

ISSUE_STATUSES = ("new", "classified", "in-progress", "in review", "accepted")
ISSUE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
BYTE_RANGE_RE = re.compile(r"^bytes=\s*(\d*)-(\d*)$", re.IGNORECASE)
STREAM_CHUNK_BYTES = 65_536
MAX_JSON_BODY_BYTES = 1_048_576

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


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_repo_relative_path(path: Path | None) -> str | None:
    if path is None:
        return None
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def validate_issue_id(issue_id: str) -> str:
    if not isinstance(issue_id, str) or not ISSUE_ID_RE.match(issue_id):
        raise ValueError("Invalid issue ID.")
    return issue_id


def normalize_bbox(raw_bbox: object) -> list[float]:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        raise ValueError("bbox must be a 4-element list [west, south, east, north].")
    values: list[float] = []
    for coord in raw_bbox:
        if isinstance(coord, bool) or not isinstance(coord, (int, float)):
            raise ValueError("bbox coordinates must be numbers.")
        val = float(coord)
        if not math.isfinite(val):
            raise ValueError("bbox coordinates must be finite numbers.")
        values.append(val)

    west, south, east, north = values
    if west > east:
        west, east = east, west
    if south > north:
        south, north = north, south
    if west < -180.0 or east > 180.0 or south < -90.0 or north > 90.0:
        raise ValueError("bbox coordinates are out of geographic bounds.")
    return [round(west, 6), round(south, 6), round(east, 6), round(north, 6)]


def normalize_optional_text(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string or null.")
    cleaned = value.strip()
    return cleaned if cleaned else None


def normalize_optional_zoom(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("zoom must be a finite number between 0 and 24, or null.")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or val > 24.0:
        raise ValueError("zoom must be a finite number between 0 and 24, or null.")
    return val


def normalize_comments(raw_comments: object, now_iso: str) -> list[dict[str, str]]:
    if raw_comments is None:
        return []
    if isinstance(raw_comments, str):
        cleaned = raw_comments.strip()
        return [{"text": cleaned, "created_at": now_iso}] if cleaned else []
    if not isinstance(raw_comments, list):
        raise ValueError("comments must be a list or string.")

    result: list[dict[str, str]] = []
    for entry in raw_comments:
        if isinstance(entry, str):
            cleaned = entry.strip()
            if cleaned:
                result.append({"text": cleaned, "created_at": now_iso})
        elif isinstance(entry, Mapping):
            text = entry.get("text")
            if not isinstance(text, str):
                raise ValueError("Each comment object must have a string 'text' field.")
            cleaned = text.strip()
            if cleaned:
                created_at = entry.get("created_at")
                ts = created_at if isinstance(created_at, str) and created_at.strip() else now_iso
                result.append({"text": cleaned, "created_at": ts})
        else:
            raise ValueError("Each comment must be a string or object with 'text'.")
    return result


def normalize_status(raw_status: object, default: str = "new") -> str:
    if raw_status is None:
        return default
    if not isinstance(raw_status, str):
        raise ValueError(f"status must be one of: {', '.join(ISSUE_STATUSES)}.")
    cleaned = raw_status.strip().lower()
    if cleaned not in ISSUE_STATUSES:
        raise ValueError(f"Invalid status '{raw_status}'. Must be one of: {', '.join(ISSUE_STATUSES)}.")
    return cleaned


def _write_json_atomic(target: Path, payload: Mapping[str, object]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp-", suffix=".json")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(serialized)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def load_issue_file(path: Path) -> dict[str, object] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    issue_id = raw.get("id")
    if not isinstance(issue_id, str) or not ISSUE_ID_RE.match(issue_id):
        raw["id"] = path.stem
    raw.setdefault("map", "")
    raw.setdefault("config", None)
    raw.setdefault("geojson", None)
    raw.setdefault("description", "")
    raw.setdefault("bbox", None)
    raw.setdefault("zoom", None)
    raw.setdefault("band", None)
    raw.setdefault("comments", [])
    raw.setdefault("classification", None)
    raw.setdefault("github_issue", None)
    raw.setdefault("status", "new")
    raw.setdefault("created_at", "")
    raw.setdefault("updated_at", raw.get("created_at", ""))
    return raw


def list_issues(
    issues_dir: Path,
    *,
    status: str | None = None,
    map_filter: str | None = None,
    classification: str | None = None,
    has_github_issue: str | None = None,
    query: str | None = None,
) -> list[dict[str, object]]:
    if not issues_dir.is_dir():
        return []

    issues: list[dict[str, object]] = []
    for path in sorted(issues_dir.glob("*.json")):
        if path.name.startswith("."):
            continue
        record = load_issue_file(path)
        if record is not None:
            issues.append(record)

    issues.sort(
        key=lambda item: (str(item.get("created_at") or ""), str(item.get("id") or "")),
        reverse=True,
    )

    if status:
        status_norm = status.strip().lower()
        issues = [i for i in issues if str(i.get("status") or "").lower() == status_norm]

    if map_filter:
        map_norm = map_filter.strip()
        issues = [i for i in issues if str(i.get("map") or "") == map_norm]

    if classification:
        cls_norm = classification.strip()
        if cls_norm == "__null__":
            issues = [i for i in issues if not i.get("classification")]
        else:
            issues = [
                i for i in issues
                if str(i.get("classification") or "").lower() == cls_norm.lower()
            ]

    if has_github_issue:
        gh_norm = has_github_issue.strip().lower()
        if gh_norm in ("true", "1", "yes", "linked"):
            issues = [i for i in issues if bool(i.get("github_issue"))]
        elif gh_norm in ("false", "0", "no", "unlinked"):
            issues = [i for i in issues if not i.get("github_issue")]

    if query:
        q = query.strip().lower()
        if q:
            filtered: list[dict[str, object]] = []
            for item in issues:
                comments_text = " ".join(
                    c.get("text", "") if isinstance(c, Mapping) else str(c)
                    for c in (item.get("comments") or [])
                )
                haystack = " ".join(
                    str(v)
                    for v in (
                        item.get("id") or "",
                        item.get("map") or "",
                        item.get("description") or "",
                        item.get("classification") or "",
                        item.get("github_issue") or "",
                        item.get("status") or "",
                        comments_text,
                    )
                ).lower()
                if q in haystack:
                    filtered.append(item)
            issues = filtered

    return issues


def create_issue_record(
    issues_dir: Path,
    payload: Mapping[str, object],
    *,
    default_map: str,
    default_config: str | None = None,
    default_geojson: str | None = None,
) -> dict[str, object]:
    if not isinstance(payload, Mapping):
        raise ValueError("Request body must be a JSON object.")

    raw_desc = payload.get("description")
    if not isinstance(raw_desc, str) or not raw_desc.strip():
        raise ValueError("description is required and must be a non-empty string.")
    description = raw_desc.strip()

    bbox = normalize_bbox(payload.get("bbox"))
    now_iso = utc_now_iso()

    raw_map = payload.get("map")
    if raw_map is None:
        map_name = default_map
    elif isinstance(raw_map, str) and raw_map.strip():
        map_name = raw_map.strip()
    else:
        raise ValueError("map must be a non-empty string.")

    config_val = (
        normalize_optional_text(payload["config"], "config")
        if "config" in payload
        else default_config
    )
    geojson_val = (
        normalize_optional_text(payload["geojson"], "geojson")
        if "geojson" in payload
        else default_geojson
    )

    comments = normalize_comments(payload.get("comments"), now_iso)
    zoom = normalize_optional_zoom(payload.get("zoom"))
    band = normalize_optional_text(payload.get("band"), "band")
    classification = normalize_optional_text(payload.get("classification"), "classification")
    github_issue = normalize_optional_text(payload.get("github_issue"), "github_issue")
    status = normalize_status(payload.get("status"), default="new")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    issue_id = f"{stamp}-{uuid.uuid4().hex[:6]}"
    record: dict[str, object] = {
        "id": issue_id,
        "map": map_name,
        "config": config_val,
        "geojson": geojson_val,
        "description": description,
        "bbox": bbox,
        "zoom": zoom,
        "band": band,
        "comments": comments,
        "classification": classification,
        "github_issue": github_issue,
        "status": status,
        "created_at": now_iso,
        "updated_at": now_iso,
    }

    target = issues_dir / f"{issue_id}.json"
    _write_json_atomic(target, record)
    return record


def update_issue_record(
    issues_dir: Path,
    issue_id: str,
    payload: Mapping[str, object],
) -> dict[str, object]:
    clean_id = validate_issue_id(issue_id)
    target = issues_dir / f"{clean_id}.json"
    if not target.is_file():
        raise FileNotFoundError(f"Issue not found: {clean_id}")

    record = load_issue_file(target)
    if record is None:
        raise ValueError(f"Failed to read issue record: {clean_id}")

    if not isinstance(payload, Mapping):
        raise ValueError("Request body must be a JSON object.")

    now_iso = utc_now_iso()

    if "description" in payload:
        raw_desc = payload["description"]
        if not isinstance(raw_desc, str) or not raw_desc.strip():
            raise ValueError("description must be a non-empty string.")
        record["description"] = raw_desc.strip()

    if "map" in payload:
        raw_map = payload["map"]
        if not isinstance(raw_map, str) or not raw_map.strip():
            raise ValueError("map must be a non-empty string.")
        record["map"] = raw_map.strip()

    if "bbox" in payload:
        record["bbox"] = normalize_bbox(payload["bbox"])

    if "zoom" in payload:
        record["zoom"] = normalize_optional_zoom(payload["zoom"])

    if "band" in payload:
        record["band"] = normalize_optional_text(payload["band"], "band")

    if "status" in payload:
        record["status"] = normalize_status(payload["status"])

    if "classification" in payload:
        record["classification"] = normalize_optional_text(payload["classification"], "classification")

    if "github_issue" in payload:
        record["github_issue"] = normalize_optional_text(payload["github_issue"], "github_issue")

    if "comments" in payload:
        record["comments"] = normalize_comments(payload["comments"], now_iso)

    if "add_comment" in payload:
        new_comment = payload["add_comment"]
        if not isinstance(new_comment, str) or not new_comment.strip():
            raise ValueError("add_comment must be a non-empty string.")
        existing = list(record.get("comments") or [])
        existing.append({"text": new_comment.strip(), "created_at": now_iso})
        record["comments"] = existing

    record["updated_at"] = now_iso
    _write_json_atomic(target, record)
    return record


def delete_issue_record(issues_dir: Path, issue_id: str) -> None:
    clean_id = validate_issue_id(issue_id)
    target = issues_dir / f"{clean_id}.json"
    if not target.is_file():
        raise FileNotFoundError(f"Issue not found: {clean_id}")
    target.unlink()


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
        config_path: Path | None = None,
        issues_dir: Path = DEFAULT_ISSUES_DIR,
        *,
        target: ViewerTarget | None = None,
    ):
        resolved_target = target if target is not None else resolve_target(geojson_path)
        self.mode = resolved_target.mode
        self.target_path = resolved_target.path
        self.geojson_path: Path | None = (
            resolved_target.path if resolved_target.mode == "geojson" else None
        )
        self.pmtiles_path: Path | None = (
            resolved_target.path if resolved_target.mode == "pmtiles" else None
        )
        self.overlay_path: Path | None = (
            resolved_target.overlay_path if resolved_target.mode == "pmtiles" else None
        )
        self.static_dir = static_dir.resolve()
        self.carto_api_key = carto_api_key
        self.config_path = config_path.resolve() if config_path is not None else None
        self.issues_dir = issues_dir.resolve()
        self.issues_lock = threading.Lock()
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
        if self.command != "HEAD":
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
        path = self.server.target_path
        exists = path.is_file()
        stat = path.stat() if exists else None
        config_rel = format_repo_relative_path(self.server.config_path)
        target_rel = format_repo_relative_path(path)
        geojson_rel = format_repo_relative_path(self.server.geojson_path)
        pmtiles_rel = format_repo_relative_path(self.server.pmtiles_path)
        overlay_path = self.server.overlay_path
        overlay_exists = bool(
            self.server.mode == "pmtiles" and overlay_path is not None and overlay_path.is_file()
        )
        map_id = config_rel or target_rel or path.name
        self._send_json(
            {
                "mode": self.server.mode,
                "path": str(path),
                "name": path.name,
                "exists": exists,
                "size_bytes": stat.st_size if stat else 0,
                "mtime": stat.st_mtime if stat else None,
                "etag": compute_file_etag(stat) if stat else None,
                "carto_key_configured": bool(self.server.carto_api_key),
                "config": config_rel,
                "geojson": geojson_rel,
                "pmtiles": pmtiles_rel,
                "pmtiles_url": "/api/pmtiles" if self.server.mode == "pmtiles" else None,
                "overlay": format_repo_relative_path(overlay_path),
                "overlay_url": "/api/overlay" if self.server.mode == "pmtiles" else None,
                "overlay_exists": overlay_exists,
                "map_id": map_id,
                "issues_dir": format_repo_relative_path(self.server.issues_dir),
                "issue_statuses": list(ISSUE_STATUSES),
            }
        )

    def _read_json_body(self) -> dict[str, object] | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json({"error": "Missing Content-Length header"}, status=HTTPStatus.LENGTH_REQUIRED)
            return None
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json({"error": "Invalid Content-Length header"}, status=HTTPStatus.BAD_REQUEST)
            return None
        if length < 0 or length > MAX_JSON_BODY_BYTES:
            self._send_json({"error": "Request body too large"}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return None
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, status=HTTPStatus.BAD_REQUEST)
            return None
        if not isinstance(parsed, dict):
            self._send_json({"error": "JSON body must be an object"}, status=HTTPStatus.BAD_REQUEST)
            return None
        return parsed

    def _serve_list_issues(self, query_string: str) -> None:
        params = parse_qs(query_string, keep_blank_values=False)

        def _first(key: str) -> str | None:
            vals = params.get(key)
            return vals[0] if vals else None

        with self.server.issues_lock:
            all_issues = list_issues(self.server.issues_dir)
            filtered = list_issues(
                self.server.issues_dir,
                status=_first("status"),
                map_filter=_first("map"),
                classification=_first("classification"),
                has_github_issue=_first("has_github_issue"),
                query=_first("q"),
            )

        maps = sorted({str(i["map"]) for i in all_issues if i.get("map")})
        classifications = sorted(
            {str(i["classification"]) for i in all_issues if i.get("classification")}
        )
        self._send_json(
            {
                "issues": filtered,
                "total": len(all_issues),
                "statuses": list(ISSUE_STATUSES),
                "maps": maps,
                "classifications": classifications,
            }
        )

    def _serve_get_issue(self, issue_id: str) -> None:
        try:
            clean_id = validate_issue_id(issue_id)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        with self.server.issues_lock:
            target = self.server.issues_dir / f"{clean_id}.json"
            record = load_issue_file(target) if target.is_file() else None
        if record is None:
            self._send_json({"error": f"Issue not found: {clean_id}"}, status=HTTPStatus.NOT_FOUND)
            return
        self._send_json(record)

    def _serve_create_issue(self) -> None:
        body = self._read_json_body()
        if body is None:
            return
        config_rel = format_repo_relative_path(self.server.config_path)
        target_rel = format_repo_relative_path(self.server.target_path)
        geojson_rel = format_repo_relative_path(self.server.geojson_path)
        default_map = config_rel or target_rel or self.server.target_path.name
        try:
            with self.server.issues_lock:
                record = create_issue_record(
                    self.server.issues_dir,
                    body,
                    default_map=default_map,
                    default_config=config_rel,
                    default_geojson=geojson_rel,
                )
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        except OSError as exc:
            self._send_json(
                {"error": f"Failed to write issue record: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        self._send_json(record, status=HTTPStatus.CREATED)

    def _serve_update_issue(self, issue_id: str) -> None:
        body = self._read_json_body()
        if body is None:
            return
        try:
            with self.server.issues_lock:
                record = update_issue_record(self.server.issues_dir, issue_id, body)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        except FileNotFoundError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            return
        except OSError as exc:
            self._send_json(
                {"error": f"Failed to update issue record: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        self._send_json(record)

    def _serve_delete_issue(self, issue_id: str) -> None:
        try:
            with self.server.issues_lock:
                delete_issue_record(self.server.issues_dir, issue_id)
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return
        except FileNotFoundError as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            return
        except OSError as exc:
            self._send_json(
                {"error": f"Failed to delete issue record: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        self._send_json({"deleted": issue_id})

    def _serve_geojson(self) -> None:
        path = self.server.geojson_path
        if path is None or not path.is_file():
            self._send_json(
                {"error": f"GeoJSON file not found: {path}" if path else "Server is in PMTiles mode"},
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

    def _serve_overlay(self) -> None:
        overlay_path = self.server.overlay_path
        if self.server.mode != "pmtiles" or overlay_path is None or not overlay_path.is_file():
            self._send_json(
                {"error": "Overlay spec not available"},
                status=HTTPStatus.NOT_FOUND,
            )
            return

        try:
            data = overlay_path.read_bytes()
        except OSError as exc:
            self._send_json(
                {"error": f"Failed to read overlay spec: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        self._send_bytes(data, "application/json; charset=utf-8")

    def _serve_pmtiles(self) -> None:
        path = self.server.pmtiles_path
        if self.server.mode != "pmtiles" or path is None or not path.is_file():
            self._send_json(
                {"error": "PMTiles archive not available"},
                status=HTTPStatus.NOT_FOUND,
            )
            return

        try:
            fp = path.open("rb")
        except OSError as exc:
            self._send_json(
                {"error": f"Failed to open PMTiles archive: {exc}"},
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return

        with fp:
            stat = os.fstat(fp.fileno())
            file_size = stat.st_size
            etag = compute_file_etag(stat)
            last_modified = formatdate(stat.st_mtime, usegmt=True)
            common_headers = {
                "Accept-Ranges": "bytes",
                "ETag": etag,
                "Last-Modified": last_modified,
                "Cache-Control": "no-cache",
            }

            if_none_match = self.headers.get("If-None-Match")
            if if_none_match and etag_matches(if_none_match, etag):
                self.send_response(HTTPStatus.NOT_MODIFIED)
                for key, value in common_headers.items():
                    self.send_header(key, value)
                self.end_headers()
                return

            range_header = self.headers.get("Range")
            if_range = self.headers.get("If-Range")
            if range_header is not None and if_range is not None:
                val = if_range.strip()
                if not (etag_matches(val, etag) or val == last_modified):
                    range_header = None
            if range_header is None:
                status = HTTPStatus.OK
                start = 0
                length = file_size
                extra_headers = common_headers
            else:
                parsed = parse_byte_range(range_header, file_size)
                if parsed is None:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.send_header("Content-Length", "0")
                    for key, value in common_headers.items():
                        self.send_header(key, value)
                    self.end_headers()
                    return
                start, end = parsed
                length = end - start + 1
                status = HTTPStatus.PARTIAL_CONTENT
                extra_headers = {
                    **common_headers,
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                }

            self.send_response(status)
            self.send_header("Content-Type", "application/vnd.pmtiles")
            self.send_header("Content-Length", str(length))
            for key, value in extra_headers.items():
                self.send_header(key, value)
            self.end_headers()

            if self.command == "HEAD" or length == 0:
                return

            fp.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fp.read(min(STREAM_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)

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

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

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
        elif route == "/api/pmtiles":
            self._serve_pmtiles()
        elif route == "/api/overlay":
            self._serve_overlay()
        elif route == "/api/issues":
            self._serve_list_issues(parsed.query)
        elif route.startswith("/api/issues/"):
            issue_id = unquote(route[len("/api/issues/"):])
            self._serve_get_issue(issue_id)
        elif route.startswith("/api/tiles/carto/"):
            self._serve_carto_tile(route)
        else:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/issues":
            self._serve_create_issue()
        else:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_PATCH(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/issues/"):
            issue_id = unquote(parsed.path[len("/api/issues/"):])
            self._serve_update_issue(issue_id)
        else:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path.startswith("/api/issues/"):
            issue_id = unquote(parsed.path[len("/api/issues/"):])
            self._serve_delete_issue(issue_id)
        else:
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)


@dataclass(frozen=True)
class ViewerTarget:
    """Resolved target archive or GeoJSON file served by the local viewer."""

    mode: str
    path: Path
    overlay_path: Path | None = None


def compute_file_etag(stat: os.stat_result) -> str:
    """Return a strong ETag derived from file size and mtime in nanoseconds."""
    return f'"{stat.st_size:x}-{stat.st_mtime_ns:x}"'


def _strip_weak_etag(tag: str) -> str:
    cleaned = tag.strip()
    if cleaned.startswith("W/"):
        cleaned = cleaned[2:].strip()
    return cleaned


def etag_matches(if_none_match: str, etag: str) -> bool:
    """Return True if *if_none_match* matches *etag* using RFC 9110 weak comparison."""
    target = _strip_weak_etag(etag)
    for candidate in if_none_match.split(","):
        cleaned = candidate.strip()
        if cleaned == "*" or _strip_weak_etag(cleaned) == target:
            return True
    return False


def parse_byte_range(header: str, file_size: int) -> tuple[int, int] | None:
    """Parse a single HTTP ``Range`` header into an inclusive ``(start, end)`` byte range."""
    match = BYTE_RANGE_RE.match(header.strip())
    if not match:
        return None
    start_s, end_s = match.groups()
    if (not start_s and not end_s) or file_size <= 0:
        return None
    if not start_s:
        suffix = int(end_s)
        if suffix <= 0:
            return None
        return (max(0, file_size - suffix), file_size - 1)
    start = int(start_s)
    if start >= file_size:
        return None
    if not end_s:
        return (start, file_size - 1)
    end = int(end_s)
    if start > end:
        return None
    return (start, min(end, file_size - 1))


def resolve_geojson_path(raw_path: str) -> Path:
    return Path(os.path.expanduser(raw_path)).resolve()


def resolve_target(
    raw_path: str | Path,
    *,
    overlay_path: str | Path | None = None,
    mode: str | None = None,
) -> ViewerTarget:
    """Resolve a direct ``.pmtiles`` or ``.geojson`` path into a ``ViewerTarget``."""
    resolved = resolve_geojson_path(str(raw_path))
    if mode is None:
        detected_mode = "pmtiles" if resolved.suffix.lower() == ".pmtiles" else "geojson"
    elif mode in ("pmtiles", "geojson"):
        detected_mode = mode
    else:
        raise ValueError(f"Unsupported viewer mode: {mode!r}")

    if detected_mode == "pmtiles":
        resolved_overlay = (
            resolve_geojson_path(str(overlay_path))
            if overlay_path is not None
            else resolved.with_suffix(".overlay.json")
        )
        return ViewerTarget(mode="pmtiles", path=resolved, overlay_path=resolved_overlay)
    return ViewerTarget(mode="geojson", path=resolved, overlay_path=None)


def _resolve_config_relative_path(raw_value: str, base_dir: Path) -> Path:
    path = Path(os.path.expanduser(raw_value))
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _load_config_output_table(config_path: str | Path) -> tuple[Path, Mapping[str, object]]:
    cfg_path = Path(os.path.expanduser(str(config_path))).resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    try:
        with open(cfg_path, "rb") as fp:
            data = tomllib.load(fp)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid TOML in '{cfg_path}': {exc}") from exc

    output_table = data.get("output", {})
    if not isinstance(output_table, Mapping):
        raise ValueError(f"Expected a table for [output] in '{cfg_path}'")
    return cfg_path, output_table


def resolve_target_from_config(config_path: str | Path) -> ViewerTarget:
    """Resolve the viewer target from ``[output]``, preferring ``pmtiles`` over ``geojson``."""
    cfg_path, output_table = _load_config_output_table(config_path)

    pmtiles_raw = output_table.get("pmtiles")
    if pmtiles_raw is not None:
        if not isinstance(pmtiles_raw, str) or not pmtiles_raw.strip():
            raise ValueError(f"Expected a non-empty string for output.pmtiles in '{cfg_path}'")
        pmtiles_path = _resolve_config_relative_path(pmtiles_raw, cfg_path.parent)
        overlay_table = output_table.get("overlay", {})
        if not isinstance(overlay_table, Mapping):
            raise ValueError(f"Expected a table for [output.overlay] in '{cfg_path}'")
        overlay_raw = overlay_table.get("path")
        if overlay_raw is not None:
            if not isinstance(overlay_raw, str) or not overlay_raw.strip():
                raise ValueError(
                    f"Expected a non-empty string for output.overlay.path in '{cfg_path}'"
                )
            overlay_path = _resolve_config_relative_path(overlay_raw, cfg_path.parent)
        else:
            overlay_path = pmtiles_path.with_suffix(".overlay.json")
        return ViewerTarget(mode="pmtiles", path=pmtiles_path, overlay_path=overlay_path)

    geojson_raw = output_table.get("geojson", "test.geojson")
    if not isinstance(geojson_raw, str) or not geojson_raw.strip():
        raise ValueError(f"Expected a non-empty string for output.geojson in '{cfg_path}'")
    geojson_path = _resolve_config_relative_path(geojson_raw, cfg_path.parent)
    return ViewerTarget(mode="geojson", path=geojson_path, overlay_path=None)


def resolve_geojson_from_config(config_path: str | Path) -> Path:
    """Read ``[output].geojson`` from a jarrett TOML config file."""
    cfg_path, output_table = _load_config_output_table(config_path)
    geojson_raw = output_table.get("geojson", "test.geojson")
    if not isinstance(geojson_raw, str) or not geojson_raw.strip():
        raise ValueError(f"Expected a non-empty string for output.geojson in '{cfg_path}'")
    return _resolve_config_relative_path(geojson_raw, cfg_path.parent)


def create_server(
    geojson_path: str | Path = DEFAULT_GEOJSON_PATH,
    host: str = "127.0.0.1",
    port: int = 8000,
    static_dir: Path = STATIC_DIR,
    carto_api_key: str | None = None,
    config_path: str | Path | None = None,
    issues_dir: str | Path = DEFAULT_ISSUES_DIR,
    overlay_path: str | Path | None = None,
    mode: str | None = None,
) -> ReusableThreadingHTTPServer:
    target = resolve_target(geojson_path, overlay_path=overlay_path, mode=mode)
    resolved_config = (
        Path(os.path.expanduser(str(config_path))).resolve()
        if config_path is not None
        else None
    )
    resolved_issues_dir = Path(os.path.expanduser(str(issues_dir))).resolve()
    return ReusableThreadingHTTPServer(
        (host, port),
        GeoJSONViewerHandler,
        geojson_path=target.path,
        static_dir=static_dir,
        carto_api_key=carto_api_key,
        config_path=resolved_config,
        issues_dir=resolved_issues_dir,
        target=target,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a local interactive MapLibre GL JS viewer for PMTiles archives and GeoJSON files."
    )
    parser.add_argument(
        "file",
        nargs="?",
        default=None,
        help=f"Path to a .pmtiles archive or .geojson file to view (default: {DEFAULT_GEOJSON_PATH}).",
    )
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        help=(
            "Path to a jarrett TOML config file to view its configured [output] "
            "(prefers pmtiles over geojson; e.g. examples/metrolinx.toml)."
        ),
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
        "--issues-dir",
        default=str(DEFAULT_ISSUES_DIR),
        help=f"Directory to store flagged map issue records (default: {DEFAULT_ISSUES_DIR}).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        dest="open_browser",
        help="Automatically open the viewer in the default web browser.",
    )
    args = parser.parse_args(argv)
    if args.file is not None and args.config is not None:
        parser.error("Cannot specify both a file path and --config.")
    if args.file is None and args.config is None:
        args.file = DEFAULT_GEOJSON_PATH
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        target = (
            resolve_target_from_config(args.config)
            if args.config is not None
            else resolve_target(args.file)
        )
        carto_api_key = resolve_carto_api_key(key_file=args.carto_key_file)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    server = create_server(
        target.path,
        host=args.host,
        port=args.port,
        carto_api_key=carto_api_key,
        config_path=args.config,
        issues_dir=args.issues_dir,
        overlay_path=target.overlay_path,
        mode=target.mode,
    )
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}"

    print(f"Jarrett Map Viewer listening on {url} (mode: {server.mode})")
    print(f"Serving file: {server.target_path}")
    if server.overlay_path is not None:
        print(f"Overlay spec: {server.overlay_path}")
    print(f"Issues directory: {server.issues_dir}")
    if carto_api_key:
        print("CARTO basemaps: enabled (key proxied server-side)")
    else:
        print(
            "CARTO basemaps: no key configured (defaulting to OpenFreeMap Positron; "
            "set CARTO_API_KEY, viewer/.env, or --carto-key-file to enable CARTO raster presets)"
        )
    if not server.target_path.is_file():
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
