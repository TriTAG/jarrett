"""Tests for the local GeoJSON map viewer HTTP server."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

VIEWER_DIR = Path(__file__).resolve().parent
if str(VIEWER_DIR) not in sys.path:
    sys.path.insert(0, str(VIEWER_DIR))

import server as viewer_server  # noqa: E402

SAMPLE_GEOJSON = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {
                "stroke-width": 3,
                "stroke": "#666666",
                "stroke-opacity": 1,
                "route": "13",
            },
            "geometry": {
                "type": "LineString",
                "coordinates": [[-80.59, 43.47], [-80.58, 43.46]],
            },
        }
    ],
}


class GeoJSONViewerServerTests(unittest.TestCase):
    def _start_server(
        self,
        geojson_path: Path,
        carto_api_key: str | None = None,
        config_path: Path | None = None,
        issues_dir: Path | None = None,
        overlay_path: Path | None = None,
    ):
        kwargs = {
            "host": "127.0.0.1",
            "port": 0,
            "carto_api_key": carto_api_key,
            "config_path": config_path,
        }
        if issues_dir is not None:
            kwargs["issues_dir"] = issues_dir
        if overlay_path is not None:
            kwargs["overlay_path"] = overlay_path
        httpd = viewer_server.create_server(geojson_path, **kwargs)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return f"http://127.0.0.1:{port}"

    def _json_request(self, url: str, method: str = "GET", payload: dict | None = None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = Request(url, data=data, headers=headers, method=method)
        with urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_serves_index_and_static_assets(self) -> None:
        base_url = self._start_server(Path("/nonexistent/test.geojson"))

        with urlopen(f"{base_url}/") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/html", resp.headers["Content-Type"])
            body = resp.read().decode("utf-8")
            self.assertIn("leaflet.js", body)
            self.assertIn("/static/app.js", body)
            self.assertIn("legacy-junction-colors-checkbox", body)
            self.assertIn("flag-issue-btn", body)
            self.assertIn("show-issues-checkbox", body)
            self.assertIn("issue-status-filter", body)

        with urlopen(f"{base_url}/static/app.js") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("javascript", resp.headers["Content-Type"])

        with urlopen(f"{base_url}/static/styles.css") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/css", resp.headers["Content-Type"])

    def test_serves_meta_and_geojson(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            geo_path = Path(td) / "sample.geojson"
            geo_path.write_text(json.dumps(SAMPLE_GEOJSON), encoding="utf-8")

            base_url = self._start_server(geo_path, carto_api_key="super-secret-key")

            with urlopen(f"{base_url}/api/meta") as resp:
                self.assertEqual(resp.status, 200)
                raw = resp.read().decode("utf-8")
                self.assertNotIn("super-secret-key", raw)
                meta = json.loads(raw)
                self.assertTrue(meta["exists"])
                self.assertTrue(meta["carto_key_configured"])
                self.assertEqual(meta["name"], "sample.geojson")
                self.assertGreater(meta["size_bytes"], 0)
                self.assertIsNotNone(meta["mtime"])

            with urlopen(f"{base_url}/api/geojson") as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("application/geo+json", resp.headers["Content-Type"])
                self.assertEqual(resp.headers["Cache-Control"], "no-store")
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload, SAMPLE_GEOJSON)

    def test_missing_geojson_returns_404(self) -> None:
        base_url = self._start_server(Path("/tmp/definitely_missing_viewer_file.geojson"))

        with urlopen(f"{base_url}/api/meta") as resp:
            meta = json.loads(resp.read().decode("utf-8"))
            self.assertFalse(meta["exists"])
            self.assertFalse(meta["carto_key_configured"])

        with self.assertRaises(HTTPError) as ctx:
            urlopen(f"{base_url}/api/geojson")
        self.assertEqual(ctx.exception.code, 404)

    def test_blocks_path_traversal(self) -> None:
        base_url = self._start_server(Path("/nonexistent/test.geojson"))

        with self.assertRaises(HTTPError) as ctx:
            urlopen(f"{base_url}/static/%2e%2e/server.py")
        self.assertEqual(ctx.exception.code, 403)

    def test_default_cli_path_is_test_geojson(self) -> None:
        args = viewer_server.parse_args([])
        self.assertEqual(args.file, str(VIEWER_DIR.parent / "test.geojson"))
        self.assertIsNone(args.config)
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8000)
        self.assertIsNone(args.carto_key_file)

    def test_config_cli_option_and_resolution(self) -> None:
        args = viewer_server.parse_args(["--config", "examples/metrolinx.toml"])
        self.assertEqual(args.config, "examples/metrolinx.toml")
        self.assertIsNone(args.file)

        with self.assertRaises(SystemExit):
            viewer_server.parse_args(["test.geojson", "--config", "examples/metrolinx.toml"])

        with tempfile.TemporaryDirectory() as td:
            cfg_dir = Path(td) / "examples"
            cfg_dir.mkdir()
            cfg = cfg_dir / "sample.toml"
            cfg.write_text('[output]\ngeojson = "sample.geojson"\n', encoding="utf-8")
            self.assertEqual(
                viewer_server.resolve_geojson_from_config(cfg),
                (cfg_dir / "sample.geojson").resolve(),
            )

            default_cfg = cfg_dir / "default.toml"
            default_cfg.write_text("[inputs]\nfeeds = []\n", encoding="utf-8")
            self.assertEqual(
                viewer_server.resolve_geojson_from_config(default_cfg),
                (cfg_dir / "test.geojson").resolve(),
            )

            bad_cfg = cfg_dir / "bad.toml"
            bad_cfg.write_text("[output\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                viewer_server.resolve_geojson_from_config(bad_cfg)

            with self.assertRaises(FileNotFoundError):
                viewer_server.resolve_geojson_from_config(cfg_dir / "missing.toml")

    def test_resolve_carto_key_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dotenv = root / ".env"
            dotenv.write_text(
                '# comment\nexport CARTO_API_KEY="from-dotenv"\n',
                encoding="utf-8",
            )
            key_file = root / "carto.key"
            key_file.write_text("from-key-file\n", encoding="utf-8")

            # 1. Falls back to .env when env var and key_file are unset
            self.assertEqual(
                viewer_server.resolve_carto_api_key(env={}, dotenv_paths=(dotenv,)),
                "from-dotenv",
            )
            # 2. Env var overrides .env
            self.assertEqual(
                viewer_server.resolve_carto_api_key(
                    env={"CARTO_API_KEY": "from-env"},
                    dotenv_paths=(dotenv,),
                ),
                "from-env",
            )
            # 3. Explicit --carto-key-file overrides env var and .env
            self.assertEqual(
                viewer_server.resolve_carto_api_key(
                    key_file=key_file,
                    env={"CARTO_API_KEY": "from-env"},
                    dotenv_paths=(dotenv,),
                ),
                "from-key-file",
            )
            # 4. Missing explicit key_file raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                viewer_server.resolve_carto_api_key(key_file=root / "missing.key", env={})

    def test_carto_tile_proxy_requires_key_and_proxies_valid_requests(self) -> None:
        base_url_no_key = self._start_server(Path("/nonexistent/test.geojson"), carto_api_key=None)
        with self.assertRaises(HTTPError) as ctx:
            urlopen(f"{base_url_no_key}/api/tiles/carto/positron/12/1132/1496.png")
        self.assertEqual(ctx.exception.code, 503)

        base_url = self._start_server(Path("/nonexistent/test.geojson"), carto_api_key="my+secret/key")
        fake_png = b"\x89PNG\r\n\x1a\nFAKE"

        with mock.patch.object(
            viewer_server,
            "fetch_carto_tile",
            return_value=(200, "image/png", fake_png),
        ) as mocked_fetch:
            with urlopen(f"{base_url}/api/tiles/carto/positron/12/1132/1496@2x.png") as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers["Content-Type"], "image/png")
                self.assertIn("max-age=", resp.headers["Cache-Control"])
                self.assertEqual(resp.read(), fake_png)

            mocked_fetch.assert_called_once_with(
                "https://a.basemaps.cartocdn.com/light_all/12/1132/1496@2x.png?key=my%2Bsecret%2Fkey"
            )

        with self.assertRaises(HTTPError) as ctx:
            urlopen(f"{base_url}/api/tiles/carto/unknown/12/1/1.png")
        self.assertEqual(ctx.exception.code, 404)

        with self.assertRaises(HTTPError) as ctx:
            urlopen(f"{base_url}/api/tiles/carto/positron/notanumber/1/1.png")
        self.assertEqual(ctx.exception.code, 400)

    def test_issues_crud_and_filtering(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            geo_path = root / "sample.geojson"
            geo_path.write_text(json.dumps(SAMPLE_GEOJSON), encoding="utf-8")
            cfg_path = root / "sample.toml"
            cfg_path.write_text('[output]\ngeojson = "sample.geojson"\n', encoding="utf-8")
            issues_dir = root / "map_issues"

            base_url = self._start_server(
                geo_path,
                config_path=cfg_path,
                issues_dir=issues_dir,
            )

            # Meta exposes config and issue statuses
            status, meta = self._json_request(f"{base_url}/api/meta")
            self.assertEqual(status, 200)
            self.assertEqual(meta["config"], str(cfg_path.resolve()))
            self.assertEqual(meta["map_id"], str(cfg_path.resolve()))
            self.assertEqual(
                meta["issue_statuses"],
                ["new", "classified", "in-progress", "in review", "accepted"],
            )

            # Initially empty
            status, listed = self._json_request(f"{base_url}/api/issues")
            self.assertEqual(status, 200)
            self.assertEqual(listed["issues"], [])
            self.assertEqual(listed["total"], 0)

            # Create first issue with defaults (status=new, classification=null, github_issue=null)
            status, created = self._json_request(
                f"{base_url}/api/issues",
                method="POST",
                payload={
                    "description": "Sharp kink on Route 13 curve",
                    "bbox": [-80.58, 43.47, -80.59, 43.46],  # intentionally reversed to test normalization
                    "comments": "Visible near King St",
                },
            )
            self.assertEqual(status, 201)
            issue_id = created["id"]
            self.assertEqual(created["map"], str(cfg_path.resolve()))
            self.assertEqual(created["description"], "Sharp kink on Route 13 curve")
            self.assertEqual(created["bbox"], [-80.59, 43.46, -80.58, 43.47])
            self.assertEqual(len(created["comments"]), 1)
            self.assertEqual(created["comments"][0]["text"], "Visible near King St")
            self.assertIsNone(created["classification"])
            self.assertIsNone(created["github_issue"])
            self.assertEqual(created["status"], "new")

            # Persisted as a JSON file in issues_dir
            issue_file = issues_dir / f"{issue_id}.json"
            self.assertTrue(issue_file.is_file())
            on_disk = json.loads(issue_file.read_text(encoding="utf-8"))
            self.assertEqual(on_disk["id"], issue_id)

            # Create second issue on another map
            status, second = self._json_request(
                f"{base_url}/api/issues",
                method="POST",
                payload={
                    "map": "examples/metrolinx.toml",
                    "description": "Missing station marker",
                    "bbox": [-79.4, 43.6, -79.35, 43.65],
                },
            )
            self.assertEqual(status, 201)

            # Update first issue: classify, link GitHub issue, move status, add comment
            status, updated = self._json_request(
                f"{base_url}/api/issues/{issue_id}",
                method="PATCH",
                payload={
                    "status": "in review",
                    "classification": "junction-geometry",
                    "github_issue": "#42",
                    "add_comment": "Fix PR opened",
                },
            )
            self.assertEqual(status, 200)
            self.assertEqual(updated["status"], "in review")
            self.assertEqual(updated["classification"], "junction-geometry")
            self.assertEqual(updated["github_issue"], "#42")
            self.assertEqual(len(updated["comments"]), 2)
            self.assertEqual(updated["comments"][1]["text"], "Fix PR opened")

            # GET single issue
            status, fetched = self._json_request(f"{base_url}/api/issues/{issue_id}")
            self.assertEqual(status, 200)
            self.assertEqual(fetched["github_issue"], "#42")

            # Filter by status
            _, res = self._json_request(f"{base_url}/api/issues?status=in%20review")
            self.assertEqual([i["id"] for i in res["issues"]], [issue_id])

            # Filter by unclassified (__null__)
            _, res = self._json_request(f"{base_url}/api/issues?classification=__null__")
            self.assertEqual([i["id"] for i in res["issues"]], [second["id"]])

            # Filter by classification
            _, res = self._json_request(f"{base_url}/api/issues?classification=junction-geometry")
            self.assertEqual([i["id"] for i in res["issues"]], [issue_id])

            # Filter by map
            _, res = self._json_request(f"{base_url}/api/issues?map=examples/metrolinx.toml")
            self.assertEqual([i["id"] for i in res["issues"]], [second["id"]])

            # Filter by GitHub issue link presence
            _, res = self._json_request(f"{base_url}/api/issues?has_github_issue=linked")
            self.assertEqual([i["id"] for i in res["issues"]], [issue_id])
            _, res = self._json_request(f"{base_url}/api/issues?has_github_issue=unlinked")
            self.assertEqual([i["id"] for i in res["issues"]], [second["id"]])

            # Filter by text query (matches comment text)
            _, res = self._json_request(f"{base_url}/api/issues?q=PR%20opened")
            self.assertEqual([i["id"] for i in res["issues"]], [issue_id])

            # Delete second issue
            status, deleted = self._json_request(
                f"{base_url}/api/issues/{second['id']}",
                method="DELETE",
            )
            self.assertEqual(status, 200)
            self.assertEqual(deleted["deleted"], second["id"])
            self.assertFalse((issues_dir / f"{second['id']}.json").exists())

    def test_issues_validation_and_security(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            issues_dir = Path(td) / "map_issues"
            base_url = self._start_server(
                Path("/nonexistent/test.geojson"),
                issues_dir=issues_dir,
            )

            # Missing description -> 400
            with self.assertRaises(HTTPError) as ctx:
                self._json_request(
                    f"{base_url}/api/issues",
                    method="POST",
                    payload={"bbox": [-80.5, 43.4, -80.4, 43.5]},
                )
            self.assertEqual(ctx.exception.code, 400)

            # Invalid bbox -> 400
            with self.assertRaises(HTTPError) as ctx:
                self._json_request(
                    f"{base_url}/api/issues",
                    method="POST",
                    payload={"description": "Bad bbox", "bbox": [1, 2, 3]},
                )
            self.assertEqual(ctx.exception.code, 400)

            # Invalid status -> 400
            with self.assertRaises(HTTPError) as ctx:
                self._json_request(
                    f"{base_url}/api/issues",
                    method="POST",
                    payload={
                        "description": "Bad status",
                        "bbox": [-80.5, 43.4, -80.4, 43.5],
                        "status": "closed",
                    },
                )
            self.assertEqual(ctx.exception.code, 400)

            # Path traversal in issue ID -> 400
            with self.assertRaises(HTTPError) as ctx:
                self._json_request(f"{base_url}/api/issues/..%2Fserver")
            self.assertEqual(ctx.exception.code, 400)

            # Nonexistent issue -> 404
            with self.assertRaises(HTTPError) as ctx:
                self._json_request(f"{base_url}/api/issues/does-not-exist")
            self.assertEqual(ctx.exception.code, 404)

    def test_pmtiles_target_autodetect_meta_and_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pmtiles_path = root / "network.pmtiles"
            pmtiles_path.write_bytes(b"PMTiles\x03" + bytes(range(100)))
            overlay_spec = {"version": 1, "pmtiles": "/api/pmtiles", "bands": []}
            overlay_path = root / "network.overlay.json"
            overlay_path.write_text(json.dumps(overlay_spec), encoding="utf-8")

            base_url = self._start_server(pmtiles_path)

            with urlopen(f"{base_url}/api/meta") as resp:
                self.assertEqual(resp.status, 200)
                meta = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(meta["mode"], "pmtiles")
                self.assertTrue(meta["exists"])
                self.assertEqual(meta["name"], "network.pmtiles")
                self.assertEqual(meta["pmtiles_url"], "/api/pmtiles")
                self.assertEqual(meta["overlay_url"], "/api/overlay")
                self.assertTrue(meta["overlay_exists"])
                self.assertIsNone(meta["geojson"])
                self.assertIsInstance(meta["etag"], str)
                self.assertTrue(meta["etag"])

            with urlopen(f"{base_url}/api/overlay") as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("application/json", resp.headers["Content-Type"])
                self.assertEqual(json.loads(resp.read().decode("utf-8")), overlay_spec)

            with self.assertRaises(HTTPError) as ctx:
                urlopen(f"{base_url}/api/geojson")
            self.assertEqual(ctx.exception.code, 404)

            # Removing companion overlay returns overlay_exists=False and 404 on /api/overlay
            overlay_path.unlink()
            with urlopen(f"{base_url}/api/meta") as resp:
                meta = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(meta["overlay_exists"])
            with self.assertRaises(HTTPError) as ctx:
                urlopen(f"{base_url}/api/overlay")
            self.assertEqual(ctx.exception.code, 404)

    def test_geojson_meta_includes_mode_and_rejects_pmtiles_and_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            geo_path = Path(td) / "sample.geojson"
            geo_path.write_text(json.dumps(SAMPLE_GEOJSON), encoding="utf-8")
            base_url = self._start_server(geo_path)

            with urlopen(f"{base_url}/api/meta") as resp:
                meta = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(meta["mode"], "geojson")
                self.assertIsNone(meta["pmtiles_url"])
                self.assertIsNone(meta["overlay_url"])
                self.assertFalse(meta["overlay_exists"])
                self.assertIsInstance(meta["etag"], str)

            for endpoint in ("/api/pmtiles", "/api/overlay"):
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(f"{base_url}{endpoint}")
                self.assertEqual(ctx.exception.code, 404)

    def test_resolve_target_from_config_prefers_pmtiles_and_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_dir = Path(td) / "examples"
            cfg_dir.mkdir()

            both_cfg = cfg_dir / "both.toml"
            both_cfg.write_text(
                '[output]\npmtiles = "out/map.pmtiles"\ngeojson = "out/map.geojson"\n',
                encoding="utf-8",
            )
            target = viewer_server.resolve_target_from_config(both_cfg)
            self.assertEqual(target.mode, "pmtiles")
            self.assertEqual(target.path, (cfg_dir / "out/map.pmtiles").resolve())
            self.assertEqual(target.overlay_path, (cfg_dir / "out/map.overlay.json").resolve())

            custom_ov_cfg = cfg_dir / "custom_ov.toml"
            custom_ov_cfg.write_text(
                '[output]\npmtiles = "map.pmtiles"\n\n[output.overlay]\npath = "custom/ov.json"\n',
                encoding="utf-8",
            )
            target = viewer_server.resolve_target_from_config(custom_ov_cfg)
            self.assertEqual(target.mode, "pmtiles")
            self.assertEqual(target.overlay_path, (cfg_dir / "custom/ov.json").resolve())

            geo_cfg = cfg_dir / "geo.toml"
            geo_cfg.write_text('[output]\ngeojson = "sample.geojson"\n', encoding="utf-8")
            target = viewer_server.resolve_target_from_config(geo_cfg)
            self.assertEqual(target.mode, "geojson")
            self.assertEqual(target.path, (cfg_dir / "sample.geojson").resolve())
            self.assertIsNone(target.overlay_path)


if __name__ == "__main__":
    unittest.main()
