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
from urllib.request import urlopen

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
    def _start_server(self, geojson_path: Path, carto_api_key: str | None = None):
        httpd = viewer_server.create_server(
            geojson_path,
            host="127.0.0.1",
            port=0,
            carto_api_key=carto_api_key,
        )
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return f"http://127.0.0.1:{port}"

    def test_serves_index_and_static_assets(self) -> None:
        base_url = self._start_server(Path("/nonexistent/test.geojson"))

        with urlopen(f"{base_url}/") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/html", resp.headers["Content-Type"])
            body = resp.read().decode("utf-8")
            self.assertIn("leaflet.js", body)
            self.assertIn("/static/app.js", body)
            self.assertIn("legacy-junction-colors-checkbox", body)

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
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 8000)
        self.assertIsNone(args.carto_key_file)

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


if __name__ == "__main__":
    unittest.main()
