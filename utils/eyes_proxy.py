"""Serve NASA's Eyes on Asteroids through localhost, with our hazard prediction added.

A browser will not let one site script a page from another site, so the Live NASA
View page cannot touch eyes.nasa.gov directly. This small server fetches NASA's
app files and passes them through unchanged, except for two edits:

* index.html gets one extra <script> tag (hazard.js, below).
* app.js gets one extra row in the asteroid panel's "Essential stats", right after
  NASA's Velocity row, whose value comes from hazard.js.

hazard.js asks /predict for the clicked asteroid. /predict runs our saved Decision
Tree (Model B) on its MOID and absolute magnitude H: from asteroids.csv when the
asteroid is in our dataset, otherwise from JPL's public Small-Body Database.
Only paths under /apps/asteroids/ are proxied, so this is not an open proxy.
"""

import json
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import requests

from utils.config import H, MOID

UPSTREAM = "https://eyes.nasa.gov"
APP_PREFIX = "/apps/asteroids/"
SBDB_URL = "https://ssd-api.jpl.nasa.gov/sbdb.api"
PORTS = range(8502, 8512)
MAX_CACHE_BYTES = 25_000_000

# NASA's Velocity row in getEssentialStats(t, e); our row is added straight after it.
PATCH_ANCHOR = (
    'return _&&c.push({title:"Velocity",content:"<p>Current velocity relative to the Sun</p>",'
    "value:`${i.AppUtils.formatNumber(_,2)} km/s`}),"
)
PATCH_ROW = (
    'window.__hazardPrediction&&c.push({title:"Hazard prediction",'
    "content:\"<p>Our Decision Tree's prediction</p>\",value:window.__hazardPrediction(t)}),"
)

HAZARD_JS = r"""
(function () {
  var done = new Map(), asked = new Set();
  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c];
    });
  }
  function render(r) {
    if (r.error) return '<span style="color:#A9B1D1">Not available</span>';
    var color = r.hazardous ? "#FF6FAE" : "#5DB8F5";
    var word = r.hazardous ? "Hazardous" : "Not hazardous";
    return '<span style="color:' + color + ';font-weight:600">' + word + '</span> ' +
      '<span style="opacity:.75">' + Math.round(r.p_hazard * 100) + '%</span>';
  }
  function fill(key) {
    document.querySelectorAll(".hz-pred").forEach(function (el) {
      if (el.getAttribute("data-k") === key) el.outerHTML = done.get(key);
    });
  }
  window.__hazardPrediction = function (t) {
    if (t.comet) return '<span style="color:#A9B1D1">Not assessed (comet)</span>';
    var key = t.name || t.iauName || t.displayName || t.pioneerName || t.id;
    if (!key) return "";
    key = String(key);
    if (done.has(key)) return done.get(key);
    if (!asked.has(key)) {
      asked.add(key);
      fetch("/predict?name=" + encodeURIComponent(key))
        .then(function (res) { return res.json(); })
        .catch(function () { return {error: "request failed"}; })
        .then(function (r) {
          done.set(key, render(r));
          asked.delete(key);
          fill(key);
        });
    }
    return '<span class="hz-pred" data-k="' + esc(key) + '" style="opacity:.7">Checking…</span>';
  };
})();
"""


def _keys(name: str) -> list[str]:
    """Lookup keys for an asteroid name: '1620 Geographos (1951 RA)' -> full, '1620', '1951 ra', ..."""
    name = name.strip().lower()
    keys = {name}
    outer = re.sub(r"\s*\(.*\)\s*", "", name).strip()
    inner = re.findall(r"\(([^)]*)\)", name)
    if outer:
        keys.add(outer)
        number = re.match(r"^(\d+)\s", outer + " ")
        if number:
            keys.add(number.group(1))
    keys.update(s.strip() for s in inner if s.strip())
    return [k for k in keys if k]


class Predictor:
    """Model B verdicts, keyed by asteroid name. Results are kept for the session."""

    def __init__(self, bundle, df: pd.DataFrame):
        self.bundle = bundle
        self.features = bundle.features("model_b")
        self.index: dict[str, int] = {}
        self.df = df.reset_index(drop=True)
        # Numbers ("1620") are unique; plain-name keys are added only when unambiguous.
        for i, name in enumerate(self.df["name"]):
            for k in _keys(name):
                self.index.setdefault(k, i)
        self.results: dict[str, dict] = {}
        self.lock = threading.Lock()

    def _run(self, values: dict) -> dict:
        model = self.bundle.model("model_b")
        row = pd.DataFrame([[float(values[f]) for f in self.features]], columns=self.features)
        classes = [bool(c) for c in model.classes_]
        return {
            "hazardous": bool(model.predict(row)[0]),
            "p_hazard": float(model.predict_proba(row)[0][classes.index(True)]),
            "model": self.bundle.metrics["model_b"]["name"],
            "inputs": {f: float(values[f]) for f in self.features},
        }

    def _from_dataset(self, name: str) -> dict | None:
        for k in _keys(name):
            if k in self.index:
                row = self.df.iloc[self.index[k]]
                if row[self.features].notna().all():
                    return {**self._run(row.to_dict()), "source": "asteroids.csv", "matched": row["name"]}
        return None

    def _from_jpl(self, name: str) -> dict:
        resp = requests.get(SBDB_URL, params={"sstr": name, "phys-par": "1"}, timeout=15)
        data = resp.json()
        if resp.status_code != 200 or "orbit" not in data:
            return {"error": data.get("message", f"JPL lookup failed (HTTP {resp.status_code})")}
        moid = data["orbit"].get("moid")
        h = next((p.get("value") for p in data.get("phys_par", []) if p.get("name") == "H"), None)
        if moid is None or h is None:
            return {"error": "JPL has no MOID or H for this object"}
        return {**self._run({MOID: moid, H: h}), "source": "JPL SBDB",
                "matched": data.get("object", {}).get("fullname", name)}

    def predict(self, name: str) -> dict:
        key = name.strip().lower()
        with self.lock:
            if key in self.results:
                return self.results[key]
        try:
            result = self._from_dataset(name) or self._from_jpl(name)
        except (requests.RequestException, ValueError) as exc:
            return {"error": f"lookup failed: {type(exc).__name__}"}  # not cached, so it retries
        with self.lock:
            self.results[key] = result
        return result


class EyesProxy:
    def __init__(self, predictor: Predictor):
        self.predictor = predictor
        self.cache: dict[str, tuple[int, str, bytes]] = {}
        self.patched = None  # True / False once app.js has been fetched
        self.session = requests.Session()
        self.server = self._bind()
        self.port = self.server.server_address[1]
        try:  # fetch app.js now, so the page knows whether the patch applied
            self.fetch(APP_PREFIX + "app.js")
        except requests.RequestException:
            pass  # offline: the browser's own request will report it
        threading.Thread(target=self.server.serve_forever, daemon=True, name="eyes-proxy").start()

    def _bind(self) -> ThreadingHTTPServer:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                proxy.handle(self)

            def log_message(self, *args):
                pass

        for port in PORTS:
            try:
                return ThreadingHTTPServer(("127.0.0.1", port), Handler)
            except OSError:
                continue
        raise OSError(f"No free port in {PORTS.start}-{PORTS.stop - 1} for the NASA Eyes proxy")

    def fetch(self, path: str) -> tuple[int, str, bytes]:
        if path in self.cache:
            return self.cache[path]
        resp = self.session.get(UPSTREAM + path, timeout=30)
        body, ctype = resp.content, resp.headers.get("Content-Type", "application/octet-stream")
        if resp.status_code == 200 and path in (APP_PREFIX, APP_PREFIX + "index.html"):
            body = body.replace(b'<script src="app.js">', b'<script src="hazard.js"></script>\n<script src="app.js">', 1)
        if resp.status_code == 200 and path == APP_PREFIX + "app.js":
            text = body.decode("utf-8")
            self.patched = PATCH_ANCHOR in text
            if self.patched:
                body = text.replace(PATCH_ANCHOR, PATCH_ANCHOR + PATCH_ROW, 1).encode("utf-8")
        result = (resp.status_code, ctype, body)
        if resp.status_code == 200 and len(body) < MAX_CACHE_BYTES:
            self.cache[path] = result
        return result

    def handle(self, req: BaseHTTPRequestHandler) -> None:
        url = urllib.parse.urlsplit(req.path)
        path = urllib.parse.unquote(url.path)
        try:
            if path == "/predict":
                name = urllib.parse.parse_qs(url.query).get("name", [""])[0][:200]
                body = json.dumps(self.predictor.predict(name) if name else {"error": "no name"}).encode()
                return self._send(req, 200, "application/json", body)
            if path == APP_PREFIX + "hazard.js":
                return self._send(req, 200, "application/javascript", HAZARD_JS.encode())
            if path == "/apps/asteroids":
                req.send_response(301)
                req.send_header("Location", APP_PREFIX)
                req.end_headers()
                return
            if not path.startswith(APP_PREFIX) or ".." in path:
                return self._send(req, 404, "text/plain", b"Not found")
            status, ctype, body = self.fetch(path)
            self._send(req, status, ctype, body)
        except requests.RequestException as exc:
            self._send(req, 502, "text/plain", f"Could not reach eyes.nasa.gov: {type(exc).__name__}".encode())
        except (BrokenPipeError, ConnectionResetError):
            pass

    @staticmethod
    def _send(req, status: int, ctype: str, body: bytes) -> None:
        req.send_response(status)
        req.send_header("Content-Type", ctype)
        req.send_header("Content-Length", str(len(body)))
        req.end_headers()
        req.wfile.write(body)
