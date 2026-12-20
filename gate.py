#!/usr/bin/env python3
"""
S Studio Controller — Band/Chalao gate for S Logo Remover.

Pure ASGI middleware (no BaseHTTPMiddleware), so when the site is ON every
request — uploads, job polling, file downloads — passes through completely
untouched. Logo-removal behaviour/quality is not changed in any way.

Polls https://s-studio-controller.pages.dev/api/site-state/s-logo-remover
(cached 20s, 2s timeout). FAIL-OPEN: controller unreachable / slow / error /
bad reply => site stays ON. Only an explicit {"state": "off"} closes the
site; the optional "ads" field is tolerated and ignored (no ads placed).
/health always stays reachable so the controller graph keeps seeing the
server truthfully even while the website is band.

Kill switch without code change: set env GATE_ENABLED=0 and restart.
"""
import asyncio
import json
import os
import threading
import time
import urllib.request

SITE_NAME = "S Logo Remover"
STATE_URL = os.environ.get(
    "CONTROLLER_STATE_URL",
    "https://s-studio-controller.pages.dev/api/site-state/s-logo-remover",
)
CACHE_S = float(os.environ.get("GATE_CACHE_S", "20"))
TIMEOUT_S = float(os.environ.get("GATE_TIMEOUT_S", "2"))
ENABLED = os.environ.get("GATE_ENABLED", "1") != "0"
CLOSED_MSG = "Website abhi band hai \u2014 thodi dair baad dobara try karo"

_CLOSED_HTML = (
    "<!doctype html>\n"
    '<html lang="ur"><head><meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
    '<meta name="robots" content="noindex, nofollow">\n'
    f"<title>{SITE_NAME} \u2014 abhi band hai</title>\n"
    "<style>body{font-family:system-ui,sans-serif;background:#0b0b12;"
    "color:#f2f2f7;display:flex;min-height:100vh;align-items:center;"
    "justify-content:center;margin:0;padding:24px;box-sizing:border-box}"
    ".card{max-width:420px;text-align:center;background:#16161f;"
    "border:1px solid #2a2a3a;border-radius:18px;padding:36px 28px}"
    "h1{font-size:22px;margin:0 0 12px}p{color:#b9b9c9;line-height:1.6;"
    "margin:0}</style></head>\n"
    f'<body><div class="card"><h1>{SITE_NAME}</h1>\n'
    f"<p>{CLOSED_MSG}.</p>\n"
    "</div></body></html>"
).encode("utf-8")

_API_PREFIXES = ("/jobs", "/detect", "/remove-photo", "/remove-video")


def fetch_state():
    """Return 'off' only on an explicit controller off; 'on' otherwise."""
    try:
        req = urllib.request.Request(
            STATE_URL, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as res:
            if res.status != 200:
                return "on"
            data = json.loads(res.read().decode("utf-8"))
        return "off" if isinstance(data, dict) and data.get("state") == "off" else "on"
    except Exception:
        return "on"  # unreachable / slow / error / bad JSON => fail-open


class ControllerGateMiddleware:
    def __init__(self, app, fetcher=None):
        self.app = app
        self._fetcher = fetcher or fetch_state  # injectable for tests
        self._cache_state = "on"
        self._cache_at = 0.0
        self._lock = threading.Lock()

    async def _state(self):
        now = time.monotonic()
        with self._lock:
            if now - self._cache_at < CACHE_S:
                return self._cache_state
        # Network poll off the event loop so jobs/uploads never stall on it.
        state = await asyncio.get_event_loop().run_in_executor(
            None, self._fetcher)
        with self._lock:
            self._cache_state = state
            self._cache_at = time.monotonic()
        return state

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not ENABLED:
            return await self.app(scope, receive, send)
        path = scope.get("path", "/")
        if path in ("/health", "/healthz"):
            return await self.app(scope, receive, send)
        if await self._state() != "off":
            return await self.app(scope, receive, send)
        # Site is band: friendly closed screen (JSON for API calls).
        if path.startswith(_API_PREFIXES):
            body = json.dumps(
                {"ok": False, "error": CLOSED_MSG}).encode("utf-8")
            ctype = b"application/json"
        else:
            body, ctype = _CLOSED_HTML, b"text/html; charset=utf-8"
        await send({
            "type": "http.response.start",
            "status": 503,
            "headers": [
                (b"content-type", ctype),
                (b"content-length", str(len(body)).encode()),
                (b"cache-control", b"no-store"),
                (b"x-robots-tag", b"noindex, nofollow"),
                (b"retry-after", b"300"),
            ],
        })
        await send({"type": "http.response.body", "body": body})
