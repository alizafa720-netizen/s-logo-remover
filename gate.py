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

Live-user presence (v4): when ON, a tiny snippet is injected into 200
text/html responses only (the homepage), pinging the controller every 30s
with a random tab id so the controller can count "abhi website par log".
Downloads, job polling, uploads and every non-HTML response pass through
byte-for-byte untouched; encoded/range/attachment responses are skipped.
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
def _env_float(name, default, lo, hi):
    try:
        v = float(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        v = default
    return max(lo, min(hi, v)) if v == v else default


# Clamped: a typo'd env value used to crash import (server down)
# or set cache<=0, polling the controller on every request.
CACHE_S = _env_float("GATE_CACHE_S", 20.0, 1.0, 300.0)
TIMEOUT_S = _env_float("GATE_TIMEOUT_S", 2.0, 0.2, 10.0)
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


def _is_api(path):
    # Boundary-aware: "/jobsx" is a page, not the jobs API (the
    # Cloudflare front already matched this way; gate did not).
    return any(path == p or path.startswith(p + "/")
               for p in _API_PREFIXES)

PRESENCE_SNIPPET = (
    "<script>(function(){try{var k='sctl-sid',sid=null;try{sid=sessionStorage.getItem(k);}catch(e){}if(!sid||!/^[A-Za-z0-9_-]{16,64}$/.test(sid)){sid='';var a=new Uint8Array(18);crypto.getRandomValues(a);for(var i=0;i<a.length;i++)sid+=('0'+a[i].toString(16)).slice(-2);try{sessionStorage.setItem(k,sid);}catch(e){}}var base='https://s-studio-controller.pages.dev/api/';function send(path){try{var body=JSON.stringify({sid:sid});if(navigator.sendBeacon&&navigator.sendBeacon(base+path,new Blob([body],{type:'text/plain'})))return;fetch(base+path,{method:'POST',headers:{'content-type':'text/plain'},body:body,keepalive:true}).catch(function(){});}catch(e){}}function ping(){send('presence/s-logo-remover');}function leave(){send('presence-leave/s-logo-remover');}ping();setInterval(ping,5000);document.addEventListener('visibilitychange',function(){if(!document.hidden)ping();});window.addEventListener('pageshow',ping);window.addEventListener('pagehide',leave);window.addEventListener('beforeunload',leave);}catch(e){}})();</script>"
).encode("utf-8")
_INJECT_MAX_BYTES = 2 * 1024 * 1024  # homepage chhota hai; is se bara skip


def fetch_state():
    """Return 'off' only on an explicit controller off; 'on' otherwise."""
    try:
        req = urllib.request.Request(
            STATE_URL, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as res:
            if res.status != 200:
                return "on"
            # Cap the read: a broken/huge controller reply must not
            # balloon memory on the tiny host. Real reply is ~50B.
            data = json.loads(res.read(65536).decode("utf-8"))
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
        self._refresh_lock = None  # asyncio.Lock, created on first use

    async def _state(self):
        now = time.monotonic()
        with self._lock:
            if now - self._cache_at < CACHE_S:
                return self._cache_state
            stale, fetched_once = self._cache_state, self._cache_at > 0
        if self._refresh_lock is None:
            self._refresh_lock = asyncio.Lock()
        if fetched_once and self._refresh_lock.locked():
            # Single-flight: cache expiry under load used to make
            # EVERY concurrent request poll the controller through
            # the shared executor. Serve the stale state (<=20s
            # old) while one refresh runs.
            return stale
        async with self._refresh_lock:
            with self._lock:
                if time.monotonic() - self._cache_at < CACHE_S:
                    return self._cache_state
            try:
                # Network poll off the event loop so jobs/uploads
                # never stall on it.
                state = await asyncio.get_event_loop().run_in_executor(
                    None, self._fetcher)
            except Exception:
                state = "on"  # fetcher blew up: still fail-open
            if state not in ("on", "off"):
                state = "on"
            with self._lock:
                self._cache_state = state
                self._cache_at = time.monotonic()
            return state

    async def _app_with_presence(self, scope, receive, send):
        """Inject PRESENCE_SNIPPET into 200 text/html only; else passthrough.

        Response start is held only until we know the content type. Any
        non-HTML / encoded / attachment / range response is forwarded
        exactly as produced (streaming downloads never buffered). HTML is
        buffered up to a cap; beyond it the original bytes are flushed
        untouched.
        """
        req_headers = {k.lower(): v for k, v in scope.get("headers", [])}
        if b"range" in req_headers:
            return await self.app(scope, receive, send)
        if "http.response.pathsend" in scope.get("extensions", {}):
            # Downstream may answer with pathsend instead of body
            # messages; holding the start message would break it.
            return await self.app(scope, receive, send)
        start = None
        chunks = []
        total = 0
        decided = False  # True once we know: inject or passthrough

        async def send_wrapper(message):
            nonlocal start, total, decided
            if message["type"] == "http.response.start":
                headers = {k.lower(): v for k, v in message.get("headers", [])}
                ctype = headers.get(b"content-type", b"").decode(
                    "latin-1").lower()
                encoding = headers.get(b"content-encoding", b"identity")
                disposition = headers.get(b"content-disposition", b"")
                if (message.get("status") == 200
                        and "text/html" in ctype
                        and encoding in (b"", b"identity")
                        and b"attachment" not in disposition.lower()):
                    start = message  # hold; decide after body
                    return
                decided = True
                await send(message)
                return
            if message["type"] == "http.response.body" and start is not None:
                body = message.get("body", b"")
                total += len(body)
                if total > _INJECT_MAX_BYTES:
                    # Bohat bara HTML: asal bytes waisay hi bhej do.
                    await send(start)
                    start = None
                    decided = True
                    for chunk in chunks:
                        await send({"type": "http.response.body",
                                    "body": chunk, "more_body": True})
                    chunks.clear()
                    await send(message)
                    return
                chunks.append(body)
                if message.get("more_body"):
                    return
                html = b"".join(chunks)
                if b"</body>" in html:
                    html = html.replace(
                        b"</body>", PRESENCE_SNIPPET + b"</body>", 1)
                else:
                    html = html + PRESENCE_SNIPPET
                headers = [(k, v) for k, v in start.get("headers", [])
                           if k.lower() not in (b"content-length", b"etag",
                                                b"cache-control")]
                headers.append(
                    (b"content-length", str(len(html)).encode()))
                # HTML hamesha revalidate ho taake naya snippet foran mile;
                # download/API/asset caching bilkul untouched hai.
                headers.append((b"cache-control", b"no-cache"))
                await send({**start, "headers": headers})
                await send({"type": "http.response.body", "body": html})
                start = None
                return
            await send(message)

        await self.app(scope, receive, send_wrapper)

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not ENABLED:
            return await self.app(scope, receive, send)
        path = scope.get("path", "/")
        if path in ("/health", "/healthz"):
            return await self.app(scope, receive, send)
        if await self._state() != "off":
            # ON: sirf homepage jaisi HTML par presence snippet; baaki sab
            # (download/job/upload/API) bilkul untouched guzarta hai.
            if scope.get("method", "GET") == "GET" and not _is_api(path):
                return await self._app_with_presence(scope, receive, send)
            return await self.app(scope, receive, send)
        # Site is band: friendly closed screen (JSON for API calls).
        if _is_api(path):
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
