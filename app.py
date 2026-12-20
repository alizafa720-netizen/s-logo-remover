#!/usr/bin/env python3
"""
S Logo Remover — backend server.

QUALITY LOCK (cheena's hard rule): the video must NOT be damaged.
Only the pixels inside the user's box are changed. Everything outside
the box is the original pixel data, composited back untouched.
Same resolution, same fps, same duration, original audio stream copied
bit-for-bit (-c:a copy). Re-encode is high quality (x264 CRF 15).

Engine (v2, after cheena rejected the blur patch on his real video):
1. STATIC-PIXEL MASK — the logo never moves, a hand/object near it
   does. Sampling frames across the video, pixels inside the box that
   never change are the logo; pixels that change (the hand) are kept
   as untouched original. Only the static logo pixels are filled, so
   a hand crossing the box stays sharp and original.
2. AI inpainting fills the logo area with reconstructed
   texture/structure instead of the old OpenCV blur. Hybrid v5:
   LaMa (cleanest, ~40s/run on the 0.5vCPU host) only for a small
   box with few estimated AI runs; MI-GAN (~8s/run live, v4
   quality fixes) for large boxes / many keyframe runs. OpenCV
   Telea/NS+Laplace remains as fallback. See README v5.

Speed (v3): the logo is static and usually the background behind it
is too, so running the AI every 5 frames (30 runs for a 5s video,
554s on the blitz free host) is waste. Instead the AI computes two
plates ONCE from a reference frame: a background plate (logo +
moving-object area both filled) and a full plate (logo filled,
object reconstructed). Their difference inside the mask is the
object segment (e.g. the arm behind the logo); each frame that
segment is shifted to the object's current position (tracked from
the context ring around the mask) over the background plate, and
any object in FRONT of the logo keeps its original pixels. No
optical flow, no per-keyframe AI. If the background itself changes
(camera move / scene cut / lighting) the plates are recomputed;
if it keeps changing (continuous pan), the cleaner falls back to
the old per-keyframe AI + flow path. REUSE_FILL=0 forces the old
path. See README.md for measured numbers and honest limits.
"""
import gc
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid

try:  # glibc: return big freed blocks to the OS instead of hoarding
    # them in the heap arena. Measured: AI peak 447MB -> 396MB.
    import ctypes
    ctypes.CDLL("libc.so.6").mallopt(-3, 65536)  # M_MMAP_THRESHOLD
except Exception:
    pass

import cv2
import numpy as np

cv2.setNumThreads(2)  # optical flow buffers grow with thread count
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

def _env_int(name, default, lo=None, hi=None):
    """Env int that can never crash the server at import: a typo'd
    value on the host falls back to the default, out-of-range values
    clamp (MAX_PARALLEL_JOBS=0 used to make every job queue forever,
    a negative value crashed import outright)."""
    try:
        v = int(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        v = default
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


def _env_float(name, default, lo=None, hi=None):
    try:
        v = float(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        v = default
    if v != v or v in (float("inf"), float("-inf")):
        v = default
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


MAX_UPLOAD_MB = max(2048, _env_int("MAX_UPLOAD_MB", 2048))
MAX_DURATION_S = _env_float("MAX_DURATION_S", 0.0, lo=0.0)
if 0 < MAX_DURATION_S < 3600:
    MAX_DURATION_S = 0  # hour-long videos must finish: no cutoff
CRF = os.environ.get("X264_CRF", "15")
PRESET = os.environ.get("X264_PRESET", "superfast")
# Job system (free hosts kill long HTTP requests, so work runs in a
# background thread and the frontend polls progress). Heavy CPU work:
# MAX_PARALLEL_JOBS run at once, a few more may queue, beyond that the
# user gets a friendly "server busy" message instead of a hang.
MAX_PARALLEL_JOBS = _env_int("MAX_PARALLEL_JOBS", 1, lo=1, hi=8)
MAX_QUEUED_JOBS = _env_int("MAX_QUEUED_JOBS", 4, lo=1, hi=64)
# Chhoti video pehle (shortest-job-first): line mein chhota kaam bari
# video ke peeche ghanton nahi rukta. Lekin bari video hamesha peeche
# bhi nahi rehti: itni dair line mein rehne ke baad wo FIFO mein sab
# se aage aa jati hai (aging, starvation guard). Sirf ORDER badalta
# hai — engine/quality bilkul waisi hi.
QUEUE_AGING_S = _env_int("QUEUE_AGING_S", 600, lo=0, hi=86400)
JOB_TTL_S = _env_int("JOB_TTL_S", 86400, lo=60)  # result kept 24h
JOB_ROOT = os.environ.get("JOB_ROOT", "/tmp/slr-jobs")
# Disk guard: free-host disks are small and one job can hold a 2GB
# input + output + chunk segments. Refuse new work before the disk
# fills completely (a full disk crashes every running job, not just
# the new one).
DISK_MIN_FREE_MB = _env_int("DISK_MIN_FREE_MB", 512, lo=64)
# Decompression-bomb guard: a crafted 30000x30000 "video" would make
# one frame ~2.7GB and OOM-kill the whole server. 4K DCI fits under
# this cap; anything bigger is rejected with a friendly message.
MAX_PIXELS = _env_int("MAX_PIXELS", 4096 * 2304, lo=1_000_000)
# AI inpainting: "auto" = HYBRID (v5, after LaMa-everywhere took
# ~30min projected for a 5s video on Cloady 0.5vCPU: one LaMa run
# there costs ~40s, MI-GAN ~8s). LaMa (cleanest fill) only where it
# is affordable: small logo box AND few estimated AI runs (photo,
# plate-reuse static background). Large box / many keyframe runs ->
# MI-GAN with the v4 quality fixes (box margin, scene-cut, mask
# dilation, colour match), which is ~5x faster per run live.
# Force with lama|migan|opencv.
INPAINT_ENGINE = os.environ.get("INPAINT_ENGINE", "auto").lower()
# Hybrid thresholds, from measured live per-run costs (above):
# cheena's small bottom-right logo box ~1.2% of frame; the large
# realistic hand-test box ~7.6%. 3% separates them with margin.
LAMA_MAX_BOX_FRAC = _env_float("LAMA_MAX_BOX_FRAC", 0.03, lo=0.0, hi=1.0)
# 3 LaMa runs ~2min live + decode/encode; more than that and the
# job stops feeling "full fast" however clean the fill is.
LAMA_MAX_AI_RUNS = _env_int("LAMA_MAX_AI_RUNS", 3, lo=0)
# Keep AI sessions loaded between plates/jobs (1GB host): unloading
# after plates forced a full 208MB LaMa session reload on every
# recompute/fallback. Set AI_KEEP_LOADED=0 on a 512MB host.
AI_KEEP_LOADED = os.environ.get("AI_KEEP_LOADED", "1") != "0"
# Legacy (moving-background) AI keyframe interval. 8 with LaMa:
# flow-warp ring diff stays ~1-2 on panning scenes (measured), and
# scene cuts / warp failure force an immediate keyframe anyway.
AI_KEYFRAME_EVERY = _env_int("AI_KEYFRAME_EVERY", 8, lo=1)
# Long videos: cap total legacy AI runs (~8s each live) so a 26s
# moving-bg video finishes inside the frontend wait instead of
# timing out at 20min. Warp-quality gate still forces an AI run
# whenever the warped fill stops matching the context ring, and
# scene cuts always keyframe — quality guard unchanged.
AI_MAX_RUNS = _env_int("AI_MAX_RUNS", 18, lo=8)
# MI-GAN resizes internally to 512, so a bigger input mostly costs
# RAM/time, not quality. 384 keeps texture detail on the fill.
AI_MAX_DIM = _env_int("AI_MAX_DIM", 384, lo=128)
# Plate-reuse fast path (see module docstring). REUSE_FILL=0 forces
# the old AI-every-keyframe path (rollback / A-B measurement).
REUSE_FILL = os.environ.get("REUSE_FILL", "1") != "0"
MODEL_URL = os.environ.get(
    "MODEL_URL",
    "https://huggingface.co/andraniksargsyan/migan/resolve/main/"
    "migan_pipeline_v2.onnx")
MODEL_SHA256 = ("6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8"
                "a48c40b")  # MI-GAN pipeline v2, 28,079,181 bytes, MIT
# LaMa (big-lama, Apache-2.0) ONNX export by Carve-Photos: fixed
# 512x512 input, 208MB. Stronger/cleaner fill than MI-GAN on busy
# backgrounds (measured, see README quality v4). With mallopt +
# arena off its inference peak is ~570MB process RSS, so ONE shared
# session + serialized inference fits the 1GB host even with
# 2 parallel jobs; per-job sessions would not.
LAMA_MODEL_URL = os.environ.get(
    "LAMA_MODEL_URL",
    "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx")
LAMA_MODEL_SHA256 = ("1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c"
                     "7a4eb68d6")  # lama_fp32.onnx, 208,044,816 bytes
LAMA_MODEL_BYTES = 208044816
PUBLIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "public")

_jobs = {}
_jobs_lock = threading.Lock()

# --- queue scheduler: chhota kaam pehle + aging + position -----------
# Pehle har job thread semaphore par rukta tha: order pakka nahi tha,
# position maloom nahi thi, aur sync route (_heavy_sync) line ko
# paar karke slot le sakta tha. Ab MAX_PARALLEL_JOBS worker threads
# line se sab se chhota kaam uthate hain (photo/chhoti video pehle),
# QUEUE_AGING_S se zyada intezar wala kaam FIFO mein aage aa jata hai
# (bari video kabhi hamesha peeche nahi rehti), aur har queued job ki
# asal position API se milti hai. Engine/quality untouched.
_sched_cond = threading.Condition(threading.Lock())
_pending = []          # (job_id, args, seq, est_work, queued_at)
_running_jobs = 0
_heavy_active = 0      # sync-route heavy kaam (wahi slot gintee)
_queue_seq = 0
_workers_started = False
EST_UNKNOWN = 1e12     # probe fail: line ke aakhir mein, error wahan milega


def _est_work(kind, info, path=None):
    """Kaam ka andaza (sirf order ke liye, quality se koi lena dena nahi).
    Video: frames x megapixels. Photo: ek frame, hamesha chhota."""
    if kind != "video":
        return 2.0
    if not info:
        return EST_UNKNOWN
    frames = (info.get("duration") or 0) * (info.get("fps") or 30)
    megapixels = (info.get("w") or 0) * (info.get("h") or 0) / 1e6
    if frames > 0 and megapixels > 0:
        return frames * megapixels
    try:  # duration maloom nahi: file size andaza
        return max(10.0, os.path.getsize(path) / 1e6 * 10)
    except Exception:
        return EST_UNKNOWN


def _order_key(entry, now):
    _jid, _args, seq, est, queued_at = entry
    if now - queued_at >= QUEUE_AGING_S:
        return (0, seq)            # purana intezar: FIFO, sab se aage
    return (1, est, seq)           # warna chhota kaam pehle


def _queue_snapshot(job_id=None):
    """Line ki asal haalat. position 1 = agla number (chal raha kaam
    khatam hotay hi shuru). queue_ahead = is se pehle kul kaam
    (chal rahe + line mein aage wale)."""
    now = time.time()
    with _sched_cond:
        order = [e[0] for e in sorted(_pending,
                                      key=lambda e: _order_key(e, now))]
        running = _running_jobs + _heavy_active
    snap = {"queued_total": len(order), "running_jobs": running,
            "queue_position": None, "queue_ahead": None}
    if job_id in order:
        pos = order.index(job_id) + 1
        snap["queue_position"] = pos
        snap["queue_ahead"] = running + pos - 1
    return snap


def _worker_loop():
    global _running_jobs
    while True:
        with _sched_cond:
            while not _pending or \
                    _running_jobs + _heavy_active >= MAX_PARALLEL_JOBS:
                _sched_cond.wait()
            now = time.time()
            entry = min(_pending, key=lambda e: _order_key(e, now))
            _pending.remove(entry)
            _running_jobs += 1
        try:
            _run_job(*entry[1])
        except Exception:
            pass  # _run_job apni error khud job mein likhta hai
        finally:
            with _sched_cond:
                _running_jobs -= 1
                _sched_cond.notify_all()


def _submit_job(job_id, args):
    """Job line mein dalo; uski position wapas. Worker threads pehli
    dafa bante hain (MAX_PARALLEL_JOBS jitne, is se zyada kabhi nahi)."""
    global _queue_seq, _workers_started
    job = _jobs.get(job_id) or {}
    with _sched_cond:
        _queue_seq += 1
        _pending.append((job_id, args, _queue_seq,
                         job.get("est_work") or EST_UNKNOWN,
                         job.get("queued_at") or time.time()))
        # Position yahin, lock ke andar ginno: worker foran utha le to
        # baad wala snapshot number gayab kar deta tha.
        now = time.time()
        order = [e[0] for e in sorted(_pending,
                                      key=lambda e: _order_key(e, now))]
        pos = order.index(job_id) + 1
        running = _running_jobs + _heavy_active
        snap = {"queued_total": len(order), "running_jobs": running,
                "queue_position": pos,
                "queue_ahead": running + pos - 1}
        if not _workers_started:
            _workers_started = True
            for _ in range(MAX_PARALLEL_JOBS):
                threading.Thread(target=_worker_loop, daemon=True).start()
        _sched_cond.notify_all()
    return snap

app = FastAPI(title="S Logo Remover")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# S Studio Controller Band/Chalao gate (gate.py): fail-open poll of the
# controller; explicit "off" shows the closed screen, /health stays up.
# When ON, requests pass through untouched — removal quality unchanged.
from gate import ControllerGateMiddleware  # noqa: E402

app.add_middleware(ControllerGateMiddleware)


def err(msg, code=400):
    return JSONResponse({"ok": False, "error": msg}, status_code=code)


def _disk_free_mb(path):
    try:
        return shutil.disk_usage(path).free // (1024 * 1024)
    except OSError:
        return None  # unknown: do not block work on a stat failure


def _wait_kill(proc, timeout):
    """Wait for a child, killing + reaping it on timeout instead of
    raising TimeoutExpired and leaving an orphan ffmpeg eating the
    tiny CPU/disk while the job slot is already freed."""
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            return proc.wait(timeout=10)
        except Exception:
            return -1


def _kill_timer(proc, seconds):
    """Watchdog for ffmpeg passes that stream progress: proc.wait()
    timeouts only start after stdout EOF, so a hung ffmpeg (no
    output, never exits) used to hold the job slot forever."""
    timer = threading.Timer(seconds, lambda: _wait_kill(proc, 0)
                            if proc.poll() is None else None)
    timer.daemon = True
    timer.start()
    return timer


# ---------------------------------------------------------------- probe
def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_streams", "-show_format", path],
        capture_output=True, text=True, timeout=60,
    )
    if out.returncode != 0:
        raise ValueError("File parhi nahi ja saki — sahi video/photo bhejo.")
    try:
        data = json.loads(out.stdout)
        streams = data["streams"]
        v = next((s for s in streams if s["codec_type"] == "video"), None)
        a = next((s for s in streams if s["codec_type"] == "audio"), None)
        if not v:
            raise ValueError("Is file mein video nahi mili.")
        w, h = int(v["width"]), int(v["height"])
        duration = float(data.get("format", {}).get("duration")
                         or v.get("duration") or 0)
    except ValueError:
        raise
    except Exception:
        # Malformed probe output used to escape as a raw KeyError/
        # JSON error -> 500 page + leaked tmp dir on sync routes.
        raise ValueError("File parhi nahi ja saki — sahi video/photo bhejo.")
    if w < 2 or h < 2 or w * h > MAX_PIXELS:
        raise ValueError(
            "Video ka size bohat bara hai — 4K ya is se chhoti video bhejo.")
    if duration != duration or duration in (float("inf"), float("-inf")) \
            or duration < 0:
        duration = 0.0
    fps = 30.0
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            num, den = v[key].split("/")
            if float(den) > 0 and float(num) > 0:
                fps = float(num) / float(den)
                break
        except Exception:
            pass
    if fps != fps or fps <= 0 or fps > 240:
        raise ValueError("Video ka frame rate samajh nahi aaya — "
                         "doosri video try karo.")
    return {
        "w": w, "h": h, "fps": fps,
        "duration": duration,
        "has_audio": a is not None,
        "audio_codec": a.get("codec_name") if a else None,
    }


def box_pixels(x, y, w, h, W, H):
    """Fraction box (0-1) -> pixel box clamped inside the frame."""
    x0 = max(0, min(W - 2, int(round(x * W))))
    y0 = max(0, min(H - 2, int(round(y * H))))
    x1 = max(x0 + 2, min(W, int(round((x + w) * W))))
    y1 = max(y0 + 2, min(H, int(round((y + h) * H))))
    return x0, y0, x1, y1


# ------------------------------------------------------------- inpainting
def _laplace_fill(img, mask):
    """Harmonic (Laplace) diffusion fill, solved coarse-to-fine.
    Pure Telea/NS leaves a visible plateau/ghost on smooth gradients;
    diffusion interpolates the background smoothly across the box."""
    m = mask > 0
    tiny = cv2.resize(img, None, fx=0.25, fy=0.25,
                      interpolation=cv2.INTER_AREA)
    tm = cv2.resize(mask, (tiny.shape[1], tiny.shape[0]),
                    interpolation=cv2.INTER_NEAREST) > 0
    out = tiny.astype(np.float32)
    if tm.any() and (~tm).any():
        out[tm] = tiny[~tm].mean(0)
    for _ in range(250):
        b = cv2.blur(out, (3, 3))
        out[tm] = b[tm]
    out = cv2.resize(out, (img.shape[1], img.shape[0]),
                     interpolation=cv2.INTER_CUBIC)
    out[~m] = img[~m].astype(np.float32)
    for _ in range(50):
        b = cv2.blur(out, (3, 3))
        out[m] = b[m]
    return np.clip(out, 0, 255).astype(np.uint8)


def inpaint_crop_opencv(crop, mask):
    """Fallback fill: Telea+NS blended with Laplace diffusion.
    Smooth/blurry on busy scenes — only used if the AI model is
    unavailable."""
    radius = 4
    a = cv2.inpaint(crop, mask, radius, cv2.INPAINT_TELEA)
    b = cv2.inpaint(crop, mask, radius, cv2.INPAINT_NS)
    tex = cv2.addWeighted(a, 0.55, b, 0.45, 0)
    smooth = _laplace_fill(crop, mask)
    return cv2.addWeighted(tex, 0.35, smooth, 0.65, 0)


# ---------------------------------------------------------- AI engines
# LaMa (big-lama, Apache-2.0) is the primary engine since quality v4:
# MI-GAN left a smudged "ajeeb nishan" on busy/moving backgrounds in
# cheena's real video; LaMa's Fourier-convolution fill reconstructs
# structure/texture far more cleanly. Fixed 512x512 input: the crop
# is reflect-padded to square, resized, filled, resized back.
# MI-GAN (Picsart, MIT, 28MB) remains the fallback if LaMa cannot
# download/load; OpenCV Telea/NS+Laplace is the last resort.
# ONE shared session for all jobs + serialized inference: LaMa peak
# ~570MB process RSS (mallopt + arena off, measured), so 2 parallel
# jobs on the 1GB host share the model instead of doubling it.
_ai_sessions = {}        # engine -> session (hybrid: both cached)
_ai_failed = {}          # engine -> retry-after time (cooldown)
_ai_lock = threading.Lock()
_ai_infer_lock = threading.Lock()
ENGINE_USED = "hybrid-auto" if INPAINT_ENGINE == "auto" \
    else INPAINT_ENGINE + "-ai"


def choose_engine(box, W, H, est_ai_runs):
    """Hybrid engine choice for one job (see INPAINT_ENGINE note).
    box is pixel coords; est_ai_runs is the expected number of AI
    runs for the whole job (2 for plate reuse, frames/keyframe
    interval for legacy, 1 for a photo)."""
    if INPAINT_ENGINE in ("lama", "migan", "opencv"):
        return INPAINT_ENGINE
    box_frac = max(0, (box[2] - box[0]) * (box[3] - box[1])) / max(1, W * H)
    if box_frac <= LAMA_MAX_BOX_FRAC and est_ai_runs <= LAMA_MAX_AI_RUNS:
        return "lama"
    return "migan"


def _model_dir():
    for base in (os.environ.get("MODEL_DIR"),
                 os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "models"),
                 "/tmp/s-logo-remover-models"):
        if not base:
            continue
        try:
            os.makedirs(base, exist_ok=True)
            probe_file = os.path.join(base, ".writable")
            with open(probe_file, "wb") as fh:
                fh.write(b"ok")
            os.remove(probe_file)
            return base
        except OSError:
            continue
    return "/tmp"


def _download_model(path, url, sha256, expected_bytes=None):
    """Download with a size cap + total deadline. urlopen's timeout
    is per-read, so a slow-drip response used to hold _ai_lock (and
    therefore every AI job) forever; a failed download also left a
    stale .part file eating disk."""
    import urllib.request
    tmp = path + ".part"
    req = urllib.request.Request(url,
                                 headers={"User-Agent": "s-logo-remover"})
    cap = expected_bytes + 1024 * 1024 if expected_bytes else None
    deadline = time.monotonic() + 1800
    try:
        size = 0
        with urllib.request.urlopen(req, timeout=60) as resp, \
                open(tmp, "wb") as fh:
            while True:
                if time.monotonic() > deadline:
                    raise ValueError("model download timeout")
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                size += len(chunk)
                if cap and size > cap:
                    raise ValueError("model download too large")
                fh.write(chunk)
        digest = hashlib.sha256()
        with open(tmp, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 256), b""):
                digest.update(chunk)
        if digest.hexdigest() != sha256:
            raise ValueError("model checksum mismatch")
        os.replace(tmp, path)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _load_session(engine):
    import onnxruntime as ort
    if engine == "lama":
        path = os.path.join(_model_dir(), "lama_fp32.onnx")
        if not (os.path.exists(path)
                and os.path.getsize(path) == LAMA_MODEL_BYTES):
            _download_model(path, LAMA_MODEL_URL, LAMA_MODEL_SHA256,
                            LAMA_MODEL_BYTES)
    else:
        path = os.path.join(_model_dir(), "migan_pipeline_v2.onnx")
        if not (os.path.exists(path)
                and os.path.getsize(path) == 28079181):
            _download_model(path, MODEL_URL, MODEL_SHA256, 28079181)
    opts = ort.SessionOptions()
    # 2 threads measured ~15-20% faster than 1 for MI-GAN on a
    # 1.5-CPU box (7.5-7.9s vs 8.9-10.1s/run); 4 was slower.
    opts.intra_op_num_threads = _env_int("AI_THREADS", 2, lo=1, hi=16)
    opts.inter_op_num_threads = 1
    # Without this the ONNX arena grows run after run
    # (measured 515MB -> 923MB peak on MI-GAN; LaMa 962MB -> 570MB
    # with arena off + mallopt mmap threshold).
    opts.enable_mem_pattern = False
    opts.enable_cpu_mem_arena = False
    opts.graph_optimization_level = \
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, opts,
                                providers=["CPUExecutionProvider"])


def _get_ai_session(engine=None):
    """Lazy-load one AI engine, cached and shared by all jobs.
    Hybrid auto: the job's chosen engine, falling back to the
    other AI, then OpenCV. Returns (engine, session) or
    (None, None) -> OpenCV."""
    global ENGINE_USED
    if INPAINT_ENGINE == "opencv" or engine == "opencv":
        return None, None
    if engine in _ai_sessions:
        return engine, _ai_sessions[engine]
    if engine in ("lama", "migan"):
        order = [engine, "migan" if engine == "lama" else "lama"]
    elif INPAINT_ENGINE in ("lama", "migan"):
        order = [INPAINT_ENGINE]
    else:
        order = ["lama", "migan"]
    with _ai_lock:
        for eng in order:
            if eng in _ai_sessions:
                return eng, _ai_sessions[eng]
            if _ai_failed.get(eng, 0) > time.monotonic():
                continue  # cooldown; retry later, not never
            try:
                _ai_sessions[eng] = _load_session(eng)
                if INPAINT_ENGINE != "auto":
                    ENGINE_USED = eng + "-ai"
                return eng, _ai_sessions[eng]
            except Exception:
                # A transient network failure at startup used to
                # disable the engine (blurry OpenCV fallback) until
                # the next restart. Retry after 10 minutes.
                _ai_failed[eng] = time.monotonic() + 600
    return None, None


def _unload_ai_session():
    """Free the ONNX sessions (512MB-host mode, AI_KEEP_LOADED=0).
    Waits for any in-flight inference (parallel job) instead of
    racing it; model files stay cached on disk."""
    with _ai_infer_lock:
        with _ai_lock:
            _ai_sessions.clear()
    _malloc_trim()


def _colour_match(crop, filled, mask):
    """Nudge the fill's brightness/colour toward the ring around
    the mask so no visible patch edge remains. Conservative clamps;
    texture inside the fill is untouched."""
    try:
        ring = cv2.dilate(mask, np.ones((17, 17), np.uint8)) > 0
        ring &= mask == 0
        band = (mask > 0) & (cv2.erode(mask, np.ones((17, 17), np.uint8)) == 0)
        if ring.sum() < 80 or band.sum() < 80:
            return filled
        out = filled.astype(np.float32)
        for c in range(3):
            target = float(crop[:, :, c][ring].mean())
            got = float(filled[:, :, c][band].mean())
            offset = float(np.clip(target - got, -14, 14))
            if abs(offset) > 2:
                out[:, :, c][mask > 0] += offset
        filled = np.clip(out, 0, 255).astype(np.uint8)
        filled[mask == 0] = crop[mask == 0]
        return filled
    except Exception:
        return filled


def _inpaint_lama(session, crop, mask):
    """LaMa fill: reflect-pad crop to square (logo at a frame edge
    still gets context on every side), resize to fixed 512, fill,
    resize back. Only mask pixels change."""
    h, w = crop.shape[:2]
    side = max(h, w)
    pad_r, pad_b = side - w, side - h
    sq = cv2.copyMakeBorder(crop, 0, pad_b, 0, pad_r,
                            cv2.BORDER_REFLECT)
    sq_mask = cv2.copyMakeBorder(mask, 0, pad_b, 0, pad_r,
                                 cv2.BORDER_CONSTANT, value=0)
    img = cv2.resize(sq, (512, 512), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mk = cv2.resize(sq_mask, (512, 512),
                    interpolation=cv2.INTER_NEAREST)
    mk = (mk > 0).astype(np.float32)
    out = session.run(None, {
        "image": np.ascontiguousarray(img.transpose(2, 0, 1)[None]),
        "mask": mk[None, None]})[0][0]
    filled = cv2.cvtColor(
        np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8),
        cv2.COLOR_RGB2BGR)
    filled = cv2.resize(filled, (side, side),
                        interpolation=cv2.INTER_CUBIC)[:h, :w]
    filled[mask == 0] = crop[mask == 0]
    return filled


def _inpaint_migan(session, crop, mask):
    h, w = crop.shape[:2]
    scale = 1.0
    work, wmask = crop, mask
    if max(h, w) > AI_MAX_DIM:  # cap AI input for RAM/speed
        scale = AI_MAX_DIM / max(h, w)
        work = cv2.resize(crop, (int(w * scale), int(h * scale)),
                          interpolation=cv2.INTER_AREA)
        wmask = cv2.resize(mask, (work.shape[1], work.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
    img = cv2.cvtColor(work, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    img = np.ascontiguousarray(img[None], dtype=np.uint8)
    mk = np.full((1, 1) + wmask.shape, 255, np.uint8)
    mk[0, 0][wmask > 0] = 0
    out = session.run(None, {"image": img, "mask": mk})[0][0]
    filled = cv2.cvtColor(out.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
    if scale < 1.0:
        filled = cv2.resize(filled, (w, h),
                            interpolation=cv2.INTER_CUBIC)
    filled[mask == 0] = crop[mask == 0]
    return filled


def inpaint_crop(crop, mask, engine=None):
    """Fill mask area with the job's chosen AI (hybrid auto, see
    choose_engine; None = strongest available). Inference is
    serialized across parallel jobs so the shared sessions' RAM
    is spent once."""
    engine, session = _get_ai_session(engine)
    if session is None:
        return inpaint_crop_opencv(crop, mask)
    try:
        with _ai_infer_lock:
            if engine == "lama":
                filled = _inpaint_lama(session, crop, mask)
            else:
                filled = _inpaint_migan(session, crop, mask)
        return _colour_match(crop, filled, mask)
    except Exception:
        return inpaint_crop_opencv(crop, mask)


def analyze_samples(path, crop_box, box, samples=24):
    """Sample frames across the video and analyse the crop around
    the box. Returns a dict with:
    - mask: static-logo mask in crop coords (pixels inside the box
      that never change = the logo; changing pixels are a hand /
      object and must stay original), or None for full-box fill.
    - median: per-pixel median crop (logo + static background,
      transient objects removed) — the template frames are compared
      against to track the moving object and detect background
      change.
    - dynamic: pixels that change across samples (object path).
    - moving_bg: True when the background itself moves in most
      sample pairs (continuous pan) — plate reuse is unsafe then.
    - ref_crop / ref_index: a representative sampled crop (object
      near its median position) to compute the AI plates from.
    Returns None when too few frames could be sampled.
    Short videos are sampled by sequential decode (cheaper than 24
    seeks, measured 1.1s vs 5.2s locally); long ones by seeking."""
    cx0, cy0, cx1, cy1 = crop_box
    x0, y0, x1, y1 = box
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total < 6:
        cap.release()
        return None
    wanted = [int(total * (i + 0.5) / samples) for i in range(samples)]
    cw, ch = cx1 - cx0, cy1 - cy0
    # Cap stored sample memory (~10MB): median/stats tolerate
    # downscaling; the reference crop is re-read at full size.
    factor = 1
    while cw * ch * 3 * samples // (factor * factor) > 10_000_000:
        factor *= 2
    small, indices, grays = [], [], []
    mean = m2 = None
    count = 0

    def take(frame, idx):
        nonlocal mean, m2, count
        crop = frame[cy0:cy1, cx0:cx1]
        if crop.shape[0] != ch or crop.shape[1] != cw:
            return
        grays.append(cv2.cvtColor(cv2.resize(
            frame, None, fx=0.25, fy=0.25,
            interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
        small.append(cv2.resize(crop, (cw // factor, ch // factor),
                                interpolation=cv2.INTER_AREA)
                     if factor > 1 else crop.copy())
        indices.append(idx)
        # Variance at half res for large crops (mask is dilated 9px
        # afterwards, so +-2px edge precision does not matter);
        # full-res float Welford was a measurable slice of analysis.
        f = (crop[::2, ::2] if cw * ch > 60000 else crop) \
            .astype(np.float32)
        count += 1
        if mean is None:
            mean = f.copy()
            m2 = np.zeros_like(f)
        else:
            delta = f - mean
            mean += delta / count
            m2 += delta * (f - mean)

    if total <= 900:  # sequential decode beats seeking here
        want = set(wanted)
        idx = 0
        while idx < total:
            if idx in want:
                ok, frame = cap.read()
                if not ok:
                    break
                take(frame, idx)
            elif not cap.grab():  # skip retrieve/colour-convert
                break
            idx += 1
    else:
        for idx in wanted:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                take(frame, idx)
    if count < 6 or mean is None:
        cap.release()
        return None
    std = np.sqrt(m2 / count).max(axis=2)
    del mean, m2
    if std.shape != (ch, cw):  # half-res variance -> full-res mask
        std = cv2.resize(std, (cw, ch), interpolation=cv2.INTER_LINEAR)
    region = np.zeros(std.shape, bool)
    region[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = True
    static = (std < 10) & region
    frac = static.sum() / max(1, region.sum())
    mask = None
    if 0.05 <= frac <= 0.97:
        mask = np.zeros(std.shape, np.uint8)
        mask[static] = 255
        # Close compression-artifact holes, then grow a few px so
        # the logo's edge/outline is fully inside the mask (a faint
        # rectangle outline remained without this in testing).
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((9, 9), np.uint8))
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        # Fill contour interiors: a semi-transparent logo's strokes
        # are static but its interior blends with the moving
        # background (std high) and was left as a ghost outline.
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
        mask[~region] = 0
    if mask is None:  # full-box fill; ring is the context margin
        eff_mask = np.zeros(std.shape, np.uint8)
        eff_mask[region] = 255
    else:
        eff_mask = mask
    ring = cv2.dilate(eff_mask, np.ones((9, 9), np.uint8)) == 0
    dynamic = std > 12
    # Median template + sample-pair background motion, on the
    # (possibly downscaled) stored samples.
    stack = np.stack(small)
    median_small = np.median(stack, axis=0).astype(np.uint8)
    median = cv2.resize(median_small, (cw, ch),
                        interpolation=cv2.INTER_LINEAR) \
        if factor > 1 else median_small
    ring_small = cv2.resize(ring.astype(np.uint8),
                            (median_small.shape[1], median_small.shape[0]),
                            interpolation=cv2.INTER_NEAREST) > 0
    # Background-motion check on ADJACENT frame pairs (3 frames
    # apart), not distant samples: on a long video distant samples
    # are seconds apart, so a moving hand/object covers most of
    # the ring and a static background was misread as moving_bg,
    # forcing the slow legacy path for the whole job (measured:
    # 60s static-bg test -> legacy, 18 AI runs). Adjacent pairs
    # separate camera pan (whole ring shifts) from object motion.
    pair_median, pair_changed, pair_q30, shifts = [], [], [], []
    # Short videos: distant samples are <1s apart, already
    # adjacent enough — skip the extra seeks (they cost ~10s
    # local throttled). Long videos get 4 adjacent pairs.
    pair_positions = range(4) if total > 900 else range(0)
    for k in pair_positions:
        idx = int(total * (k + 0.5) / 4)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok1, f1 = cap.read()
        for _ in range(2):
            cap.grab()
        ok2, f2 = cap.read()
        if not (ok1 and ok2):
            continue
        c1 = f1[cy0:cy1, cx0:cx1]
        c2 = f2[cy0:cy1, cx0:cx1]
        if factor > 1:
            c1 = cv2.resize(c1, (cw // factor, ch // factor),
                            interpolation=cv2.INTER_AREA)
            c2 = cv2.resize(c2, (cw // factor, ch // factor),
                            interpolation=cv2.INTER_AREA)
        if c1.shape[:2] != ring_small.shape:
            continue
        d = np.abs(c2.astype(np.int16)
                   - c1.astype(np.int16)).max(axis=2)
        if ring_small.sum() > 50:
            pair_median.append(float(np.median(d[ring_small])))
            pair_q30.append(float(np.quantile(d[ring_small], 0.3)))
            pair_changed.append(float((d[ring_small] > 25).mean()))
        g1 = cv2.cvtColor(cv2.resize(f1, None, fx=0.25, fy=0.25,
                          interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(cv2.resize(f2, None, fx=0.25, fy=0.25,
                          interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2GRAY)
        try:
            win = cv2.createHanningWindow(g1.shape[::-1], cv2.CV_32F)
            (sx, sy), resp = cv2.phaseCorrelate(
                g1.astype(np.float32), g2.astype(np.float32), win)
            if resp > 0.25:
                shifts.append((abs(sx) + abs(sy)) * 4)
        except cv2.error:
            pass
    if not pair_median:
        # short video: distant-sample pairs (already stored small)
        for i in range(1, len(small)):
            d = np.abs(small[i].astype(np.int16)
                       - small[i - 1].astype(np.int16)).max(axis=2)
            if ring_small.sum() > 50:
                pair_median.append(float(np.median(d[ring_small])))
                pair_changed.append(float((d[ring_small] > 25).mean()))
    moving_bg = False
    if len(pair_median) >= 4:
        moving_bg = (float(np.median(pair_median)) > 9 or
                     float(np.mean([c > 0.35 for c in pair_changed])) >= 0.5)
    # Consistent global shift over 3 frames = camera pan.
    if len(shifts) >= 4 and float(np.median(shifts)) > 6:
        moving_bg = True
    # Reference sample: object near its median ring position with
    # near-maximal visible area, so the extracted object segment is
    # whole. No object -> middle sample.
    dyn_small = cv2.resize(dynamic.astype(np.uint8),
                           (median_small.shape[1], median_small.shape[0]),
                           interpolation=cv2.INTER_NEAREST) > 0
    dyn_small = cv2.dilate(dyn_small.astype(np.uint8),
                           np.ones((5, 5), np.uint8)) > 0
    stats = []
    for s in small:
        d = np.abs(s.astype(np.int16)
                   - median_small.astype(np.int16)).max(axis=2)
        a = (d > 25) & ring_small & dyn_small
        ys, xs = np.where(a)
        stats.append((len(xs),
                      float(xs.mean()) if len(xs) else 0.0,
                      float(ys.mean()) if len(ys) else 0.0))
    max_area = max(s[0] for s in stats)
    if max_area < 0.002 * max(1, ring_small.sum()):
        ref_i = len(small) // 2
    else:
        # Object nearest the mask centre: the segment extracted
        # there is whole (not clipped by the mask edge), so it can
        # be shifted cleanly to other positions.
        ys, xs = np.where(eff_mask > 0)
        mcx = float(xs.mean()) / factor / 2 if len(xs) else 0.0
        mcy = float(ys.mean()) / factor / 2 if len(ys) else 0.0
        # stats centroids are in stored-sample coords; when factor
        # is 1 they are full-res, so scale mask centre to match.
        mcx = float(xs.mean()) / factor if len(xs) else 0.0
        mcy = float(ys.mean()) / factor if len(ys) else 0.0
        ref_i = min((i for i, s in enumerate(stats)
                     if s[0] >= 0.6 * max_area),
                    key=lambda i: (stats[i][1] - mcx) ** 2
                    + (stats[i][2] - mcy) ** 2)
    ref_index = indices[ref_i]
    cap.set(cv2.CAP_PROP_POS_FRAMES, ref_index)
    ok, frame = cap.read()
    cap.release()
    if ok and frame.shape[0] >= cy1 and frame.shape[1] >= cx1:
        ref_crop = frame[cy0:cy1, cx0:cx1].copy()
    else:
        ref_crop = cv2.resize(small[ref_i], (cw, ch),
                              interpolation=cv2.INTER_LINEAR)
    return {"mask": mask, "median": median, "dynamic": dynamic,
            "std": std,
            "ring": ring, "moving_bg": moving_bg,
            "ref_crop": ref_crop, "ref_index": ref_index,
            "pair_median": pair_median, "pair_q30": pair_q30,
            "pair_changed": pair_changed,
            "samples": count}


def static_logo_mask(path, crop_box, box, samples=24):
    """Back-compat wrapper: only the static-logo mask."""
    a = analyze_samples(path, crop_box, box, samples)
    return a["mask"] if a else None


def _expand_box(box, W, H):
    """Safety margin around the user's box. A tight box leaves logo
    edge pixels in the context ring, and the AI then reconstructs
    text-like smudge inside the mask (cheena's ajeeb nishan).
    Expanding by ~10% (6-20px) covers the logo edge; only this
    small margin outside the drawn box can change."""
    x0, y0, x1, y1 = box
    pad = int(min(20, max(6, round(0.10 * max(x1 - x0, y1 - y0)))))
    return (max(0, x0 - pad), max(0, y0 - pad),
            min(W, x1 + pad), min(H, y1 + pad))


def _crop_box_for(box, W, H):
    """Context crop around the (expanded) box. Wider context than
    the old fixed 56px: LaMa fills far more cleanly when it can see
    enough surrounding structure, especially for edge logos."""
    x0, y0, x1, y1 = box
    m = int(min(150, max(64, round(0.6 * max(x1 - x0, y1 - y0)))))
    return (max(0, x0 - m), max(0, y0 - m),
            min(W, x1 + m), min(H, y1 + m))


class BoxCleaner:
    """Cleans one fixed box across frames. Only mask pixels change.

    Fast path (plate reuse, when analysis says the background is
    static): AI runs once or twice total to build a background
    plate + object segment (see module docstring); each frame the
    segment is shifted to the object's tracked position. Objects
    in front of the logo keep original pixels. Background change
    triggers a plate recompute; repeated triggers (continuous
    camera/background motion) fall back to the legacy path: AI on
    keyframes (every AI_KEYFRAME_EVERY frames), optical-flow warp
    in between."""

    def __init__(self, W, H, box, mask_override=None, analysis=None,
                 crop_box=None, pre_expanded=False, engine=None,
                 keyframe_every=None):
        self.W, self.H = W, H
        # Hybrid: caller passes the job's engine; default by box
        # size assuming few runs (photo / direct use).
        self.engine = engine or choose_engine(box, W, H, 1)
        self.keyframe_every = max(1, keyframe_every or AI_KEYFRAME_EVERY)
        if not pre_expanded:
            box = _expand_box(box, W, H)
        self.x0, self.y0, self.x1, self.y1 = box
        if crop_box is None:
            crop_box = _crop_box_for(box, W, H)
        self.cx0, self.cy0, self.cx1, self.cy1 = crop_box
        cw, ch = self.cx1 - self.cx0, self.cy1 - self.cy0
        self.cw, self.ch = cw, ch
        # With a static-logo mask, the AI fills ONLY the never-changing
        # logo pixels; dynamic pixels inside the box (the moving hand)
        # keep their original pixels. (Filling the full box and
        # compositing only the static part tested WORSE: the warped
        # full-box fill ghosted skin/tiles where the hand had moved.)
        if mask_override is not None and mask_override.shape == (ch, cw):
            # Grow a few px past the analysed region so a faint logo
            # outline at the box edge is inside the fill, not in the
            # AI's context ring.
            mask = cv2.dilate(mask_override, np.ones((9, 9), np.uint8))
        else:
            mask = np.zeros((ch, cw), np.uint8)
            mask[self.y0 - self.cy0:self.y1 - self.cy0,
                 self.x0 - self.cx0:self.x1 - self.cx0] = 255
        self.mask = mask
        # Sub-rectangle that can actually change (mask bbox + feather).
        # The two-pass video pipeline stores only this per frame.
        ys, xs = np.where(mask > 0)
        if len(xs):
            pad = 6
            self.sx0 = max(0, int(xs.min()) - pad)
            self.sy0 = max(0, int(ys.min()) - pad)
            self.sx1 = min(cw, int(xs.max()) + 1 + pad)
            self.sy1 = min(ch, int(ys.max()) + 1 + pad)
        else:
            self.sx0, self.sy0, self.sx1, self.sy1 = 0, 0, cw, ch
        self._grid = None
        # feather only the mask edge so the seam disappears
        self.alpha = cv2.GaussianBlur(mask, (0, 0), 1.2).astype(
            np.float32) / 255.0
        self.alpha3 = self.alpha[:, :, None]
        self.prev_clean = None
        self.prev_gray = None
        self._prev_frame_small = None
        self._scene_cut = False
        self.frame_no = 0
        self.ai_runs = 0
        self.recomputes = 0
        self.mode = "legacy"
        self._analysis = analysis
        if (REUSE_FILL and analysis is not None
                and not analysis["moving_bg"]
                and analysis["median"].shape[:2] == (ch, cw)):
            self.mode = "reuse"
            self._median = analysis["median"]
            self._ring = analysis["ring"]
            self._dynamic = analysis["dynamic"]
            # Downsampled (x2) copies for cheap per-frame statistics.
            self._median_s = self._median[::2, ::2].astype(np.int16)
            self._ring_s = self._ring[::2, ::2]
            dyn = cv2.dilate(self._dynamic.astype(np.uint8),
                             np.ones((3, 3), np.uint8)) > 0
            self._dyn_s = dyn[::2, ::2]
            # Static ring pixels (never change in samples):
            # background-change evidence a moving object cannot
            # explain. No dilation — a sweeping object path plus
            # dilation can cover the whole ring (measured).
            std = analysis.get("std")
            if std is not None and std.shape == (ch, cw):
                self._static_ring_s = self._ring_s & (std[::2, ::2] < 8)
            else:
                self._static_ring_s = self._ring_s & ~self._dyn_s
            self._bg_template_s = None
            # Precomputed once (was dilated again EVERY frame in
            # _strip_centres and the front-object check — a large
            # slice of the 12.9s/150-frame reuse cost, measured v6).
            self._dyn_dil = cv2.dilate(
                self._dynamic.astype(np.uint8),
                np.ones((3, 3), np.uint8)) > 0
            self._dyn_dil5 = cv2.dilate(
                self._dynamic.astype(np.uint8),
                np.ones((5, 5), np.uint8)) > 0
            self._ring_dyn = self._ring & self._dyn_dil
            self._fill_cache = {}
            # Mask bbox + boundary strips: the object interval where
            # it crosses the mask edge is what the shifted segment
            # must line up with, so track position there directly.
            ys, xs = np.where(mask > 0)
            self._mask_bbox = (int(xs.min()), int(ys.min()),
                               int(xs.max()) + 1, int(ys.max()) + 1) \
                if len(xs) else (0, 0, cw, ch)
            self._last_plate_frame = -10 ** 9
            self._short_recomputes = 0
            self._compute_plates(analysis["ref_crop"])

    # ------------------------------------------------ plate reuse
    def _object_mask_s(self, crop_s, template_s=None):
        """Moving-object pixels in the context ring (downsampled):
        where the frame differs from the background template inside
        the known object path. The background template (AI plate
        with the object removed) avoids the median template's
        ghost: wood where the median shows the object would
        otherwise count as object too."""
        template_s = self._bg_template_s if template_s is None \
            else template_s
        if template_s is None:
            template_s = self._median_s
        d = np.abs(crop_s - template_s).max(axis=2)
        return (d > 30) & self._ring_s & self._dyn_s

    def _object_stats(self, crop_s, template_s=None):
        a = self._object_mask_s(crop_s, template_s)
        ys, xs = np.where(a)
        if not len(xs):
            return 0, 0.0, 0.0, a
        return len(xs), float(xs.mean()), float(ys.mean()), a

    def _strip_centres(self, crop):
        """Object interval centre/width where it crosses each mask
        edge (full-res coords). Returns dict edge -> (centre,
        width) or None per edge. This is the alignment that
        matters: the shifted segment must meet the object exactly
        at the mask boundary."""
        if self._bg_template_s is None:
            return {}
        # Object mask only inside the four edge strips (was a
        # full-crop int16 diff + dilation every frame, v6 profile).
        x0, y0, x1, y1 = self._mask_bbox
        bands = {
            "top": (slice(max(0, y0 - 14), max(0, y0 - 2)), slice(None)),
            "bottom": (slice(y1 + 2, y1 + 14), slice(None)),
            "left": (slice(None), slice(max(0, x0 - 14), max(0, x0 - 2))),
            "right": (slice(None), slice(x1 + 2, x1 + 14)),
        }
        strips = {}
        for edge, (ys_, xs_) in bands.items():
            d = np.abs(crop[ys_, xs_].astype(np.int16)
                       - self._bg_template[ys_, xs_].astype(np.int16)
                       ).max(axis=2)
            strips[edge] = (d > 30) & self._ring_dyn[ys_, xs_]
        out = {}
        for edge, strip in strips.items():
            if strip.size == 0:
                continue
            cols = strip.sum(axis=0) if edge in ("top", "bottom") \
                else strip.sum(axis=1)
            depth = strip.shape[0] if edge in ("top", "bottom") \
                else strip.shape[1]
            hit = np.where(cols >= max(3, depth // 2))[0]
            if len(hit) >= 4:
                # Largest CONTIGUOUS run, not the span of all hits:
                # in a wide crop the arm plus unrelated dynamic
                # bits spanned 393px and the segment shift landed
                # off the arm (measured v5, arm notch at 1.9s).
                breaks = np.where(np.diff(hit) > 3)[0]
                runs = np.split(hit, breaks + 1)
                run = max(runs, key=len)
                if len(run) >= 4:
                    out[edge] = (float(run.mean()),
                                 float(run.max() - run.min() + 1))
        return out

    def _compute_plates(self, ref_crop):
        """Two AI runs (one if nothing moves): full plate P (logo
        filled, object reconstructed behind it) and background
        plate B (logo + object at its reference position filled,
        object gone). The object segment is where P and B differ
        inside the mask."""
        plate = inpaint_crop(ref_crop, self.mask, self.engine)
        self.ai_runs += 1
        ref_s = ref_crop[::2, ::2].astype(np.int16)
        # Object at its reference position (vs median template),
        # upscaled to full res for the background-plate mask. Only
        # the reference position is masked, not the whole object
        # path — masking the whole path leaves the AI almost no
        # real background context (measured: path = 70% of crop).
        obj_s = self._object_mask_s(ref_s, template_s=self._median_s)
        dyn_ring = self._dynamic & self._ring
        # Guard: after a scene cut the median is the OLD scene, so
        # "object" can read as most of the crop; masking that for
        # the background plate leaves the AI no context. Skip the
        # segment then (front-object pixels still stay original).
        if dyn_ring.sum() > 0.002 * self.cw * self.ch and obj_s.any() \
                and obj_s.mean() < 0.40:
            obj_full = cv2.resize(obj_s.astype(np.uint8),
                                  (self.cw, self.ch),
                                  interpolation=cv2.INTER_NEAREST) > 0
            mask2 = self.mask.copy()
            grown = cv2.dilate(obj_full.astype(np.uint8),
                               np.ones((15, 15), np.uint8)) > 0
            mask2[grown] = 255
            bg_full = inpaint_crop(ref_crop, mask2, self.engine)
            self.ai_runs += 1
            self._bg_template = bg_full
            self._bg_template_s = bg_full[::2, ::2].astype(np.int16)
            bg = bg_full.copy()
            bg[self.mask == 0] = ref_crop[self.mask == 0]
            diff = np.abs(plate.astype(np.int16)
                          - bg.astype(np.int16)).max(axis=2)
            seg = ((diff > 18) & (self.mask > 0)).astype(np.uint8) * 255
            seg = cv2.morphologyEx(seg, cv2.MORPH_CLOSE,
                                   np.ones((9, 9), np.uint8))
            seg = cv2.morphologyEx(seg, cv2.MORPH_OPEN,
                                   np.ones((5, 5), np.uint8))
            # Fill interior holes: where plate and bg plate happen
            # to match inside the arm, the segment had a notch and
            # the shifted arm showed a bite at 2.8s (measured v5).
            contours, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(seg, contours, -1, 255, cv2.FILLED)
            seg[self.mask == 0] = 0
            # Keep only the largest component (the object segment);
            # small AI artifacts elsewhere in the plate would
            # otherwise shift around with it (measured white blob).
            n, lab, stats_cc, _ = cv2.connectedComponentsWithStats(
                (seg > 0).astype(np.uint8), 8)
            if n > 2:
                biggest = 1 + int(np.argmax(stats_cc[1:, cv2.CC_STAT_AREA]))
                seg[lab != biggest] = 0
        else:
            bg, seg = plate, np.zeros(self.mask.shape, np.uint8)
            self._bg_template = ref_crop
            self._bg_template_s = ref_s
        self._bg_plate = bg
        self._fill_cache = {}
        self._seg_rgb = plate
        self._seg_alpha = cv2.GaussianBlur(seg, (0, 0), 1.2).astype(
            np.float32) / 255.0
        self._seg_area = int((seg > 0).sum())
        area, cx, cy, ref_obj_mask = self._object_stats(ref_s)
        self._ref_obj = (area, cx, cy)
        self._ref_obj_mask_s = cv2.dilate(
            ref_obj_mask.astype(np.uint8),
            np.ones((7, 7), np.uint8)) > 0
        self._ref_strips = self._strip_centres(ref_crop)
        self._ref_crop_s = ref_s
        self._last_plate_frame = self.frame_no
        # Keep the session loaded (1GB host): unloading here forced
        # a full LaMa session reload on every recompute/fallback,
        # and killed a parallel job's session too. 512MB hosts set
        # AI_KEEP_LOADED=0 to unload for the streaming pass.
        if not AI_KEEP_LOADED:
            _unload_ai_session()

    def _plate_stale(self, crop_s, obj, strips):
        """Decide whether the plates no longer match this frame:
        background changed (static ring pixels differ from the
        reference), or the object changed shape/entered so the
        extracted segment no longer represents it."""
        if self._scene_cut:
            return True
        d = np.abs(crop_s - self._ref_crop_s).max(axis=2)
        if self._static_ring_s.sum() >= 100:
            ring_d = d[self._static_ring_s]
            if float(np.median(ring_d)) > 12 or \
                    float((ring_d > 25).mean()) > 0.35:
                return True  # camera move / scene cut / lighting
        else:
            # No truly static ring (grain + sweeping object):
            # compare ring pixels outside both object positions.
            keep = self._ring_s & ~obj[3] & ~self._ref_obj_mask_s
            if keep.sum() >= 100:
                ring_d = d[keep]
                if float(np.median(ring_d)) > 12 or \
                        float((ring_d > 25).mean()) > 0.35:
                    return True
        # NOTE (v5, measured false trigger): object-shape checks
        # used to stale the plates here — strip "width" is the span
        # of hit columns across the whole crop, so a large hand in
        # a wide crop read 393px vs the reference 243px at frame 0
        # (ring diff exactly 0: background had NOT changed), the
        # recompute then extracted no segment (median overwritten
        # with the current frame), frame 1 "object arrived" staled
        # again, and plate reuse fell to legacy for the whole job:
        # 22 AI runs instead of 2, ~30min projected live with LaMa.
        # Object shape/arrival is handled without new plates: the
        # segment shifts to the tracked position and any object in
        # FRONT of the logo keeps original pixels. Only a real
        # background change (static-ring diff / scene cut above)
        # recomputes plates.
        return False

    def _clean_reuse(self, crop):
        crop_s = crop[::2, ::2].astype(np.int16)
        obj = self._object_stats(crop_s)
        strips = self._strip_centres(crop)
        if self._plate_stale(crop_s, obj, strips):
            gap = self.frame_no - self._last_plate_frame
            # Frequent plate recomputes (scene cuts every few
            # seconds on a long video) cost 2 AI runs each and
            # beat the legacy cap — fall back to legacy, whose
            # total AI runs are capped, instead of recomputing
            # plates all video long.
            self._short_recomputes = self._short_recomputes + 1 \
                if gap <= 180 else 0
            if self._short_recomputes >= 2 or self.recomputes >= 8:
                # Background/object keeps changing: plate reuse is
                # the wrong tool. Legacy AI keyframes from here.
                self.mode = "legacy"
                self.prev_clean = None
                return self._clean_legacy(crop)
            self.recomputes += 1
            # New reference: this frame. Compute plates BEFORE
            # updating the median template: overwriting it with the
            # current frame first made object extraction see zero
            # difference, so no segment was ever extracted on a
            # recompute (measured, v5 diagnosis).
            self._compute_plates(crop)
            self._median = crop.copy()
            self._median_s = crop_s.copy()
            obj = self._object_stats(crop_s)
            strips = self._strip_centres(crop)
        area, cx, cy, _ = obj
        ref_area, ref_cx, ref_cy = self._ref_obj
        # Segment shift: prefer mask-edge strip centres (exact
        # boundary alignment); fall back to ring centroid.
        dx = dy = None
        for edge in ("top", "bottom"):
            if edge in strips and edge in self._ref_strips:
                v = strips[edge][0] - self._ref_strips[edge][0]
                dx = v if dx is None else (dx + v) / 2
        for edge in ("left", "right"):
            if edge in strips and edge in self._ref_strips:
                v = strips[edge][0] - self._ref_strips[edge][0]
                dy = v if dy is None else (dy + v) / 2
        # Object crossing top/bottom moves horizontally (dy=0) and
        # vice versa; centroid shift only when no edge is crossed.
        if dx is None and dy is None:
            dx = (cx - ref_cx) * 2 if area > 0 and ref_area > 0 else 0.0
            dy = (cy - ref_cy) * 2 if area > 0 and ref_area > 0 else 0.0
        elif dx is None:
            dx = 0.0
        elif dy is None:
            dy = 0.0
        dx = float(np.clip(dx, -self.cw, self.cw))
        dy = float(np.clip(dy, -self.ch, self.ch))
        # v6 speed: all per-frame float work only inside the changed
        # sub-rectangle (mask bbox + feather), not the whole context
        # crop; segment shift quantized to whole px and the shifted
        # fill cached (object moves slowly, most frames repeat).
        sx0, sy0, sx1, sy1 = self.sx0, self.sy0, self.sx1, self.sy1
        key = (int(round(dx)), int(round(dy)),
               bool(strips or area > 0))
        fill = self._fill_cache.get(key)
        if fill is None:
            fill = self._bg_plate[sy0:sy1, sx0:sx1].astype(np.float32)
            if self._seg_area and key[2]:
                shift = np.float32([[1, 0, key[0] - sx0],
                                    [0, 1, key[1] - sy0]])
                seg_rgb = cv2.warpAffine(
                    self._seg_rgb, shift, (sx1 - sx0, sy1 - sy0),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT)
                seg_a = cv2.warpAffine(
                    self._seg_alpha, shift, (sx1 - sx0, sy1 - sy0),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT)
                a3 = seg_a[:, :, None]
                fill = seg_rgb.astype(np.float32) * a3 + fill * (1 - a3)
            if len(self._fill_cache) > 64:
                self._fill_cache.clear()
            self._fill_cache[key] = fill
        else:
            fill = fill.copy()
        crop_sub = crop[sy0:sy1, sx0:sx1]
        # Object in FRONT of the logo: pixels inside the mask that
        # no longer look like the logo template are original object
        # pixels and must stay untouched (never blurred/filled).
        d = np.abs(crop_sub.astype(np.int16)
                   - self._median[sy0:sy1, sx0:sx1].astype(np.int16)
                   ).max(axis=2)
        # Gate by the dynamic map + opening: the median template
        # is built from downscaled samples, so sharp static logo
        # text edges diff >28 against the blurred median and were
        # restored as a readable logo ghost (measured v5). A real
        # front object is dynamic across samples and a solid blob;
        # logo text is static and thin outlines.
        front = ((d > 28) & (self.mask[sy0:sy1, sx0:sx1] > 0)
                 & self._dyn_dil5[sy0:sy1, sx0:sx1]
                 ).astype(np.uint8) * 255
        front = cv2.morphologyEx(front, cv2.MORPH_OPEN,
                                 np.ones((5, 5), np.uint8))
        if front.any():
            fa = cv2.GaussianBlur(front, (0, 0), 1.0).astype(
                np.float32) / 255.0
            fa3 = fa[:, :, None]
            fill = crop_sub.astype(np.float32) * fa3 + fill * (1 - fa3)
        out = crop.copy()
        alpha = self.alpha3[sy0:sy1, sx0:sx1]
        out[sy0:sy1, sx0:sx1] = (
            fill * alpha + crop_sub.astype(np.float32) * (1 - alpha)
        ).astype(np.uint8)
        return out

    # ------------------------------------------------ legacy path
    def _clean_legacy(self, crop):
        # Work only on the changed sub-rectangle + 48px context:
        # flow/warp/gate on the whole context crop was the legacy
        # path's main non-AI cost on long videos.
        if not hasattr(self, "_lx0"):
            self._lx0 = max(0, self.sx0 - 48)
            self._ly0 = max(0, self.sy0 - 48)
            self._lx1 = min(self.cw, self.sx1 + 48)
            self._ly1 = min(self.ch, self.sy1 + 48)
            self._lmask = self.mask[self._ly0:self._ly1,
                                    self._lx0:self._lx1]
        lx0, ly0, lx1, ly1 = self._lx0, self._ly0, self._lx1, self._ly1
        sub = crop[ly0:ly1, lx0:lx1]
        gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        # Scene cut: never warp the previous scene's fill into the
        # new scene (that was a visible smudge for up to 4 frames).
        scene_cut = self._scene_cut
        if self.prev_gray is not None and not scene_cut:
            d = np.abs(gray.astype(np.int16)
                       - self.prev_gray.astype(np.int16))
            scene_cut = (float(d.mean()) > 34 and
                         float((d > 40).mean()) > 0.55)
        if scene_cut:
            self.prev_clean = None
            self.prev_gray = None
        scheduled = self.frame_no % self.keyframe_every == 0
        warped = None
        if self.prev_clean is not None and not scheduled:
            try:
                # Flow at half res, scaled up; warp only guides
                # the fill, ring gate catches smear.
                pg = cv2.resize(self.prev_gray, None, fx=0.5, fy=0.5,
                                interpolation=cv2.INTER_AREA)
                cg = cv2.resize(gray, None, fx=0.5, fy=0.5,
                                interpolation=cv2.INTER_AREA)
                flow = cv2.calcOpticalFlowFarneback(
                    pg, cg, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                flow = cv2.resize(flow, (gray.shape[1], gray.shape[0]),
                                  interpolation=cv2.INTER_LINEAR) * 2.0
                if self._grid is None:
                    hh, ww = gray.shape
                    self._grid = np.meshgrid(
                        np.arange(ww, dtype=np.float32),
                        np.arange(hh, dtype=np.float32))
                gx, gy = self._grid
                warped = cv2.remap(self.prev_clean, gx - flow[:, :, 0],
                                   gy - flow[:, :, 1], cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
                del flow
            except cv2.error:
                warped = None
        keyframe = scheduled or warped is None
        if warped is not None and not keyframe:
            # Warp quality gate: warped fill must still match the
            # current context ring or it will smear inside mask.
            ring = self._lmask == 0
            if ring.sum() > 200:
                rd = np.abs(warped[::2, ::2].astype(np.int16)
                            - sub[::2, ::2].astype(np.int16)).max(axis=2)
                if float(np.median(rd[ring[::2, ::2]])) > 16:
                    keyframe = True
        if keyframe:
            filled = inpaint_crop(crop, self.mask, self.engine)
            self.ai_runs += 1
            filled_sub = filled[ly0:ly1, lx0:lx1]
        else:
            filled_sub = warped
            keep = self._lmask == 0
            filled_sub[keep] = sub[keep]
        self.prev_clean = filled_sub.copy()
        self.prev_gray = gray
        out = crop.copy()
        sx0, sy0, sx1, sy1 = self.sx0, self.sy0, self.sx1, self.sy1
        alpha = self.alpha3[sy0:sy1, sx0:sx1]
        fsub = filled_sub[sy0 - ly0:sy1 - ly0, sx0 - lx0:sx1 - lx0]
        out[sy0:sy1, sx0:sx1] = (
            fsub.astype(np.float32) * alpha
            + crop[sy0:sy1, sx0:sx1].astype(np.float32) * (1 - alpha)
        ).astype(np.uint8)
        return out

    def clean_crop(self, frame):
        """Return the blended crop only (no full-frame copy)."""
        # Full-frame scene-cut detection (crop-only diff misses cuts
        # where the bottom of frame looks similar). Measured: cuts
        # mean-diff 39-98, normal motion <=13.
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                           (120, max(1, int(120 * frame.shape[0]
                                            / frame.shape[1]))))
        self._scene_cut = False
        if self._prev_frame_small is not None and \
                self._prev_frame_small.shape == small.shape:
            d = np.abs(small.astype(np.int16)
                       - self._prev_frame_small.astype(np.int16))
            self._scene_cut = float(d.mean()) > 20
        self._prev_frame_small = small
        crop = frame[self.cy0:self.cy1, self.cx0:self.cx1]
        if self.mode == "reuse":
            out = self._clean_reuse(crop)
        else:
            out = self._clean_legacy(crop)
        self.frame_no += 1
        return out

    def clean(self, frame):
        blended = self.clean_crop(frame)
        out = frame.copy()  # original pixels everywhere...
        out[self.cy0:self.cy1, self.cx0:self.cx1] = blended
        return out


def clean_image(img, box):
    H, W = img.shape[:2]
    return BoxCleaner(W, H, box).clean(img)


# --------------------------------------------------------------- detection
def detect_box(frames):
    """Heuristic corner-watermark detection (v1, honest limits):
    a logo sits still while the scene moves, so edges that are present in
    almost every frame inside a corner region are probably the logo.
    Works for corner logos on moving video. A logo over a static scene,
    a moving/animated logo, or a centre logo will be missed or rough —
    that is why the manual drag-box is the primary path in the UI.
    Returns (x, y, w, h fractions, confidence 0-1) or (None, 0).
    """
    if not frames:
        return None, 0.0
    H, W = frames[0].shape[:2]
    edge_sum = np.zeros((H, W), np.float32)
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        edge_sum += (cv2.Canny(g, 60, 160) > 0).astype(np.float32)
    persistent = edge_sum / len(frames)
    strong = (persistent > 0.7).astype(np.uint8)
    # Drop scene structure: long thin lines (horizon, walls, letterbox)
    # are not logos. Keep compact persistent edge clusters (text/logo).
    n, lab, stats, _ = cv2.connectedComponentsWithStats(strong, 8)
    clean = np.zeros_like(strong)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 20:
            continue
        if (w > 0.35 * W and h < 24) or (h > 0.35 * H and w < 24):
            continue
        clean[lab == i] = 1
    # Merge letters/shapes of one logo into a single cluster.
    merged = cv2.morphologyEx(clean, cv2.MORPH_CLOSE,
                              np.ones((21, 61), np.uint8))
    n, _, stats, cents = cv2.connectedComponentsWithStats(merged, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        cx, cy = cents[i]
        in_corner = (cx < 0.5 * W or cx > 0.5 * W) and \
                    (cy < 0.4 * H or cy > 0.6 * H)
        if not in_corner or w < 24 or h < 14:
            continue
        if w > 0.55 * W or h > 0.3 * H or area < 0.001 * W * H:
            continue
        score = area * float(persistent[y:y + h, x:x + w].mean())
        if best is None or score > best[0]:
            pad_x, pad_y = int(w * 0.1) + 6, int(h * 0.12) + 6
            best = (score, max(0, x - pad_x), max(0, y - pad_y),
                    min(W, x + w + pad_x), min(H, y + h + pad_y))
    if best is None:
        return None, 0.0
    _, x0, y0, x1, y1 = best
    conf = min(0.95, 0.45 + best[0] / (0.02 * W * H))
    return (x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H), round(float(conf), 2)


def sample_frames(path, count=12):
    cap = cv2.VideoCapture(path)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        frames = []
        if total > 0:
            for i in range(count):
                cap.set(cv2.CAP_PROP_POS_FRAMES,
                        int(total * (i + 0.5) / count))
                ok, f = cap.read()
                if ok:
                    frames.append(f)
        return frames
    finally:
        cap.release()


def _decoder(path):
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-threads", "1", "-i", path,
         "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE)


def _read_frame(dec, frame_bytes):
    raw = b""
    while len(raw) < frame_bytes:
        chunk = dec.stdout.read(frame_bytes - len(raw))
        if not chunk:
            break
        raw += chunk
    return raw if len(raw) == frame_bytes else None


def _malloc_trim():
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _encode_args(info, out):
    cmd = ["-c:v", "libx264", "-crf", CRF, "-preset", PRESET,
           # low-RAM encoder settings (measured 145MB -> 95MB;
           # CRF unchanged, file a bit larger)
           "-x264-params",
           "threads=2:rc-lookahead=0:sync-lookahead=0:ref=1:"
           "bframes=0:aq-mode=0",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if info["duration"] > 0:
        cmd += ["-t", f"{info['duration']:.3f}"]
    cmd.append(out)
    return cmd


def _pass_b_overlay(path, out, info, tmp_path, sub_w, sub_h,
                    ox, oy, frames, progress_cb):
    """Encode pass via ffmpeg overlay: original video + the stored
    cleaned sub-rectangles as a raw stream, composited inside
    ffmpeg. No python per-frame full-frame copy/pipe (that was a
    second full decode in python). Audio copied. Returns encoded
    frame count, or None on failure (caller falls back)."""
    fps = info["fps"]
    cmd = ["ffmpeg", "-v", "error", "-y", "-progress", "pipe:1",
           "-i", path,
           "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{sub_w}x{sub_h}", "-r", f"{fps:.6f}", "-i", tmp_path,
           "-filter_complex",
           f"[0:v][1:v]overlay={ox}:{oy}:eof_action=endall[v]",
           "-map", "[v]"]
    if info["has_audio"]:
        cmd += ["-map", "0:a:0", "-c:a", "copy"]
    cmd += _encode_args(info, out)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    watchdog = _kill_timer(proc, 900)
    written = 0
    tail = []
    try:
        for line in proc.stdout:
            tail.append(line)
            if len(tail) > 20:
                tail.pop(0)
            if line.startswith("frame="):
                try:
                    written = int(line.split("=", 1)[1])
                except ValueError:
                    pass
                if progress_cb and frames:
                    progress_cb(min(99, 55 + int(written * 44 / frames)))
        rc = _wait_kill(proc, 60)
    except Exception:
        _wait_kill(proc, 0)
        return None
    finally:
        watchdog.cancel()
    if rc != 0 or written < frames * 0.9:
        return None
    return written


def _pass_b_python(path, out, info, tmp_path, crop_box, sub,
                   frames, progress_cb):
    """Fallback encode pass: ffmpeg decode -> python composite ->
    ffmpeg encode. Slower, kept only if the overlay pass fails."""
    W, H, fps = info["w"], info["h"], info["fps"]
    sx0, sy0, sx1, sy1 = sub
    sub_bytes = (sx1 - sx0) * (sy1 - sy0) * 3
    frame_bytes = W * H * 3
    enc_cmd = ["ffmpeg", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-",
               "-i", path, "-map", "0:v:0"]
    if info["has_audio"]:
        enc_cmd += ["-map", "1:a:0", "-c:a", "copy"]
    enc_cmd += _encode_args(info, out)
    dec = _decoder(path)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE,
                           stderr=subprocess.PIPE)
    # Drain encoder stderr concurrently: an unread PIPE fills at
    # ~64KB, then ffmpeg blocks writing errors while we block
    # writing frames to its stdin — a permanent deadlock that
    # held the job slot forever.
    enc_tail = []
    def _drain():
        try:
            for line in enc.stderr:
                enc_tail.append(line)
                if len(enc_tail) > 20:
                    enc_tail.pop(0)
        except Exception:
            pass
    drainer = threading.Thread(target=_drain, daemon=True)
    drainer.start()
    written = 0
    try:
        with open(tmp_path, "rb") as fh:
            while True:
                raw = _read_frame(dec, frame_bytes)
                chunk = fh.read(sub_bytes)
                if raw is None or len(chunk) < sub_bytes:
                    break
                frame = np.frombuffer(raw, np.uint8).reshape(
                    H, W, 3).copy()
                frame[crop_box[1] + sy0:crop_box[1] + sy1,
                      crop_box[0] + sx0:crop_box[0] + sx1] = \
                    np.frombuffer(chunk, np.uint8).reshape(
                        sy1 - sy0, sx1 - sx0, 3)
                try:
                    enc.stdin.write(frame.tobytes())
                except BrokenPipeError:
                    break  # encoder died; error raised below
                written += 1
                if progress_cb and frames and written % 10 == 0:
                    progress_cb(min(99, 55 + int(written * 44 / frames)))
    finally:
        dec.stdout.close()
        _wait_kill(dec, 60)
        try:
            enc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
    rc = _wait_kill(enc, 900)
    drainer.join(timeout=5)
    if rc != 0 or written < frames * 0.9:
        enc_err = b"".join(enc_tail).decode(errors="replace")
        raise ValueError("Video ban nahi saki. " + enc_err[-300:])
    return written


def process_video(path, out, info, box, progress_cb=None, stats=None, checkpoint_dir=None):
    """Clean the box from every frame. Quality lock lives here: original
    pixels outside the box, same resolution/fps/duration, audio copied.
    Returns frame count. Raises ValueError with a Roman Urdu message.

    Two passes, for the 512MB free-host limit: pass A decodes and
    cleans, storing only the changed sub-rectangle of each frame in
    a temp file; pass B composites + encodes with the AI idle.
    Running decoder + AI + encoder at once peaked ~814MB RSS and
    OOM-killed the blitz.cloud container; sequential passes keep
    each phase comfortably under the limit. With plate reuse pass A
    is mostly decode + cheap numpy; the AI runs once or twice."""
    if info["duration"] > 120:
        return process_video_chunked(path, out, info, box,
                                     progress_cb, stats,
                                     checkpoint_dir)
    W, H, fps = info["w"], info["h"], info["fps"]
    total = max(1, int(info["duration"] * fps)) if info["duration"] else 0
    frame_bytes = W * H * 3
    box = _expand_box(box, W, H)
    crop_box = _crop_box_for(box, W, H)
    if progress_cb:
        progress_cb(3)
    try:
        analysis = analyze_samples(path, crop_box, box)
    except Exception:
        analysis = None
    mask = analysis["mask"] if analysis else None
    # Hybrid engine: plate reuse needs ~2 AI runs; legacy needs a
    # keyframe every AI_KEYFRAME_EVERY frames. LaMa only for a
    # small box with few runs, else MI-GAN (see choose_engine).
    reuse = bool(REUSE_FILL and analysis is not None
                 and not analysis["moving_bg"])
    # Cap legacy runs even when starting in reuse: a mid-job
    # fallback to legacy must not inherit every-8-frames AI.
    keyframe_every = AI_KEYFRAME_EVERY
    if total > AI_KEYFRAME_EVERY * AI_MAX_RUNS:
        keyframe_every = min(240, -(-total // AI_MAX_RUNS))
    est_ai_runs = 2 if reuse else max(
        1, -(-max(total, 1) // keyframe_every))
    engine = choose_engine(box, W, H, est_ai_runs)
    cleaner = BoxCleaner(W, H, box, mask_override=mask,
                         analysis=analysis, crop_box=crop_box,
                         pre_expanded=True, engine=engine,
                         keyframe_every=keyframe_every)
    if progress_cb:
        progress_cb(8)
    sx0, sy0, sx1, sy1 = cleaner.sx0, cleaner.sy0, cleaner.sx1, cleaner.sy1
    tmp_fd, tmp_path = tempfile.mkstemp(prefix="slr-crops-",
                                         dir=os.path.dirname(
                                             os.path.abspath(out)))
    frames = 0
    try:
        # ---- pass A: decode + clean, store changed sub-rectangles.
        # Decode in-process with OpenCV: an ffmpeg decoder child added
        # ~80-120MB PSS on top of the AI peak and OOM-killed the
        # 512MB container. Fall back to ffmpeg if OpenCV cannot read
        # the file at the probed size.
        cap = cv2.VideoCapture(path)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        use_cv = cap.isOpened() and \
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == W and \
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == H
        if use_cv:
            try:
                with os.fdopen(tmp_fd, "wb") as fh:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        blended = cleaner.clean_crop(frame)
                        fh.write(blended[sy0:sy1, sx0:sx1].tobytes())
                        frames += 1
                        if progress_cb and total and frames % 5 == 0:
                            progress_cb(min(
                                55, 8 + int(frames * 47 / total)))
            finally:
                cap.release()
        else:
            cap.release()
            dec = _decoder(path)
            try:
                with os.fdopen(tmp_fd, "wb") as fh:
                    while True:
                        raw = _read_frame(dec, frame_bytes)
                        if raw is None:
                            break
                        frame = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
                        blended = cleaner.clean_crop(frame)
                        fh.write(blended[sy0:sy1, sx0:sx1].tobytes())
                        frames += 1
                        if progress_cb and total and frames % 5 == 0:
                            progress_cb(min(
                                55, 8 + int(frames * 47 / total)))
            finally:
                dec.stdout.close()
                _wait_kill(dec, 60)
        # Quality lock guard: never hand back a truncated video.
        if frames == 0 or (total and frames < total * 0.9):
            raise ValueError(
                "Server kamzor hai, video poori saaf nahi ho saki "
                f"({frames}/{total} frame). Chhoti video try karo.")
        if stats is not None:
            stats.update({"mode": cleaner.mode,
                          "ai_runs": cleaner.ai_runs,
                          "recomputes": cleaner.recomputes,
                          "frames": frames,
                          "engine": engine,
                          "est_ai_runs": est_ai_runs,
                          "keyframe_every": keyframe_every,
                          "box_frac": round(
                              (box[2] - box[0]) * (box[3] - box[1])
                              / max(1, W * H), 4)})
        del cleaner, mask, analysis
        if not AI_KEEP_LOADED:
            _unload_ai_session()
        # ---- pass B: composite + encode (AI idle)
        written = _pass_b_overlay(
            path, out, info, tmp_path, sx1 - sx0, sy1 - sy0,
            crop_box[0] + sx0, crop_box[1] + sy0, frames, progress_cb)
        if written is None:
            written = _pass_b_python(
                path, out, info, tmp_path, crop_box,
                (sx0, sy0, sx1, sy1), frames, progress_cb)
            if stats is not None:
                stats["pass_b"] = "python-fallback"
        elif stats is not None:
            stats["pass_b"] = "ffmpeg-overlay"
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    if progress_cb:
        progress_cb(100)
    return frames


CHUNK_S = _env_float("CHUNK_S", 60.0, lo=10.0, hi=600.0)  # 0 used to divide-by-zero


def _decoder_range(path, start_s, dur_s):
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-threads", "1",
         "-ss", f"{start_s:.3f}", "-i", path, "-t", f"{dur_s:.3f}",
         "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE)


def process_video_chunked(path, out, info, box, progress_cb=None,
                          stats=None, checkpoint_dir=None):
    """Long videos (incl. hour-long): 60s chunks, each chunk cleaned
    + encoded to a segment file and checkpointed on disk, then
    segments are concat-copied (no re-encode) and original audio
    muxed back. No duration cutoff. If the server restarts, finished
    segments are skipped (resume). Raw crops never exceed one chunk,
    so disk stays bounded however long the video is."""
    W, H, fps = info["w"], info["h"], info["fps"]
    duration = info["duration"]
    total = max(1, int(duration * fps))
    box = _expand_box(box, W, H)
    crop_box = _crop_box_for(box, W, H)
    # No checkpoint dir (sync route): work inside the output's own
    # tmp dir so the caller's cleanup removes segments too. A bare
    # mkdtemp here leaked every segment file forever.
    work = checkpoint_dir or os.path.join(
        os.path.dirname(os.path.abspath(out)), "chunks-tmp")
    os.makedirs(work, exist_ok=True)
    try:
        analysis = analyze_samples(path, crop_box, box)
    except Exception:
        analysis = None
    mask = analysis["mask"] if analysis else None
    reuse = bool(REUSE_FILL and analysis is not None
                 and not analysis["moving_bg"])
    n_chunks = max(1, int(-(-duration // CHUNK_S)))
    seg_files, frames_done, ai_runs = [], 0, 0
    for ci in range(n_chunks):
        start = ci * CHUNK_S
        dur = min(CHUNK_S, duration - start)
        seg = os.path.join(work, f"seg{ci:04d}.mp4")
        meta_p = os.path.join(work, f"seg{ci:04d}.json")
        if os.path.exists(seg) and os.path.exists(meta_p):
            try:
                with open(meta_p) as fh:
                    frames_done += json.load(fh)["frames"]
                seg_files.append(seg)
                if progress_cb:
                    progress_cb(min(95, int(frames_done * 95 / total)))
                continue
            except Exception:
                pass
        chunk_frames = max(1, int(dur * fps))
        keyframe_every = AI_KEYFRAME_EVERY
        if chunk_frames > AI_KEYFRAME_EVERY * AI_MAX_RUNS:
            keyframe_every = min(240, -(-chunk_frames // AI_MAX_RUNS))
        engine = choose_engine(
            box, W, H, 2 if reuse else max(1, chunk_frames // keyframe_every))
        cleaner = BoxCleaner(W, H, box, mask_override=mask,
                             analysis=analysis, crop_box=crop_box,
                             pre_expanded=True, engine=engine,
                             keyframe_every=keyframe_every)
        sx0, sy0, sx1, sy1 = cleaner.sx0, cleaner.sy0, cleaner.sx1, cleaner.sy1
        crops = os.path.join(work, f"crops{ci:04d}.raw")
        frames = 0
        dec = _decoder_range(path, start, dur + 1.0 / fps)
        try:
            with open(crops, "wb") as fh:
                while frames < chunk_frames + 2:
                    raw = _read_frame(dec, W * H * 3)
                    if raw is None:
                        break
                    frame = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
                    blended = cleaner.clean_crop(frame)
                    fh.write(blended[sy0:sy1, sx0:sx1].tobytes())
                    frames += 1
                    if progress_cb and frames % 10 == 0:
                        # clean = first 80% of chunk, encode = rest,
                        # so progress never stalls through encode
                        progress_cb(min(95, int(
                            (frames_done + frames * 0.8) * 95 / total)))
        finally:
            dec.stdout.close()
            _wait_kill(dec, 60)
        ai_runs += cleaner.ai_runs
        del cleaner
        if frames == 0:
            try:
                os.remove(crops)
            except OSError:
                pass
            raise ValueError("Video ka hissa parha nahi ja saka.")
        # Encode this segment: original segment + cleaned sub-rect.
        tmp_seg = seg + ".part.mp4"
        cmd = ["ffmpeg", "-v", "error", "-y",
               "-ss", f"{start:.3f}", "-i", path,
               "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{sx1-sx0}x{sy1-sy0}", "-r", f"{fps:.6f}",
               "-i", crops,
               "-filter_complex",
               f"[0:v][1:v]overlay={crop_box[0]+sx0}:{crop_box[1]+sy0}"
               ":eof_action=endall[v]",
               "-map", "[v]", "-frames:v", str(frames), "-an",
               "-c:v", "libx264", "-crf", CRF, "-preset", PRESET,
               "-x264-params",
               "threads=2:rc-lookahead=0:sync-lookahead=0:ref=1:"
               "bframes=0:aq-mode=0",
               "-pix_fmt", "yuv420p", "-r", f"{fps:.6f}", tmp_seg]
        cmd[1:1] = ["-progress", "pipe:2"]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, text=True)
        watchdog = _kill_timer(proc, 3600)
        err_tail = []
        for line in proc.stderr:
            err_tail.append(line)
            if len(err_tail) > 20:
                err_tail.pop(0)
            if progress_cb and line.startswith("frame="):
                try:
                    enc = int(line.split("=", 1)[1])
                    progress_cb(min(95, int(
                        (frames_done + frames * (0.8 + 0.2 * min(
                            1.0, enc / max(1, frames)))) * 95 / total)))
                except ValueError:
                    pass
        rc = _wait_kill(proc, 60)
        watchdog.cancel()
        try:
            os.remove(crops)
        except OSError:
            pass
        if rc != 0 or not os.path.exists(tmp_seg):
            try:
                os.remove(tmp_seg)
            except OSError:
                pass
            raise ValueError("Video ban nahi saki. "
                             + "".join(err_tail[-20:])[-300:])
        os.replace(tmp_seg, seg)
        with open(meta_p, "w") as fh:
            json.dump({"frames": frames}, fh)
        frames_done += frames
        seg_files.append(seg)
        if progress_cb:
            progress_cb(min(95, int(frames_done * 95 / total)))
    # Concat segments (stream copy) + original audio.
    list_p = os.path.join(work, "concat.txt")
    with open(list_p, "w") as fh:
        for seg in seg_files:
            fh.write(f"file '{os.path.abspath(seg)}'\n")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
           "-i", list_p]
    if info["has_audio"]:
        cmd += ["-i", path, "-map", "0:v:0", "-map", "1:a:0",
                "-c", "copy", "-shortest"]
    else:
        cmd += ["-map", "0:v:0", "-c", "copy"]
    cmd += ["-movflags", "+faststart", out]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise ValueError("Video jod nahi saki. " + r.stderr[-300:])
    if stats is not None:
        stats.update({"mode": "chunked-reuse" if reuse else "chunked-legacy",
                      "ai_runs": ai_runs, "chunks": n_chunks,
                      "frames": frames_done})
    if progress_cb:
        progress_cb(100)
    return frames_done


def process_photo(path, out, x, y, w, h, auto):
    # Dimension guard BEFORE decoding where possible: a crafted
    # gigapixel image would OOM the whole server in imread.
    try:
        probe(path)
    except ValueError as e:
        if "bohat bara" in str(e):
            raise
    except Exception:
        pass
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Photo parhi nahi ja saki — JPG/PNG bhejo.")
    H, W = img.shape[:2]
    if W * H > MAX_PIXELS:
        raise ValueError(
            "Photo ka size bohat bara hai — chhoti photo bhejo.")
    if auto:
        box, _ = detect_box([img])
        if box is None:
            raise ValueError("AI ko logo nahi mila — khud box bana kar try karo.")
        px = box_pixels(*box, W, H)
    elif None in (x, y, w, h) or w <= 0 or h <= 0:
        raise ValueError("Logo par box banao, phir bhejo.")
    else:
        px = box_pixels(x, y, w, h, W, H)
    if not cv2.imwrite(out, clean_image(img, px)):
        raise ValueError("Photo ban nahi saki.")
    return px


# ------------------------------------------------------------------ routes
@app.get("/health")
def health():
    with _jobs_lock:
        active = sum(1 for v in _jobs.values()
                     if v.get("status") == "running")
        queued = sum(1 for v in _jobs.values()
                     if v.get("status") in ("queued", "uploading"))
    snap = _queue_snapshot()
    return {"ok": True, "service": "s-logo-remover", "engine": ENGINE_USED,
            "crf": CRF, "max_upload_mb": MAX_UPLOAD_MB,
            "active_jobs": active, "queued_jobs": queued,
            "pending_jobs": snap["queued_total"],
            "max_parallel_jobs": MAX_PARALLEL_JOBS,
            "disk_free_mb": _disk_free_mb(JOB_ROOT)}


async def save_upload(file: UploadFile, tmp):
    size = 0
    ext = os.path.splitext(file.filename or "")[1][:8]
    ext = "." + "".join(c for c in ext[1:] if c.isalnum()) if ext else ""
    path = os.path.join(tmp, "input" + ext)
    with open(path, "wb") as fh:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                raise ValueError(f"File bohat bari hai (max {MAX_UPLOAD_MB}MB).")
            # Stop before the disk is completely full: a full disk
            # kills every running job, not just this upload.
            if size % (64 * 1024 * 1024) < 1024 * 1024:
                free = _disk_free_mb(tmp)
                if free is not None and free < 128:
                    raise ValueError(
                        "Server par jagah khatam ho gayi hai — "
                        "thodi dair baad try karo.")
            fh.write(chunk)
    if size == 0:
        raise ValueError("File khaali hai.")
    return path


def resolve_box(path, info, x, y, w, h, auto):
    if auto:
        box, conf = detect_box(sample_frames(path))
        if box is None:
            raise ValueError("AI ko logo nahi mila — khud box bana kar try karo.")
        return box_pixels(*box, info["w"], info["h"]), conf
    if None in (x, y, w, h) or w <= 0 or h <= 0:
        raise ValueError("Logo par box banao, phir bhejo.")
    return box_pixels(x, y, w, h, info["w"], info["h"]), None


class _ServerBusy(Exception):
    pass


def _heavy_sync(fn, *args):
    """Sync-route heavy work: same slot limit as jobs, so a direct
    /remove-video call can never run beside MAX_PARALLEL_JOBS jobs
    and OOM the host. Runs in a threadpool (caller), never on the
    event loop — previously one sync call froze /health, polling
    and the gate for the whole cleaning duration."""
    global _heavy_active
    with _sched_cond:
        # Line mein kaam ho to sync route paar karke slot nahi leta
        # (pehle semaphore barging se queued job peeche reh jata tha).
        if _pending or _running_jobs + _heavy_active >= MAX_PARALLEL_JOBS:
            raise _ServerBusy()
        _heavy_active += 1
    try:
        return fn(*args)
    finally:
        with _sched_cond:
            _heavy_active -= 1
            _sched_cond.notify_all()


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    tmp = tempfile.mkdtemp(prefix="slr-")
    try:
        path = await save_upload(file, tmp)

        def _detect():
            img = cv2.imread(path)
            if img is not None and \
                    not (file.content_type or "").startswith("video"):
                if img.shape[0] * img.shape[1] > MAX_PIXELS:
                    raise ValueError(
                        "Photo ka size bohat bara hai — chhoti photo bhejo.")
                frames = [img]
            else:
                probe(path)  # dimension/fps guard before sampling
                frames = sample_frames(path)
            return detect_box(frames)

        box, conf = await run_in_threadpool(_detect)
        if box is None:
            return {"ok": True, "found": False,
                    "message": "Logo nahi mila — khud box banao."}
        return {"ok": True, "found": True, "confidence": conf,
                "box": {"x": box[0], "y": box[1], "w": box[2], "h": box[3]}}
    except ValueError as e:
        return err(str(e))
    except subprocess.TimeoutExpired:
        return err("Server par time zyada lag gaya — chhoti file try karo.", 500)
    except Exception:
        return err("Kuch masla ho gaya — dobara try karo.", 500)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/remove-photo")
async def remove_photo(file: UploadFile = File(...),
                       x: float = Form(None), y: float = Form(None),
                       w: float = Form(None), h: float = Form(None),
                       auto: int = Form(0)):
    tmp = tempfile.mkdtemp(prefix="slr-")
    keep = False  # FileResponse background deletes tmp on success
    try:
        path = await save_upload(file, tmp)
        out = os.path.join(tmp, "saaf-photo.png")
        await run_in_threadpool(
            _heavy_sync, process_photo, path, out, x, y, w, h, auto)
        keep = True
        return FileResponse(out, media_type="image/png",
                            filename="saaf-photo.png",
                            background=BackgroundTask(
                                shutil.rmtree, tmp, ignore_errors=True))
    except _ServerBusy:
        return err("Server abhi busy hai — thori dair baad try karo.", 503)
    except ValueError as e:
        return err(str(e))
    except subprocess.TimeoutExpired:
        return err("Server par time zyada lag gaya — chhoti photo try karo.", 500)
    except Exception:
        return err("Kuch masla ho gaya — dobara try karo.", 500)
    finally:
        if not keep:
            # Error/disconnect used to leak the uploaded file in
            # /tmp forever; enough errors filled the disk.
            shutil.rmtree(tmp, ignore_errors=True)


@app.post("/remove-video")
async def remove_video(file: UploadFile = File(...),
                       x: float = Form(None), y: float = Form(None),
                       w: float = Form(None), h: float = Form(None),
                       auto: int = Form(0)):
    tmp = tempfile.mkdtemp(prefix="slr-")
    t0 = time.time()
    keep = False
    try:
        path = await save_upload(file, tmp)

        def _work():
            info = probe(path)
            if MAX_DURATION_S and info["duration"] > MAX_DURATION_S:
                raise ValueError(
                    f"Video bohat lambi hai (max {int(MAX_DURATION_S)} second).")
            box, conf = resolve_box(path, info, x, y, w, h, auto)
            out = os.path.join(tmp, "saaf-video.mp4")
            frames = process_video(path, out, info, box)
            return out, frames, box, conf

        out, frames, box, conf = await run_in_threadpool(_heavy_sync, _work)
        headers = {"X-Frames": str(frames),
                   "X-Seconds": f"{time.time() - t0:.1f}",
                   "X-Box": ",".join(str(v) for v in box)}
        if conf is not None:
            headers["X-Detect-Confidence"] = str(conf)
        keep = True
        return FileResponse(out, media_type="video/mp4",
                            filename="saaf-video.mp4", headers=headers,
                            background=BackgroundTask(
                                shutil.rmtree, tmp, ignore_errors=True))
    except _ServerBusy:
        return err("Server abhi busy hai — thori dair baad try karo.", 503)
    except ValueError as e:
        return err(str(e))
    except subprocess.TimeoutExpired:
        return err("Server par time zyada lag gaya — chhoti video try karo.", 500)
    except Exception:
        return err("Kuch masla ho gaya — dobara try karo.", 500)
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------ job system
# Free hosts kill long HTTP requests (often 30-100s) while a 10s video
# can take 1-3 min to clean there. So: POST a job, get an id instantly,
# poll GET /jobs/{id} for progress %, download from /jobs/{id}/file.
# Results auto-delete after JOB_TTL_S (default 30 min).

def _save_job(job_id):
    job = _jobs.get(job_id)
    if not job:
        return
    try:
        data = {k: job.get(k) for k in
                ("status", "progress", "kind", "tmp", "out", "path",
                 "x", "y", "w", "h", "auto", "created_at",
                 "finished_at", "error", "seconds",
                 "est_work", "queued_at")}
        with open(os.path.join(job["tmp"], "job.json"), "w") as fh:
            json.dump(data, fh)
    except Exception:
        pass


def _resume_jobs():
    """After a server restart, reload saved jobs; unfinished ones
    resume (chunked videos skip finished segments). A job whose
    input/output vanished (disk cleanup, partial write) becomes a
    clean error — previously it stayed "running" forever, eating a
    queue slot and polling forever. One corrupt job.json must not
    abort resuming the rest."""
    try:
        os.makedirs(JOB_ROOT, exist_ok=True)
        names = os.listdir(JOB_ROOT)
    except Exception:
        return
    for name in names:
        try:
            meta = os.path.join(JOB_ROOT, name, "job.json")
            if not os.path.exists(meta) or name in _jobs:
                continue
            with open(meta) as fh:
                job = json.load(fh)
            if not isinstance(job, dict):
                continue
            job.setdefault("tmp", os.path.join(JOB_ROOT, name))
            job.setdefault("progress", 0)
            job.setdefault("kind", "video")
            job.setdefault("created_at", time.time())
            job.setdefault("finished_at", 0)
            status = job.get("status")
            if status in ("queued", "running", "uploading"):
                if status != "uploading" and job.get("path") and \
                        os.path.exists(job["path"]) and job.get("out"):
                    job["status"] = "queued"
                    job.setdefault("est_work",
                                   2.0 if job["kind"] != "video"
                                   else EST_UNKNOWN)
                    # Restart se pehle ka intezar ginna hai: queued_at
                    # created_at hi rehta hai, aging se ye aage aayega.
                    job.setdefault("queued_at", job.get("created_at")
                                   or time.time())
                    _jobs[name] = job
                    _submit_job(name, (name, job["kind"], job["path"],
                                       job["out"], job.get("x"),
                                       job.get("y"), job.get("w"),
                                       job.get("h"),
                                       job.get("auto") or 0))
                else:
                    job["status"] = "error"
                    job["error"] = ("Server restart ho gaya tha — "
                                    "dobara try karo.")
                    job["finished_at"] = time.time()
                    _jobs[name] = job
                    _save_job(name)
            elif status == "done" and not (
                    job.get("out") and os.path.exists(job["out"])):
                job["status"] = "error"
                job["error"] = "Saaf file nahi mili — dobara try karo."
                job["finished_at"] = job.get("finished_at") or time.time()
                _jobs[name] = job
                _save_job(name)
            elif status in ("done", "error"):
                _jobs[name] = job
            else:
                job["status"] = "error"
                job["error"] = "Kuch masla ho gaya — dobara try karo."
                job["finished_at"] = time.time()
                _jobs[name] = job
                _save_job(name)
        except Exception:
            continue


def _cleanup_jobs():
    """Drop expired finished jobs and orphan job dirs (crash during
    upload left dirs with no job.json that were never cleaned, so
    the disk filled a little more every crash). rmtree happens
    OUTSIDE the lock: deleting a 2GB dir under _jobs_lock blocked
    every new job admission and status poll."""
    now = time.time()
    dead_dirs = []
    with _jobs_lock:
        dead = [j for j, v in _jobs.items()
                if (v.get("status") in ("done", "error")
                    and now - (v.get("finished_at")
                               or v.get("created_at") or now) > JOB_TTL_S)
                or (v.get("status") == "uploading"
                    and now - (v.get("created_at") or now) > JOB_TTL_S)]
        for j in dead:
            dead_dirs.append(_jobs[j].get("tmp"))
            del _jobs[j]
        known = set(_jobs)
    for d in dead_dirs:
        if d:
            shutil.rmtree(d, ignore_errors=True)
    try:
        for name in os.listdir(JOB_ROOT):
            if name in known:
                continue
            p = os.path.join(JOB_ROOT, name)
            try:
                # 1h grace: never race a just-created dir.
                if os.path.isdir(p) and now - os.path.getmtime(p) > 3600:
                    shutil.rmtree(p, ignore_errors=True)
            except OSError:
                pass
    except OSError:
        pass


def _run_job(job_id, kind, path, out, x, y, w, h, auto):
    job = _jobs.get(job_id)
    if job is None:
        return
    # Slot scheduler deta hai (_worker_loop); seedha call (tests)
    # bhi waisa hi chalta hai. Status yahin running hota hai.
    job["status"] = "running"
    job["progress"] = 1
    t0 = time.time()
    try:
        if kind == "video":
            info = job.get("_info") or probe(path)
            if MAX_DURATION_S and info["duration"] > MAX_DURATION_S:
                raise ValueError(
                    f"Video bohat lambi hai (max {int(MAX_DURATION_S)} second).")
            if auto:
                job["progress"] = 2  # detection phase
            box, conf = resolve_box(path, info, x, y, w, h, auto)
            job["box"] = box
            if conf is not None:
                job["confidence"] = conf
            def _prog(p):
                p = max(int(p), job.get("progress") or 0)  # monotonic
                if p != job.get("progress"):
                    job["progress"] = p
                    _save_job(job_id)
            job["frames"] = process_video(
                path, out, info, box, progress_cb=_prog,
                checkpoint_dir=os.path.join(job["tmp"], "chunks"))
        else:
            job["box"] = process_photo(path, out, x, y, w, h, auto)
            job["progress"] = 100
        job["status"] = "done"
        job["seconds"] = round(time.time() - t0, 1)
    except subprocess.TimeoutExpired:
        job["status"] = "error"
        job["error"] = ("Server par time zyada lag gaya — "
                        "chhoti video try karo.")
    except Exception as e:  # surfaced to the user, never a raw 500 page
        job["status"] = "error"
        job["error"] = str(e) or "Kuch masla ho gaya — dobara try karo."
    finally:
        job["finished_at"] = time.time()
        _save_job(job_id)
        # Terminal state: input + chunk segments are dead weight
        # (a failed 2GB upload used to sit on disk for 24h, and
        # a done long video kept segments + output = 2x disk).
        # Only the result + job.json stay for the TTL.
        try:
            os.remove(path)
        except OSError:
            pass
        shutil.rmtree(os.path.join(job["tmp"], "chunks"),
                      ignore_errors=True)


async def _start_job(kind, file, x, y, w, h, auto):
    _cleanup_jobs()
    if not auto and (None in (x, y, w, h) or w <= 0 or h <= 0):
        return err("Logo par box banao, phir bhejo.")
    free = _disk_free_mb(JOB_ROOT) if os.path.isdir(JOB_ROOT) else None
    if free is not None and free < DISK_MIN_FREE_MB:
        return err("Server par jagah khatam ho gayi hai — "
                   "thodi dair baad try karo.", 503)
    # Reserve the queue slot BEFORE the upload: counting first and
    # registering after a multi-GB upload let unlimited concurrent
    # uploads all pass the busy check and fill the disk.
    job_id = uuid.uuid4().hex[:16]
    tmp = os.path.join(JOB_ROOT, job_id)
    out = os.path.join(tmp, "saaf-video.mp4" if kind == "video"
                       else "saaf-photo.png")
    with _jobs_lock:
        active = sum(1 for v in _jobs.values()
                     if v.get("status") in ("queued", "running",
                                            "uploading"))
        if active >= MAX_QUEUED_JOBS:
            return err("Server abhi busy hai — thori dair baad try karo.", 503)
        _jobs[job_id] = {"status": "uploading", "progress": 0,
                         "kind": kind, "tmp": tmp, "out": out,
                         "path": None, "x": x, "y": y, "w": w, "h": h,
                         "auto": auto, "created_at": time.time(),
                         "finished_at": 0}
    try:
        os.makedirs(tmp, exist_ok=True)
        path = await save_upload(file, tmp)
    except ValueError as e:
        with _jobs_lock:
            _jobs.pop(job_id, None)
        shutil.rmtree(tmp, ignore_errors=True)
        return err(str(e))
    except BaseException:
        # Client disconnect / cancellation mid-upload: free the
        # reserved slot and the partial file, then propagate.
        with _jobs_lock:
            _jobs.pop(job_id, None)
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    job = _jobs.get(job_id)
    if job is None:  # cleaned up while uploading (stale-upload TTL)
        shutil.rmtree(tmp, ignore_errors=True)
        return err("Server abhi busy hai — thori dair baad try karo.", 503)
    job["path"] = path
    job["status"] = "queued"
    job["queued_at"] = time.time()
    # Order ke liye kaam ka andaza: video probe (ffprobe, halka) yahin
    # kar lo, _run_job wahi info dobara istemal karta hai (doosra probe
    # nahi). Probe fail ho to job line ke aakhir mein jata hai aur asal
    # error _run_job mein waisa hi milta hai jaisa pehle milta tha.
    if kind == "video":
        try:
            info = await run_in_threadpool(probe, path)
            job["_info"] = info
            job["est_work"] = _est_work(kind, info, path)
        except Exception:
            job["est_work"] = EST_UNKNOWN
    else:
        job["est_work"] = _est_work(kind, None, path)
    _save_job(job_id)
    snap = _submit_job(job_id, (job_id, kind, path, out, x, y, w, h, auto))
    return {"ok": True, "job_id": job_id, "status": "queued",
            "queue_position": snap["queue_position"],
            "queue_ahead": snap["queue_ahead"],
            "queued_total": snap["queued_total"],
            "running_jobs": snap["running_jobs"]}


@app.post("/jobs/remove-video")
async def job_remove_video(file: UploadFile = File(...),
                           x: float = Form(None), y: float = Form(None),
                           w: float = Form(None), h: float = Form(None),
                           auto: int = Form(0)):
    return await _start_job("video", file, x, y, w, h, auto)


@app.post("/jobs/remove-photo")
async def job_remove_photo(file: UploadFile = File(...),
                           x: float = Form(None), y: float = Form(None),
                           w: float = Form(None), h: float = Form(None),
                           auto: int = Form(0)):
    return await _start_job("photo", file, x, y, w, h, auto)


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    _cleanup_jobs()
    job = _jobs.get(job_id)
    if not job:
        return err("Ye kaam nahi mila — shayad time khatam ho gaya, "
                   "dobara try karo.", 404)
    # .get everywhere: a resumed/legacy job dict missing a key used
    # to 500 every poll, so the frontend retried forever.
    out = {"ok": True, "job_id": job_id,
           "status": job.get("status", "error"),
           "progress": job.get("progress") or 0,
           "kind": job.get("kind", "video"),
           "elapsed_s": int(time.time()
                            - (job.get("created_at") or time.time()))}
    snap = _queue_snapshot(job_id)
    out["queue_position"] = (snap["queue_position"]
                             if out["status"] == "queued" else
                             0 if out["status"] == "running" else None)
    out["queue_ahead"] = (snap["queue_ahead"]
                          if out["status"] == "queued" else
                          0 if out["status"] == "running" else None)
    out["queued_total"] = snap["queued_total"]
    out["running_jobs"] = snap["running_jobs"]
    if job.get("status") == "error":
        out["error"] = job.get("error") or "Kuch masla ho gaya — dobara try karo."
    if job.get("status") == "done":
        out["seconds"] = job.get("seconds")
        out["download"] = f"/jobs/{job_id}/file"
    return out


@app.get("/jobs/{job_id}/file")
def job_file(job_id: str):
    _cleanup_jobs()
    job = _jobs.get(job_id)
    if not job or job.get("status") != "done" or not job.get("out") \
            or not os.path.exists(job["out"]):
        return err("Saaf file abhi tayyar nahi — thora intezar karo.", 404)
    name = os.path.basename(job["out"])
    return FileResponse(
        job["out"],
        media_type="video/mp4" if job.get("kind") == "video" else "image/png",
        filename=name)


_resume_jobs()

# Frontend (single-server deployment). API routes above win; this only
# serves public/ for everything else, including "/" -> index.html.
if os.path.isdir(PUBLIC_DIR):
    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True),
              name="public")


# Preload/download the AI model in the background so the first user
# job does not pay the download wait. Failure is fine: OpenCV fallback.
threading.Thread(target=_get_ai_session, daemon=True).start()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
