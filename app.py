#!/usr/bin/env python3
"""
S Logo Remover — backend server.

QUALITY LOCK (cheena's hard rule): the video must NOT be damaged.
Only the pixels inside the user's box are changed. Everything outside
the box is the original pixel data, composited back untouched.
Same resolution, same fps, same duration, original audio stream copied
bit-for-bit (-c:a copy). Re-encode is high quality (x264 CRF 15).

Engine: OpenCV inpainting (Telea + Navier-Stokes averaged) on a crop
around the box, with optical-flow temporal blending inside the mask so
the filled area does not flicker between frames. A LaMa-class AI model
would fill busy backgrounds better but needs PyTorch/ONNX + a large
model download and is far slower on a free CPU server; the engine is
isolated in inpaint_crop() so it can be swapped later without touching
the pipeline. See README.md for honest limits.
"""
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "200"))
MAX_DURATION_S = float(os.environ.get("MAX_DURATION_S", "180"))
CRF = os.environ.get("X264_CRF", "15")
PRESET = os.environ.get("X264_PRESET", "veryfast")
# Job system (free hosts kill long HTTP requests, so work runs in a
# background thread and the frontend polls progress). Heavy CPU work:
# MAX_PARALLEL_JOBS run at once, a few more may queue, beyond that the
# user gets a friendly "server busy" message instead of a hang.
MAX_PARALLEL_JOBS = int(os.environ.get("MAX_PARALLEL_JOBS", "1"))
MAX_QUEUED_JOBS = int(os.environ.get("MAX_QUEUED_JOBS", "4"))
JOB_TTL_S = int(os.environ.get("JOB_TTL_S", "1800"))  # result kept 30 min
PUBLIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "public")

_jobs = {}
_jobs_lock = threading.Lock()
_job_slots = threading.BoundedSemaphore(MAX_PARALLEL_JOBS)

app = FastAPI(title="S Logo Remover")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


def err(msg, code=400):
    return JSONResponse({"ok": False, "error": msg}, status_code=code)


# ---------------------------------------------------------------- probe
def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_streams", "-show_format", path],
        capture_output=True, text=True, timeout=60,
    )
    if out.returncode != 0:
        raise ValueError("File parhi nahi ja saki — sahi video/photo bhejo.")
    data = json.loads(out.stdout)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    if not v:
        raise ValueError("Is file mein video nahi mili.")
    fps = 30.0
    for key in ("avg_frame_rate", "r_frame_rate"):
        try:
            num, den = v[key].split("/")
            if float(den) > 0 and float(num) > 0:
                fps = float(num) / float(den)
                break
        except Exception:
            pass
    return {
        "w": int(v["width"]), "h": int(v["height"]), "fps": fps,
        "duration": float(data["format"].get("duration") or v.get("duration") or 0),
        "has_audio": a is not None,
        "audio_codec": a["codec_name"] if a else None,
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


def inpaint_crop(crop, mask):
    """Fill mask area: Telea+NS (keeps texture/edges) blended with
    Laplace diffusion (smooth background, no ghost rectangle)."""
    radius = 4  # larger radius is ~4x slower for no visible gain
    a = cv2.inpaint(crop, mask, radius, cv2.INPAINT_TELEA)
    b = cv2.inpaint(crop, mask, radius, cv2.INPAINT_NS)
    tex = cv2.addWeighted(a, 0.55, b, 0.45, 0)
    smooth = _laplace_fill(crop, mask)
    return cv2.addWeighted(tex, 0.35, smooth, 0.65, 0)


class BoxCleaner:
    """Cleans one fixed box across frames with temporal consistency."""

    def __init__(self, W, H, box):
        self.W, self.H = W, H
        self.x0, self.y0, self.x1, self.y1 = box
        m = 56  # context margin around the box for the inpaint engine
        self.cx0, self.cy0 = max(0, self.x0 - m), max(0, self.y0 - m)
        self.cx1, self.cy1 = min(W, self.x1 + m), min(H, self.y1 + m)
        cw, ch = self.cx1 - self.cx0, self.cy1 - self.cy0
        mask = np.zeros((ch, cw), np.uint8)
        mask[self.y0 - self.cy0:self.y1 - self.cy0,
             self.x0 - self.cx0:self.x1 - self.cx0] = 255
        # feather only the mask edge so the seam disappears; the feather
        # ring is 3px, everything beyond it stays original pixels.
        self.mask = mask
        self.alpha = cv2.GaussianBlur(mask, (0, 0), 1.2).astype(np.float32) / 255.0
        self.alpha3 = self.alpha[:, :, None]
        self.prev_clean = None
        self.prev_gray = None

    def clean(self, frame):
        crop = frame[self.cy0:self.cy1, self.cx0:self.cx1]
        # Large box: the fill is smooth by nature, so inpaint at half
        # scale (~8x faster) and upscale only the filled region.
        # Small box: full resolution for maximum detail.
        self.scale = 0.5 if max(crop.shape[:2]) > 260 else 1.0
        if self.scale < 1.0:
            small = cv2.resize(crop, None, fx=0.5, fy=0.5,
                               interpolation=cv2.INTER_AREA)
            smask = cv2.resize(self.mask, (small.shape[1], small.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
            filled = cv2.resize(inpaint_crop(small, smask),
                                (crop.shape[1], crop.shape[0]),
                                interpolation=cv2.INTER_CUBIC)
            filled = np.where(self.mask[:, :, None] > 0, filled, crop)
        else:
            filled = inpaint_crop(crop, self.mask)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if self.prev_clean is not None:
            # Warp last frame's cleaned crop along the motion, then blend
            # inside the mask only -> no flicker, no ghosting of the scene.
            try:
                flow = cv2.calcOpticalFlowFarneback(
                    self.prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                hh, ww = gray.shape
                gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32),
                                     np.arange(hh, dtype=np.float32))
                warped = cv2.remap(self.prev_clean, gx - flow[:, :, 0],
                                   gy - flow[:, :, 1], cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
                filled = np.where(
                    self.mask[:, :, None] > 0,
                    cv2.addWeighted(filled, 0.62, warped, 0.38, 0), filled)
            except cv2.error:
                pass
        self.prev_clean = filled.copy()
        self.prev_gray = gray
        out = frame.copy()  # original pixels everywhere...
        region = out[self.cy0:self.cy1, self.cx0:self.cx1].astype(np.float32)
        blended = filled.astype(np.float32) * self.alpha3 + region * (1 - self.alpha3)
        out[self.cy0:self.cy1, self.cx0:self.cx1] = blended.astype(np.uint8)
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
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    frames = []
    if total > 0:
        for i in range(count):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / count))
            ok, f = cap.read()
            if ok:
                frames.append(f)
    cap.release()
    return frames


def process_video(path, out, info, box, progress_cb=None):
    """Clean the box from every frame. Quality lock lives here: original
    pixels outside the box, same resolution/fps/duration, audio copied.
    Returns frame count. Raises ValueError with a Roman Urdu message."""
    W, H, fps = info["w"], info["h"], info["fps"]
    total = max(1, int(info["duration"] * fps)) if info["duration"] else 0
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-threads", "1", "-i", path,
         "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE)
    enc_cmd = ["ffmpeg", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-",
               "-i", path,
               "-map", "0:v:0"]
    if info["has_audio"]:
        enc_cmd += ["-map", "1:a:0", "-c:a", "copy"]
    enc_cmd += ["-c:v", "libx264", "-crf", CRF, "-preset", PRESET,
                "-x264-params", "threads=1:rc-lookahead=10:sync-lookahead=0",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if info["duration"] > 0:
        enc_cmd += ["-t", f"{info['duration']:.3f}"]
    enc_cmd.append(out)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE,
                           stderr=subprocess.PIPE)
    cleaner = BoxCleaner(W, H, box)
    frame_bytes = W * H * 3
    frames = 0
    try:
        while True:
            raw = b""
            while len(raw) < frame_bytes:
                chunk = dec.stdout.read(frame_bytes - len(raw))
                if not chunk:
                    break
                raw += chunk
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
            enc.stdin.write(cleaner.clean(frame).tobytes())
            frames += 1
            if progress_cb and total and frames % 5 == 0:
                progress_cb(min(99, int(frames * 100 / total)))
    finally:
        dec.stdout.close()
        dec.wait(timeout=60)
        try:
            enc.stdin.close()
        except BrokenPipeError:
            pass
    enc_err = enc.stderr.read().decode(errors="replace")
    if enc.wait(timeout=600) != 0 or frames == 0:
        raise ValueError("Video ban nahi saki. " + enc_err[-300:])
    # Quality lock guard: never hand back a truncated video as "done".
    # On a weak free host the decoder/encoder can die mid-stream; if we
    # processed far fewer frames than the video has, fail honestly.
    if total and frames < total * 0.9:
        raise ValueError(
            "Server kamzor hai, video poori saaf nahi ho saki "
            f"({frames}/{total} frame). Chhoti video try karo.")
    if progress_cb:
        progress_cb(100)
    return frames


def process_photo(path, out, x, y, w, h, auto):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Photo parhi nahi ja saki — JPG/PNG bhejo.")
    H, W = img.shape[:2]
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
    return {"ok": True, "service": "s-logo-remover", "engine": "opencv-inpaint",
            "crf": CRF, "max_upload_mb": MAX_UPLOAD_MB}


async def save_upload(file: UploadFile, tmp):
    size = 0
    path = os.path.join(tmp, "input" + os.path.splitext(file.filename or "")[1][:8])
    with open(path, "wb") as fh:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                raise ValueError(f"File bohat bari hai (max {MAX_UPLOAD_MB}MB).")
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


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    tmp = tempfile.mkdtemp(prefix="slr-")
    try:
        path = await save_upload(file, tmp)
        img = cv2.imread(path)
        if img is not None and not (file.content_type or "").startswith("video"):
            frames = [img]
        else:
            frames = sample_frames(path)
        box, conf = detect_box(frames)
        if box is None:
            return {"ok": True, "found": False,
                    "message": "Logo nahi mila — khud box banao."}
        return {"ok": True, "found": True, "confidence": conf,
                "box": {"x": box[0], "y": box[1], "w": box[2], "h": box[3]}}
    except ValueError as e:
        return err(str(e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.post("/remove-photo")
async def remove_photo(file: UploadFile = File(...),
                       x: float = Form(None), y: float = Form(None),
                       w: float = Form(None), h: float = Form(None),
                       auto: int = Form(0)):
    tmp = tempfile.mkdtemp(prefix="slr-")
    try:
        path = await save_upload(file, tmp)
        out = os.path.join(tmp, "saaf-photo.png")
        process_photo(path, out, x, y, w, h, auto)
        return FileResponse(out, media_type="image/png",
                            filename="saaf-photo.png",
                            background=BackgroundTask(
                                shutil.rmtree, tmp, ignore_errors=True))
    except ValueError as e:
        return err(str(e))


@app.post("/remove-video")
async def remove_video(file: UploadFile = File(...),
                       x: float = Form(None), y: float = Form(None),
                       w: float = Form(None), h: float = Form(None),
                       auto: int = Form(0)):
    tmp = tempfile.mkdtemp(prefix="slr-")
    t0 = time.time()
    try:
        path = await save_upload(file, tmp)
        info = probe(path)
        if info["duration"] > MAX_DURATION_S:
            return err(f"Video bohat lambi hai (max {int(MAX_DURATION_S)} second).")
        box, conf = resolve_box(path, info, x, y, w, h, auto)
        out = os.path.join(tmp, "saaf-video.mp4")
        frames = process_video(path, out, info, box)

        headers = {"X-Frames": str(frames),
                   "X-Seconds": f"{time.time() - t0:.1f}",
                   "X-Box": ",".join(str(v) for v in box)}
        if conf is not None:
            headers["X-Detect-Confidence"] = str(conf)
        return FileResponse(out, media_type="video/mp4",
                            filename="saaf-video.mp4", headers=headers,
                            background=BackgroundTask(
                                shutil.rmtree, tmp, ignore_errors=True))
    except ValueError as e:
        return err(str(e))
    except subprocess.TimeoutExpired:
        return err("Server par time zyada lag gaya — chhoti video try karo.", 500)


# ------------------------------------------------------------ job system
# Free hosts kill long HTTP requests (often 30-100s) while a 10s video
# can take 1-3 min to clean there. So: POST a job, get an id instantly,
# poll GET /jobs/{id} for progress %, download from /jobs/{id}/file.
# Results auto-delete after JOB_TTL_S (default 30 min).

def _cleanup_jobs():
    now = time.time()
    with _jobs_lock:
        dead = [j for j, v in _jobs.items()
                if v["status"] in ("done", "error")
                and now - v["finished_at"] > JOB_TTL_S]
        for j in dead:
            shutil.rmtree(_jobs[j]["tmp"], ignore_errors=True)
            del _jobs[j]


def _run_job(job_id, kind, path, out, x, y, w, h, auto):
    job = _jobs[job_id]
    with _job_slots:  # bounded concurrency; extra jobs wait as "queued"
        job["status"] = "running"
        job["progress"] = 1
        t0 = time.time()
        try:
            if kind == "video":
                info = probe(path)
                if info["duration"] > MAX_DURATION_S:
                    raise ValueError(
                        f"Video bohat lambi hai (max {int(MAX_DURATION_S)} second).")
                if auto:
                    job["progress"] = 2  # detection phase
                box, conf = resolve_box(path, info, x, y, w, h, auto)
                job["box"] = box
                if conf is not None:
                    job["confidence"] = conf
                job["frames"] = process_video(
                    path, out, info, box,
                    progress_cb=lambda p: job.__setitem__("progress", p))
            else:
                job["box"] = process_photo(path, out, x, y, w, h, auto)
                job["progress"] = 100
            job["status"] = "done"
            job["seconds"] = round(time.time() - t0, 1)
        except Exception as e:  # surfaced to the user, never a raw 500 page
            job["status"] = "error"
            job["error"] = str(e) or "Kuch masla ho gaya — dobara try karo."
        finally:
            job["finished_at"] = time.time()
            try:
                os.remove(path)  # original deleted as soon as work ends
            except OSError:
                pass


async def _start_job(kind, file, x, y, w, h, auto):
    _cleanup_jobs()
    with _jobs_lock:
        active = sum(1 for v in _jobs.values()
                     if v["status"] in ("queued", "running"))
    if active >= MAX_QUEUED_JOBS:
        return err("Server abhi busy hai — thori dair baad try karo.", 503)
    if not auto and (None in (x, y, w, h) or w <= 0 or h <= 0):
        return err("Logo par box banao, phir bhejo.")
    tmp = tempfile.mkdtemp(prefix="slr-job-")
    try:
        path = await save_upload(file, tmp)
    except ValueError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        return err(str(e))
    job_id = uuid.uuid4().hex[:16]
    out = os.path.join(tmp, "saaf-video.mp4" if kind == "video"
                       else "saaf-photo.png")
    _jobs[job_id] = {"status": "queued", "progress": 0, "kind": kind,
                     "tmp": tmp, "out": out, "created_at": time.time(),
                     "finished_at": 0}
    threading.Thread(target=_run_job,
                     args=(job_id, kind, path, out, x, y, w, h, auto),
                     daemon=True).start()
    return {"ok": True, "job_id": job_id, "status": "queued"}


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
    out = {"ok": True, "job_id": job_id, "status": job["status"],
           "progress": job["progress"], "kind": job["kind"]}
    if job["status"] == "error":
        out["error"] = job["error"]
    if job["status"] == "done":
        out["seconds"] = job.get("seconds")
        out["download"] = f"/jobs/{job_id}/file"
    return out


@app.get("/jobs/{job_id}/file")
def job_file(job_id: str):
    _cleanup_jobs()
    job = _jobs.get(job_id)
    if not job or job["status"] != "done" or not os.path.exists(job["out"]):
        return err("Saaf file abhi tayyar nahi — thora intezar karo.", 404)
    name = os.path.basename(job["out"])
    return FileResponse(
        job["out"],
        media_type="video/mp4" if job["kind"] == "video" else "image/png",
        filename=name)


# Frontend (single-server deployment). API routes above win; this only
# serves public/ for everything else, including "/" -> index.html.
if os.path.isdir(PUBLIC_DIR):
    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True),
              name="public")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
