# S Logo Remover — Backend

Strong backend for cheena's S Logo Remover website. **Quality lock:**
only the pixels inside the user's box change. Everything outside the box
is the original pixel data. Same resolution, same fps, same duration,
original audio copied bit-for-bit. Nothing is deployed live yet.

## Run

```bash
cd ~/workspace/s-logo-remover
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt   # fastapi, uvicorn, opencv-headless
PORT=8000 .venv/bin/python app.py
# needs ffmpeg + ffprobe on PATH
```

Env knobs: `PORT`, `MAX_UPLOAD_MB` (default 200), `MAX_DURATION_S`
(default 180), `X264_CRF` (default 15), `X264_PRESET` (default medium).

## Endpoints

| Route | Input (multipart) | Output |
|---|---|---|
| `GET /health` | — | `{ok, engine, crf, max_upload_mb}` |
| `POST /remove-video` | `file`, `x,y,w,h` (fractions 0–1) **or** `auto=1` | cleaned MP4 (`saaf-video.mp4`), headers `X-Frames`, `X-Seconds`, `X-Box` |
| `POST /remove-photo` | `file`, `x,y,w,h` or `auto=1` | cleaned PNG |
| `POST /detect` | `file` | `{found, confidence, box:{x,y,w,h}}` fractions |

Errors are JSON `{ok:false, error:"..."}` in simple Roman Urdu.

## How the removal works (quality lock)

1. `ffprobe` reads resolution / fps / duration / audio.
2. ffmpeg decodes frames losslessly (rawvideo pipe — no temp frame files,
   no JPEG generation loss).
3. Per frame, only a crop around the box is processed:
   - OpenCV inpainting Telea + Navier-Stokes (keeps texture/edges)
     blended with Laplace diffusion fill (smooth background — pure
     Telea left a visible ghost rectangle on gradients; the blend
     removed it in testing).
   - Optical-flow warp of the previous cleaned frame, blended inside
     the mask only → no flicker between frames.
   - Large boxes inpaint at half scale (fill is smooth by nature,
     ~8× faster); small boxes at full resolution.
4. Composite: filled pixels go in through a 3px-feathered mask;
   **every pixel outside the box is the untouched original**.
5. Re-encode: libx264 CRF 15, same resolution/fps, `+faststart`;
   audio `-c:a copy` (bit-identical, verified by MD5 in the test).
6. Temp files deleted after the response streams.

## Engine v2 — MI-GAN AI + static-pixel mask (2026-12-18)

Cheena tested v1 on his real video and rejected it: "logo blur kar
diya, haath bhi blur ho raha hai." Two fixes, both proved on a
realistic synthetic test (textured brick/wood scene, detailed hand
moving across an opaque corner logo, `test/realistic-logo-video.mp4`):

1. **Static-pixel mask.** The logo never moves; a hand near it does.
   24 frames are sampled (streaming Welford variance on the crop,
   low RAM): pixels inside the box that never change are the logo
   and get filled; pixels that change keep their **original**
   pixels. The hand crossing the box stays sharp and untouched.
   Falls back to the full box when nothing is separable (static
   scene, animated logo).
2. **MI-GAN AI inpainting** (Picsart AI Research, MIT, ONNX pipeline
   v2, 28MB) reconstructs texture/structure — wood grain lines
   continue, the arm behind the logo is rebuilt — instead of
   OpenCV's smooth blur patch. Model downloads once at startup into
   `models/` (or `/tmp`), SHA-256 verified, never committed to git.
   Runs on keyframes only (`AI_KEYFRAME_EVERY`, default 5); between
   keyframes the fill is warped along optical flow. OpenCV
   Telea/NS+Laplace remains as automatic fallback
   (`INPAINT_ENGINE=opencv` forces it).

Measured (this machine): realistic 5s 720x1280 video **32-36s**
(old engine 17.7s, but blurry) → ~1-1.2 min per 10s here; photo
0.65s. Model download 28MB in ~13s.

**RAM fix (2026-12-18, after live OOM on blitz 512MB):** the first
live realistic-video job died (504, container restart) — decoder +
AI + encoder running at once peaked **814MB RSS** (python 556MB +
ffmpeg children 258MB) locally. Fixes, all measured:
- glibc `mallopt(M_MMAP_THRESHOLD, 64KB)` at import + ONNX
  `enable_cpu_mem_arena=False` + mem-pattern off: AI-only peak
  517MB → **~396MB** (302px crop). MI-GAN resizes internally to
  512, so input size barely moves RAM (256px: 396MB too); AI input
  cap lowered 640 → 384 (`AI_MAX_DIM`) for large boxes.
- **Two-pass pipeline:** pass A decodes in-process (OpenCV, no
  ffmpeg decoder child) + AI, storing only the changed
  sub-rectangle per frame in a temp file; AI session is then
  unloaded + `malloc_trim`; pass B re-decodes with ffmpeg and
  encodes (AI idle). Encoder x264 params trimmed
  (`rc-lookahead=0:ref=1:bframes=0:aq-mode=0`, CRF 15 unchanged):
  encoder child 145MB → ~95MB.
- Two-pass without in-process decode still peaked 517MB PSS;
  in-process decode removes the decoder child from the AI peak.
- **Final measured peak (full realistic-video run, PSS sampled
  every 0.25s): 402MB total** (python peak 402MB in pass A;
  ffmpeg children peak 184MB in pass B while python is low after
  AI unload) — comfortably under 512MB. Output verified:
  150/150 frames, 720x1280, 30fps, 5.000s, audio MD5 identical,
  frames at 1.9s/2.8s viewed: logo gone, hand/arm sharp original,
  wood grain reconstructed, no blur patch (small AI artifact on
  the arm where it was fully hidden behind the logo, as before).
  Proof: `proof/realistic-ramfix.mp4`, `proof/ramfix-1.9.png`,
  `proof/ramfix-2.8.png`. Local wall time during this run was
  CPU-throttled and is not a speed measure; re-measure on host.
Proof:
`proof/old-vs-new-video-compare.png` (before/old/new at hand-over-
logo and hand-passed moments, viewed by eye: old = big blur patch
smearing the arm; new = logo gone, arm/hand sharp original, wood
grain reconstructed; small AI artifact where the arm was fully
hidden behind the opaque logo — that part is genuinely
unrecoverable, the AI guesses skin there).

## Speed v3 — plate reuse (2026-12-18)

Live problem: realistic 5s 720x1280 video took **554s** on blitz
free (AI every 5 frames = 30 MI-GAN runs; AI is ~98% of the cost,
measured locally: one AI run ~9.4s on this throttled machine,
encode 2.3s, decode 1.1s, flow 0.035s/frame).

Fix: the logo is static and usually the background behind it is
too. Sample 24 frames once (sequential decode for short videos),
then compute two AI plates ONCE from a reference frame (object
near mask centre): background plate (logo + object removed) and
full plate (logo filled, object reconstructed). Their difference
inside the mask is the object segment (arm behind the logo);
each frame it is shifted to the object's current position,
tracked at the mask-edge strips, over the background plate.
Object in front of the logo keeps original pixels. No optical
flow, no per-keyframe AI. Background change (static-ring diff /
scene cut) recomputes plates; repeated triggers or detected
camera motion (phase correlation on sampled full frames — diff
stats cannot separate pan from a moving arm, measured) fall back
to the old per-keyframe AI + flow path. `REUSE_FILL=0` forces
the old path. Encode pass B now composites via ffmpeg overlay
(no python per-frame full-frame copy), progress from ffmpeg.

Measured (this machine, CPU-throttled — ratios matter, not
absolute): realistic 5s video, box (446,1050,706,1242):
**before 286.4s** (exact-logo box, 30 AI runs) -> **after 22.4s**
(mode=reuse, **3 AI runs**, 1 recompute at final frame),
**peak PSS 401-421MB** (< 512MB), 150/150 frames, 720x1280,
30fps, 5.000s, audio MD5 identical. Frames at 1.9s/2.8s viewed:
logo gone, hand/arm sharp and aligned, wood grain reconstructed,
no blur patch; small AI artifact on the arm (same class as the
ramfix proof) and a small light artifact in the background plate
right of the arm at 2.8s. Proof: `proof/speed-after.mp4`,
`proof/speed-after-1.9.png`, `proof/speed-after-2.8.png`.
Note: an exact-logo-sized box gives a much worse AI fill
(hallucinated collage, `proof/speed-before-1.9.png`) — the user
box should include some area around the logo, as drag-box users
naturally do; static-mask separation needs that margin.

Moving-background proof: `test/make-moving-bg.py` (3px/frame pan,
static logo, arm sweeping behind it). Camera motion detected ->
legacy fallback (mode=legacy, 16 AI runs for 2.5s/77 frames,
84.5s throttled local, peak PSS 428MB); frame at 1.2s viewed:
logo gone, arm aligned, planks aligned, no stale fill
(`proof/moving-bg-after.png`). Moving-background videos stay
slow — that is the honest floor on this CPU; reuse only helps
when the background is static.

Blitz estimate (not yet measured live): AI runs drop 30 -> ~3,
so the AI share of the 554s (~510s) drops to ~51s; plus
sampling/decode/encode overhead, expect roughly **60-110s for a
5s video** and **110-180s for 10s** (AI cost stays flat, the
rest scales). Measure on the host after deploy before promising
users a time.

## Auto Detect (honest limits)

Heuristic, not a trained model: a logo sits still while the scene
moves, so edges present in almost every sampled frame, clustered in a
corner, are treated as the logo. Long thin scene lines (horizon,
walls) are discarded. Works for corner logos on moving video (proved
on the test video). It can miss: logos on a static scene, animated/
moving logos, centre logos, very faint transparent logos. That is why
the manual drag-box ("Khud Try Karo") is the primary path and Auto
Detect is the helper. If detection fails, the API says so plainly and
asks for a manual box — it never guesses silently.

## Proof test (2026-12-18, this machine, 4 CPU)

Synthetic 720×1280 vertical video, 5s, 30fps, moving shapes + audio
tone, black "LOGO / WATERMARK" box bottom-right
(`test/test-logo-video.mp4`), run through the real HTTP endpoints:

- Manual box: **20.5s** for 5s video (150 frames) → ~41s per 10s video
  on this machine; a weaker free server will be slower (plan ~1–3 min
  per 10s there — measure again after deploying).
- Auto Detect found the logo (confidence 0.52, box covering it) and
  cleaned it in 27.2s including detection.
- Output: 720×1280, 30fps, 5.000s — identical to input. Audio MD5
  identical before/after (true copy).
- Outside-box pixels (frames at 0.5s/2.5s/4.5s): mean |diff|
  **1.87–1.93 / 255**, p99 = 4 — re-encode noise only, invisible.
  Inside-box mean |diff| ≈ 54–57 (the logo actually changed).
- Frames viewed by eye: logo fully gone, no ghost rectangle, moving
  shapes and background intact at start/middle/end.
- Photo endpoint: 0.2s, logo removed, same 720×1280 size.
- Proof frames in `proof/` (`pehle-baad-mein.png` is the side-by-side
  to show cheena).

## Honest limits

- Simple/smooth background behind the logo (wall, sky, ground, blur):
  clean, near-invisible. Busy texture, a face, or fast motion behind
  a large logo: the fill is a smooth guess — a soft patch can show.
  No remover can recreate what the logo covered; LaMa would guess
  better on busy scenes.
- Re-encode is CRF 15 (visually near-lossless, file can grow vs a
  heavily-compressed original). Outside-box pixels are original
  before encoding; the tiny measured diff is encoder noise only.
- One box per request in v1. Rotated (portrait-metadata) videos are
  not specially handled yet — test with a real phone video before
  launch. HDR/10-bit input will be converted to 8-bit yuv420p.
- CPU-bound: one video at a time per worker is realistic on a free
  server. Add a queue + progress polling in the frontend for long
  videos instead of one long HTTP request (free hosts often time out
  around 30–100s — a 10s+ video may exceed that; this is the main
  deployment risk to solve, e.g. job-id + poll endpoints).

## Frontend + job system (added 2026-12-18)

`public/index.html` — single-file mobile-first frontend, approved v6
dark design, Roman Urdu UI. Flow: select video/photo → preview →
"Khud Try Karo — Box Banao" drag-box (mouse+touch) or Auto Detect
(calls `/detect`, draws the box, user can redraw) → "Logo Remove
Karo" → progress % bar → Pehle/Baad Mein toggle + Download.
`API_BASE` const at the top of the script: empty = same origin;
set it to the backend URL when the frontend lives on Cloudflare.

Job endpoints (survive free-host request timeouts — work runs in a
background thread, frontend polls):

| Route | Input | Output |
|---|---|---|
| `POST /jobs/remove-video` | same as `/remove-video` | `{job_id, status:"queued"}` instantly |
| `POST /jobs/remove-photo` | same as `/remove-photo` | `{job_id}` |
| `GET /jobs/{id}` | — | `{status: queued/running/done/error, progress: 0-100}` |
| `GET /jobs/{id}/file` | — | cleaned file (auto-deleted ~30 min after finish) |

Bounded concurrency: `MAX_PARALLEL_JOBS` (default 1) run at once,
up to `MAX_QUEUED_JOBS` (default 4) queued/running total, beyond
that a friendly Roman Urdu "server busy" 503. Original upload is
deleted as soon as its job ends. CORS open. Backend also serves the
frontend at `/` from `public/`, so single-server deployment works.
Direct `/remove-video` etc. still work unchanged.

Verified locally 2026-12-18 (this machine): page served at `/`
(200, 24.8KB); synthetic logo video through the JOB endpoints —
progress polled 1→99→100, done in 22.7s for the 5s/150-frame video
(~45s per 10s here), downloaded result 720×1280/30fps/5.000s,
audio MD5 identical to input, extracted frame viewed: logo fully
gone, scene intact. Photo job 0.2s. Error cases return Roman Urdu
JSON (no box → 400 "Logo par box banao, phir bhejo."; bad job id →
404). Mobile screenshot (390px) in `proof/frontend-mobile.png`,
viewed: v6 design renders correctly, buttons fully on screen.
NOT yet verified: real phone video (rotated metadata), real cheena
video, drag-box on a real touch device, any free host.

## Deploy (parent agent does this; not deployed yet)

Two options:

**A) Single server (simplest):** deploy this whole folder to a free
Python/Docker host; it serves frontend + API on one link.
- Docker hosts: `Dockerfile` included (python:3.12-slim + ffmpeg).
- Procfile hosts: `Procfile` = `web: python app.py`
  (host must provide ffmpeg — many free Python hosts do NOT; check).
- Start command either way: `python app.py` with `PORT` env from host.
- Install: `pip install -r requirements.txt` (fastapi, uvicorn,
  python-multipart, opencv-python-headless, numpy, onnxruntime).
  First start downloads the 28MB MI-GAN model (needs outbound
  internet + writable models/ or /tmp); without it the OpenCV
  fallback engine runs and /health says so.

**B) Cloudflare frontend + free backend (S Download pattern):**
put `public/index.html` on Cloudflare Pages, deploy backend as in
(A), then set `API_BASE = "https://<backend-host>"` at the top of
the script in index.html before uploading. CORS is already open.

Env vars: `PORT` (host), `MAX_UPLOAD_MB` (200), `MAX_DURATION_S`
(180), `X264_CRF` (15 — do not raise, quality lock), `X264_PRESET`
(medium; `fast`/`veryfast` speeds encoding but grows files),
`MAX_PARALLEL_JOBS` (1), `MAX_QUEUED_JOBS` (4), `JOB_TTL_S` (1800),
`INPAINT_ENGINE` (auto|migan|opencv), `AI_KEYFRAME_EVERY` (5),
`AI_MAX_DIM` (384), `REUSE_FILL` (1; 0 = old per-keyframe path),
`MODEL_DIR`, `MODEL_URL`.

**Free-host honesty:** needs Python 3.11+, ffmpeg binary, and real
CPU. Measured here (4 CPU): ~45s per 10s 720×1280 video. A
Wispbyte-class free box (512MB RAM / 35% CPU, like S Download's) is
likely TOO WEAK for comfort: OpenCV+ffmpeg at 720×1280 fits in
512MB for one job, but 35% CPU means roughly 3–8 minutes per 10s
video and possible OOM on 1080p+ — treat 512MB/35% as absolute
floor for 720p-only, prefer ≥1GB RAM and ≥1 full CPU. The job
system means slow is survivable (no request timeout), but do not
promise users a time until measured on the actual host; if the
host is that weak, lower `MAX_DURATION_S` (e.g. 60) and
`MAX_UPLOAD_MB` (e.g. 100). Also confirm the host allows background
threads to keep running between polls and has writable temp disk
for upload+result (a few hundred MB).
