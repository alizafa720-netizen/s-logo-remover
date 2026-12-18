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

## Heavy free host hunt (2026-12-18, public launch)

Cheena's order: server heavy karo — no sleep for first user, fast,
10-12 users at once if genuinely possible, free only, no card.
Checked against providers' own docs/pricing on 2026-12-18:

| Host | Free specs | Sleep | Card | Verdict |
|---|---|---|---|---|
| blitz.cloud (current) | 5 apps, 512MB reserved pool shared, burst ceiling 3GB, ~0.5 core fair-use | 30 min idle, only browser visit wakes (API/program requests get 503, do not wake) | No | Fallback only; first user after idle waits/errors |
| Hugging Face Spaces | CPU Basic 2 vCPU / 16GB / 50GB ephemeral | 48h idle | PRO $9/mo required to CREATE Docker/Gradio Space (official docs); free account = static + up to 2 ZeroGPU Gradio (account 30+ days; cheena's `shaheer720` created 2026-12-05, too young + Gradio-only + visitor quota) | REJECTED — not free anymore |
| **Cloady** | **0.5 vCPU / 1GB RAM / 5GB disk, Docker from GitHub, cloady.io HTTPS** | **Paused only after 7 days without traffic** | **No** | **CHOSEN to try** — limits: 4 CPU-hours/month, 360 GB-hours memory, 10GB outbound traffic, 1M requests; past 100% apps stop till next month. One free workspace per person (terms) |
| Render | 512MB / 0.1 CPU, 750h/mo | 15 min | Card demanded on cheena's account ($1 auth, seen 2026-12-04/14) | Rejected |
| Koyeb | 512MB / 0.1 vCPU | 1h scale-to-zero | Yes ($29 hold) | Rejected |
| Northflank Sandbox | up to $20/mo resources, always-on | Never | Payment method required | Rejected (card) |
| Fly.io | $1 credit 7 days no card; $5/mo with card | — | Yes for monthly | Rejected (trial/card) |
| Railway | $5/mo usage, 0.5GB/1vCPU per service | 5-10 min idle | No | Trial-credit class; sleeps; S Upscale already uses Railway trial |
| Modal | $30/mo credits | scale-to-zero | Only $1/mo without card, rest needs payment method | Rejected |
| Leapcell | 3 vCPU/4GB serverless | scale-to-zero, cold start | No | 3 GB-hours/mo + 2GB egress — exhausts almost immediately |
| Serv00 | 512MB RAM, 3GB SSD, SSH | login every 90 days | No | Same RAM as blitz, FreeBSD/no Docker, approval pending for other site |
| Oracle / GCP | big always-free | Never | Card required (Oracle signup stopped at card) | Rejected |

Honest ceiling: **no free no-card host gives 10-12 concurrent
MI-GAN video jobs.** Each job peaks ~400MB RAM; 12 at once needs
~5GB RAM + many cores. Cloady 1GB allows **2 parallel jobs**
(MAX_PARALLEL_JOBS=2, ~800MB peak) + queue (MAX_QUEUED_JOBS=12),
rest get Roman Urdu busy message. CPU is shared 0.5 vCPU, so 2
parallel jobs each run slower; monthly 4 CPU-hours caps total
volume (rough estimate only: at ~40 CPU-seconds per 5s job,
~300+ short jobs/month; measure live). 10GB traffic caps downloads.

Deploy plan (browser step — signup is Google/GitHub/email-code):
1. cloady.com sign in (Google), create workspace.
2. New application → paste GitHub repo URL
   `https://github.com/alizafa720-netizen/s-logo-remover`
   (public, Dockerfile auto-detected; default service size is
   exactly 0.5 vCPU / 1GB = free threshold — do NOT scale up).
3. Region: a FREE-TIER region (Germany EU1 / US East USE1 /
   US West USW1 per docs; trial regions stop after 1 month).
   Confirm deploy page shows FREE plan / $0 before deploying.
4. Env: `MAX_PARALLEL_JOBS=2`, `MAX_QUEUED_JOBS=12`,
   `MAX_DURATION_S=60`, `MAX_UPLOAD_MB=100`. Port: app reads
   `PORT` env (Dockerfile default 8000) — set listening port to
   match what Cloady assigns/expects.
5. Verify /health engine=migan-ai, run realistic job + 2-3
   concurrent jobs, measure times, view frame.
6. Frontend: Cloudflare Pages (never sleeps) with
   `API_BASE="https://<app>.cloady.io"` for one clean public link;
   keep blitz site untouched as fallback until proven.

## Quality v4 — LaMa stronger AI + anti-nishan fixes (2026-12-18)

Cheena's real output (13s, 480x854, multi-scene, moving camera,
small semi-transparent bottom-right logo) came back with a smudged
text-like artifact ("ajeeb nishan") where the logo was. Diagnosis
on that file: static-mask fraction ~0 (background changes every
scene) -> full-box legacy path; tight box leaves logo edge pixels
in the AI context ring and MI-GAN reconstructs text-like smudge;
flow warp across scene cuts smears the previous scene's fill;
MI-GAN fill on busy texture is soft/patchy. Reproduced on a new
multi-scene test (`test/make-multiscene.py`: 3 scenes, cuts, pan,
semi-transparent "Sora" logo bottom-right, tight box): before =
text ghost + smudge patch in scenes 2-3 (`proof/multiscene-before.mp4`).

Fixes:
- **LaMa (big-lama) primary AI** (`INPAINT_ENGINE=auto` -> lama,
  else migan, else opencv; force with lama|migan|opencv).
  208MB ONNX (Carve-Photos export, Apache-2.0, SHA-256 verified,
  downloaded once like MI-GAN). Fixed 512x512 input; crop is
  reflect-padded square so edge logos get context on all sides.
  Single-frame fills on cheena's artifact frames and the
  multi-scene frames are visibly cleaner than MI-GAN (no text
  ghost). RAM: naive load peaked **962MB** process RSS; with
  mallopt mmap-threshold + arena off **570MB**, full multi-scene
  job peak **603MB**. One shared session + serialized inference
  across parallel jobs, so 2 jobs on the 1GB Cloady host share the
  model (estimated total <800MB; live-measure after deploy).
  Cost: ~2x MI-GAN time per AI run (local throttled: LaMa
  ~17-23s/run vs MI-GAN ~9-12s/run; ratios matter, not absolute).
  First start downloads 208MB (disk 5GB on Cloady OK).
- **Box safety margin**: effective box expanded ~10% (6-20px)
  beyond the drawn box; static mask dilated 9px past the analysed
  region; contour interiors filled (semi-transparent logo ghost).
  Only this small margin outside the drawn box can change.
- **Wider AI context**: crop margin 64-150px (was fixed 56).
- **Scene-cut detection** on the full frame (mean diff >20;
  measured cuts 39-98 vs motion <=13): legacy forces an AI
  keyframe at a cut, plate reuse recomputes; no cross-scene warp.
- **Warp quality gate**: warped fill whose context-ring median
  diff >16 is replaced by an AI keyframe. Legacy keyframe
  interval 5 -> 8 (warp ring diff measured ~1-2 on pans).
- **Colour matching**: fill brightness nudged toward the ring
  around the mask (clamped +-14) so no patch edge shows.

Proof (local, CPU-throttled): multi-scene 4.5s/108 frames after =
logo gone in all 3 scenes incl. just after cuts, no text ghost,
108/108 frames, 480x854, 24fps, 4.500s, audio MD5 identical,
outside-expanded-box mean diff 0.7-1.5/255 (re-encode noise),
15 AI runs, peak RSS 603MB, 335s throttled local (before: 22
MI-GAN runs, 273s contended). Proof: `proof/multiscene-after.mp4`,
`proof/multiscene-after-strips.png`,
`proof/multiscene-before-after.png`. Realistic hand test: analysis
still plate-reuse (moving_bg=False, mask found), LaMa plates
computed (2 runs); full-video regression run was cut short for
cheena's wrap-up — re-run before/after deploy and view 1.9s/2.8s
frames. Honest limits: fill on very busy texture is still
smoother than the surroundings (no text/artifact, but a soft
area can show); moving-background videos remain the slow path
(LaMa keyframes); an object crossing a full-box mask in legacy
mode can soften inside the box. MAT/ZITS not adopted: no
maintained small ONNX export found that beats LaMa within 1GB;
quantized LaMa (37MB int4/int8) constant-folds to fp32 at load,
so RAM saving is download-only.

## Hybrid v5 — speed/quality balance (2026-12-18)

Live failure: LaMa-everywhere (v4) on Cloady 0.5vCPU/1GB reached
only 26% after 497s on the realistic 5s hand video (~30min
projected). Diagnosis (instrumented local run, same box
x=0.60,y=0.80,w=0.40,h=0.19): plate reuse was NOT running. At
frame 0 the strip-width stale check read the hand span as 393px
vs reference 243px (static-ring diff exactly 0 — background had
not changed), recomputed plates; that recompute overwrote the
median template with the current frame first, so object
extraction saw zero diff and extracted no segment; frame 1
"object arrived" staled again and reuse fell to legacy for the
whole job: **22 AI runs instead of 2**. Per-run live cost from
that job ~40s LaMa vs ~8s MI-GAN (MI-GAN: 82s single on blitz,
~195s for 2 concurrent on Cloady, same 22-run legacy path).

Fixes:
- **Plate-stale only on real background change** (static-ring
  diff / scene cut). Object shape/arrival no longer stales:
  segment shifts to the tracked position, front object keeps
  original pixels. Recompute computes plates before updating
  the median template; segment extraction is skipped if the
  "object" reads as >40% of crop (old-scene median after a cut).
- **Strip centre = largest contiguous run**, not span of all
  hits (wide-crop span misplaced the segment).
- **Front-object gate**: dynamic-map + 5x5 opening. The median
  template is built from downscaled samples, so sharp static
  logo text edges diffed >28 against the blurred median and
  were restored as a readable logo ghost; a real front object
  is dynamic and a solid blob, logo text is static/thin.
- **Hybrid engine** (`INPAINT_ENGINE=auto`, force still works
  with lama|migan|opencv): LaMa only when box <=3% of frame
  (`LAMA_MAX_BOX_FRAC`) AND estimated AI runs <=3
  (`LAMA_MAX_AI_RUNS`) — photo, small logo on static background
  (plate reuse, ~2 runs). Large box or many keyframe runs ->
  MI-GAN with all v4 quality fixes. Thresholds from measured
  boxes: cheena/multiscene small logo ~1.2-1.9% of frame,
  realistic large box 7.4-9.2%; 3 LaMa runs ~2min live is the
  "full fast" budget. Both sessions cached, inference
  serialized; sessions stay loaded between plates/jobs
  (`AI_KEEP_LOADED=0` restores unload for 512MB hosts) —
  unloading forced a 208MB LaMa session reload per recompute
  and killed a parallel job's session.
- Health `engine` now reports `hybrid-auto` in auto mode; job
  stats carry chosen `engine`, `est_ai_runs`, `box_frac`.

Proof (local, CPU-throttled; ratios are the measure):
- Realistic 5s 720x1280, live box: **reuse, 2 AI runs,
  0 recomputes, MI-GAN, 40-42s local** (legacy MI-GAN same box
  225.7s/22 runs; LaMa legacy ~30min projected live). Live
  estimate: 2 MI-GAN runs + decode/encode, well under the
  82s blitz / ~195s 2-concurrent Cloady legacy numbers —
  target <2-3min single job with large margin. 150/150
  frames, 720x1280, 30fps, 5.000s, audio MD5 identical.
  Frames 1.9s/2.8s viewed: logo gone, no text ghost, hand
  sharp original; small known artifact where the arm was
  fully hidden behind the opaque logo (arm notch/white mark
  at 2.8s — that hidden part is AI-guessed).
  Proof: `proof/realistic-hybrid-v5.mp4`,
  `proof/realistic-hybrid-v5-1.9.png`, `-2.8.png`.
- Multi-scene 4.5s (small logo, moving bg, est 14 runs):
  auto -> MI-GAN legacy, 15 runs, 144s local throttled
  (LaMa would be 15 x ~40s live = ~10min+). Frames
  0.7/2.2/3.8s viewed: logo text ghost gone in all 3 scenes
  with v4 fixes; fill area is softer than surroundings on
  busy texture (honest limit, no ajeeb text nishan).
  108/108 frames, 480x854, 24fps, 4.500s, audio MD5 same.
  Proof: `proof/multiscene-hybrid-v5.mp4`,
  `proof/multiscene-migan-v4-*.png`.
- Small-box photo path: auto -> LaMa, 1 run, 27.1s local
  throttled incl. session load. `proof/smallbox-lama-photo.png`.
- Peak RSS local: realistic job ~606MB, multi-scene ~644MB,
  LaMa photo ~599MB (process peak incl. kept-loaded session;
  under the 1GB host, but 2 parallel jobs + both sessions
  cached must be live-measured — do not claim proven).

## Full-fast v6 (2026-12-18, no quality loss)

Cheena: live 93.6s for the realistic 5s video is too slow.
Profiled locally (throttled, ratios matter): total 40.6s =
AI plates 21.2s (2 MI-GAN runs, 52%), per-frame reuse work
12.9s, analysis 3.1s, encode pass 2.3s, decode/write ~1.2s.

Cuts, all quality-neutral:
- Per-frame reuse float work only inside the changed
  sub-rectangle (was whole 458x426 context crop); strip centres
  computed only in the edge bands; dynamic-map dilations
  precomputed once (were redone every frame); segment shift
  quantized to whole px + shifted fill cached.
  clean_crop 12.9s -> 3.7s per 150 frames.
- Analysis: cap.grab() skip for non-sample frames, half-res
  variance for large crops (mask dilated 9px after, edge
  precision unaffected), cheaper gray downscale. 3.1s -> 2.1s.
- ONNX intra-op threads 1 -> 2 (`AI_THREADS`): MI-GAN run
  8.9-10.1s -> 7.5-7.9s locally; 4 threads slower.
- Encode preset veryfast -> superfast + x264 threads=2, CRF 15
  unchanged: encode 2.19s -> ~1.5s, SSIM vs veryfast encode
  0.9977, file 1.72MB -> 2.41MB (bigger download is the cost).
  Ultrafast measured 1.19s/2.66MB/SSIM 0.9975 — rejected,
  size/traffic cost not worth ~0.3s.
- Legacy flow at half res scaled up; legacy blend sub-rect only.
- Rejected after measuring: int8-quantized MI-GAN (slower,
  13.2-13.7s/run, fill diff p99=19), context margin 150->64
  (24.1s but rectangular arm artifact at 2.8s; margin 96 fell
  to legacy), AI_MAX_DIM 256/320 (no clear gain, MI-GAN
  resizes to 512 internally).

Proof (local throttled): realistic 5s **40.6s -> 28.8-29.0s
(~29% faster)**, 150/150, 720x1280, 30fps, 5.000s, audio MD5
identical, frames 1.9s/2.8s viewed (logo gone, hand sharp,
same small arm notch as v5 where it was hidden behind the
logo), frame diff vs live v5 output mean 0.71-0.75/255,
p99 4-5 (encode-preset noise only). Multi-scene 4.5s
**144s -> 118s**, 108/108, audio MD5 identical, no text
ghost. Peak RSS 642MB (<1GB; 2 parallel jobs share sessions,
inference serialized — live-measure, do not claim proven).
Proof: `proof/realistic-fast-v6.mp4`, `proof/fast-v6-*.png`,
`proof/multiscene-fast-v6.mp4`.

Live estimate: 93.6s x (29.0/40.6) ≈ **~67s** for the realistic
5s job single; AI plates remain ~65% of the remaining time
and are the floor on 0.5 vCPU without quality loss.

## Long-video timeout + speed (2026-12-18)

Cheena got "Bohat time lag gaya — server slow hai" again on a
long video (live frontend had a 20-min poll cutoff). Fixes,
not yet deployed (parent deploys):

Frontend (`public/index.html`):
- NO poll cutoff ever: polling continues until server says
  done/error, however long the video. Progress + elapsed
  m:ss (h:mm:ss past an hour) + "page khula rakho" hint.
- Transient poll failures (network drop, 5xx, non-JSON during
  restart, job 404 while resuming) retry with backoff
  (2s -> 30s cap) instead of killing the job UI; only a
  server-reported job error is terminal.
- Result download retries with backoff (8 attempts); saved
  job id resumes after reload (existing).

Backend (`app.py`):
- Background-motion check now uses ADJACENT frame pairs
  (3 frames apart, 4 seeks) on long videos. Distant samples
  on a 60s video are seconds apart, so a moving hand covered
  most of the ring and static background was misread as
  moving_bg -> slow legacy for the whole job (measured).
  Short videos keep distant-sample pairs (extra seeks cost
  ~10s local throttled, measured and reverted for them).
- Frequent plate recomputes (scene cuts every few seconds)
  fall back to legacy after 2 short gaps (<=180 frames) or
  8 recomputes; legacy AI-run cap now applies even when the
  job starts in reuse (keyframe interval from total frames),
  so a mid-job fallback cannot inherit every-8-frames AI.
- Legacy path works only on changed sub-rectangle + 48px
  context (flow/warp/gate), skips flow on scheduled
  keyframes, ring gate at half res.
- Progress monotonic (job layer clamps); chunked encode
  reports ffmpeg frame progress (clean 80% + encode 20% of
  each chunk) so % never stalls through encode.

Proof (local throttled ~1 core; live 0.5 vCPU same order):
- 63s multi-scene/moving (looped 4.5s test, cuts every
  1.5s — harsher than real): completes, 1512 frames,
  480x854, 24fps, 63.30s, audio MD5 identical, logo gone
  in viewed frames (1/30/60s), peak RSS 664MB. BUT 460.6s
  local (~7.7 min per minute of video): 54 AI runs because
  every scene cut + warp gate forces a keyframe. Honest
  floor: truly moving/multi-scene long video on 0.5 vCPU
  takes roughly 5-8x its duration; no timeout will kill
  it now, but it is not fast.
- 60s static-bg loop (cuts every 5s from looping): 1800
  frames, 720x1280, 60.26s, audio MD5 identical, peak
  670MB, 413.5s local, 19 AI runs (reuse -> legacy
  fallback). A truly static single-scene long video stays
  in reuse at 2 AI runs total; per-frame cost dominates.
- Realistic 5s regression: reuse, 2 AI runs, 29.2s local
  (= v6 28.8-29.0s), 150/150, frame 1.9s viewed clean.
Proof: `proof/long63-multiscene-cleaned.mp4`,
`proof/long60-static-cleaned.mp4`, `proof/long63-*.png`,
`proof/long60-32.png`, `proof/realistic-longfix.mp4`.
Test inputs: `test/long60-static.mp4`,
`test/long63-multiscene.mp4` (looped existing assets).
