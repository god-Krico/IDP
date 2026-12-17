# Precast Tunnel Segment — Construction Monitor

Computer vision-based monitoring of **progress, productivity and safety** in
precast tunnel ring segment casting.

CE491 Interdisciplinary Design Project · Team 4 · in partnership with
**Afcons Infrastructure Ltd.**, Afcons Casting Yard, Mahape, Navi Mumbai.

The system turns ordinary CCTV and timelapse footage from the casting shed into
three things a project manager can act on: a digital time-cycle sheet, a Lean
productivity breakdown per mould, and a safety event log.

![Dashboard](dash.png)

## Live demo

| | Link |
|---|---|
| **Project site** | <https://god-krico.github.io/IDP/> |
| **Sample footage** | <https://huggingface.co/datasets/god-Krico/idp-footage> |
| **Live dashboard** | Hugging Face Space — see [Deploying the dashboard](#deploying-the-dashboard) |

**Quick demo for a viewer:** open the dashboard → sidebar → **🎬 Load sample
footage** → pick `TLC5.MP4` (1.3 min, the fastest) → raise **Frame Sample
Interval** to ~30 → run an analysis. The hosted app is CPU-only, so a short
clip with a coarse interval keeps the wait to a few minutes.

---

## Showcase site

A static project site lives in [`site/`](site/) and deploys to GitHub Pages on
every push to `main` (see `.github/workflows/deploy-site.yml`). Being static, it
is always live and never sleeps.

To preview it locally:

```bash
cd site
python -m http.server 8000     # then open http://localhost:8000
```

---

## Dashboard

```bash
git clone https://github.com/god-Krico/IDP.git
cd IDP
pip install -r requirements.txt
streamlit run dashboard.py
```

Model weights download automatically from HuggingFace on first launch. Set
`HF_REPO` and `HF_TOKEN` as environment variables, or add them to
`.streamlit/secrets.toml`:

```toml
[models]
HF_REPO  = "your-org/your-model-repo"
HF_TOKEN = "hf_..."
```

A GPU is strongly recommended — four models run per frame, so CPU-only inference
over a long video is slow. Raise **Frame Sample Interval** in the sidebar to
trade temporal resolution for speed.

### Deploying the dashboard

The live dashboard runs as a **Docker Space on Hugging Face** (free CPU tier:
2 vCPU, 16 GB RAM). The `Dockerfile` builds it; the
`sync-hf-space.yml` workflow mirrors `main` to the Space on every push, and the
Space rebuilds itself.

One-time setup:

1. **Create the Space** — <https://huggingface.co/new-space> → name
   `idp-dashboard`, SDK **Docker** (blank template), hardware **CPU basic
   (free)**, visibility **Public**.
2. **Space secrets** — Space → *Settings → Variables and secrets*, add two
   secrets: `HF_REPO` (the model-weights repo, e.g. `god-Krico/idp-models`) and
   `HF_TOKEN` (a token that can read it).
3. **Connect GitHub** — in this GitHub repo, *Settings → Secrets and variables →
   Actions*: add secret `HF_TOKEN` (a Hugging Face token with **write** access)
   and, under *Variables*, `HF_SPACE` = `god-Krico/idp-dashboard`.
4. **Deploy** — *Actions → Deploy dashboard to Hugging Face Space → Run
   workflow*. The first build takes ~10 minutes; later pushes to `main` redeploy
   automatically.

The dashboard is then at `https://huggingface.co/spaces/god-Krico/idp-dashboard`.
Free Spaces sleep after 48 hours without visitors — open the link a minute
before a demo so it can wake up.

To run the same container anywhere else:

```bash
docker build -t idp-dashboard .
docker run -p 7860:7860 -e HF_REPO=your-org/your-model-repo -e HF_TOKEN=hf_... idp-dashboard
```

### Try it on the sample footage

Seven casting-cycle recordings (23 GB, ~43 minutes of yard time) are hosted
publicly at [god-Krico/idp-footage](https://huggingface.co/datasets/god-Krico/idp-footage).
In the sidebar, press **🎬 Load sample footage** — all of them register at once
and stream with no download, and the demo video **`TLC1.MP4`** is preselected.
The file list is read from the repo, so footage added later appears automatically.

| File | Frames | Duration | Size |
|---|---|---|---|
| **`TLC1.MP4`** ⭐ *demo* | 14,374 | 8.0 min | 4.19 GB |
| `TLC2.MP4` | 13,934 | 7.7 min | 4.19 GB |
| `TLC3.MP4` | 12,053 | 6.7 min | 4.19 GB |
| `TLC4.MP4` | 14,025 | 7.8 min | 4.19 GB |
| `TLC5.MP4` | 2,270 | 1.3 min | 0.68 GB |
| `TLC6.MP4` | 15,240 | 8.5 min | 4.19 GB |
| `TLC7.MP4` | 5,985 | 3.3 min | 1.59 GB |

`TLC1.MP4` is the featured demo recording — a full casting cycle. It is also
8 minutes of 30 fps footage, so a complete pass over every frame is a long job;
raise **Frame Sample Interval** in the sidebar to trade temporal resolution for
speed. `TLC5.MP4` (1.3 min) is the fastest file if you just want to smoke-test
the pipeline.

---

## Features

### Stream videos instead of downloading them
Videos are **streamed in place** — no download. Both supported hosts serve HTTP
byte ranges, and the camera writes the MP4 `moov` atom at the front of the file,
so `cv2.VideoCapture` opens the URL directly and the processors need no changes.

This matters because the footage is timelapse: the camera cannot exploit
temporal redundancy between frames, so it writes ~70 Mbps. A 7-minute clip is
4.2 GB. Streaming reads only the bytes the decoder consumes.

| Host | Use it? |
|---|---|
| **Hugging Face** | **Recommended.** CDN-backed, no anonymous download quota, so a multi-GB file stays reachable indefinitely. The repo must be public to stream. |
| **Google Drive** | Fine for short clips and ad-hoc links. Google caps daily downloads per public file; multi-GB files exhaust that cap fast, taking the file offline for everyone for ~24 hours. |

Use `upload_video.py` to put footage on Hugging Face and get its streaming URL:

```bash
python upload_video.py TLC1.MP4 --repo your-org/casting-yard-videos
```

**On Drive's quota:** when it trips, Drive still answers *ranged* requests with
real bytes but returns a "Quota exceeded" HTML page to un-ranged ones — which is
exactly the request FFmpeg makes first. So a naive health check reports the link
as fine while streaming fails. The dashboard probes the way FFmpeg does and
reports the quota explicitly, both when registering a source and again
immediately before each analysis.

### Queue a batch
Add several videos to the analysis queue and pick which of the three analyses
each should run. Jobs can be reordered or removed, and the whole batch processes
back-to-back. Stopping mid-batch returns the in-flight job to the front of the
queue rather than losing it.

### Every result is kept
Each finished analysis is archived to `output/runs/<run_id>/` — raw JSON, a
spreadsheet-ready CSV, and any generated imagery — so a new run never overwrites
an older one. The **Results & Downloads** tab browses the history and downloads
any single run, any single file, or everything, as a ZIP.

---

## The three pillars

| Pillar | What it produces |
|---|---|
| **Progress & time-cycle** | Six-stage classification per mould, OCR-derived real timestamps, CSV + Primavera P6 XER export |
| **Worker productivity** | Zone-based Lean VA / NVAN / NVA breakdown, crew balance charts, heatmap and spaghetti diagrams |
| **Safety** | PPE violations, proximity and danger-zone events, logged with the frames that triggered them |

## Models

| Model | Weights | Function |
|---|---|---|
| Mould segmentation | `finetuned_multi.pt` | Instance segmentation — finds the physical mould shapes |
| Phase detection | `phase_detection.pt` | Object detection — classifies the work activity |
| Worker tracker | `proximity_best.pt` | Detection + ByteTrack — finds and follows people |
| Pose estimation | `yolov8n-pose.pt` | 17-keypoint skeleton — detects wrist movement |

Phase detection (YOLO11m) reaches **mAP50 0.980 / mAP50-95 0.946** across the six
production stages on the site-specific validation set. Mould segmentation
(YOLOv8n-seg) reaches a mask **mAP50-95 of 0.995**.

---

## Layout

| Path | Purpose |
|---|---|
| `dashboard.py` | Streamlit UI — four tabs, sidebar controls, queue |
| `video_processor.py` | Progress pipeline |
| `productivity_processor.py` | Productivity pipeline |
| `safety_processor.py` | Safety pipeline |
| `mould_detector.py`, `mould_tracker.py` | Mould localisation and stage tracking |
| `timestamp_ocr.py` | Reads timestamps burned into the frame |
| `gdrive.py` | Drive link resolution, quota detection, optional download |
| `video_sources.py` | Streaming source registry (Hugging Face + Drive) |
| `upload_video.py` | Upload footage to Hugging Face, print its streaming URL |
| `job_queue.py` | Sequential analysis queue |
| `runs.py` | Run archiving, CSV flattening, ZIP bundling |
| `config.py` | Class names, colours, thresholds |
| `Dockerfile` | Container for the live dashboard (Hugging Face Space) |
| `site/` | Static showcase site (GitHub Pages) |

---

## Team

Karan Satarkar (23B0708) · Aditya Patil (23B0720) · Dibyanshu Dash (23B0725) ·
Ashwin Mankar (23B0726) · Vishal Patel (23B0745)

**Project Supervisor:** Prof. Varun Kumar Reja
**Industry Mentor:** Dr. Guru Raju Pokkunuri
