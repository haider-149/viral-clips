# Viral Clips — free local WayinVideo-style AI clip maker

Paste a YouTube link (or upload a video) → get vertical **9:16 clips (720×1280)**
with word-by-word captions and a heuristic virality score. **100% free, no API
keys, no watermark, everything runs on your own machine.**

## How it works

1. **Download** — `yt-dlp` fetches the video (720p max).
2. **Transcribe** — `faster-whisper` (base model, CPU, int8) with word-level timestamps.
3. **Score** — the transcript is split into 30/45/60 s windows and each gets a
   **heuristic virality score (0–100)**: hook words at the start ("how", "why",
   "secret", "never", questions), numbers/stats, emotional words, speech
   density (words/sec), minus a penalty for long silences. Top windows are kept
   (de-duplicated so clips don't overlap). The score is an **indicator, never a
   guarantee** — it is labelled as such in the UI.
4. **Smart reframe** — OpenCV Haar face detection samples the frame every
   second; the 9:16 crop's x-position follows the smoothed face centre so the
   speaker stays in frame. Centre crop is the fallback when no face is found.
5. **Captions** — word-group captions (≤3 words per line) are burned in with
   ffmpeg's `subtitles` filter from a generated ASS file: bold yellow text,
   black outline, bottom-centre, 64 px on the 720×1280 output.
6. **Results** — clip cards with score, AI-style title (first striking phrase),
   start–end times, preview player and MP4 download.

## Run locally

```bash
cd viral-clips
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
# open http://localhost:5000
```

Requirements: Python 3.10+, `ffmpeg`/`ffprobe` on PATH, ~2 GB free disk for
the Whisper model + downloads. First run downloads the Whisper `base` model
(~150 MB) into `models/`.

Environment variables:

| Variable | Default | Notes |
|---|---|---|
| `PORT` | `5000` | web port |
| `WHISPER_MODEL` | `base` | use `tiny` if base is too slow on your CPU |

## Honest limits

- **Slow on CPU.** Transcription + encoding take roughly **1–2× the video
  length**. A 5-minute video ≈ 5–10 minutes of processing. This is *not* the
  30-second generation a paid service advertises.
- **Videos capped at 30 minutes** and jobs at 1 hour (see `MAX_VIDEO_SECONDS`,
  `JOB_TIMEOUT_SECONDS` in `app.py`).
- **Face tracking is Haar-cascade based** — decent for a talking head, weak for
  fast cuts, profile faces or multiple speakers.
- **Virality score is a heuristic.** It cannot predict the algorithm.
- **YouTube may block downloads** for age-restricted, private, or
  login-required videos; the UI shows a clear error instead of hanging.
- **English works best.** Whisper `base` handles many languages, but the
  hook/emotion word lists are English-only, so scores are less meaningful for
  other languages.
- RAM: Whisper `base` (int8) needs ~1 GB; keep other heavy apps closed on a
  small VM. If it is too slow, set `WHISPER_MODEL=tiny`.

## Deploy free — Hugging Face Spaces (CPU)

1. Create a Space (SDK: **Docker**, hardware: **CPU basic — free**).
2. Upload this folder (`app.py`, `requirements.txt`, `Dockerfile`, `templates/`).
   Do **not** upload `venv/`, `downloads/`, `clips/` or `models/`.
3. The Space builds the Docker image (ffmpeg included) and serves on port 7860.
   First request downloads the Whisper model (~150 MB) — allow a couple of
   minutes; later requests reuse it while the Space stays warm.

Note: free Spaces sleep when idle and have limited disk — long videos may hit
the limits. Local use is the recommended setup.

## Project layout

```
viral-clips/
  app.py            Flask app + full pipeline (download/transcribe/score/reframe/captions)
  requirements.txt  pinned deps
  Dockerfile        HF Spaces / Docker deploy
  templates/
    index.html      single-page UI (no build step)
  downloads/        per-job source video + audio (gitignored)
  clips/            rendered 9:16 MP4s, per job (gitignored)
  models/           Whisper model cache (gitignored)
```
