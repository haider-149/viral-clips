#!/usr/bin/env python3
"""
Viral Clips — free local WayinVideo-style AI clip maker.
Paste a YouTube URL (or upload a video file) -> get 9:16 vertical clips
with word-by-word captions and a heuristic virality score.

100% free, no API keys, all processing local (CPU).
Stack: Flask + yt-dlp + faster-whisper (base, int8, CPU) +
opencv-python-headless (face-tracked smart reframe) + ffmpeg.
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
DOWNLOADS = BASE_DIR / "downloads"
CLIPS_DIR = BASE_DIR / "clips"
MODEL_DIR = BASE_DIR / "models"
DOWNLOADS.mkdir(exist_ok=True)
CLIPS_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ---- limits (keep CPU/disk sane on a small VM) ---------------------------
MAX_VIDEO_SECONDS = 30 * 60          # refuse videos longer than 30 min
JOB_TIMEOUT_SECONDS = 60 * 60        # hard cap per job (1 hour)
MAX_UPLOAD_MB = 1024
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base")  # "tiny" if base too slow

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

JOBS = {}  # job_id -> dict(status, progress, log[], clips[], error)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def log(job, msg):
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    job["log"].append(line)
    print(line, flush=True)


def run(cmd, timeout=600, **kw):
    return subprocess.run(cmd, capture_output=True, text=True,
                          timeout=timeout, **kw)


def ffprobe_json(path):
    r = run(["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", "-show_streams", str(path)], timeout=60)
    return json.loads(r.stdout)


def fmt_time(s):
    s = max(0, int(s))
    return f"{s // 60:02d}:{s % 60:02d}"


# --------------------------------------------------------------------------
# step 1 — download (yt-dlp) or accept upload
# --------------------------------------------------------------------------
def download_youtube(url, outdir, job):
    """Returns (video_path, title, duration_s). Raises RuntimeError on failure."""
    # run yt-dlp as a module (the binary is only inside the venv, not on PATH)
    # YouTube intermittently bot-checks the default (web) client
    # ("Sign in to confirm you're not a bot"). Retrying with a different
    # player client usually gets through — no login/cookies involved.
    # skip=dash avoids the DASH/SABR manifests that fail here with
    # "The page needs to be reloaded" (progressive formats work fine).
    ytdlp_base = [sys.executable, "-m", "yt_dlp",
                  "--extractor-args", "youtube:skip=dash"]
    client_args = [
        [],  # default
        ["--extractor-args", "youtube:player_client=android,web"],
        ["--extractor-args", "youtube:player_client=ios,web"],
        ["--extractor-args", "youtube:player_client=tv,web"],
    ]
    info = None
    last_err = ""
    for extra in client_args:
        # 1) probe metadata first (fast, lets us reject early)
        r = run(ytdlp_base + extra + ["--no-playlist", "--dump-json",
                                 "--no-warnings", url], timeout=120)
        if r.returncode == 0:
            try:
                info = json.loads(r.stdout)
                break
            except json.JSONDecodeError:
                last_err = "bad metadata response"
                continue
        last_err = (r.stderr or "").strip()
        log(job, f"  probe with {extra or 'default client'} failed, retrying…")
    if info is None:
        raise RuntimeError(f"Could not read this YouTube link "
                           f"(YouTube bot-check / network): {classify_yt_error(last_err)}")
    title = info.get("title") or "video"
    duration = info.get("duration") or 0
    if duration > MAX_VIDEO_SECONDS:
        raise RuntimeError(
            f"Video is {duration // 60} min — this free local version caps "
            f"at {MAX_VIDEO_SECONDS // 60} min (CPU/time limits).")
    log(job, f"Video found: {title!r} ({fmt_time(duration)})")

    out_tpl = str(outdir / "source.%(ext)s")
    dl_ok = False
    # Prefer H.264 (avc) — OpenCV's bundled ffmpeg cannot decode AV1/VP9
    # reliably, and face tracking needs decodable frames. Fall back to any
    # codec if no avc format exists at <=720p.
    fmt = ("bv*[height<=720][vcodec^=avc]+ba/"
           "b[height<=720][vcodec^=avc]/"
           "bv*[height<=720]+ba/b[height<=720]/b")
    for extra in client_args:
        r = run(ytdlp_base + extra + ["--no-playlist", "-f", fmt,
                 "--merge-output-format", "mp4", "-o", out_tpl,
                 "--no-warnings", url], timeout=900)
        if r.returncode == 0:
            dl_ok = True
            break
        last_err = (r.stderr or "").strip()
        log(job, f"  download with {extra or 'default client'} failed, retrying…")
    if not dl_ok:
        raise RuntimeError(f"Download failed: {classify_yt_error(last_err)}")
    files = sorted(outdir.glob("source.*"))
    files = [f for f in files if f.suffix.lower() in (".mp4", ".mkv", ".webm")]
    if not files:
        raise RuntimeError("Download finished but no video file was produced.")
    return files[0], title, duration


def classify_yt_error(stderr):
    """Human-readable cause from yt-dlp stderr (stderr only — never the JSON)."""
    low = stderr.lower()
    if "private video" in low:
        return "Video is private — cannot download."
    if "age" in low and ("confirm" in low or "restrict" in low):
        return "Age-restricted / login-required video — cannot download."
    if "not a bot" in low or "sign in to confirm" in low:
        return ("YouTube asked for a bot check ('Sign in to confirm you're not "
                "a bot') on every retry. Try again in a few minutes, or try a "
                "different video.")
    if "video unavailable" in low or "removed" in low:
        return "Video is unavailable or removed."
    tail = " ".join(stderr.strip().splitlines()[-2:])
    return tail[:300] if tail else "unknown error"


# --------------------------------------------------------------------------
# step 2 — audio + transcription (faster-whisper, word timestamps)
# --------------------------------------------------------------------------
def extract_audio(video_path, wav_path):
    r = run(["ffmpeg", "-y", "-v", "error", "-i", str(video_path),
             "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
             str(wav_path)], timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"Audio extraction failed: {r.stderr[-300:]}")


def transcribe(wav_path, job):
    from faster_whisper import WhisperModel
    log(job, f"Loading Whisper model '{WHISPER_MODEL}' (CPU, int8) — first run downloads ~150 MB…")
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8",
                         download_root=str(MODEL_DIR))
    log(job, "Transcribing with word-level timestamps…")
    segments, _info = model.transcribe(
        str(wav_path), word_timestamps=True, vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500})
    words = []
    for seg in segments:
        for w in (seg.words or []):
            words.append({"start": float(w.start), "end": float(w.end),
                          "text": w.word.strip()})
    words = [w for w in words if w["text"]]
    if not words:
        raise RuntimeError("No speech found in this video — nothing to clip.")
    log(job, f"Transcribed {len(words)} words.")
    return words


# --------------------------------------------------------------------------
# step 3 — virality scoring (HEURISTIC — an indicator, never a guarantee)
# --------------------------------------------------------------------------
HOOK_WORDS = {"how", "why", "what", "secret", "never", "stop", "don't",
              "mistake", "truth", "nobody", "everyone", "actually", "watch",
              "warning", "free", "proven", "shocking", "insane"}
EMOTION_WORDS = {"amazing", "incredible", "shocking", "secret", "truth",
                 "love", "hate", "fear", "powerful", "insane", "crazy",
                 "best", "worst", "free", "proven", "unbelievable", "brutal",
                 "genius", "stupid", "huge", "massive", "impossible"}
NUM_RE = re.compile(r"\d")


def score_window(win_words, total_words, start, end):
    """Score one candidate window 0-100. Pure heuristic."""
    if not win_words:
        return 0.0
    text = " ".join(w["text"] for w in win_words)
    low = text.lower()
    toks = re.findall(r"[a-z']+", low)
    score = 0.0
    # 1) hook words in the first ~6 words (+20)
    first = set(toks[:6])
    hook_hits = len(first & HOOK_WORDS)
    score += min(20, hook_hits * 10)
    if "?" in text or toks[:3] and toks[0] in ("how", "why", "what", "when", "where"):
        score += 8
    # 2) numbers / stats (+15 max)
    score += min(15, len(NUM_RE.findall(text)) * 5)
    # 3) emotional words (+15 max)
    score += min(15, sum(1 for t in toks if t in EMOTION_WORDS) * 3)
    # 4) speech density — ideal 2.0–3.0 words/sec (+20)
    dur = max(1.0, end - start)
    wps = len(win_words) / dur
    if 2.0 <= wps <= 3.0:
        score += 20
    elif 1.5 <= wps < 2.0 or 3.0 < wps <= 3.5:
        score += 12
    elif 1.0 <= wps < 1.5:
        score += 6
    # 5) silence penalty — gaps > 2s between words (-5 each, max -20)
    gaps = 0
    for a, b in zip(win_words, win_words[1:]):
        if b["start"] - a["end"] > 2.0:
            gaps += 1
    score -= min(20, gaps * 5)
    # 6) length bonus — a complete thought, not a fragment (+7)
    if len(win_words) >= 40:
        score += 7
    return max(0.0, min(100.0, score))


def pick_clips(words, duration, target_len, num_clips, job):
    """Sliding windows, scored, de-duplicated (max ~50% overlap)."""
    step = 5.0
    cands = []
    t = 0.0
    while t + 10 < duration:  # need at least 10s of speech
        end = min(duration, t + target_len)
        win = [w for w in words if w["start"] >= t and w["end"] <= end]
        if len(win) >= 15:  # need real speech
            s = score_window(win, len(words), t, end)
            cands.append({"start": t, "end": end, "score": s, "words": win})
        t += step
    if not cands:
        raise RuntimeError("Not enough continuous speech to make a clip.")
    cands.sort(key=lambda c: c["score"], reverse=True)
    picked = []
    for c in cands:
        overlap = any(not (c["end"] <= p["start"] + target_len * 0.5 or
                           c["start"] >= p["end"] - target_len * 0.5)
                      for p in picked)
        if not overlap:
            picked.append(c)
        if len(picked) >= num_clips:
            break
    picked.sort(key=lambda c: c["start"])
    log(job, f"Scored {len(cands)} windows, kept top {len(picked)}.")
    return picked


def make_title(win_words):
    """AI-style title: first striking phrase of the transcript."""
    text = " ".join(w["text"] for w in win_words).strip()
    # prefer a clause containing a hook/emotion word
    clauses = re.split(r"[.!?,;:]\s+", text)
    for cl in clauses:
        low = cl.lower()
        if any(w in low for w in HOOK_WORDS | EMOTION_WORDS) and len(cl) > 12:
            t = cl.strip()
            break
    else:
        t = clauses[0] if clauses else text
    t = t[:60].strip()
    if t:
        t = t[0].upper() + t[1:]
    return t or "Untitled clip"


# --------------------------------------------------------------------------
# step 4 — smart reframe (face-tracked 9:16 crop) + captions
# --------------------------------------------------------------------------
def face_centers(video_path, start, end, job):
    """Sample 1 frame/sec, Haar face detect, return {sec: center_x or None}."""
    import cv2
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    centers = {}
    sec = int(math.floor(start))
    last = width / 2
    while sec <= end:
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
        ok, frame = cap.read()
        if not ok or frame is None:
            sec += 1
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (640, int(640 * gray.shape[0] / gray.shape[1])))
        faces = cascade.detectMultiScale(small, 1.1, 4, minSize=(60, 60))
        if len(faces):
            fx, _fy, fw, _fh = max(faces, key=lambda f: f[2] * f[3])
            cx = (fx + fw / 2) * (width / small.shape[1])
            last = cx
            centers[sec] = cx
        else:
            centers[sec] = None
        sec += 1
    cap.release()
    # fill gaps with last known, then smooth (5-sample moving average)
    filled, last = [], width / 2
    face_hits = 0
    for sec in range(int(math.floor(start)), int(math.floor(end)) + 1):
        v = centers.get(sec)
        if v is None:
            v = last
        else:
            face_hits += 1
        last = v
        filled.append(v)
    sm = []
    for i, v in enumerate(filled):
        lo, hi = max(0, i - 2), min(len(filled), i + 3)
        sm.append(sum(filled[lo:hi]) / (hi - lo))
    return sm, width, face_hits


def crop_x_expression(centers, crop_w, src_w, clip_start):
    """Nested-if ffmpeg expression: x(t) follows the smoothed face centre."""
    half = crop_w / 2
    max_x = src_w - crop_w
    xs = []
    for c in centers:
        xs.append(int(min(max(0, c - half), max_x)))
    # build from the last bucket backwards: if(lt(t,1),x0,if(lt(t,2),x1,...))
    expr = str(xs[-1])
    for i in range(len(xs) - 2, -1, -1):
        expr = f"if(lt(t,{i + 1}),{xs[i]},{expr})"
    return expr


def write_ass(words, start, end, ass_path):
    """Word-group captions (<=3 words / ~1.2s per line), ASS with exact PlayRes."""
    groups = []
    cur, cur_start = [], None
    for w in words:
        if w["start"] < start or w["end"] > end:
            continue
        if cur_start is None:
            cur_start = w["start"]
        cur.append(w)
        span = w["end"] - cur_start
        if len(cur) >= 3 or span >= 1.2:
            groups.append((cur_start, w["end"], " ".join(x["text"] for x in cur)))
            cur, cur_start = [], None
    if cur:
        groups.append((cur_start, cur[-1]["end"], " ".join(x["text"] for x in cur)))

    def ts(t):
        t = max(0.0, t - start)
        h = int(t // 3600); m = int((t % 3600) // 60); s = t % 60
        return f"{h}:{m:02d}:{s:05.2f}"

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 720",
        "PlayResY: 1280",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        # 720x1280 output, PlayRes matches video -> Fontsize is exact pixels.
        # 64px bold yellow, black outline, bottom-centre.
        # NOTE: ASS colours are &HAABBGGRR — yellow is &H0000FFFF (BB=00,GG=FF,RR=FF).
        "Style: Default,DejaVu Sans,64,&H0000FFFF,&H000000FF,&H00000000,"
        "&H80000000,-1,0,0,0,100,100,0,0,1,4,0,2,40,40,140,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text",
    ]
    for gs, ge, text in groups:
        text = text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
        lines.append(f"Dialogue: 0,{ts(gs)},{ts(ge)},Default,,0,0,0,,{text}")
    ass_path.write_text("\n".join(lines), encoding="utf-8")


def render_clip(video_path, clip, out_path, job):
    """Crop to 9:16 with face-tracked x, burn captions, 720x1280."""
    info = ffprobe_json(video_path)
    vstream = next(s for s in info["streams"] if s["codec_type"] == "video")
    src_w, src_h = int(vstream["width"]), int(vstream["height"])
    start, end = clip["start"], clip["end"]
    dur = end - start

    centers, _w, face_hits = face_centers(video_path, start, end, job)
    log(job, f"  face tracking: speaker found in {face_hits}/{len(centers)}s" if face_hits else
             "  no face found — centre crop fallback")

    target_w, target_h = 720, 1280
    if src_w / src_h > 9 / 16:  # landscape -> crop width, full height
        crop_w = int(src_h * 9 / 16 // 2 * 2)  # even
        crop_h = src_h
        x_expr = crop_x_expression(centers, crop_w, src_w, start)
        vf = (f"crop={crop_w}:{crop_h}:x='{x_expr}':y=0,"
              f"scale={target_w}:{target_h}")
    else:  # portrait/square -> crop height, full width
        crop_w = src_w
        crop_h = int(src_w * 16 / 9 // 2 * 2)
        y0 = max(0, (src_h - crop_h) // 2)
        vf = f"crop={crop_w}:{crop_h}:x=0:y={y0},scale={target_w}:{target_h}"

    ass_path = out_path.with_suffix(".ass")
    write_ass(clip["words"], start, end, ass_path)
    vf += f",subtitles='{ass_path}':fontsdir='/usr/share/fonts'"

    cmd = ["ffmpeg", "-y", "-v", "error",
           "-ss", str(start), "-to", str(end), "-i", str(video_path),
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart", str(out_path)]
    r = run(cmd, timeout=1200)
    if r.returncode != 0 or not out_path.exists():
        raise RuntimeError(f"Clip render failed: {r.stderr[-400:]}")
    return out_path


# --------------------------------------------------------------------------
# job runner
# --------------------------------------------------------------------------
def run_job(job_id, url, upload_path, clip_len, num_clips):
    job = JOBS[job_id]
    jobdir = DOWNLOADS / job_id
    jobdir.mkdir(exist_ok=True)
    outdir = CLIPS_DIR / job_id
    outdir.mkdir(exist_ok=True)
    deadline = time.time() + JOB_TIMEOUT_SECONDS
    try:
        if upload_path:
            video_path = jobdir / "source.mp4"
            shutil.copy(upload_path, video_path)
            info = ffprobe_json(video_path)
            duration = float(info["format"]["duration"])
            title = re.sub(r"^upload_[0-9a-f]{8}_", "", Path(upload_path).stem)
            log(job, f"Uploaded file: {title} ({fmt_time(duration)})")
            if duration > MAX_VIDEO_SECONDS:
                raise RuntimeError(
                    f"Video is {duration // 60:.0f} min — cap is "
                    f"{MAX_VIDEO_SECONDS // 60} min.")
        else:
            video_path, title, duration = download_youtube(url, jobdir, job)
        job["progress"] = 15
        job["title"] = title

        wav_path = jobdir / "audio.wav"
        log(job, "Extracting audio (16 kHz mono)…")
        extract_audio(video_path, wav_path)
        job["progress"] = 25

        words = transcribe(wav_path, job)
        job["progress"] = 50

        log(job, f"Scoring {clip_len}s windows (heuristic virality score)…")
        picked = pick_clips(words, duration, clip_len, num_clips, job)

        clips_meta = []
        for i, clip in enumerate(picked, 1):
            if time.time() > deadline:
                raise RuntimeError("Job timed out (1 hour cap).")
            title_i = make_title(clip["words"])
            log(job, f"Clip {i}/{len(picked)}: {fmt_time(clip['start'])}–"
                     f"{fmt_time(clip['end'])} · score {clip['score']:.0f} · "
                     f"{title_i!r}")
            job["progress"] = 50 + int(50 * i / len(picked))
            out_path = outdir / f"clip{i:02d}_{int(clip['start'])}s.mp4"
            render_clip(video_path, clip, out_path, job)
            probe = ffprobe_json(out_path)
            vs = next(s for s in probe["streams"] if s["codec_type"] == "video")
            has_audio = any(s["codec_type"] == "audio" for s in probe["streams"])
            clips_meta.append({
                "file": out_path.name,
                "title": title_i,
                "score": round(clip["score"], 1),
                "start": round(clip["start"], 1),
                "end": round(clip["end"], 1),
                "duration": round(float(probe["format"]["duration"]), 1),
                "width": int(vs["width"]), "height": int(vs["height"]),
                "has_audio": has_audio,
            })
        job["clips"] = clips_meta
        job["status"] = "done"
        job["progress"] = 100
        log(job, f"Done — {len(clips_meta)} clips ready.")
    except Exception as e:  # noqa: BLE001 — surface any failure in the UI
        job["status"] = "error"
        job["error"] = str(e)
        log(job, f"ERROR: {e}")
    finally:
        # keep the downloaded source for the session, it is under downloads/
        pass


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    from flask import render_template
    return render_template("index.html")


@app.route("/api/jobs", methods=["POST"])
def create_job():
    url = (request.form.get("url") or "").strip()
    clip_len = int(request.form.get("clip_length", 45))
    num_clips = int(request.form.get("num_clips", 3))
    clip_len = min(60, max(30, clip_len))
    num_clips = min(5, max(1, num_clips))
    upload_path = None
    f = request.files.get("file")
    if f and f.filename:
        tmp = DOWNLOADS / f"upload_{uuid.uuid4().hex[:8]}_{f.filename}"
        f.save(tmp)
        upload_path = str(tmp)
    if not url and not upload_path:
        return jsonify({"error": "Paste a YouTube URL or upload a video file."}), 400
    if url and not re.search(r"(youtube\.com|youtu\.be)", url):
        return jsonify({"error": "That does not look like a YouTube URL."}), 400
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "running", "progress": 5, "log": [],
                    "clips": [], "error": None, "title": None}
    threading.Thread(target=run_job,
                     args=(job_id, url, upload_path, clip_len, num_clips),
                     daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/api/jobs/<job_id>")
def job_status(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "Unknown job."}), 404
    return jsonify(job)


@app.route("/clips/<job_id>/<filename>")
def serve_clip(job_id, filename):
    return send_from_directory(CLIPS_DIR / job_id, filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    print(f"Viral Clips running on http://0.0.0.0:{port} — "
          f"Whisper model: {WHISPER_MODEL}", flush=True)
    app.run(host="0.0.0.0", port=port, threaded=True)
