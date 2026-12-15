"""Web server: accepts a YouTube link, runs the clipping pipeline in the
background, and serves progress and finished clips to the page."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.background import BackgroundTask

from . import autopilot, config, discover, render, selector, source, trim, youtube

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _resume_saved_jobs()
    autopilot.brain.register_hooks(
        create_job=_autopilot_create_job,
        get_job=lambda jid: dict(_jobs[jid]) if jid in _jobs else None,
        list_jobs=list_jobs,
        pause_job=pause_job,
        resume_job=resume_job,
        delete_job=delete_job,
        set_youtube=_set_youtube,
    )
    autopilot.brain.start()
    try:
        yield
    finally:
        autopilot.brain.stop()


app = FastAPI(title="CLIPMASTER", lifespan=_lifespan)


_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"} | {
    h.strip().lower()
    for h in (os.environ.get("CLIPMASTER_ALLOWED_HOSTS") or os.environ.get("CLIPSMITH_ALLOWED_HOSTS") or "").split(",")
    if h.strip()
}


def _hostname(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):  # [::1]:9000
        return host[1:host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    """Only this computer's own web pages may use the app.

    - Host check (DNS rebinding): a site can point its own name at 127.0.0.1,
      making its requests look same-origin. Requests not addressed to
      127.0.0.1 / localhost are refused, reads included.
    - Origin check (CSRF): browsers send Origin on cross-site POST/DELETE; a
      page on another site must not delete videos, post clips or disconnect
      YouTube. Extra hostnames can be allowed with CLIPMASTER_ALLOWED_HOSTS."""
    if _hostname(request.headers.get("host", "")) not in _LOCAL_HOSTS:
        return JSONResponse({"detail": "Open CLIPMASTER at http://127.0.0.1:9000."}, status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "Request from another website refused."}, status_code=403)
    return await call_next(request)

_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_pause_req: set[str] = set()
# One video at a time; encoding uses every core. Clip-editor re-renders queue here too.
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clipmaster-encode")
_upload_pool = ThreadPoolExecutor(max_workers=1)  # YouTube uploads don't wait behind rendering


class _JobPaused(Exception):
    pass

_YT = re.compile(r"^https?://([\w-]+\.)?(youtube\.com|youtu\.be)/", re.I)


class JobRequest(BaseModel):
    url: str
    clip_count: int = Field(default=5, ge=1, le=15)
    min_len: int = Field(default=30, ge=10, le=900)
    max_len: int = Field(default=60, ge=15, le=900)
    style: str = "yellow"
    layout: str = "auto"
    hook: bool = True
    prompt: str = Field(default="", max_length=300)
    start_time: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    end_time: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    aspect: str = "9:16"
    trim_pauses: bool = True
    highlight_keywords: bool = False  # colour + pop the key word of each caption group
    emoji: bool = False  # with highlight_keywords: add an emoji from a small local map


_JOB_ID = re.compile(r"[0-9a-f]{10}")  # uuid4().hex[:10], see _new_job


def _job_dir(job_id: str) -> Path:
    """A job's folder. Job IDs come from URLs, so anything that isn't exactly a
    generated ID is refused before it can become part of a file path."""
    if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
        raise ValueError("Not a valid job ID.")
    # Belt and braces: resolve the path and confirm it is still inside the jobs folder.
    root = os.path.realpath(config.JOBS_DIR)
    path = os.path.realpath(os.path.join(root, job_id))
    if not path.startswith(root + os.sep):
        raise ValueError("Not a valid job ID.")
    return Path(path)


def _atomic_write_text(target: Path, text: str) -> None:
    """Write text atomically via a temporary file, retrying transient Windows file locks."""
    tmp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(10):
        try:
            tmp.replace(target)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.02 * (attempt + 1))


def _save(job: dict) -> None:
    d = _job_dir(job["id"])
    d.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(d / "job.json", json.dumps(job, ensure_ascii=False, indent=1))


def _update(job_id: str, **fields) -> None:
    with _lock:
        job = _jobs[job_id]
        job.update(fields)
        _save(job)


def _load_existing() -> list[str]:
    to_resume: list[str] = []
    for f in config.JOBS_DIR.glob("*/job.json"):
        try:
            job = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not _JOB_ID.fullmatch(str(job.get("id", ""))):
            continue  # not a job this app created
        job["pause_requested"] = False
        if job.get("status") in ("queued", "running"):
            job["status"] = "queued"
            job["message"] = "Resuming after restart"
            to_resume.append(job["id"])
        for clip in job.get("clips") or []:
            yt = clip.get("youtube")
            if yt and yt.get("status") in ("queued", "uploading"):
                clip["youtube"] = {"status": "error", "error": "The app was closed during the upload. Post it again."}
        _jobs[job["id"]] = job
    return to_resume


def _clock(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def error_code(exc: BaseException) -> str | None:
    """A stable tag for errors the page can offer a fix for."""
    low = str(exc).lower()
    if "confirm you" in low and "not a bot" in low:
        return "bot_check"
    return None


def friendly_error(exc: BaseException) -> str:
    """Turn a pipeline exception (often raw yt-dlp output) into a message for the page."""
    text = _ANSI.sub("", str(exc)).strip()
    text = re.sub(r"^ERROR:\s*", "", text)
    low = text.lower()
    if "getaddrinfo" in low or "failed to resolve" in low or "connection refused" in low or "timed out" in low:
        return "Couldn't reach YouTube. Check your internet connection and try again."
    if error_code(exc) == "bot_check":
        return ("YouTube wants to confirm you're not a bot. Add your YouTube cookies "
                "(takes about a minute) and try again, or download the video yourself and upload the file.")
    if "429" in low or "too many requests" in low:
        return "YouTube is limiting requests from your connection right now. Wait a few minutes and try again."
    text = re.sub(r"^\[\w+\]\s*[\w-]+:\s*", "", text)  # drop yt-dlp's "[youtube] <id>: " prefix
    return text or type(exc).__name__


def _render_bounds(
    clip_start: float,
    clip_end: float,
    words: list,
    duration: float | None,
    range_start: float | None = None,
    range_end: float | None = None,
) -> tuple[float, float]:
    """Pad a clip slightly so its first word isn't cut and the moment can land:
    run on into the pause after the last word (a laugh, a reaction, engine
    noise), never past the video or outside a requested From/To range."""
    start = max(0.0, clip_start - 0.15)
    next_word = next((w.start for w in words if w.start >= clip_end - 0.05), None)
    tail = 1.5 if next_word is None else max(0.3, min(1.5, next_word - clip_end - 0.1))
    end = clip_end + tail
    if duration:
        end = min(end, duration)
    if range_start is not None:
        start = max(start, range_start)
    if range_end is not None:
        end = min(end, range_end)
    return round(start, 3), round(end, 3)


def _save_picks(workdir: Path, clips: list[selector.Clip]) -> None:
    _atomic_write_text(
        workdir / "picks.json",
        json.dumps([asdict(c) for c in clips], ensure_ascii=False),
    )


def _load_picks(workdir: Path) -> list[selector.Clip] | None:
    p = workdir / "picks.json"
    if not p.is_file():
        return None
    try:
        return [selector.Clip(**item) for item in json.loads(p.read_text(encoding="utf-8"))]
    except (OSError, ValueError, TypeError):
        return None


def _run(job_id: str, req: JobRequest) -> None:
    workdir = _job_dir(job_id)

    def check_pause() -> None:
        if job_id in _pause_req:
            raise _JobPaused()

    last = {"pct": -1.0, "msg": "", "at": 0.0}

    def progress(pct: float, message: str) -> None:
        check_pause()
        pct = round(min(pct, 99), 1)
        now = time.monotonic()
        same_stage = message.split(" · ", 1)[0] == last["msg"].split(" · ", 1)[0]
        # Throttle frequent download/Whisper callbacks while keeping live updates smooth.
        if same_stage and abs(pct - last["pct"]) < 0.5 and (now - last["at"]) < 1.5:
            return
        last.update(pct=pct, msg=message, at=now)
        _update(job_id, progress=pct, message=message)

    try:
        with _lock:
            job_snap = dict(_jobs.get(job_id) or {})
        if not job_snap or job_id in _pause_req or job_snap.get("status") == "paused":
            raise _JobPaused()
        _update(job_id, status="running", pause_requested=False, error=None, error_code=None)

        cached_video = _source_video(job_id)
        cached_words = _load_transcript(job_id)
        if cached_video is not None and cached_words is not None and job_snap.get("title"):
            src = source.Source(
                video_path=cached_video,
                title=str(job_snap["title"]),
                duration=float(job_snap.get("duration") or (cached_words[-1].end if cached_words else 0)),
                language="",
                words=cached_words,
                transcript_source=str(job_snap.get("transcript_source") or "whisper"),
                channel=str(job_snap.get("channel") or ""),
            )
            progress(41, "Loaded saved transcript")
        else:
            upload = job_snap.get("upload")
            if upload:
                path = next(workdir.glob("source.*"))
                src = source.from_local_file(path, workdir, progress, title=Path(upload).stem)
            else:
                src = source.download(req.url, workdir, progress)
            _save_transcript(job_id, src.words)
            _update(job_id, title=src.title, duration=src.duration, transcript_source=src.transcript_source, channel=src.channel)

        check_pause()
        clips = _load_picks(workdir) if job_snap.get("selection") else None
        if clips is None:
            progress(42, "Scanning hype & finding the best moments")
            try:
                energy = selector.audio_energy_map(src.video_path)
            except Exception:
                energy = []
            signals = (src.heatmap or []) + energy
            sentences = selector.within(selector.to_sentences(src.words), req.start_time, req.end_time)
            clips, method, warning = selector.select(
                sentences, src.title, req.clip_count, req.min_len, req.max_len, progress,
                prompt=req.prompt, heatmap=signals, source_channel=src.channel,
            ) if sentences else ([], "basic", None)
            if not clips:
                ranged = req.start_time is not None or req.end_time is not None
                where = (
                    f"between {_clock(req.start_time or 0)} and "
                    f"{_clock(req.end_time) if req.end_time is not None else 'the end'} of this video"
                    if ranged else "in this video"
                )
                raise RuntimeError(
                    f"No stretch of speech between {req.min_len} and {req.max_len} seconds was found {where}."
                )
            _save_picks(workdir, clips)
            _update(job_id, selection=method, warning=warning)
        else:
            progress(44, "Loaded saved moment picks")

        existing_clips = list(job_snap.get("clips") or [])
        done: list[dict] = []
        for idx, c in enumerate(existing_clips[:len(clips)]):
            name = f"clip_{idx + 1:02d}"
            if (workdir / f"{name}.mp4").is_file() and (workdir / f"{name}.jpg").is_file():
                done.append(c)
            else:
                break

        for i in range(len(done), len(clips)):
            check_pause()
            clip = clips[i]
            progress(45 + 54 * i / len(clips), f"Rendering clip {i + 1} of {len(clips)}")
            start, end = _render_bounds(
                clip.start, clip.end, src.words, src.duration, req.start_time, req.end_time
            )
            name = f"clip_{i + 1:02d}"
            keep = trim.plan(src.video_path, src.words, start, end) if req.trim_pauses else None
            info = render.render_clip(
                src.video_path, src.words, start, end, workdir, name,
                style=req.style, layout=req.layout, hook=clip.hook if req.hook else None, aspect=req.aspect,
                keep=keep, highlight=req.highlight_keywords, emoji=req.emoji,
            )
            done.append(
                asdict(clip)
                | {
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "length": round(info.get("length", end - start), 1),
                    "video": f"/media/{job_id}/{name}.mp4",
                    "thumb": f"/media/{job_id}/{name}.jpg",
                    "layout": info["layout"],
                    "aspect": req.aspect,
                }
            )
            _update(job_id, clips=list(done))

        # Keep the source video and its transcript so a clip can be re-cut later
        # in the clip editor; both go when the job is deleted.
        _save_transcript(job_id, src.words)
        (workdir / "picks.json").unlink(missing_ok=True)
        for leftover in workdir.glob("source.*"):
            if leftover != src.video_path:
                leftover.unlink(missing_ok=True)
        _update(job_id, status="done", progress=100, message="Done", pause_requested=False)
    except _JobPaused:
        _pause_req.discard(job_id)
        with _lock:
            cur = _jobs.get(job_id)
            cur_msg = (cur or {}).get("message") or "Paused"
        if not cur_msg.startswith("Paused"):
            cur_msg = f"Paused · {cur_msg}"
        _update(job_id, status="paused", pause_requested=False, message=cur_msg)
    except Exception as exc:
        if job_id in _pause_req:
            _pause_req.discard(job_id)
            _update(job_id, status="paused", pause_requested=False, message="Paused")
            return
        traceback.print_exc()
        _update(job_id, status="error", pause_requested=False, error=friendly_error(exc)[:500], error_code=error_code(exc))
        autopilot.brain.notify_job_error(job_id, exc)


_resume_ids = _load_existing()


def _resume_saved_jobs() -> None:
    while _resume_ids:
        jid = _resume_ids.pop(0)
        job_data = _jobs.get(jid)
        if not job_data or job_data.get("status") != "queued":
            continue
        try:
            req = JobRequest(url=job_data.get("url") or "", **(job_data.get("options") or {}))
            _save(job_data)
            _pool.submit(_run, jid, req)
        except ValidationError:
            job_data["status"] = "error"
            job_data["error"] = "Saved job options could not be restored."
            _save(job_data)


@app.get("/api/status")
def status() -> dict:
    return {
        "ai": config.ai_provider(),
        "missing": config.missing_tools(),
        "model": {
            "gemini": config.GEMINI_MODEL,
            "claude": config.CLAUDE_MODEL,
            "ollama": f"{config.OLLAMA_MODEL} (local)",
        }.get(config.ai_provider()),
        "styles": {k: v["label"] for k, v in render.STYLES.items()},
        "style_looks": {
            k: {"font": v["font"], "active": v["css"], "upper": v["upper"], "width": v["cw"],
                "reveal": bool(v.get("reveal"))} for k, v in render.STYLES.items()
        },
    }


def _check_options(req: JobRequest) -> None:
    if req.min_len >= req.max_len:
        raise HTTPException(400, "Minimum length must be shorter than maximum length.")
    if req.style not in render.STYLES:
        raise HTTPException(400, "Unknown caption style.")
    if req.layout not in ("auto", "fill", "fit", "split", "podcast"):
        raise HTTPException(400, "Unknown layout.")
    if req.start_time is not None and req.end_time is not None and req.end_time <= req.start_time:
        raise HTTPException(400, "The 'To' time must be after the 'From' time.")
    if req.aspect not in render.ASPECTS:
        raise HTTPException(400, "Unknown aspect ratio.")


def _new_job(req: JobRequest, job_id: str | None = None, **extra) -> dict:
    job_id = job_id or uuid.uuid4().hex[:10]
    job = {
        "id": job_id, "url": req.url.strip(), "status": "queued", "progress": 0, "message": "Waiting to start",
        "title": None, "clips": [], "error": None, "warning": None, "selection": None,
        "created": time.time(), "options": req.model_dump(exclude={"url"}),
    } | extra
    with _lock:
        _jobs[job_id] = job
        _save(job)
    _pool.submit(_run, job_id, req)
    return job


def _autopilot_create_job(**kwargs) -> dict:
    req = JobRequest(**kwargs)
    _check_options(req)
    return _new_job(req)


class DiscoverRequest(BaseModel):
    topic: str = Field(min_length=2, max_length=200)
    this_week: bool = True


@app.get("/api/autopilot/status")
def autopilot_status() -> dict:
    return {"status": autopilot.brain.status_text()}


@app.post("/api/discover")
def discover_topic(req: DiscoverRequest) -> dict:
    try:
        return discover.discover_videos(req.topic, limit=5, max_age_days=7 if req.this_week else 0)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    except Exception as exc:
        raise HTTPException(502, friendly_error(exc)) from None


@app.post("/api/jobs")
def create_job(req: JobRequest) -> dict:
    if not _YT.match(req.url.strip()):
        raise HTTPException(400, "That doesn't look like a YouTube link.")
    _check_options(req)
    return _new_job(req)


_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
_MAX_UPLOAD_BYTES = 15 * 1024**3


@app.post("/api/jobs/upload")
async def upload_job(
    file: UploadFile = File(...),
    clip_count: int = Form(5),
    min_len: int = Form(30),
    max_len: int = Form(60),
    style: str = Form("yellow"),
    layout: str = Form("auto"),
    hook: bool = Form(True),
    prompt: str = Form(""),
    start_time: float | None = Form(None),
    end_time: float | None = Form(None),
    aspect: str = Form("9:16"),
    trim_pauses: bool = Form(True),
    highlight_keywords: bool = Form(False),
    emoji: bool = Form(False),
) -> dict:
    name = Path(file.filename or "").name
    ext = Path(name).suffix.lower()
    if ext not in _VIDEO_EXTS:
        raise HTTPException(400, "Please upload a video file: mp4, mov, mkv or webm.")
    try:
        req = JobRequest(url="", clip_count=clip_count, min_len=min_len, max_len=max_len,
                         style=style, layout=layout, hook=hook,
                         prompt=prompt, start_time=start_time, end_time=end_time, aspect=aspect,
                         trim_pauses=trim_pauses, highlight_keywords=highlight_keywords, emoji=emoji)
    except ValidationError as exc:
        raise HTTPException(422, str(exc)) from None
    _check_options(req)
    job_id = uuid.uuid4().hex[:10]
    d = _job_dir(job_id)
    d.mkdir(parents=True, exist_ok=True)
    size = 0
    try:
        with open(d / f"source{ext}", "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > _MAX_UPLOAD_BYTES:
                    raise HTTPException(413, f"File is too large (limit {_MAX_UPLOAD_BYTES // 1024**3} GB).")
                out.write(chunk)
    except BaseException:  # includes a cancelled/interrupted upload
        shutil.rmtree(d, ignore_errors=True)
        raise
    return _new_job(req, job_id, upload=name)


@app.get("/api/jobs/{job_id}/zip")
def download_zip(job_id: str) -> FileResponse:
    with _lock:
        job = _jobs.get(job_id)
        # Copy the list: a clip can be deleted while the zip is being built.
        clips = list(job.get("clips") or []) if job else []
    if not job:
        raise HTTPException(404, "Job not found.")
    d = _job_dir(job_id)
    files = [d / Path(c["video"]).name for c in clips]
    files = [f for f in files if f.is_file()]
    if not files:
        raise HTTPException(409, "This video has no finished clips yet.")
    # Build in a throwaway file (outside the served /media tree) and delete it once sent,
    # so a download doesn't leave a second copy of every clip on disk.
    fd, tmp = tempfile.mkstemp(suffix=".zip", dir=config.DATA_DIR)
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            for f in files:
                try:
                    z.write(f, f.name)
                except FileNotFoundError:
                    continue  # deleted from another tab while zipping
    except BaseException:
        os.unlink(tmp)
        raise
    title = re.sub(r'[\\/:*?"<>|]+', "", job.get("title") or "clips").strip()[:80] or "clips"
    return FileResponse(tmp, media_type="application/zip", filename=f"{title}.zip",
                        background=BackgroundTask(os.unlink, tmp))


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    with _lock:
        return sorted(_jobs.values(), key=lambda j: -j["created"])


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    with _lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    return job


@app.post("/api/jobs/{job_id}/pause")
def pause_job(job_id: str) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found.")
        if job["status"] == "paused":
            return job
        if job["status"] == "queued":
            _pause_req.add(job_id)
            job["status"] = "paused"
            job["pause_requested"] = False
            msg = job.get("message") or "Waiting to start"
            job["message"] = msg if msg.startswith("Paused") else f"Paused · {msg}"
            _save(job)
            return job
        if job["status"] == "running":
            _pause_req.add(job_id)
            job["pause_requested"] = True
            _save(job)
            return job
        raise HTTPException(409, "Only a running or queued video can be paused.")


@app.post("/api/jobs/{job_id}/resume")
def resume_job(job_id: str) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found.")
        if job["status"] in ("queued", "running"):
            return job
        if job["status"] not in ("paused", "error"):
            raise HTTPException(409, "This video is already finished.")
        try:
            req = JobRequest(url=job.get("url") or "", **(job.get("options") or {}))
        except ValidationError as exc:
            raise HTTPException(400, str(exc)) from None
        _pause_req.discard(job_id)
        job["status"] = "queued"
        job["pause_requested"] = False
        job["error"] = None
        job["error_code"] = None
        msg = str(job.get("message") or "").removeprefix("Paused · ").strip()
        job["message"] = f"Resuming · {msg}" if msg and msg != "Paused" else "Resuming from saved step"
        _save(job)
    _pool.submit(_run, job_id, req)
    return job


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found.")
        if job["status"] in ("queued", "running"):
            raise HTTPException(409, "This video is still processing.")
        if any((c.get("youtube") or {}).get("status") in ("queued", "uploading") for c in job.get("clips") or []):
            raise HTTPException(409, "A clip from this video is being posted to YouTube. Wait for it to finish.")
        if job_id in _editing:
            raise HTTPException(409, "A clip from this video is being re-rendered. Wait for it to finish.")
        del _jobs[job_id]
    shutil.rmtree(_job_dir(job_id), ignore_errors=True)
    return {"ok": True}


@app.delete("/api/jobs/{job_id}/clips/{index}")
def delete_clip(job_id: str, index: int) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found.")
        clips = job.get("clips") or []
        if not 0 <= index < len(clips):
            raise HTTPException(404, "Clip not found.")
        if job["status"] in ("queued", "running"):
            raise HTTPException(409, "This video is still processing.")
        # Uploads find their clip by position, so removing one would point them at the wrong clip.
        if any((c.get("youtube") or {}).get("status") in ("queued", "uploading") for c in clips):
            raise HTTPException(409, "A clip from this video is being posted to YouTube. Wait for it to finish.")
        # The editor writes its clip back by position once the render finishes.
        if job_id in _editing:
            raise HTTPException(409, "A clip from this video is being re-rendered. Wait for it to finish.")
        clip = clips.pop(index)
        _save(job)
    d = _job_dir(job_id)
    for url in (clip.get("video"), clip.get("thumb")):
        if url:
            (d / Path(url).name).unlink(missing_ok=True)
    return {"ok": True}


# ---------- Clip editor ----------
# Re-cut one finished clip: new start/end, edited caption text or title. The
# source video and word timings are kept in the job folder for this.

_TRANSCRIPT = "transcript.json"
_editing: set[str] = set()  # jobs with a clip re-render in progress


def _save_transcript(job_id: str, words: list) -> None:
    data = [[w.text, round(w.start, 3), round(w.end, 3)] for w in words]
    (_job_dir(job_id) / _TRANSCRIPT).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _load_transcript(job_id: str) -> list[source.Word] | None:
    try:
        data = json.loads((_job_dir(job_id) / _TRANSCRIPT).read_text(encoding="utf-8"))
        return [source.Word(str(t), float(s), float(e)) for t, s, e in data]
    except (OSError, ValueError, TypeError):
        return None


def _source_video(job_id: str) -> Path | None:
    return next((p for p in _job_dir(job_id).glob("source.*") if p.suffix != ".part"), None)


def _retime_words(words: list, start: float, end: float, text: str) -> list[source.Word]:
    """Captions for edited text. Same number of words: each keeps its spoken
    timing (typo fixes stay in sync). Otherwise the new words are spread over
    the span that was spoken, weighted by length; with no speech, the clip."""
    tokens = text.split()
    spoken = [w for w in words if w.end > start and w.start < end]
    if not tokens:
        return []
    if len(tokens) == len(spoken):
        return [source.Word(t, w.start, w.end) for t, w in zip(tokens, spoken)]
    a, b = (spoken[0].start, spoken[-1].end) if spoken else (start, end)
    a, b = max(a, start), min(b, end)
    weights = [len(t) + 1 for t in tokens]
    total, t0, out = sum(weights), a, []
    for tok, wt in zip(tokens, weights):
        t1 = t0 + (b - a) * wt / total
        out.append(source.Word(tok, round(t0, 3), round(t1, 3)))
        t0 = t1
    return out


@app.get("/api/jobs/{job_id}/transcript")
def get_transcript(job_id: str, start: float, end: float) -> dict:
    with _lock:
        if job_id not in _jobs:
            raise HTTPException(404, "Job not found.")
    words = _load_transcript(job_id)
    if words is None:
        raise HTTPException(409, "The transcript for this video wasn't kept.")
    return {"text": " ".join(w.text for w in words if w.end > start and w.start < end)}


class ClipEdit(BaseModel):
    start: float = Field(allow_inf_nan=False)
    end: float = Field(allow_inf_nan=False)
    title: str | None = Field(default=None, max_length=500)
    text: str | None = Field(default=None, max_length=5000)  # caption text; None = as spoken


@app.post("/api/jobs/{job_id}/clips/{index}/edit")
def edit_clip(job_id: str, index: int, req: ClipEdit) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(404, "Job not found.")
        clips = job.get("clips") or []
        if not 0 <= index < len(clips):
            raise HTTPException(404, "Clip not found.")
        if job["status"] != "done":
            raise HTTPException(409, "This video is still processing.")
        if any((c.get("youtube") or {}).get("status") in ("queued", "uploading") for c in clips):
            raise HTTPException(409, "A clip from this video is being posted to YouTube. Wait for it to finish.")
        clip = dict(clips[index])
        duration = job.get("duration") or 0
        if not (0 <= req.start < req.end) or (duration and req.end > duration + 0.01):
            raise HTTPException(400, "Start must be before end, and both inside the video.")
        if req.end - req.start < 1:
            raise HTTPException(400, "A clip must be at least 1 second long.")
        text = req.text.strip() if req.text is not None else None
        rerender = (
            abs(req.start - clip.get("start", 0)) > 0.005 or abs(req.end - clip.get("end", 0)) > 0.005
            or (text is not None and text != clip.get("text"))
            or (text is None and clip.get("text") is not None)  # back to the spoken captions
        )
        if rerender:
            if job_id in _editing:
                raise HTTPException(409, "A clip from this video is already being re-rendered.")
            _editing.add(job_id)
        options = dict(job.get("options") or {})
    orig_video = clip.get("video")
    changes: dict = {}
    old: list = []
    new_files: list[Path] = []
    d = _job_dir(job_id)
    try:
        if rerender:
            video, spoken = _source_video(job_id), _load_transcript(job_id)
            if video is None or spoken is None:
                raise HTTPException(
                    409, "The source video for this job wasn't kept, so its clips can't be re-cut. "
                         "You can still change the title.")
            words = _retime_words(spoken, req.start, req.end, text) if text is not None else spoken
            base = re.sub(r"_v\d+$", "", Path(clip["video"]).stem)
            version = 2
            while (d / f"{base}_v{version}.mp4").exists():
                version += 1
            name = f"{base}_v{version}"
            new_files = [d / f"{name}.mp4", d / f"{name}.jpg"]
            # Caption effects (keyword highlight / emoji) only exist on newer jobs and
            # renderers: pass them only when the job asked for them.
            fx = {arg: True for opt, arg in (("highlight_keywords", "highlight"), ("emoji", "emoji"))
                  if options.get(opt) is True}

            def encode() -> dict:
                # Cuts follow what was actually said (pauses, "uh"/"um"), not the edited caption text.
                keep = trim.plan(video, spoken, req.start, req.end) if options.get("trim_pauses") else None
                return render.render_clip(
                    video, words, req.start, req.end, d, name,
                    style=options.get("style", "yellow"), layout=options.get("layout", "auto"),
                    hook=clip.get("hook") if options.get("hook", True) else None,
                    aspect=options.get("aspect", "9:16"), keep=keep, **fx,
                )

            # Same single worker as the pipeline, so only one encode runs at a time. _lock is
            # not held here, and _editing already refused a second re-render of this job.
            info = _pool.submit(encode).result()
            old = [clip.get("video"), clip.get("thumb")]
            changes = {
                "start": round(req.start, 2), "end": round(req.end, 2),
                "length": round(info.get("length", req.end - req.start), 1),
                "video": f"/media/{job_id}/{name}.mp4", "thumb": f"/media/{job_id}/{name}.jpg",
                "layout": info["layout"], "text": text,  # None: captions follow the speech again
            }
        if req.title is not None and req.title.strip():
            changes["title"] = req.title.strip()
        with _lock:
            # The render ran without the lock: commit only to the same clip (found by its
            # video file, not just its position) and only the fields this edit changed.
            job = _jobs.get(job_id)
            clips = (job or {}).get("clips") or []
            if not (0 <= index < len(clips) and clips[index].get("video") == orig_video):
                raise HTTPException(409, "This clip changed while it was being edited. Reload and try again.")
            current = clips[index]
            for k, v in changes.items():
                if v is None:
                    current.pop(k, None)
                else:
                    current[k] = v
            _save(job)
            new_files = []  # committed: keep them
            result = job
        for url in old:  # only once the job points at the new files
            if url:
                (d / Path(url).name).unlink(missing_ok=True)
        return result
    finally:
        for f in new_files:  # render finished but couldn't be committed
            f.unlink(missing_ok=True)
        if rerender:
            with _lock:
                _editing.discard(job_id)


# ---------- YouTube ----------

class PublishRequest(BaseModel):
    title: str = Field(max_length=500)
    description: str = Field(default="", max_length=10000)
    hashtags: list[str] = Field(default_factory=list, max_length=100)
    privacy: str = "public"
    publish_at: datetime | None = None
    made_for_kids: bool = False
    notify_subscribers: bool = True
    add_source_link: bool = False
    # The clip's video path when the dialog opened. Clips are addressed by position, so if one
    # was deleted meanwhile this catches a post landing on a different clip.
    clip_video: str | None = None


@app.get("/api/youtube")
def youtube_status() -> dict:
    return youtube.status()


@app.get("/api/youtube/analytics")
def youtube_analytics() -> dict:
    if not youtube.status()["connected"]:
        raise HTTPException(409, "Connect YouTube first.")
    try:
        return youtube.analyze_own_channel()
    except youtube.UploadError as exc:
        raise HTTPException(400, str(exc)) from None


@app.get("/api/youtube/connect")
def youtube_connect(request: Request) -> RedirectResponse:
    # Google documents the desktop loopback redirect as http://127.0.0.1:port with
    # no path, so Google sends the user back to this app's root URL (see index()).
    redirect = str(request.base_url)
    try:
        return RedirectResponse(youtube.start_auth(redirect), status_code=307)
    except youtube.NotConfigured as exc:
        raise HTTPException(400, str(exc)) from None


@app.post("/api/youtube/disconnect")
def youtube_disconnect() -> dict:
    youtube.disconnect()
    return {"ok": True}


# ---------- YouTube cookies (for "Sign in to confirm you're not a bot") ----------

_MAX_COOKIES_BYTES = 1024 * 1024


def _cookies_status() -> dict:
    src = source.cookie_source()
    added = None
    if src == "upload":
        added = datetime.fromtimestamp(config.COOKIES_FILE.stat().st_mtime).isoformat(timespec="seconds")
    return {"set": src is not None, "source": src, "added": added}


@app.get("/api/cookies")
def cookies_status() -> dict:
    return _cookies_status()


@app.post("/api/cookies")
async def upload_cookies(file: UploadFile = File(...)) -> dict:
    data = await file.read(_MAX_COOKIES_BYTES + 1)
    if len(data) > _MAX_COOKIES_BYTES:
        raise HTTPException(413, "That file is too big for a cookies.txt (limit 1 MB).")
    text = data.decode("utf-8", errors="replace")
    try:
        source.check_cookies(text)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    # Write then swap, so a failed write never leaves half a file. Cookies are a login:
    # keep them readable by this user only where the OS supports it.
    tmp = config.COOKIES_FILE.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, config.COOKIES_FILE)
    return _cookies_status()


@app.delete("/api/cookies")
def delete_cookies() -> dict:
    config.COOKIES_FILE.unlink(missing_ok=True)
    return _cookies_status()


@app.post("/api/jobs/{job_id}/clips/{index}/youtube")
def publish_clip(job_id: str, index: int, req: PublishRequest) -> dict:
    if not youtube.status()["connected"]:
        raise HTTPException(409, "Connect YouTube first.")
    with _lock:
        job = _jobs.get(job_id)
        clips = (job or {}).get("clips") or []
        if not job or not 0 <= index < len(clips):
            raise HTTPException(404, "Clip not found.")
        clip = clips[index]
        if req.clip_video is not None and req.clip_video != clip.get("video"):
            raise HTTPException(409, "This clip changed since you opened it (another clip was deleted). Reload the page and try again.")
        if (clip.get("youtube") or {}).get("status") in ("queued", "uploading"):
            raise HTTPException(409, "This clip is already being posted.")
        if job_id in _editing:  # the re-render replaces and deletes clip files when it finishes
            raise HTTPException(409, "A clip from this video is being re-rendered. Wait for it to finish.")
        source_url = job.get("url") if req.add_source_link and _YT.match(job.get("url") or "") else None
        source_channel = job.get("channel") or None
        try:
            meta = youtube.build_metadata(
                title=req.title, description=req.description, hashtags=req.hashtags, privacy=req.privacy,
                publish_at=req.publish_at, made_for_kids=req.made_for_kids, source_url=source_url,
                source_channel=source_channel,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        clip["youtube"] = {"status": "queued", "progress": 0}
        _save(job)
    _upload_pool.submit(_publish, job_id, index, meta, req.notify_subscribers)
    return clip["youtube"]


def _set_youtube(job_id: str, index: int, value: dict) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job and index < len(job.get("clips") or []):
            job["clips"][index]["youtube"] = value
            _save(job)


def _publish(job_id: str, index: int, meta: dict, notify: bool) -> None:
    with _lock:
        job = _jobs.get(job_id)
        clip = job["clips"][index] if job else None
    if not clip:
        return
    path = _job_dir(job_id) / Path(clip["video"]).name
    last = {"pct": -10}

    def progress(pct: int) -> None:
        if pct - last["pct"] >= 5 or pct == 100:  # don't rewrite job.json for every chunk
            last["pct"] = pct
            _set_youtube(job_id, index, {"status": "uploading", "progress": pct})

    try:
        _set_youtube(job_id, index, {"status": "uploading", "progress": 0})
        video_id = youtube.upload(path, meta, notify_subscribers=notify, progress=progress)
        result = {"status": "done", "video_id": video_id, "url": f"https://youtu.be/{video_id}"}
        if meta.get("status", {}).get("publishAt"):
            result["scheduled_for"] = meta["status"]["publishAt"]
        else:
            result["privacy"] = meta.get("status", {}).get("privacyStatus")
        _set_youtube(job_id, index, result)
    except youtube.UploadError as exc:
        _set_youtube(job_id, index, {"status": "error", "error": str(exc)})
    except Exception as exc:
        traceback.print_exc()
        _set_youtube(job_id, index, {"status": "error", "error": f"Upload failed: {exc}"[:300]})


app.mount("/fonts", StaticFiles(directory=render.FONTS_DIR), name="fonts")
app.mount("/media", StaticFiles(directory=config.JOBS_DIR), name="media")


@app.get("/")
def index(state: str | None = None, code: str | None = None, error: str | None = None):
    # Google sends the browser back here after the YouTube sign-in.
    if error and state:
        reason = "access_denied" if error == "access_denied" else "failed"  # never echo the raw value
        return RedirectResponse(f"/?youtube=error&reason={reason}", status_code=303)
    if state and code:
        try:
            youtube.finish_auth(state, code)
        except youtube.AuthError:
            return RedirectResponse("/?youtube=error&reason=expired", status_code=303)
        return RedirectResponse("/?youtube=connected", status_code=303)
    return FileResponse(config.STATIC_DIR / "index.html")
