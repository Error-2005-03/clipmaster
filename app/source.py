"""Download a YouTube video and get a word-level transcript for it."""
from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import yt_dlp

from . import config

Progress = Callable[[float, str], None]


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Source:
    video_path: Path
    title: str
    duration: float
    language: str
    words: list[Word]
    transcript_source: str  # "youtube-captions" or "whisper"
    heatmap: list[dict] = field(default_factory=list)
    channel: str = ""


def _ydl_base() -> dict:
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True}
    # yt-dlp needs a JavaScript runtime for YouTube; it finds Deno itself,
    # Node has to be enabled explicitly.
    if not shutil.which("deno") and shutil.which("node"):
        opts["js_runtimes"] = {"node": {}}
    opts.update(_cookie_opts())
    return opts


def cookie_source() -> str | None:
    """Where YouTube cookies come from: "env" (YTDLP_COOKIES_FILE), "upload" (the page),
    "browser" (YTDLP_COOKIES_FROM_BROWSER), or None. Same order as _cookie_opts."""
    if os.environ.get("YTDLP_COOKIES_FILE", "").strip():
        return "env"
    if config.COOKIES_FILE.is_file():
        return "upload"
    if os.environ.get("YTDLP_COOKIES_FROM_BROWSER", "").strip():
        return "browser"
    return None


def _cookie_opts() -> dict:
    """Cookies for YouTube's "confirm you're not a bot" check. In order: YTDLP_COOKIES_FILE
    from .env, then a cookies.txt uploaded from the page, then YTDLP_COOKIES_FROM_BROWSER
    ("firefox" or "firefox:<profile>"). Read at call time so changes apply to the next job."""
    path = os.environ.get("YTDLP_COOKIES_FILE", "").strip().strip('"')
    if path:
        p = Path(path)
        if not p.is_absolute():
            p = config.ROOT / p
        if not p.is_file():
            raise RuntimeError(f"YTDLP_COOKIES_FILE points to a file that doesn't exist: {p}")
        return {"cookiefile": str(p)}
    if config.COOKIES_FILE.is_file():
        return {"cookiefile": str(config.COOKIES_FILE)}
    browser = os.environ.get("YTDLP_COOKIES_FROM_BROWSER", "").strip()
    if browser:
        name, _, profile = browser.partition(":")
        return {"cookiesfrombrowser": (name.strip().lower(), profile.strip() or None, None, None)}
    return {}


_COOKIE_DOMAINS = ("youtube.com", "google.com")


def check_cookies(text: str) -> int:
    """Check an uploaded cookies.txt is the Netscape format yt-dlp reads and has YouTube or
    Google cookies. Returns how many such cookies it has; raises ValueError with a reason."""
    count = 0
    for line in text.lstrip("﻿").splitlines():
        line = line.strip()
        if line.startswith("#HttpOnly_"):
            line = line[len("#HttpOnly_"):]
        elif not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) != 7:
            continue
        domain = fields[0].lstrip(".").lower()
        if any(domain == d or domain.endswith("." + d) for d in _COOKIE_DOMAINS):
            count += 1
    if not count:
        raise ValueError(
            "That isn't a YouTube cookies.txt. Export it from youtube.com with the "
            '"Get cookies.txt LOCALLY" extension, in Netscape format, while signed in.')
    return count


def _find_downloaded_video(workdir: Path) -> Path | None:
    video_path = workdir / "source.mp4"
    if video_path.is_file():
        return video_path
    found = [p for p in workdir.glob("source.*") if p.suffix in (".mkv", ".webm", ".mp4") and p.is_file()]
    return found[0] if found else None


def download(url: str, workdir: Path, progress: Progress) -> Source:
    meta_path = workdir / "source_meta.json"
    video_path = _find_downloaded_video(workdir)
    if meta_path.is_file() and video_path is not None:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            title = str(meta.get("title") or "Untitled")
            duration = float(meta.get("duration") or 0)
            lang = str(meta.get("language") or "en")
            track = meta.get("track")
            heatmap = list(meta.get("heatmap") or [])
            channel = str(meta.get("channel") or "")
            progress(25, "Using downloaded video")
        except (OSError, ValueError, TypeError):
            meta = None
    else:
        meta = None

    if meta is None:
        progress(2, "Reading video details")
        with yt_dlp.YoutubeDL(_ydl_base()) as ydl:
            info = ydl.extract_info(url, download=False)

        duration = float(info.get("duration") or 0)
        if duration and duration > config.MAX_VIDEO_HOURS * 3600:
            raise ValueError(f"Video is longer than {config.MAX_VIDEO_HOURS} hours.")
        if info.get("is_live"):
            raise ValueError("Live streams can't be clipped until they finish.")

        lang = (info.get("language") or "en").split("-")[0]
        title = info.get("title") or "Untitled"
        channel = str(info.get("channel") or info.get("uploader") or "")
        track = pick_caption_track(info, lang)
        heatmap = [
            {"start": float(h.get("start_time") or 0), "end": float(h.get("end_time") or 0), "value": float(h.get("value") or 0)}
            for h in (info.get("heatmap") or [])
        ]

        def hook(d: dict) -> None:
            if d.get("status") == "downloading":
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                done = d.get("downloaded_bytes") or 0
                if total:
                    ratio = min(done / total, 1.0)
                    eta = d.get("eta")
                    eta_str = f", ~{_fmt_eta(eta)} left" if isinstance(eta, (int, float)) and eta > 0 else ""
                    progress(
                        3 + 22 * ratio,
                        f"Downloading video · {_fmt_bytes(done)} / {_fmt_bytes(total)} ({ratio * 100:.0f}%{eta_str})",
                    )

        opts = _ydl_base() | {
            "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b",
            "merge_output_format": "mp4",
            "outtmpl": str(workdir / "source.%(ext)s"),
            "retries": 5,
            "fragment_retries": 10,
            "http_chunk_size": 10 * 1024 * 1024,
            "continuedl": True,
            "progress_hooks": [hook],
        }
        nocookie = {k: v for k, v in opts.items() if k not in ("cookiefile", "cookiesfrombrowser")}
        attempts = [
            opts,
            nocookie,
            opts | {"extractor_args": {"youtube": {"player_client": ["tv", "web_embedded"]}}},
            nocookie | {"extractor_args": {"youtube": {"player_client": ["android_vr", "tv"]}}},
        ]
        last_err: Exception | None = None
        for idx, try_opts in enumerate(attempts):
            try:
                with yt_dlp.YoutubeDL(try_opts) as ydl:
                    ydl.download([url])
                last_err = None
                break
            except yt_dlp.utils.DownloadError as exc:
                last_err = exc
                low = str(exc).lower()
                retryable = any(tok in low for tok in ("403", "forbidden", "reloaded", "unable to download video data"))
                if not retryable or idx == len(attempts) - 1:
                    raise
                progress(12, "Refreshing YouTube stream session & resuming download…")
        if last_err is not None:
            raise last_err

        video_path = _find_downloaded_video(workdir)
        if video_path is None:
            raise RuntimeError("Download finished but no video file was produced.")
        tmp_meta = workdir / "source_meta.json.tmp"
        tmp_meta.write_text(
            json.dumps(
                {"title": title, "duration": duration, "language": lang, "track": track, "heatmap": heatmap, "channel": channel},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp_meta.replace(meta_path)

    words: list[Word] = []
    transcript_source = "youtube-captions"
    if track:
        progress(25, "Getting captions")
        words = _fetch_captions(url, workdir, track)
    if not words:
        progress(26, "No captions from YouTube, transcribing audio (slower)")
        words = whisper_transcribe(video_path, workdir, progress)
        transcript_source = "whisper"
    if not words:
        raise RuntimeError("Could not get any speech from this video.")

    return Source(
        video_path=video_path,
        title=title,
        duration=duration or words[-1].end,
        language=lang,
        words=words,
        transcript_source=transcript_source,
        heatmap=heatmap,
        channel=channel,
    )


def pick_caption_track(info: dict, lang: str) -> str | None:
    """The one caption track worth fetching: manual captions beat automatic ones,
    and the video's own language beats English. Asking YouTube for a single track
    (not every variant) keeps us clear of its rate limit."""
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    for pool, codes in ((manual, [lang, "en"]), (auto, [f"{lang}-orig", lang, "en-orig", "en"])):
        for code in codes:
            if code in pool:
                return code
    return None


def _fetch_captions(url: str, workdir: Path, track: str) -> list[Word]:
    """Captions are a shortcut, not a requirement: if YouTube refuses them
    (e.g. HTTP 429 Too Many Requests), return nothing and let Whisper transcribe."""
    opts = _ydl_base() | {
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": [track],
        "subtitlesformat": "json3",
        "outtmpl": str(workdir / "source.%(ext)s"),
        "retries": 3,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except yt_dlp.utils.DownloadError:
        return []
    sub = workdir / f"source.{track}.json3"
    return parse_json3(sub) if sub.exists() else []


def from_local_file(path: Path, workdir: Path, progress: Progress, title: str | None = None) -> Source:
    """An uploaded video: no captions to fetch, so transcribe it with Whisper."""
    progress(2, "Reading video details")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    )
    try:
        duration = float(out.stdout.strip())
    except ValueError:
        raise ValueError("That file doesn't look like a video ffmpeg can read.") from None
    if duration > config.MAX_VIDEO_HOURS * 3600:
        raise ValueError(f"Video is longer than {config.MAX_VIDEO_HOURS} hours.")

    progress(26, "Transcribing audio")
    words = whisper_transcribe(path, workdir, progress)
    if not words:
        raise RuntimeError("Could not get any speech from this video.")
    return Source(
        video_path=path,
        title=title or path.stem or "Untitled",
        duration=duration or words[-1].end,
        language="",
        words=words,
        transcript_source="whisper",
    )


# A token of only dashes is a speaker-change mark in manual captions ("- Joe's dish").
_NOISE = re.compile(r"^\[.*\]$|^\(.*\)$|^>>+$|^♪+$|^[-–—]+$")


def _clean(token: str) -> str:
    token = token.replace("\n", " ").strip()
    token = token.replace(">>", "").strip()
    return "" if _NOISE.match(token) else token


def parse_json3(path: Path) -> list[Word]:
    """YouTube json3 captions -> words. Auto captions carry per-word offsets;
    manual captions carry whole lines, which are spread evenly across the line."""
    data = json.loads(path.read_text(encoding="utf-8"))
    words: list[Word] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        ev_start = ev.get("tStartMs", 0) / 1000
        ev_end = ev_start + ev.get("dDurationMs", 0) / 1000
        timed = any("tOffsetMs" in s for s in segs[1:])
        if not timed:
            # Manual captions: the whole line, possibly split over several segs
            # with no offsets. Joined and spread evenly below; giving every word
            # the line's start time made them zero-length, so they were skipped.
            # Each seg is cleaned first so a multi-word tag like "[Music playing]"
            # is still dropped whole rather than split into caption words.
            segs = [{"utf8": " ".join(_clean(s.get("utf8", "")) for s in segs)}]
        if timed:
            for s in segs:
                tok = _clean(s.get("utf8", ""))
                if not tok:
                    continue
                start = ev_start + s.get("tOffsetMs", 0) / 1000
                for part in tok.split():
                    words.append(Word(part, start, ev_end))
        else:
            parts = [p for p in (_clean(t) for t in segs[0].get("utf8", "").split()) if p]
            if not parts:
                continue
            step = max(ev_end - ev_start, 0.2) / len(parts)
            for i, part in enumerate(parts):
                words.append(Word(part, ev_start + i * step, ev_start + (i + 1) * step))

    words.sort(key=lambda w: w.start)
    # A word ends when the next one starts (captions overlap), capped so
    # a word before a pause doesn't linger on screen.
    for i, w in enumerate(words):
        nxt = words[i + 1].start if i + 1 < len(words) else w.start + 0.6
        w.end = max(w.start + 0.08, min(nxt, w.start + 0.9))
    return words


def read_wav_16k(path: Path) -> np.ndarray:
    """Mono 16-bit 16 kHz WAV (as ffmpeg writes it above) -> float32 in [-1, 1)."""
    with wave.open(str(path), "rb") as w:
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def _fmt_bytes(n: float) -> str:
    if n >= 1024**3:
        return f"{n / 1024**3:.2f} GB"
    return f"{n / 1024**2:.0f} MB"


def _fmt_clock(sec: float) -> str:
    s = max(0, int(sec))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _fmt_eta(sec: float) -> str:
    s = max(1, int(sec))
    if s >= 3600:
        return f"{s // 3600}h {s % 3600 // 60}m"
    if s >= 60:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s}s"


def _register_cuda_dlls() -> None:
    """Expose pip-installed nvidia/*/bin DLLs (cuBLAS/cuDNN) on Windows."""
    if os.name != "nt":
        return
    try:
        import ctranslate2
    except Exception:
        return
    nvidia_dir = Path(ctranslate2.__file__).resolve().parent.parent / "nvidia"
    if not nvidia_dir.is_dir():
        return
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for bin_dir in nvidia_dir.glob("*/bin"):
        s = str(bin_dir)
        try:
            os.add_dll_directory(s)
        except OSError:
            pass
        if s not in path_parts:
            path_parts.insert(0, s)
    os.environ["PATH"] = os.pathsep.join(path_parts)


def _has_cuda() -> bool:
    try:
        import ctranslate2

        _register_cuda_dlls()
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _save_whisper_ckpt(path: Path, resume_from: float, words: list[Word]) -> None:
    tmp = path.with_suffix(".json.tmp")
    data = {"resume_from": round(resume_from, 3), "words": [[w.text, round(w.start, 3), round(w.end, 3)] for w in words]}
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _load_whisper_ckpt(path: Path) -> tuple[float, list[Word]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        words = [Word(str(t), float(s), float(e)) for t, s, e in data.get("words") or []]
        return float(data.get("resume_from") or 0.0), words
    except (OSError, ValueError, TypeError):
        return 0.0, []


def _run_whisper(
    model,
    samples: np.ndarray,
    progress: Progress,
    mode: str,
    ckpt_path: Path,
    resume_from: float = 0.0,
    prior_words: list[Word] | None = None,
) -> list[Word]:
    total = len(samples) / 16000.0 or 1.0
    offset = max(0.0, min(resume_from, total))
    chunk = samples[int(offset * 16000):] if offset > 0 else samples
    words: list[Word] = list(prior_words or [])
    if len(chunk) == 0:
        return words

    if offset > 0:
        progress(
            26 + 14 * min(offset / total, 1.0),
            f"Resuming transcription at {_fmt_clock(offset)} / {_fmt_clock(total)} ({mode})",
        )
    else:
        progress(26.0, f"Scanning speech in {_fmt_clock(total)} of audio ({mode})")

    segments, info = model.transcribe(chunk, word_timestamps=True, vad_filter=True, beam_size=1)
    chunk_total = float(info.duration or (len(chunk) / 16000.0) or 1.0)
    t0 = time.monotonic()
    last_ckpt_at = t0
    last_pos = offset
    progressed = False
    try:
        for seg in segments:
            for w in seg.words or []:
                tok = w.word.strip()
                if tok:
                    words.append(Word(tok, float(w.start) + offset, float(w.end) + offset))
            seg_end = min(float(seg.end), chunk_total)
            done_s = min(offset + seg_end, total)
            last_pos = max(last_pos, done_s)
            progressed = True
            now = time.monotonic()
            if now - last_ckpt_at >= 15:
                _save_whisper_ckpt(ckpt_path, last_pos, words)
                last_ckpt_at = now
            ratio = min(done_s / total, 1.0)
            chunk_ratio = min(seg_end / chunk_total, 1.0)
            elapsed = now - t0
            eta_str = (
                f", ~{_fmt_eta(elapsed * (1 - chunk_ratio) / chunk_ratio)} left"
                if chunk_ratio > 0.005 and elapsed >= 3
                else ""
            )
            progress(
                26 + 14 * ratio,
                f"Transcribing audio ({mode}) · {_fmt_clock(done_s)} / {_fmt_clock(total)} ({ratio * 100:.1f}%{eta_str})",
            )
    except BaseException:
        if progressed:
            _save_whisper_ckpt(ckpt_path, last_pos, words)
        raise
    return words


def whisper_transcribe(video_path: Path, workdir: Path, progress: Progress) -> list[Word]:
    from faster_whisper import WhisperModel

    wav = workdir / "audio.wav"
    ckpt_path = workdir / "whisper_ckpt.json"
    if not wav.is_file() or wav.stat().st_size <= 44:
        progress(25.2, "Extracting audio for speech-to-text")
        wav_tmp = workdir / "audio.wav.tmp"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_tmp)],
            check=True,
        )
        wav_tmp.replace(wav)
    # Pass samples, not the path: faster-whisper's own decoder breaks on PyAV >= 15.
    samples = read_wav_16k(wav)
    resume_from, prior_words = _load_whisper_ckpt(ckpt_path)
    use_cuda = os.environ.get("WHISPER_DEVICE", "").strip().lower() != "cpu" and _has_cuda()
    attempts = [("cuda", "int8_float16", "GPU"), ("cpu", "int8", "CPU")] if use_cuda else [("cpu", "int8", "CPU")]
    words: list[Word] = []
    for idx, (device, compute_type, mode) in enumerate(attempts):
        model = None
        try:
            progress(25.6, f"Loading Whisper model ({mode})")
            kw: dict = {"device": device, "compute_type": compute_type, "download_root": str(config.MODELS_DIR / "whisper")}
            if device == "cpu":
                kw["cpu_threads"] = min(os.cpu_count() or 4, 8)
            model = WhisperModel(config.WHISPER_MODEL, **kw)
            words = _run_whisper(model, samples, progress, mode, ckpt_path, resume_from, prior_words)
            break
        except Exception as exc:
            if type(exc).__name__ == "_JobPaused" or idx == len(attempts) - 1:
                raise
            # Reload latest checkpoint in case partial GPU progress was saved before falling back.
            resume_from, prior_words = _load_whisper_ckpt(ckpt_path)
            progress(25.8, "GPU unavailable, falling back to CPU")
        finally:
            del model
            gc.collect()
    ckpt_path.unlink(missing_ok=True)
    wav.unlink(missing_ok=True)
    return words
