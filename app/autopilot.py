"""24x7 autonomous YouTube channel brain: daily 9 AM IST hunts, news/social/channel monitoring,
Telegram approvals, smart YouTube scheduling, and post-upload cleanup prompts."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.parse
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import requests
import yt_dlp

from . import ai_keys, config, discover, render, source, tg_bot, youtube

IST = timezone(timedelta(hours=5, minutes=30), "IST")
STATE_PATH = config.DATA_DIR / "autopilot.json"

DEFAULT_TOPICS = ["Free Fire India esports", "Free Fire India news", "Free Fire India"]
DEFAULT_CHANNELS = ["Nonstop Gaming", "Total Gaming", "Free Fire India Esports", "Pahadi Gaming", "Rocky and RDX"]
BASE_SHORTS_TAGS = ["FreeFireIndia", "FreeFireEsports", "FreeFireShorts", "FFWS", "GarenaFreeFire", "GamingShorts"]
BASE_VIDEO_TAGS = ["FreeFireIndia", "FreeFireEsports", "FFWS", "FreeFireNews", "GarenaFreeFire", "EsportsIndia"]


class AutopilotBrain:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._poller: tg_bot.TelegramPoller | None = None
        self._brain_state = "Idle — waiting for schedule"
        self._hooks: dict[str, Callable] = {}
        self._state = self._load_state()
        self._last_poll_at = 0.0
        self._analytics_cache: dict[str, Any] = {}
        self._analytics_at = 0.0
        self._alert_sent_at: dict[str, float] = {}
        self._last_health_at = 0.0

    def register_hooks(
        self,
        *,
        create_job: Callable[..., dict],
        get_job: Callable[[str], dict | None],
        list_jobs: Callable[[], list[dict]],
        pause_job: Callable[[str], dict],
        resume_job: Callable[[str], dict],
        delete_job: Callable[[str], dict],
        set_youtube: Callable[[str, int, dict], None],
    ) -> None:
        self._hooks = {
            "create_job": create_job,
            "get_job": get_job,
            "list_jobs": list_jobs,
            "pause_job": pause_job,
            "resume_job": resume_job,
            "delete_job": delete_job,
            "set_youtube": set_youtube,
        }

    def _default_state(self) -> dict[str, Any]:
        return {
            "paused": False,
            "last_daily_date": "",
            "seen_videos": [],
            "seen_live": [],
            "active_lives": {},
            "seen_news": [],
            "pending_alerts": {},
            "scheduled_slots": [],
            "cleanup_asked": [],
            "posted_count": 0,
        }

    def _load_state(self) -> dict[str, Any]:
        base = self._default_state()
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                base.update(data)
        except (OSError, ValueError):
            pass
        return base

    def _save_state(self) -> None:
        with self._lock:
            for k, cap in (("seen_videos", 500), ("seen_live", 200), ("seen_news", 300), ("cleanup_asked", 300), ("scheduled_slots", 100)):
                self._state[k] = list(self._state.get(k) or [])[-cap:]
            tmp = STATE_PATH.with_suffix(".tmp")
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(self._state, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(STATE_PATH)

    def _set_brain(self, text: str) -> None:
        with self._lock:
            self._brain_state = text

    def _enabled(self) -> bool:
        return os.environ.get("AUTOPILOT_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")

    def _daily_hour_ist(self) -> int:
        try:
            return max(0, min(23, int(os.environ.get("AUTOPILOT_DAILY_HOUR_IST", "9"))))
        except ValueError:
            return 9

    def _poll_seconds(self) -> int:
        try:
            return max(300, int(os.environ.get("AUTOPILOT_POLL_MIN", "10")) * 60)
        except ValueError:
            return 600

    def _topics(self) -> list[str]:
        raw = os.environ.get("AUTOPILOT_TOPICS", "").strip()
        return [x.strip() for x in raw.split(",") if x.strip()] if raw else list(DEFAULT_TOPICS)

    def _channels(self) -> list[str]:
        raw = os.environ.get("AUTOPILOT_CHANNELS", "").strip()
        return [x.strip() for x in raw.split(",") if x.strip()] if raw else list(DEFAULT_CHANNELS)

    def _skip_streams(self) -> bool:
        return os.environ.get("AUTOPILOT_SKIP_STREAMS", "true").strip().lower() not in ("0", "false", "no", "off")

    def _max_age_days(self) -> int:
        try:
            return max(1, min(30, int(os.environ.get("AUTOPILOT_MAX_AGE_DAYS", "7"))))
        except ValueError:
            return 7

    def _alert_cooldown_sec(self) -> int:
        try:
            return max(300, int(os.environ.get("AUTOPILOT_ALERT_COOLDOWN_MIN", "60")) * 60)
        except ValueError:
            return 3600

    def _max_vod_hours(self) -> int:
        try:
            return max(1, min(12, int(os.environ.get("AUTOPILOT_MAX_VOD_HOURS", "4"))))
        except ValueError:
            return 4

    def _long_enabled(self) -> bool:
        return os.environ.get("AUTOPILOT_LONG_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")

    def _notify_once(self, key: str, text: str, cooldown_sec: int = 3600) -> None:
        now = time.monotonic()
        with self._lock:
            last = self._alert_sent_at.get(key, 0.0)
            if last and (now - last) < cooldown_sec:
                return
            self._alert_sent_at[key] = now
        tg_bot.send(text)

    def notify_job_error(self, job_id: str, exc: BaseException) -> None:
        low = str(exc).lower()
        if ("confirm you" in low and "not a bot" in low) or "ytdlp_cookies_file" in low or "cookies" in low:
            self._notify_once(
                "yt_cookie_expired",
                "🍪 *YouTube Cookies Alert!*\n"
                "YouTube blocked a download (`Sign in to confirm you're not a bot`) or `cookie.txt` is missing.\n"
                "Export fresh Netscape cookies from youtube.com and upload them in CLIPMASTER UI or update `cookie.txt` on your VPS.",
                cooldown_sec=3600,
            )

    def start(self) -> None:
        if (
            os.environ.get("PYTEST_CURRENT_TEST")
            or os.environ.get("CLIPMASTER_DISABLE_AUTOPILOT") == "1"
            or os.environ.get("CLIPSMITH_DISABLE_AUTOPILOT") == "1"
        ):
            return
        ai_keys.set_alert_callback(lambda k, msg: self._notify_once(k, msg, cooldown_sec=3600))
        if tg_bot.is_configured():
            self._poller = tg_bot.TelegramPoller(self._on_command, self._on_callback)
            self._poller.start()
        if not self._enabled():
            self._set_brain("Autopilot disabled via .env")
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._last_poll_at = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name="clipmaster-autopilot", daemon=True)
        self._thread.start()
        if tg_bot.is_configured():
            tg_bot.send(
                "🤖 CLIPMASTER 24x7 Channel Brain is online!\n"
                f"Daily run: {self._daily_hour_ist():02d}:00 IST (10am Short, 12pm Video, 2pm Short)\n"
                "Commands: /status, /run, /pause, /resume, /help"
            )

    def stop(self) -> None:
        self._stop.set()
        if self._poller:
            self._poller.stop()

    # ---------- Telegram command & button handlers ----------

    def _own_channel_insights(self, force: bool = False) -> dict[str, Any]:
        if not youtube.status().get("connected"):
            return {}
        now = time.monotonic()
        if not force and self._analytics_cache and (now - self._analytics_at) < 7200:
            return self._analytics_cache
        try:
            data = youtube.analyze_own_channel(max_videos=25)
            self._analytics_cache = data
            self._analytics_at = now
            return data
        except Exception:
            return self._analytics_cache or {}

    def analytics_text(self, force: bool = True) -> str:
        data = self._own_channel_insights(force=force)
        if not data:
            return "📉 YouTube isn't connected yet — connect YouTube in the CLIPMASTER UI to enable live channel analytics."
        top_lines = [
            f"• {v['title'][:50]} ({v['views']:,} views, {v['likes']:,} likes)"
            for v in (data.get("top_videos") or [])[:5]
        ]
        topics = ", ".join(data.get("winning_topics") or []) or "Not enough data yet"
        return (
            f"📈 *Channel Analytics: {data.get('channel_title') or 'Your Channel'}*\n"
            f"Subscribers: {data.get('subscribers', 0):,} | Total views: {data.get('total_views', 0):,}\n"
            f"Working topics: {topics}\n\n"
            f"Top performing videos:\n" + ("\n".join(top_lines) if top_lines else "• No uploads found yet")
        )

    def status_text(self) -> str:
        now_ist = datetime.now(IST)
        hour = self._daily_hour_ist()
        next_run = now_ist.replace(hour=hour, minute=0, second=0, microsecond=0)
        if now_ist >= next_run and self._state.get("last_daily_date") == now_ist.strftime("%Y-%m-%d"):
            next_run += timedelta(days=1)

        with self._lock:
            brain = self._brain_state
            paused = bool(self._state.get("paused"))
            pending = len(self._state.get("pending_alerts") or {})
            posted = int(self._state.get("posted_count") or 0)

        keys = ai_keys.active_status()
        yt = youtube.status()
        yt_str = f"Connected ({(yt.get('channel') or {}).get('title') or 'channel'})" if yt["connected"] else "Not connected"
        insights = self._own_channel_insights(force=False)
        top_line = ""
        if insights and insights.get("top_videos"):
            tv = insights["top_videos"][0]
            wt = ", ".join((insights.get("winning_topics") or [])[:4])
            top_line = (
                f"Channel stats: {insights.get('subscribers', 0):,} subs | {insights.get('total_views', 0):,} views\n"
                f"Best video: {tv['title'][:40]} ({tv['views']:,} views)\n"
                f"Hot topics on your channel: {wt or 'n/a'}\n"
            )

        jobs = self._hooks["list_jobs"]() if "list_jobs" in self._hooks else []
        active = [j for j in jobs if j.get("status") in ("queued", "running", "paused")]
        job_lines = []
        for j in active[:4]:
            name = j.get("title") or j.get("upload") or j.get("url") or j["id"]
            job_lines.append(f"• [{j['status']}] {name[:45]} — {j.get('progress', 0)}% ({j.get('message', '')})")
        jobs_block = "\n".join(job_lines) if job_lines else "• None running right now"

        return (
            f"📊 *CLIPMASTER Brain Status*\n"
            f"Mode: {'⏸ Paused' if paused else '🟢 Active 24x7'}\n"
            f"Brain: {brain}\n"
            f"Time (IST): {now_ist.strftime('%Y-%m-%d %I:%M %p')}\n"
            f"Next daily hunt: {next_run.strftime('%Y-%m-%d %I:%M %p IST')}\n"
            f"Gemini keys: {keys['active_index']}/{keys['total']} active\n"
            f"YouTube: {yt_str}\n"
            f"{top_line}"
            f"Pending approvals: {pending} | Total posted: {posted}\n\n"
            f"Active jobs:\n{jobs_block}"
        )

    def _on_command(self, cmd: str, arg: str) -> None:
        if cmd in ("/status", "/s"):
            tg_bot.send(self.status_text())
        elif cmd in ("/analytics", "/stats"):
            tg_bot.send(self.analytics_text(force=True))
        elif cmd in ("/run", "/hunt"):
            if self._state.get("paused"):
                with self._lock:
                    self._state["paused"] = False
                self._save_state()
            tg_bot.send("🚀 Starting an on-demand news, channel & clip hunt right now!")
            threading.Thread(target=self.run_daily_batch, kwargs={"force": True}, daemon=True).start()
        elif cmd == "/pause":
            with self._lock:
                self._state["paused"] = True
            self._save_state()
            self._set_brain("Paused by owner via Telegram")
            if "list_jobs" in self._hooks and "pause_job" in self._hooks:
                for j in self._hooks["list_jobs"]():
                    if j.get("status") in ("queued", "running"):
                        try:
                            self._hooks["pause_job"](j["id"])
                        except Exception:
                            pass
            tg_bot.send("⏸ Autopilot and any running jobs paused. Send /resume anytime.")
        elif cmd == "/resume":
            with self._lock:
                self._state["paused"] = False
            self._save_state()
            self._set_brain("Resumed by owner via Telegram")
            if "list_jobs" in self._hooks and "resume_job" in self._hooks:
                for j in self._hooks["list_jobs"]():
                    if j.get("status") == "paused":
                        try:
                            self._hooks["resume_job"](j["id"])
                        except Exception:
                            pass
            tg_bot.send("▶️ Autopilot resumed!")
        else:
            tg_bot.send(
                "🤖 Commands:\n"
                "/status — Check brain & job progress\n"
                "/analytics — View your YouTube channel top videos & winning topics\n"
                "/run — Hunt news/videos and make clips now\n"
                "/pause — Pause autopilot & active jobs\n"
                "/resume — Resume autopilot & paused jobs"
            )

    def _on_callback(self, data: str, _chat_id: str, msg_id: int) -> None:
        action, _, target = data.partition(":")
        if action == "approve":
            with self._lock:
                alert = (self._state.get("pending_alerts") or {}).pop(target, None)
            self._save_state()
            if not alert:
                tg_bot.update_message(msg_id, "⚠️ That alert was already handled.")
                return
            tg_bot.update_message(msg_id, f"✅ Approved: {alert['title']}\nStarting clipping & 1-hour spaced YouTube scheduling...")
            threading.Thread(target=self._process_approved_alert, args=(alert,), daemon=True).start()
        elif action == "decline":
            with self._lock:
                alert = (self._state.get("pending_alerts") or {}).pop(target, None)
                if alert and alert.get("video_id") not in self._state["seen_videos"]:
                    self._state["seen_videos"].append(alert["video_id"])
            self._save_state()
            title = alert["title"] if alert else "video"
            tg_bot.update_message(msg_id, f"❌ Declined: {title}")
        elif action == "deljob":
            if "delete_job" in self._hooks:
                try:
                    self._hooks["delete_job"](target)
                    tg_bot.update_message(msg_id, f"🗑 Deleted job folder `{target}` to free disk space.")
                except Exception as exc:
                    tg_bot.update_message(msg_id, f"⚠️ Couldn't delete job `{target}`: {exc}")
        elif action == "keepjob":
            tg_bot.update_message(msg_id, f"📁 Kept job folder `{target}` on disk.")

    # ---------- Intelligence gathering (Google News / Social / Channels / YouTube) ----------

    def _fetch_news_headlines(self) -> list[dict[str, str]]:
        queries = [
            "Free Fire India OR Free Fire esports",
            "Nonstop Gaming OR Total Gaming OR FFWS India Free Fire",
            "(site:instagram.com OR site:facebook.com) Free Fire India",
        ]
        headlines: list[dict[str, str]] = []
        seen = set(self._state.get("seen_news") or [])
        for q in queries:
            url = f"https://news.google.com/rss/search?q={urllib.parse.quote(q)}&hl=en-IN&gl=IN&ceid=IN:en"
            try:
                res = requests.get(url, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
                if not res.ok:
                    continue
                root = ET.fromstring(res.text)
                for item in root.findall("./channel/item")[:5]:
                    title = (item.findtext("title") or "").strip()
                    link = (item.findtext("link") or "").strip()
                    pub = (item.findtext("pubDate") or "").strip()
                    if title and title not in seen:
                        headlines.append({"title": title, "link": link, "pub": pub})
            except Exception:
                continue
        return headlines

    def _search_yt(self, query: str, count: int = 6, this_week: bool = True) -> list[dict[str, Any]]:
        opts = source._ydl_base() | {"extract_flat": "in_playlist", "skip_download": True}
        if this_week:
            opts["playlistend"] = count
            target = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(query)}&sp=EgIIAw%3D%3D"
        else:
            target = f"ytsearch{count}:{query}"
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                res = ydl.extract_info(target, download=False)
        except Exception:
            return []
        max_sec = config.MAX_VIDEO_HOURS * 3600
        out = []
        for e in (res or {}).get("entries") or []:
            vid = str(e.get("id") or "").strip()
            if not vid:
                continue
            dur = float(e.get("duration") or 0)
            live_status = str(e.get("live_status") or "")
            if live_status != "is_live" and dur and (dur < 120 or dur > max_sec):
                continue
            out.append({
                "id": vid,
                "url": f"https://www.youtube.com/watch?v={vid}",
                "title": str(e.get("title") or "Untitled"),
                "channel": str(e.get("channel") or e.get("uploader") or "Unknown"),
                "duration": dur,
                "duration_text": discover._fmt_duration(dur) if dur else "Live",
                "view_count": int(e.get("view_count") or 0),
                "views_text": discover._fmt_views(int(e.get("view_count") or 0)),
                "was_live": live_status == "was_live",
                "is_live": live_status == "is_live",
            })
        return out

    def _distill_news_query(self, headlines: list[dict[str, str]]) -> str:
        if not headlines:
            return "Free Fire India esports news"
        joined = "\n".join(f"- {h['title']}" for h in headlines[:8])
        if config.ai_provider() == "gemini":
            try:
                ans = ai_keys.gemini_interaction(
                    "Turn these breaking Free Fire India / esports news headlines into ONE short YouTube search query "
                    "(4-7 words, plain text, no quotes) to find the most relevant recent video:\n" + joined
                )
                clean = " ".join(ans.strip().strip('"').split())[:80]
                if clean:
                    return clean
            except Exception:
                pass
        return headlines[0]["title"].split(" - ")[0][:70]

    def _cross_check_viral(
        self, cands: list[dict[str, Any]], headlines: list[dict[str, str]], winning_topics: list[str]
    ) -> list[dict[str, Any]]:
        """Use Gemini to cross-check verified this-week candidates + news to pick what is truly viral right now."""
        if not cands or config.ai_provider() != "gemini":
            return cands
        top = cands[:8]
        news_block = "\n".join(f"- {h['title']}" for h in headlines[:5]) or "- None"
        cand_block = "\n".join(
            f"[{i}] title={c['title']} | channel={c['channel']} | age={c.get('age_text', '?')} | "
            f"views={c['views_text']} ({int(c.get('views_per_hour', 0))}/hr) | "
            f"length={c['duration_text']} | type={'stream VOD' if c.get('was_live') else 'video'}"
            for i, c in enumerate(top)
        )
        schema = {
            "type": "object",
            "properties": {
                "winner_index": {"type": "integer"},
                "why_viral": {"type": "string"},
                "ordered_indices": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["winner_index", "why_viral", "ordered_indices"],
        }
        prompt = (
            f"Breaking Free Fire India / Esports news right now:\n{news_block}\n\n"
            f"Topics winning on our channel: {', '.join(winning_topics[:5]) or 'Free Fire India esports'}\n\n"
            f"Verified THIS-WEEK candidates:\n{cand_block}\n\n"
            "Cross-check views/hour momentum, freshness, and current news/esports hype. "
            "Pick winner_index for the single most viral scene/video RIGHT NOW and give a short 1-sentence why_viral, "
            "plus ordered_indices from best to worst."
        )
        try:
            raw = ai_keys.gemini_interaction(prompt, schema=schema)
            data = json.loads(raw)
            order = list(dict.fromkeys([int(data["winner_index"]), *[int(i) for i in (data.get("ordered_indices") or [])]]))
            why = str(data.get("why_viral") or "").strip()
            out: list[dict[str, Any]] = []
            for idx in order:
                if 0 <= idx < len(top):
                    item = dict(top[idx])
                    if idx == int(data["winner_index"]) and why:
                        item["source_note"] = why
                    out.append(item)
            for i, c in enumerate(top):
                if i not in order:
                    out.append(c)
            out.extend(cands[8:])
            return out
        except Exception:
            return cands

    def _gather_candidates(self) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, Any]]]:
        self._set_brain("Scanning Google News & social trends (Instagram/Facebook/Web)")
        headlines = self._fetch_news_headlines()

        raw_videos: list[dict[str, Any]] = []
        raw_vods: list[dict[str, Any]] = []
        seen_ids = set(self._state.get("seen_videos") or [])
        seen_live = set(self._state.get("seen_live") or [])
        max_age = self._max_age_days()
        skip_streams = self._skip_streams()

        self._set_brain("Checking monitored channels & live streams (this week)")
        for ch in self._channels():
            ch_low = ch.lower()
            # Live check uses regular ytsearch (live streams are right now, not sorted by week filter).
            for item in self._search_yt(f"{ch} free fire", count=3, this_week=False):
                if item["is_live"] and ch_low in item["channel"].lower():
                    if item["id"] not in seen_live:
                        with self._lock:
                            self._state["seen_live"].append(item["id"])
                            self._state.setdefault("active_lives", {})[item["id"]] = {
                                "id": item["id"],
                                "title": item["title"],
                                "channel": item["channel"],
                                "url": item["url"],
                            }
                        self._save_state()
                        tg_bot.send(
                            f"🔴 *LIVE STREAM STARTED!*\n"
                            f"{item['channel']} is live: {item['title']}\n"
                            f"{item['url']}\n"
                            "I'll alert you when it ends so you can run it fast on your PC!"
                        )
            # Fresh videos/VODs strictly from THIS WEEK
            for item in self._search_yt(f"{ch} free fire", count=4, this_week=True):
                if item["is_live"] or item["id"] in seen_ids:
                    continue
                tagged = item | {"source_note": f"Monitored channel: {ch}"}
                if item["was_live"]:
                    raw_vods.append(tagged)
                else:
                    raw_videos.append(tagged)

        if headlines:
            self._set_brain("Finding this-week YouTube videos matching breaking news")
            news_q = self._distill_news_query(headlines)
            for item in self._search_yt(news_q, count=5, this_week=True):
                if item["is_live"] or item["id"] in seen_ids:
                    continue
                tagged = item | {"source_note": f"Breaking news: {headlines[0]['title'][:90]}"}
                if item["was_live"]:
                    raw_vods.append(tagged)
                else:
                    raw_videos.append(tagged)

        self._set_brain("Searching top viral this-week Free Fire videos")
        insights = self._own_channel_insights(force=False)
        winning_topics = [t.lower() for t in (insights.get("winning_topics") or [])]
        topics = list(self._topics())
        for wt in winning_topics[:2]:
            q = f"Free Fire {wt}"
            if q not in topics:
                topics.append(q)
        for topic in topics[:4]:
            try:
                for item in self._search_yt(topic, count=5, this_week=True):
                    if item["is_live"] or item["id"] in seen_ids:
                        continue
                    tagged = item | {"source_note": f"Trending this week on '{topic}'"}
                    if item["was_live"]:
                        raw_vods.append(tagged)
                    else:
                        raw_videos.append(tagged)
            except Exception:
                continue

        def dedup(lst: list[dict[str, Any]]) -> list[dict[str, Any]]:
            by_id: dict[str, dict[str, Any]] = {}
            for c in lst:
                old = by_id.get(c["id"])
                if not old or c.get("view_count", 0) > old.get("view_count", 0):
                    by_id[c["id"]] = c
            return list(by_id.values())

        if len(raw_vods) < 3:
            try:
                for item in self._search_yt("free fire india live stream", count=6, this_week=True):
                    if item["is_live"] or item["id"] in seen_ids:
                        continue
                    if item["was_live"] or float(item.get("duration") or 0) >= 1200:
                        raw_vods.append(item | {"source_note": "This-week livestream VOD"})
            except Exception:
                pass

        self._set_brain(f"Verifying upload dates (strictly last {max_age} days) & viral velocity")
        verified_videos = discover.verify_freshness(dedup(raw_videos), max_age_days=max_age, check_limit=10)
        verified_vods = discover.verify_freshness(dedup(raw_vods), max_age_days=max_age, check_limit=10)
        if not skip_streams:
            verified_videos = dedup(verified_videos + verified_vods)

        ranked_videos = self._cross_check_viral(verified_videos, headlines, winning_topics)
        ranked_vods = self._cross_check_viral(verified_vods, headlines, winning_topics) if verified_vods else []
        return ranked_videos, headlines, ranked_vods

    def _pick_current_shorts_source(
        self, pool: list[dict[str, Any]], max_age_days: int,
    ) -> dict[str, Any] | None:
        """Pick current fresh video/stream VOD for Shorts (prefers Tier-1 creators & high velocity)."""
        max_h = max_age_days * 24.0
        max_vod_sec = self._max_vod_hours() * 3600
        eligible = [
            c for c in pool
            if c.get("age_hours") is not None
            and float(c["age_hours"]) <= max_h
            and (not float(c.get("duration") or 0) or 60 <= float(c["duration"]) <= max_vod_sec)
        ]
        if not eligible:
            return None

        # Avoid low-view re-streamers when Tier-1 creators or high-view viral videos exist.
        quality = [
            c for c in eligible
            if c.get("tier1") or discover.is_tier1_creator(c.get("channel", ""))
            or int(c.get("view_count") or 0) >= 40_000
            or float(c.get("views_per_hour") or 0.0) >= 2500.0
        ]
        if quality:
            eligible = quality

        def key_fn(c: dict[str, Any]) -> tuple[int, int, float]:
            age = float(c.get("age_hours", 999.0))
            recency_tier = 0 if age <= 48 else 1 if age <= 96 else 2
            t1 = 1 if (c.get("tier1") or discover.is_tier1_creator(c.get("channel", ""))) else 0
            return (-recency_tier, t1, float(c.get("views_per_hour") or 0.0))

        eligible.sort(key=key_fn, reverse=True)
        return eligible[0]

    def _pick_long_livestream(
        self, verified_vods: list[dict[str, Any]], verified_videos: list[dict[str, Any]], max_age_days: int,
    ) -> dict[str, Any] | None:
        """Strictly target a current livestream VOD (never a 10-15 min regular upload) to cut a 5-6m clip."""
        max_h = max_age_days * 24.0
        max_vod_sec = self._max_vod_hours() * 3600

        def ok_vod(c: dict[str, Any], min_dur: int, require_live_vod: bool) -> bool:
            dur = float(c.get("duration") or 0)
            age = c.get("age_hours")
            if age is None or float(age) > max_h:
                return False
            if require_live_vod and not c.get("was_live"):
                return False
            return min_dur <= dur <= max_vod_sec

        # Primary: actual ended livestreams >= 20 min (never 10-15 min videos)
        streams = [c for c in verified_vods if ok_vod(c, 1200, True)]
        if not streams:
            streams = [c for c in verified_videos if ok_vod(c, 1200, True)]
        # Fallback only if another stream-length recording >= 30 min exists (still skips 10-15m videos)
        if not streams:
            streams = [c for c in (verified_vods + verified_videos) if ok_vod(c, 1800, False)]
        if not streams:
            return None
        streams.sort(
            key=lambda c: (-(0 if float(c.get("age_hours", 999)) <= 72 else 1), float(c.get("views_per_hour") or 0.0)),
            reverse=True,
        )
        return streams[0]

    # ---------- Scheduling & Posting ----------

    def _next_hourly_slot(self, min_from_now_minutes: int = 15) -> datetime:
        now_utc = datetime.now(timezone.utc)
        candidate = now_utc + timedelta(minutes=min_from_now_minutes)
        with self._lock:
            slots = []
            for raw in self._state.get("scheduled_slots") or []:
                try:
                    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                    if dt > now_utc:
                        slots.append(dt)
                except ValueError:
                    pass
        if slots:
            latest = max(slots)
            if latest + timedelta(hours=1) > candidate:
                candidate = latest + timedelta(hours=1)
        # Round up cleanly to the next minute
        candidate = candidate.replace(second=0, microsecond=0) + timedelta(minutes=1)
        with self._lock:
            self._state["scheduled_slots"].append(candidate.isoformat())
        self._save_state()
        return candidate

    def _daily_slots_ist(self) -> tuple[datetime, datetime, datetime]:
        now_ist = datetime.now(IST)
        today = now_ist.replace(minute=0, second=0, microsecond=0)

        def slot(hour: int, fallback_offset_h: int) -> datetime:
            target = today.replace(hour=hour)
            if target <= now_ist + timedelta(minutes=10):
                target = (now_ist + timedelta(hours=fallback_offset_h)).replace(second=0, microsecond=0)
            return target

        s1 = slot(10, 1)
        s2 = max(slot(12, 2), s1 + timedelta(hours=1))
        s3 = max(slot(14, 3), s2 + timedelta(hours=1))
        for dt in (s1, s2, s3):
            with self._lock:
                self._state["scheduled_slots"].append(dt.astimezone(timezone.utc).isoformat())
        self._save_state()
        return s1, s2, s3

    def _wait_for_job(self, job_id: str) -> dict | None:
        get_job = self._hooks.get("get_job")
        if not get_job:
            return None
        while not self._stop.is_set():
            j = get_job(job_id)
            if not j:
                return None
            st = j.get("status")
            if st in ("done", "error"):
                return j
            self._set_brain(f"Processing '{(j.get('title') or j.get('url'))[:35]}' ({j.get('progress', 0)}%)")
            self._stop.wait(4)
        return None

    def _post_and_notify(
        self, job_id: str, schedule_times: list[datetime],
        extra_mined_tags: list[str] | None = None, source_channel: str | None = None,
    ) -> None:
        get_job = self._hooks["get_job"]
        set_yt = self._hooks["set_youtube"]
        j = get_job(job_id)
        if not j or j.get("status") != "done":
            return
        clips = j.get("clips") or []
        if not clips:
            return
        credit_ch = (j.get("channel") or source_channel or "").strip() or None
        credit_line = f"\nCredit: Video clip from {credit_ch}" if credit_ch else ""

        if not youtube.status().get("connected"):
            for idx, clip in enumerate(clips):
                if clip.get("aspect") == "9:16":
                    clip_path = config.JOBS_DIR / job_id / Path(clip["video"]).name
                    cap_tags = " ".join("#" + t.replace(" ", "") for t in [*(clip.get("hashtags") or []), *BASE_SHORTS_TAGS[:4]])
                    tg_bot.send_video(clip_path, f"{clip.get('title') or 'Free Fire Short'}{credit_line}\n\n{cap_tags}")
            tg_bot.send(
                f"✅ Clips ready for '{j.get('title') or j.get('url')}' ({len(clips)} clips), "
                "but YouTube isn't connected yet. Open CLIPMASTER UI and click 'Connect YouTube' to enable auto-posting."
            )
            return

        posted_all = True
        for idx, clip in enumerate(clips):
            if (clip.get("youtube") or {}).get("status") == "done":
                continue
            pub_at = schedule_times[idx] if idx < len(schedule_times) else self._next_hourly_slot()
            is_short = clip.get("aspect") == "9:16"
            extra_tags = BASE_SHORTS_TAGS if is_short else BASE_VIDEO_TAGS
            tags = list(dict.fromkeys([*(clip.get("hashtags") or []), *(extra_mined_tags or []), *extra_tags]))
            title = clip.get("title") or j.get("title") or "Free Fire India Esports Highlight"
            if is_short and "#shorts" not in title.lower() and len(title) <= 92:
                title = f"{title} #Shorts"
            desc = clip.get("description") or clip.get("reason") or title
            try:
                meta = youtube.build_metadata(
                    title=title,
                    description=desc,
                    hashtags=tags,
                    privacy="public",
                    publish_at=pub_at,
                    made_for_kids=False,
                    source_url=j.get("url") or None,
                    source_channel=credit_ch,
                )
                clip_path = config.JOBS_DIR / job_id / Path(clip["video"]).name
                self._set_brain(f"Uploading clip {idx + 1}/{len(clips)} to YouTube...")
                video_id = youtube.upload(clip_path, meta, notify_subscribers=True)
                thumb_note = ""
                if not is_short:
                    custom_jpg = config.JOBS_DIR / job_id / f"{Path(clip['video']).stem}_ctr.jpg"
                    if render.make_custom_thumbnail(clip_path, custom_jpg, clip.get("hook") or title):
                        if youtube.set_thumbnail(video_id, custom_jpg):
                            thumb_note = "\n🖼 Custom CTR thumbnail uploaded!"
                yt_url = f"https://youtu.be/{video_id}"
                sched_ist = pub_at.astimezone(IST).strftime("%Y-%m-%d %I:%M %p IST")
                set_yt(job_id, idx, {"status": "done", "video_id": video_id, "url": yt_url, "scheduled_for": meta["status"]["publishAt"]})
                with self._lock:
                    self._state["posted_count"] = int(self._state.get("posted_count") or 0) + 1
                self._save_state()
                kind = "Short" if is_short else "Video"
                tg_bot.send(f"📺 Scheduled {kind} on YouTube!\nTitle: {title}\nTime: {sched_ist}\nLink: {yt_url}{credit_line}{thumb_note}")
                if is_short:
                    reels_tags = " ".join("#" + t.replace(" ", "") for t in tags[:8])
                    tg_bot.send_video(clip_path, f"📲 Ready for Instagram Reels / Shorts:\n{title}\n\n{desc}{credit_line}\n\n{reels_tags}")
            except Exception as exc:
                posted_all = False
                set_yt(job_id, idx, {"status": "error", "error": str(exc)[:250]})
                if "expired" in str(exc).lower() or "revoked" in str(exc).lower() or "401" in str(exc):
                    self._notify_once(
                        "yt_oauth_expired",
                        "🚨 *YouTube Login Expired!*\n"
                        "Your YouTube OAuth token expired or was revoked. Open CLIPMASTER UI and click 'Connect YouTube' to restore auto-posting.",
                        cooldown_sec=21600,
                    )
                else:
                    tg_bot.send(f"⚠️ Failed uploading clip {idx + 1} for '{j.get('title')}': {exc}")

        if posted_all and job_id not in (self._state.get("cleanup_asked") or []):
            with self._lock:
                self._state["cleanup_asked"].append(job_id)
            self._save_state()
            tg_bot.send(
                f"🧹 Boss, all clips for '{j.get('title') or job_id}' are already posted/scheduled on YouTube.\n"
                "Should I delete that job folder to save disk space?",
                buttons=[[
                    {"text": "🗑 Delete folder", "callback_data": f"deljob:{job_id}"},
                    {"text": "📁 Keep", "callback_data": f"keepjob:{job_id}"},
                ]],
            )

    def _clip_and_schedule(
        self, url: str, clip_count: int, min_len: int, max_len: int, aspect: str,
        slots: list[datetime], prompt: str = "", extra_mined_tags: list[str] | None = None,
        source_channel: str | None = None,
    ) -> None:
        create_job = self._hooks["create_job"]
        job = create_job(
            url=url,
            clip_count=clip_count,
            min_len=min_len,
            max_len=max_len,
            aspect=aspect,
            style="yellow",
            layout="auto",
            hook=True,
            prompt=prompt,
            trim_pauses=True,
            highlight_keywords=True,
            emoji=(aspect == "9:16"),
        )
        finished = self._wait_for_job(job["id"])
        if not finished or finished.get("status") != "done":
            err = (finished or {}).get("error") or "Job stopped before finishing"
            tg_bot.send(f"⚠️ Clipping failed for {url}: {err}")
            return
        self._post_and_notify(job["id"], slots, extra_mined_tags=extra_mined_tags, source_channel=source_channel)

    def run_daily_batch(self, force: bool = False) -> None:
        if "create_job" not in self._hooks:
            return
        now_ist = datetime.now(IST)
        today_str = now_ist.strftime("%Y-%m-%d")
        if not force and (self._state.get("paused") or self._state.get("last_daily_date") == today_str):
            return

        with self._lock:
            self._state["last_daily_date"] = today_str
        self._save_state()

        try:
            candidates, _, verified_vods = self._gather_candidates()
            max_age = self._max_age_days()
            long_on = self._long_enabled()
            shorts_pool = list({c["id"]: c for c in (candidates + verified_vods)}.values())
            pick_shorts = self._pick_current_shorts_source(shorts_pool, max_age)
            pick_video = self._pick_long_livestream(verified_vods, candidates, max_age) if long_on else None

            if not pick_shorts and not pick_video:
                self._set_brain("Idle — no fresh this-week videos or streams found today")
                tg_bot.send(f"ℹ️ Daily hunt finished: no fresh videos or livestreams from the last {max_age} days found right now.")
                return

            with self._lock:
                for p in (pick_shorts, pick_video):
                    if p and p["id"] not in self._state["seen_videos"]:
                        self._state["seen_videos"].append(p["id"])
            self._save_state()

            self._set_brain("Mining trending competitor tags...")
            tag_urls = [p["url"] for p in (pick_shorts, pick_video) if p]
            mined_tags = discover.mine_competitor_tags(tag_urls, limit=10)

            s1, s2, s3 = self._daily_slots_ist()
            short_line = (
                f"Shorts source ({pick_shorts.get('age_text', '')}, {pick_shorts.get('channel', '')}): {pick_shorts['title']} ({pick_shorts['views_text']})"
                if pick_shorts else "Shorts source: None fresh found"
            )
            if not long_on:
                long_line = "Long 5-6m clip: Paused (Shorts-first growth mode)"
            elif pick_video:
                long_line = f"Long 5-6m Livestream ({pick_video.get('age_text', '')}, {pick_video['duration_text']}): {pick_video['title']}"
            else:
                long_line = "Long 5-6m Livestream: Skipped (no fresh 20m+ livestream VOD; 10-15m videos excluded)"
            tg_bot.send(
                "🌅 *Daily Channel Run Started!*\n"
                f"{short_line}\n"
                f"{long_line}\n"
                f"Target slots: {s1.strftime('%I:%M %p')}, {s3.strftime('%I:%M %p IST')}" + (f" + {s2.strftime('%I:%M %p IST')}" if pick_video else "")
            )

            # 10 AM & 2 PM Shorts (2 vertical high-hype clips from verified current sources)
            if pick_shorts:
                self._clip_and_schedule(
                    pick_shorts["url"], 2, 30, 60, "9:16", [s1, s3],
                    prompt="Best high-energy Free Fire clutch, squad wipe, or tournament hype moment aligned with audio spikes",
                    extra_mined_tags=mined_tags,
                    source_channel=pick_shorts.get("channel"),
                )
            # 12 PM Long Video (when enabled: 5-6 minute highlight clip cut from a fresh livestream + thumbnail)
            if pick_video:
                self._clip_and_schedule(
                    pick_video["url"], 1, 300, 360, "16:9", [s2],
                    prompt=(
                        "Find the SINGLE best 5-6 minute match climax or clutch highlight stretch from this livestream "
                        "(intense fights, 1v4 clutches, Booyah final zone). Cut ONLY that highlight clip, never the whole video."
                    ),
                    extra_mined_tags=mined_tags,
                    source_channel=pick_video.get("channel"),
                )

            # Also send top extra news/video alert if more hot candidates exist
            extra = [c for c in candidates if c["id"] not in {p["id"] for p in (pick_shorts, pick_video) if p}]
            if extra:
                self._send_approval_alert(extra[0])
        finally:
            self._set_brain("Idle — waiting for next check or 9:00 AM IST")

    def _send_approval_alert(self, item: dict[str, Any]) -> None:
        alert_id = uuid.uuid4().hex[:8]
        with self._lock:
            if item["id"] in self._state["seen_videos"]:
                return
            self._state["seen_videos"].append(item["id"])
            self._state["pending_alerts"][alert_id] = {
                "id": alert_id,
                "video_id": item["id"],
                "url": item["url"],
                "title": item["title"],
                "channel": item["channel"],
                "views_text": item["views_text"],
                "duration_text": item["duration_text"],
                "source_note": item.get("source_note") or "",
            }
        self._save_state()
        age_part = f" · {item['age_text']}" if item.get("age_text") else ""
        vel_part = f" (~{int(item['views_per_hour']):,}/hr)" if item.get("views_per_hour") else ""
        tg_bot.send(
            f"🔥 Boss, I found a viral video from this week — can you check?\n\n"
            f"🎬 {item['title']}\n"
            f"📺 {item['channel']} · {item['views_text']}{vel_part}{age_part} · {item['duration_text']}\n"
            f"📰 {item.get('source_note', '')}\n"
            f"🔗 {item['url']}",
            buttons=[[
                {"text": "✅ Approve", "callback_data": f"approve:{alert_id}"},
                {"text": "❌ Decline", "callback_data": f"decline:{alert_id}"},
            ]],
        )

    def _process_approved_alert(self, alert: dict[str, Any]) -> None:
        try:
            s1 = self._next_hourly_slot(15)
            s2 = self._next_hourly_slot(15)
            mined = discover.mine_competitor_tags([alert["url"]], limit=8)
            self._clip_and_schedule(
                alert["url"], 2, 30, 60, "9:16", [s1, s2],
                prompt="Free Fire India esports news and top moments", extra_mined_tags=mined,
                source_channel=alert.get("channel"),
            )
        finally:
            self._set_brain("Idle — waiting for next check or 9:00 AM IST")

    def _check_ended_streams(self) -> None:
        with self._lock:
            lives = dict(self._state.get("active_lives") or {})
        if not lives:
            return
        opts = source._ydl_base() | {"skip_download": True}
        for vid, info_saved in lives.items():
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(info_saved["url"], download=False)
            except Exception as exc:
                self.notify_job_error(vid, exc)
                continue
            if not info or info.get("is_live") or info.get("live_status") == "is_live":
                continue
            with self._lock:
                self._state.get("active_lives", {}).pop(vid, None)
                if vid not in self._state["seen_videos"]:
                    self._state["seen_videos"].append(vid)
            self._save_state()
            dur = discover._fmt_duration(float(info.get("duration") or 0))
            tg_bot.send(
                f"🏁 *LIVE STREAM ENDED — Ready for your PC (run.bat)!*\n"
                f"🎬 {info.get('title') or info_saved['title']}\n"
                f"📺 {info_saved['channel']} · {dur}\n"
                f"🔗 {info_saved['url']}"
            )

    def _check_health(self) -> None:
        now = time.monotonic()
        if self._last_health_at and (now - self._last_health_at) < 21600:
            return
        self._last_health_at = now
        if youtube.status().get("connected"):
            try:
                youtube._service()
            except Exception as exc:
                self._notify_once(
                    "yt_oauth_expired",
                    f"🚨 *YouTube Login Expired!*\n{exc}\nOpen CLIPMASTER UI and click 'Connect YouTube' to reconnect.",
                    cooldown_sec=21600,
                )
        if source.cookie_source():
            try:
                with yt_dlp.YoutubeDL(source._ydl_base() | {"skip_download": True}) as ydl:
                    ydl.extract_info("https://www.youtube.com/watch?v=dQw4w9WgXcQ", download=False)
            except Exception as exc:
                self.notify_job_error("cookie_health", exc)

    def _monitor_tick(self) -> None:
        if self._state.get("paused") or "create_job" not in self._hooks:
            return
        try:
            self._check_health()
            self._check_ended_streams()
            candidates, headlines, verified_vods = self._gather_candidates()
            for h in headlines[:10]:
                if h["title"] not in self._state["seen_news"]:
                    with self._lock:
                        self._state["seen_news"].append(h["title"])
            self._save_state()

            cooldown = self._alert_cooldown_sec()
            now = time.monotonic()
            last_alert = self._alert_sent_at.get("discovery_alert", 0.0)
            cooldown_ok = not last_alert or (now - last_alert) >= cooldown
            if candidates and cooldown_ok:
                self._alert_sent_at["discovery_alert"] = now
                self._send_approval_alert(candidates[0])
            elif verified_vods and cooldown_ok:
                top_vod = verified_vods[0]
                if top_vod["id"] not in self._state["seen_videos"]:
                    self._alert_sent_at["discovery_alert"] = now
                    with self._lock:
                        self._state["seen_videos"].append(top_vod["id"])
                    self._save_state()
                    tg_bot.send(
                        f"📺 *Top Viral Stream VOD This Week (for your PC run.bat):*\n"
                        f"🎬 {top_vod['title']}\n"
                        f"📺 {top_vod['channel']} · {top_vod['views_text']} · {top_vod.get('age_text', '')} · {top_vod['duration_text']}\n"
                        f"🔗 {top_vod['url']}"
                    )
        finally:
            self._set_brain("Idle — waiting for next check or 9:00 AM IST")

    def _loop(self) -> None:
        while not self._stop.is_set():
            now_ist = datetime.now(IST)
            if not self._state.get("paused"):
                if now_ist.hour >= self._daily_hour_ist() and self._state.get("last_daily_date") != now_ist.strftime("%Y-%m-%d"):
                    self.run_daily_batch()
                elif time.monotonic() - self._last_poll_at >= self._poll_seconds():
                    self._last_poll_at = time.monotonic()
                    self._monitor_tick()
            self._stop.wait(30)


brain = AutopilotBrain()
