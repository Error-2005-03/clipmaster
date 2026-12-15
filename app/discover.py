"""Discover popular and recent (this-week) YouTube videos or stream VODs for a topic."""
from __future__ import annotations

import math
import re
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import yt_dlp
from pydantic import BaseModel, Field

from . import ai_keys, config, source

TIER1_CREATORS = (
    "total gaming", "ajjubhai", "nonstop gaming", "free fire india esports",
    "free fire india official", "garena free fire", "pahadi gaming",
    "rocky & rdx", "rocky and rdx", "desi gamers", "amitbhai",
    "gyan gaming", "badge 99", "lokesh gamer", "as gaming",
    "two side gamers", "tsg", "ffws", "gw manish",
)


def is_tier1_creator(channel: str) -> bool:
    low = (channel or "").lower()
    return any(t in low for t in TIER1_CREATORS)


class _PickItem(BaseModel):
    index: int = Field(description="0-based index of the chosen video from the candidate list")
    why: str = Field(description="Short 1-sentence reason why this video is viral right now and great for clips")


class _PickList(BaseModel):
    picks: list[_PickItem]


def _fmt_views(n: int | None) -> str:
    if not n:
        return "Views hidden"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M views"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K views"
    return f"{n} views"


def _fmt_duration(sec: float) -> str:
    s = max(0, int(sec))
    h, m, rem = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{rem:02d}" if h else f"{m}:{rem:02d}"


def _fmt_age(age_hours: float) -> str:
    if age_hours < 24:
        return f"{max(1, int(round(age_hours)))}h ago"
    return f"{max(1, int(round(age_hours / 24)))}d ago"


def _best_thumb(entry: dict[str, Any]) -> str:
    thumbs = entry.get("thumbnails") or []
    if thumbs:
        return str(thumbs[-1].get("url") or thumbs[0].get("url") or "")
    vid = entry.get("id")
    return f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg" if vid else ""


def _parse_upload_ts(info: dict[str, Any]) -> float | None:
    for key in ("release_timestamp", "timestamp"):
        val = info.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    ud = str(info.get("upload_date") or "").strip()
    if len(ud) == 8 and ud.isdigit():
        try:
            dt = datetime.strptime(ud, "%Y%m%d").replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            pass
    return None


def _search_candidates(topic: str, fetch: int = 12, this_week: bool = True) -> list[dict[str, Any]]:
    opts = source._ydl_base() | {"extract_flat": "in_playlist", "skip_download": True}
    if this_week:
        opts["playlistend"] = fetch
        query_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(topic)}&sp=EgIIAw%3D%3D"
    else:
        query_url = f"ytsearch{fetch}:{topic}"
    with yt_dlp.YoutubeDL(opts) as ydl:
        res = ydl.extract_info(query_url, download=False)

    max_sec = config.MAX_VIDEO_HOURS * 3600
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for e in (res or {}).get("entries") or []:
        vid = str(e.get("id") or "").strip()
        if not vid or vid in seen:
            continue
        if e.get("live_status") == "is_live":
            continue  # active streams cannot be downloaded until they finish
        dur = float(e.get("duration") or 0)
        if dur and (dur < 60 or dur > max_sec):
            continue
        seen.add(vid)
        views = int(e.get("view_count") or 0)
        was_live = e.get("live_status") == "was_live"
        out.append({
            "id": vid,
            "url": f"https://www.youtube.com/watch?v={vid}",
            "title": str(e.get("title") or "Untitled"),
            "channel": str(e.get("channel") or e.get("uploader") or "Unknown channel"),
            "duration": dur,
            "duration_text": _fmt_duration(dur) if dur else "Unknown length",
            "view_count": views,
            "views_text": _fmt_views(views),
            "was_live": was_live,
            "thumbnail": _best_thumb(e),
            "description": str(e.get("description") or "")[:200],
        })
    return out


def verify_freshness(cands: list[dict[str, Any]], max_age_days: int = 7, check_limit: int = 10) -> list[dict[str, Any]]:
    """Fetch real upload_date/timestamp on shortlisted candidates and drop anything older than `max_age_days`."""
    if not cands:
        return []
    now_ts = time.time()
    max_age_sec = max_age_days * 86400

    def inspect_one(c: dict[str, Any]) -> dict[str, Any] | None:
        opts = source._ydl_base() | {"skip_download": True}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(c["url"], download=False)
        except Exception:
            return None
        if not info or info.get("is_live") or info.get("live_status") == "is_live":
            return None
        ts = _parse_upload_ts(info)
        if ts is None:
            return None
        age_sec = max(0.0, now_ts - ts)
        if age_sec > max_age_sec:
            return None
        views = int(info.get("view_count") or c.get("view_count") or c.get("views") or 0)
        dur = float(info.get("duration") or c.get("duration") or 0)
        if dur and (dur < 60 or dur > config.MAX_VIDEO_HOURS * 3600):
            return None
        age_hours = max(1.0, age_sec / 3600.0)
        hm = info.get("heatmap") or []
        peak_heat = max((float(h.get("value") or 0) for h in hm), default=0.0)
        ch_name = str(info.get("channel") or info.get("uploader") or c.get("channel", ""))
        t1 = is_tier1_creator(ch_name)
        return c | {
            "title": str(info.get("title") or c.get("title", "")),
            "channel": ch_name,
            "tier1": t1,
            "duration": dur,
            "duration_text": _fmt_duration(dur) if dur else c.get("duration_text", ""),
            "view_count": views,
            "views_text": _fmt_views(views),
            "was_live": info.get("live_status") == "was_live" or c.get("was_live", False),
            "upload_date": str(info.get("upload_date") or ""),
            "age_hours": round(age_hours, 1),
            "age_text": _fmt_age(age_hours),
            "views_per_hour": round(views / age_hours, 1),
            "has_heatmap": peak_heat >= 0.7,
        }

    # Check top candidates sorted roughly by current views first.
    shortlist = sorted(cands, key=lambda x: x.get("view_count") or x.get("views") or 0, reverse=True)[:check_limit]
    verified: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(inspect_one, shortlist):
            if res is not None:
                verified.append(res)
    verified.sort(
        key=lambda x: (x.get("views_per_hour", 0) * (1.6 if x.get("tier1") else 1.0), x.get("view_count", 0)),
        reverse=True,
    )
    return verified


def _heuristic_rank(cands: list[dict[str, Any]], topic: str, limit: int) -> list[dict[str, Any]]:
    toks = {w for w in topic.lower().split() if len(w) > 1}

    def score(c: dict[str, Any]) -> float:
        title_low = c["title"].lower()
        hits = sum(1 for t in toks if t in title_low)
        vel = math.log10(max(c.get("views_per_hour") or c["view_count"], 1) + 1)
        vod_bonus = 0.4 if c.get("was_live") else 0.0
        len_bonus = 0.6 if c["duration"] >= 300 else 0.0
        return vel + 1.2 * hits + vod_bonus + len_bonus

    ranked = sorted(cands, key=score, reverse=True)[:limit]
    out = []
    for c in ranked:
        age = f", {c['age_text']}" if c.get("age_text") else ""
        tag = "Trending stream VOD" if c.get("was_live") else "Trending video"
        out.append(c | {"why": f"{tag} ({c['views_text']}{age}, {c['duration_text']})."})
    return out


def _ai_rank(cands: list[dict[str, Any]], topic: str, limit: int, provider: str) -> list[dict[str, Any]]:
    lines = "\n".join(
        f"[{i}] title={c['title']} | channel={c['channel']} | age={c.get('age_text', '?')} | "
        f"views={c['views_text']} ({int(c.get('views_per_hour', 0))}/hr) | "
        f"length={c['duration_text']} | type={'stream VOD' if c['was_live'] else 'video'}"
        for i, c in enumerate(cands)
    )
    prompt = (
        f"Topic: {topic}\n\n"
        f"Fresh YouTube candidates from THIS WEEK:\n{lines}\n\n"
        f"Pick the {min(limit, len(cands))} best videos or stream VODs for clipping viral moments right now. "
        f"Prioritize: (1) highest views-per-hour momentum right now, (2) strong relevance to '{topic}', "
        f"and (3) high-energy / viral clip potential. Return best first with distinct indices."
    )
    system = "You select the hottest viral YouTube videos from this week for creating short-form clips."

    if provider == "gemini":
        out = ai_keys.gemini_interaction(f"{system}\n\n{prompt}", schema=_PickList.model_json_schema())
        parsed = _PickList.model_validate_json(out)
    elif provider == "claude":
        import anthropic

        client = anthropic.Anthropic()
        response = client.messages.parse(
            model=config.CLAUDE_MODEL,
            max_tokens=2048,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=_PickList,
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            raise RuntimeError("Model declined.")
        parsed = response.parsed_output
    else:
        from . import local_llm

        raw = local_llm.chat_json(system, prompt, _PickList.model_json_schema())
        parsed = _PickList.model_validate_json(raw)

    picked: list[dict[str, Any]] = []
    seen_idx: set[int] = set()
    for item in parsed.picks:
        if 0 <= item.index < len(cands) and item.index not in seen_idx:
            seen_idx.add(item.index)
            picked.append(cands[item.index] | {"why": item.why.strip()})
            if len(picked) >= limit:
                break
    return picked


def discover_videos(topic: str, limit: int = 5, max_age_days: int = 7) -> dict[str, Any]:
    """Search YouTube for `topic` (this week) and return 4-5 verified fresh viral picks."""
    query = " ".join(topic.split()).strip()
    if len(query) < 2:
        raise ValueError("Please enter a topic to search.")
    raw = _search_candidates(query, fetch=12, this_week=(max_age_days <= 7))
    cands = verify_freshness(raw, max_age_days=max_age_days, check_limit=10) if max_age_days > 0 else raw
    if not cands:
        return {"topic": query, "method": "none", "picks": []}

    provider = config.ai_provider()
    if provider:
        try:
            picks = _ai_rank(cands, query, limit, provider)
            if picks:
                return {"topic": query, "method": provider, "picks": picks}
        except Exception:
            pass
    return {"topic": query, "method": "basic", "picks": _heuristic_rank(cands, query, limit)}


def mine_competitor_tags(urls: list[str], limit: int = 12) -> list[str]:
    """Extract trending YouTube tags & hashtags from top-performing competitor videos."""
    opts = source._ydl_base() | {"skip_download": True}
    counts: dict[str, int] = {}
    for url in urls[:3]:
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
        except Exception:
            continue
        raw_tags = list((info or {}).get("tags") or [])
        desc = str((info or {}).get("description") or "")
        raw_tags.extend(re.findall(r"#([A-Za-z0-9_]{2,40})", desc))
        for tag in raw_tags:
            clean = " ".join(str(tag).replace("#", "").split()).strip()
            if 2 <= len(clean) <= 35:
                key = clean.lower()
                counts[key] = counts.get(key, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], len(kv[0])))
    return [t for t, _ in ranked[:limit]]
