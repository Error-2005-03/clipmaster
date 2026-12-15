# CLIPMASTER

**Built & Maintained by [Error-2005-03](https://github.com/Error-2005-03) — A free, open-source alternative to OpusClip. Turn long YouTube videos, livestreams, or local files into viral, captioned vertical Shorts and highlight clips on your own computer.**

[![tests](https://github.com/Error-2005-03/clipmaster/actions/workflows/tests.yml/badge.svg)](https://github.com/Error-2005-03/clipmaster/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Runs offline](https://img.shields.io/badge/runs-offline-brightgreen)
![No API key](https://img.shields.io/badge/API%20key-not%20needed-brightgreen)
![No GPU](https://img.shields.io/badge/GPU-not%20needed-brightgreen)
[![GitHub stars](https://img.shields.io/github/stars/Error-2005-03/clipmaster?style=social)](https://github.com/Error-2005-03/clipmaster/stargazers)

Paste a YouTube link. CLIPMASTER finds the best 30–60 second moments, crops them to vertical 9:16 around the speaker, burns in animated word-by-word captions, and ranks them by how likely they are to hold a viewer.

- **Free and unlimited.** No credits, no monthly plan, no watermark, no clips that expire after 3 days.
- **Runs offline.** Moment picking uses a local AI model (Qwen via Ollama). No API key, no account, your videos never leave your computer.
- **Works on an ordinary laptop.** No GPU needed; it was built and tested on a 4-core Intel laptop CPU.

> Not affiliated with OpusClip. "OpusClip" is mentioned only to describe what this project is an alternative to.

![CLIPMASTER all-features desktop screenshot](docs/ss.png)

<details>
<summary>Mobile UI screenshot</summary>

![CLIPMASTER mobile screenshot](docs/ss-mobile.png)

</details>

## CLIPMASTER vs OpusClip

| | CLIPMASTER | OpusClip Free | OpusClip paid |
|---|---|---|---|
| Price | **Free forever** | $0 | from $15/month |
| Clips per month | **Unlimited** | 60 credits | 150+ credits |
| Watermark | **None** | Yes | No |
| Clips expire | **Never** | After 3 days | After 30 days+ |
| Runs on your computer, offline | **Yes** | No | No |
| Your videos stay private | **Yes** | Uploaded | Uploaded |
| Open source | **Yes (MIT)** | No | No |
| AI picks + viral score | Yes | No score | Yes |
| Animated captions + 9:16 reframe | Yes | Yes | Yes |
| B-roll, scheduler, team features | Not yet | No | Yes |

*OpusClip details from its public pricing page, November 2026.*

## What it does

1. **AI Topic Discovery & Video Download:** Paste a link, drop a local video (`MP4/MOV/MKV/WebM`), or type a topic to let AI discover the best trending videos/streams from the past 7 days (`Find 5 picks`). Transcribes automatically via YouTube captions or local `faster-whisper`.
2. **Viral Moment Picking & Scoring:** Picks the strongest hooks (`15–30s`, `30–60s`, `45–60s`, `60–90s`, or `5–7m` highlights), scores retention potential, and drafts titles, hooks, descriptions, and hashtags (supports English + Hindi Devanagari fonts).
3. **5 Smart Framing Modes:** `Auto`, `Fill (speaker tracking)`, `Fit (blurred backdrop)`, `Split (facecam + gameplay)`, and `Podcast (two speakers stacked)`.
4. **7+ Animated Caption Styles + Effects:** Live UI preview cards (`Bold Yellow`, `Comic`, `Impact`, `Tall`, `Build-up`, etc.) with one-click **Keyword Highlight**, **Auto Emoji**, **Hook banner**, and **Pause / "uh" filler removal**.
5. **In-App Clip Editor & Re-cut:** Fine-tune start/end timestamps, title, or caption text inside the app and re-render instantaneously without re-downloading.
6. **One-Click YouTube Scheduling & 24×7 Autopilot:** Export MP4s/ZIPs, schedule Shorts straight to YouTube, or automate daily clipping + notifications with the built-in **Telegram Bot**.

## Install

You need **Python 3.10+**, **ffmpeg** and, for AI moment picking, **Ollama**.

### 1. Prerequisites

| | Windows | macOS | Linux |
|---|---|---|---|
| Python | [python.org](https://www.python.org/downloads/) | `brew install python` | your package manager |
| ffmpeg | `winget install Gyan.FFmpeg` | `brew install ffmpeg` | `sudo apt install ffmpeg` |
| Ollama | [ollama.com/download](https://ollama.com/download) | [ollama.com/download](https://ollama.com/download) | `curl -fsSL https://ollama.com/install.sh \| sh` |
| Deno *(YouTube downloads need a JS runtime)* | `winget install DenoLand.Deno` | `brew install deno` | `curl -fsSL https://deno.land/install.sh \| sh` |

Node.js works instead of Deno if you already have it.

### 2. Download the AI model (about 3.3 GB, once)

```
ollama pull qwen3.5:4b
```

### 3. Set up CLIPMASTER

```
git clone https://github.com/Error-2005-03/clipmaster.git
cd clipmaster
```

- **Windows:** double-click `setup.bat`
- **macOS / Linux:** `./setup.sh`

## Run

- **Windows:** double-click `run.bat`
- **macOS / Linux:** `./run.sh`

Then open **http://127.0.0.1:9000**, paste a YouTube link (or drop in a video file) and click **Get clips**.

## Using it

- **Discover or Paste:** Paste any YouTube URL, upload a local file (`MP4`, `MOV`, `MKV`, `WebM`), or enter a niche topic and click **Find 5 picks** to discover recent trending videos/streams.
- **Clip settings:** Pick number of clips (`3/5/8/10`), clip length (`15–30s`, `30–60s`, `45–60s`, `60–90s`, or `5–7m` highlights), aspect ratio (`9:16`, `1:1`, `16:9`), caption style (live preview + keyword highlights + auto-emoji), and framing (`Auto`, `Fill`, `Fit`, `Split`, `Podcast`).
- **Focus (optional):** Describe what moments to extract, or restrict the time window with **From** and **To** (e.g. `12:30`).
- **Edit & Export:** Click **Download**, **Edit** (adjust start/end/captions/title), **Post to YouTube**, or open **⋯** to copy captions or delete a clip. Use **Download all** for a ZIP bundle.

The page works with a keyboard and a screen reader: every control has a label and a visible focus ring, and progress and upload changes are announced.

## 24×7 Autopilot & Telegram Bot (optional)

CLIPMASTER can monitor topics/channels automatically and post or send clips to your Telegram:
1. Copy `.env.example` to `.env` (already done by `setup.bat` / `./setup.sh`).
2. Set `AUTOPILOT_ENABLED=true`, `AUTOPILOT_DAILY_HOUR_IST=9`, `AUTOPILOT_TOPICS=...`, `AUTOPILOT_CHANNELS=...`.
3. Add `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (restricted strictly to your chat ID) to control CLIPMASTER via `/status`, `/run`, `/pause`, `/resume`, `/help`.

## How long it takes

On a 4-core laptop CPU, a 12-minute video takes about **10 minutes**: a few minutes for the AI to read it, then about 1–3 minutes per clip to render. Longer videos take proportionally longer. Fewer clips means faster results.

## Post straight to YouTube

Connect your channel once and every clip gets a **Post to YouTube** button: the AI's title, description and hashtags are filled in, and you can post now or **schedule** it (YouTube publishes it at that time, even if your computer is off). Setup takes about 5 minutes with your own free Google app: see **[docs/youtube-setup.md](docs/youtube-setup.md)**.

## Choosing the AI

Set this in `.env` (copy it from `.env.example`):

| Option | Cost | Speed | Setting |
|---|---|---|---|
| **Local Qwen** (default) | Free | Slow on CPU | `AI_PROVIDER=ollama` |
| Google Gemini | Free tier | Fast | `AI_PROVIDER=gemini` + `GEMINI_API_KEY` (supports `GEMINI_API_KEY_1`…`_10` auto-rotation) |
| Anthropic Claude | Paid | Fast | `AI_PROVIDER=claude` + `ANTHROPIC_API_KEY` |
| None | Free | Fastest | `AI_PROVIDER=none` (basic scoring by rules) |

On a machine with more RAM or a GPU, try a bigger local model for better picks, e.g. `OLLAMA_MODEL=qwen3.5:9b`.

## Known limitations

- The small local model sometimes gets facts or numbers wrong in titles. **Check titles before posting.**
- Face tracking is basic (OpenCV, frontal faces only). Fast camera cuts can make the crop lag, and podcast mode can miss speakers filmed in profile. There is no audio-based active-speaker detection; framing favours the biggest, steadiest face.
- Posting is built in for YouTube only; for TikTok and Reels, download the MP4 and upload it yourself.
- If YouTube says **"Sign in to confirm you're not a bot"**, click **Add YouTube cookies** on the failed video and follow the steps. In short: install the **Get cookies.txt LOCALLY** browser extension, export your cookies from youtube.com while signed in, choose the file, then click **Try again**. Cookies stay on your computer. They last a few weeks; add a fresh file if downloads get blocked again. You can also download the video yourself and upload the file. (Advanced: `YTDLP_COOKIES_FILE` or `YTDLP_COOKIES_FROM_BROWSER=firefox` in `.env` also work.)

## Roadmap

- [x] Filler word and silence removal
- [x] "Prompt to clip": describe the moment you want
- [x] Post and schedule directly to YouTube
- [x] Edit clip start/end and caption text before export
- [x] Keyword and emoji highlights in captions
- [x] AI topic video discovery & 5–7 min highlight mode
- [x] 24×7 Autopilot + Telegram Bot controller
- [x] Multi-key Gemini failover & Hindi Devanagari font rendering
- [ ] Brand template (logo, fonts, colours)

## Running Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

Contributions are welcome! Open an issue or pull request on [Error-2005-03/clipmaster](https://github.com/Error-2005-03/clipmaster/issues) and see [CONTRIBUTING.md](CONTRIBUTING.md). If CLIPMASTER saves you time, a ⭐ helps other people find it.

## Use responsibly

Only post clips of videos you own, or that the creator allows you to clip (for example through a creator's clipping or affiliate program). Re-uploading other people's streams or videos without permission can lead to Content ID claims and copyright strikes.

Monetization is a separate question: YouTube's [reused-content policy](https://support.google.com/youtube/answer/1311392) is separate from copyright and **applies even if you have permission from the original creator**. Channels that mostly repost others' content with little of their own added can be refused monetization.

Downloading from YouTube may also break YouTube's Terms of Service. You are responsible for how you use this tool.

## License

[MIT](LICENSE)
