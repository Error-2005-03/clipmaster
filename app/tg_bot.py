"""Telegram bot client strictly restricted to a single authorized TELEGRAM_CHAT_ID."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Callable

import requests

CommandHandler = Callable[[str, str], None]
CallbackHandler = Callable[[str, str, int], None]


def bot_token() -> str:
    return os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()


def allowed_chat_id() -> str:
    return os.environ.get("TELEGRAM_CHAT_ID", "").strip()


def is_configured() -> bool:
    return bool(bot_token() and allowed_chat_id())


def _api(method: str, payload: dict | None = None, timeout: int = 15) -> dict | None:
    token = bot_token()
    if not token:
        return None
    url = f"https://api.telegram.org/bot{token}/{method}"
    try:
        res = requests.post(url, json=payload or {}, timeout=timeout)
        data = res.json()
        return data if data.get("ok") else None
    except Exception:
        return None


def send(text: str, buttons: list[list[dict[str, str]]] | None = None) -> int | None:
    """Send a message strictly to TELEGRAM_CHAT_ID. Returns message_id or None."""
    chat_id = allowed_chat_id()
    if not bot_token() or not chat_id:
        return None
    msg_text = text[:4000]
    payload: dict = {
        "chat_id": chat_id,
        "text": msg_text,
        "disable_web_page_preview": False,
    }
    if buttons:
        payload["reply_markup"] = {"inline_keyboard": buttons}
    data = _api("sendMessage", payload, timeout=15)
    if not data:
        return None
    return (data.get("result") or {}).get("message_id")


def send_video(video_path: Path, caption: str = "") -> int | None:
    """Send a rendered Short MP4 (<= 49 MB) directly to TELEGRAM_CHAT_ID for 1-tap cross-posting."""
    token = bot_token()
    chat_id = allowed_chat_id()
    if not token or not chat_id or not video_path.is_file():
        return None
    if video_path.stat().st_size > 49 * 1024 * 1024:
        return None
    url = f"https://api.telegram.org/bot{token}/sendVideo"
    try:
        with open(video_path, "rb") as f:
            res = requests.post(
                url,
                data={"chat_id": chat_id, "caption": caption[:1000], "supports_streaming": "true"},
                files={"video": (video_path.name, f, "video/mp4")},
                timeout=120,
            )
        data = res.json()
        if data.get("ok"):
            return (data.get("result") or {}).get("message_id")
    except Exception:
        pass
    return None


def answer_callback(callback_id: str, text: str = "") -> None:
    if not callback_id or not bot_token():
        return
    _api("answerCallbackQuery", {"callback_query_id": callback_id, "text": text[:190]}, timeout=10)


def update_message(message_id: int, text: str | None = None) -> None:
    """Remove inline buttons (and optionally update text) after a button is clicked."""
    chat_id = allowed_chat_id()
    if not message_id or not chat_id or not bot_token():
        return
    if text is not None:
        _api("editMessageText", {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text[:4000],
            "reply_markup": {"inline_keyboard": []},
        }, timeout=10)
    else:
        _api("editMessageReplyMarkup", {
            "chat_id": chat_id,
            "message_id": message_id,
            "reply_markup": {"inline_keyboard": []},
        }, timeout=10)


class TelegramPoller:
    """Background long-polling loop locked to TELEGRAM_CHAT_ID."""

    def __init__(self, on_command: CommandHandler, on_callback: CallbackHandler) -> None:
        self._on_command = on_command
        self._on_callback = on_callback
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._offset = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="clipmaster-tg", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def process_update(self, upd: dict) -> None:
        """Process one Telegram update only if it originates from allowed_chat_id()."""
        owner = allowed_chat_id()
        if not owner:
            return

        cb = upd.get("callback_query")
        if cb:
            msg = cb.get("message") or {}
            chat_id = str((msg.get("chat") or {}).get("id", ""))
            from_id = str((cb.get("from") or {}).get("id", ""))
            if chat_id != owner and from_id != owner:
                return  # unauthorized user: ignore completely
            cb_id = str(cb.get("id") or "")
            data = str(cb.get("data") or "")
            msg_id = int(msg.get("message_id") or 0)
            answer_callback(cb_id, "Got it!")
            try:
                self._on_callback(data, chat_id or from_id, msg_id)
            except Exception as exc:
                send(f"Error handling action: {exc}")
            return

        msg = upd.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id", ""))
        from_id = str((msg.get("from") or {}).get("id", ""))
        if chat_id != owner and from_id != owner:
            return  # unauthorized user: ignore completely
        text = str(msg.get("text") or "").strip()
        if not text:
            return
        cmd = text.split()[0].split("@")[0].lower()
        arg = text[len(text.split()[0]):].strip()
        try:
            self._on_command(cmd, arg)
        except Exception as exc:
            send(f"Command failed: {exc}")

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not is_configured():
                self._stop.wait(10)
                continue
            data = _api("getUpdates", {"offset": self._offset, "timeout": 25, "allowed_updates": ["message", "callback_query"]}, timeout=35)
            if not data:
                self._stop.wait(5)
                continue
            for upd in data.get("result") or []:
                uid = int(upd.get("update_id") or 0)
                if uid >= self._offset:
                    self._offset = uid + 1
                self.process_update(upd)
            time.sleep(0.2)
