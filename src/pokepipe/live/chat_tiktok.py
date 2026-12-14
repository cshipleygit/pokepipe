"""TikTok LIVE chat, read with the unofficial `TikTokLive` library (optional extra).

TikTok has no official API for LIVE chat (2026-12), so this uses TikTokLive, a
third-party reader. Things to know:

- **Unofficial.** It reads the same web traffic tikTok.com uses, which TikTok's terms
  don't allow and which can break whenever TikTok changes it. Everything else in live
  mode carries on if it fails: chat is the only part that stops.
- **Read-only.** Posting needs the creator's TikTok session cookies, which pokepipe
  will not handle. Answers are drawn on stream instead (`ChatAnswerEvent`).
- **Signing server.** The library signs its requests through Euler Stream's server.
  A free tier with rate limits needs no key; `TIKTOK_SIGN_API_KEY` raises the limits.
- **License.** TikTokLive is under a modified AGPL-3.0, so it's an optional install
  (`pip install -e .[tiktok-live]`), never bundled with pokepipe.

The library is asyncio-based; the adapter runs it on its own event loop in a worker
thread and hands comments to `messages()` through a queue. If the creator isn't live
yet, it retries until they are, so `live run` can be started before going live.
"""

from __future__ import annotations

import asyncio
import queue
import threading
from collections.abc import Callable, Iterator
from typing import Protocol

from pokepipe.live.chat import ChatMessage

PLATFORM = "tiktok"


class Connection(Protocol):
    """One connection to a TikTok LIVE room. `run` returns when the room closes."""

    async def run(self) -> None: ...

    async def close(self) -> None: ...


# (unique_id, on_comment(user, text), on_connect(), sign_api_key) -> Connection
ConnectionFactory = Callable[
    [str, Callable[[str, str], None], Callable[[], None], str | None], Connection]


class Fatal(Exception):
    """Retrying won't help (no such user)."""


class TikTokLiveConnection:
    """The only code that touches the TikTokLive library."""

    def __init__(self, unique_id: str, on_comment: Callable[[str, str], None],
                 on_connect: Callable[[], None], sign_api_key: str | None = None) -> None:
        try:
            from TikTokLive import TikTokLiveClient
            from TikTokLive.client.web.web_settings import WebDefaults
            from TikTokLive.events import CommentEvent, ConnectEvent
        except ImportError as exc:
            raise Fatal("TikTok chat needs the optional extra: pip install -e .[tiktok-live]"
                        ) from exc
        if sign_api_key:
            WebDefaults.tiktok_sign_api_key = sign_api_key
        self.client = TikTokLiveClient(unique_id=unique_id)

        async def on_event(event: CommentEvent) -> None:
            on_comment(display_name(event.user), event.content or "")

        async def on_connected(_event: ConnectEvent) -> None:
            on_connect()

        self.client.add_listener(CommentEvent, on_event)
        self.client.add_listener(ConnectEvent, on_connected)

    async def run(self) -> None:
        from TikTokLive.client.errors import UserNotFoundError

        try:
            await self.client.connect(fetch_live_check=True)
        except UserNotFoundError as exc:
            raise Fatal(f"no TikTok user {self.client.unique_id!r}") from exc

    async def close(self) -> None:
        await self.client.disconnect()


def display_name(user) -> str:
    """The commenter's display name, else their @handle. TikTokLive 7 names these
    `nickname` / `display_id` (older releases: `nick_name` / `unique_id`)."""
    if user is None:
        return "viewer"
    for attr in ("nickname", "nick_name", "display_id", "unique_id"):
        value = getattr(user, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "viewer"


def explain(exc: BaseException) -> str:
    """A short reason for the log, without importing the library."""
    name = type(exc).__name__
    if name == "UserOfflineError":
        return "not live yet"
    if name == "SignatureRateLimitError":
        return "Euler Stream's free signing limit reached (set TIKTOK_SIGN_API_KEY)"
    return f"{name}: {exc}"[:160]


class TikTokChat:
    platform = PLATFORM
    can_reply = False

    def __init__(self, unique_id: str, stop: threading.Event | None = None,
                 log: Callable[[str], None] = print, sign_api_key: str | None = None,
                 retry_seconds: float = 30.0,
                 connect: ConnectionFactory = TikTokLiveConnection) -> None:
        self.unique_id = unique_id.lstrip("@")
        self.stop = stop or threading.Event()
        self.log = log
        self.sign_api_key = sign_api_key
        self.retry_seconds = retry_seconds
        self.connect = connect

    def messages(self) -> Iterator[ChatMessage]:
        inbox: queue.Queue[ChatMessage | None] = queue.Queue()
        worker = threading.Thread(target=lambda: asyncio.run(self._run(inbox)), daemon=True,
                                  name="tiktok-chat")
        worker.start()
        while True:
            try:
                item = inbox.get(timeout=0.5)
            except queue.Empty:
                if self.stop.is_set():
                    return
                continue
            if item is None:  # the worker gave up (fatal error) or was stopped
                return
            yield item

    def reply(self, text: str) -> None:  # pragma: no cover - can_reply is False
        raise NotImplementedError("TikTok chat is read-only here")

    async def _run(self, inbox: queue.Queue) -> None:
        def on_comment(user: str, text: str) -> None:
            if text.strip():
                inbox.put(ChatMessage(PLATFORM, user, text.strip()))

        last_note = ""

        def on_connect() -> None:
            nonlocal last_note
            last_note = f"TikTok chat: connected to @{self.unique_id}"
            self.log(last_note)

        try:
            while not self.stop.is_set():
                try:
                    conn = self.connect(self.unique_id, on_comment, on_connect,
                                        self.sign_api_key)
                    if await self._until_stopped(conn.run(), conn):
                        return
                    note = "TikTok chat: room closed; reconnecting when live again"
                except Fatal as exc:
                    self.log(f"TikTok chat stopped: {exc}")
                    return
                except Exception as exc:  # network, signing, offline: try again later
                    note = f"TikTok chat: {explain(exc)}; retrying in {self.retry_seconds:.0f}s"
                if note != last_note:  # don't repeat "not live yet" every 30 s
                    self.log(note)
                    last_note = note
                await self._sleep(self.retry_seconds)
        finally:
            inbox.put(None)

    async def _until_stopped(self, run, conn: Connection) -> bool:
        """Run the connection until it ends; True if it ended because of `stop`."""
        task = asyncio.ensure_future(run)
        while not task.done():
            if self.stop.is_set():
                await conn.close()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                return True
            await asyncio.wait({task}, timeout=0.25)
        task.result()  # re-raise what ended it
        return False

    async def _sleep(self, seconds: float) -> None:
        end = asyncio.get_running_loop().time() + seconds
        while not self.stop.is_set() and asyncio.get_running_loop().time() < end:
            await asyncio.sleep(0.1)
