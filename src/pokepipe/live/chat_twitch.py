"""Twitch chat: read over an EventSub WebSocket, reply with the Send Chat Message API.

Setup, once: register an app at dev.twitch.tv/console (client type **Public**), put
its Client ID in `.env` as `TWITCH_CLIENT_ID`, then `pokepipe live twitch-login`.
`--chat twitch` reads the signed-in account's own channel, or `--twitch-channel`.

How a session runs (`TwitchChat._run`):
1. Check the token and work out who reads and which channel (`twitch_api`).
2. Open the WebSocket. Twitch's first message is `session_welcome` with a session id
   and the keepalive interval; subscribe to `channel.chat.message` with that id
   (Twitch only allows a few seconds for this).
3. Chat arrives as `notification`s. Twitch sends `session_keepalive` when chat is
   quiet; silence longer than the interval (+5 s) means the link is dead, so start
   again from step 2.
4. `session_reconnect` gives a new URL to move to: subscriptions carry over, so no
   new subscription. (The old socket is closed before the new one opens, so a message
   sent in that instant can be missed; acceptable for chat commands.)
5. `revocation` (sign-in revoked, channel gone) ends Twitch chat. Network failures
   retry with backoff, up to 2 minutes apart. Twitch can deliver a notification
   twice, so chat message ids are de-duplicated.

Replies go out as Twitch replies to the asking message (threaded in chat), as the
signed-in user. Answers are drawn on stream as well, as on every platform.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections import deque
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from typing import Literal, Protocol

from pokepipe.live.chat import ChatMessage, Emit, pump, sleep_unless_stopped
from pokepipe.live.twitch_api import EVENTSUB_WS, NotLoggedIn, TwitchApi, TwitchError

PLATFORM = "twitch"


class Socket(Protocol):
    async def recv(self) -> str: ...

    async def close(self) -> None: ...


SocketFactory = Callable[[str], Awaitable[Socket]]


class Fatal(Exception):
    """Retrying won't help: sign-in, scopes, an unknown channel, a revoked subscription."""


class Dropped(Exception):
    """The connection went quiet or closed: start a new session."""


async def websocket_connect(url: str) -> Socket:
    try:
        import websockets
    except ImportError as exc:
        raise Fatal("Twitch chat needs the optional extra: pip install -e .[twitch]") from exc
    return await websockets.connect(url, max_size=2 ** 20)


@dataclass(frozen=True)
class Frame:
    kind: Literal["welcome", "keepalive", "chat", "reconnect", "revoked", "other"]
    message_id: str = ""
    session_id: str = ""
    keepalive: float = 10.0
    url: str = ""
    chat: ChatMessage | None = None
    reason: str = ""


def classify(msg: dict) -> Frame:
    """One EventSub WebSocket message → what it means for us. Pure."""
    meta = msg.get("metadata") or {}
    payload = msg.get("payload") or {}
    kind = meta.get("message_type")
    mid = str(meta.get("message_id") or "")
    if kind == "session_welcome":
        session = payload.get("session") or {}
        keepalive = session.get("keepalive_timeout_seconds")
        return Frame("welcome", mid, session_id=str(session.get("id", "")),
                     keepalive=float(keepalive) if keepalive is not None else 10.0)
    if kind == "session_keepalive":
        return Frame("keepalive", mid)
    if kind == "session_reconnect":
        return Frame("reconnect", mid, url=(payload.get("session") or {}).get("reconnect_url")
                     or "")
    if kind == "revocation":
        return Frame("revoked", mid, reason=(payload.get("subscription") or {}).get("status")
                     or "revoked")
    sub = payload.get("subscription") or {}
    if kind == "notification" and sub.get("type") == "channel.chat.message":
        event = payload.get("event") or {}
        text = ((event.get("message") or {}).get("text") or "").strip()
        user = event.get("chatter_user_name") or event.get("chatter_user_login") or "viewer"
        return Frame("chat", mid, chat=ChatMessage(PLATFORM, user, text,
                                                   event.get("message_id")))
    return Frame("other", mid)


def transient(exc: TwitchError) -> bool:
    """Twitch-side hiccups worth retrying (rate limit, server errors)."""
    status = getattr(exc, "status", None)
    return status is not None and (status == 429 or status >= 500)


class TwitchChat:
    platform = PLATFORM

    def __init__(self, api: TwitchApi, channel: str | None = None,
                 stop: threading.Event | None = None, log: Callable[[str], None] = print,
                 connect: SocketFactory = websocket_connect, url: str = EVENTSUB_WS,
                 keepalive_slack: float = 5.0, retry_seconds: float = 5.0,
                 max_retry_seconds: float = 120.0) -> None:
        self.api = api
        self.channel = channel.lstrip("#@") if channel else None
        self.stop = stop or threading.Event()
        self.log = log
        self.connect = connect
        self.url = url
        self.keepalive_slack = keepalive_slack
        self.retry_seconds = retry_seconds
        self.max_retry_seconds = max_retry_seconds
        self.can_reply = False  # known once signed in (needs user:write:chat)
        self.broadcaster_id = ""
        self.sender_id = ""
        self._seen: deque[str] = deque(maxlen=500)

    def messages(self) -> Iterator[ChatMessage]:
        return pump(self._run, self.stop, "twitch-chat")

    def reply(self, text: str, to: ChatMessage) -> None:
        result = self.api.send_chat(self.broadcaster_id, self.sender_id, text, reply_to=to.id)
        if not result.sent:
            self.log(f"Twitch didn't post a reply: {result.reason or 'dropped'}")

    # --- session ----------------------------------------------------------------------

    async def _setup(self) -> None:
        token = await asyncio.to_thread(self.api.token)
        if not token.can("user:read:chat"):
            raise Fatal("the Twitch sign-in lacks user:read:chat: run "
                        "`pokepipe live twitch-login` again")
        channel = self.channel or token.login
        if channel.lower() == token.login.lower():
            self.broadcaster_id = token.user_id
        else:
            self.broadcaster_id = str((await asyncio.to_thread(self.api.user, channel))["id"])
        self.sender_id = token.user_id
        self.can_reply = token.can("user:write:chat")
        self.log(f"Twitch chat: reading #{channel} as {token.login}"
                 + ("" if self.can_reply else " (read-only: sign-in lacks user:write:chat)"))

    async def _run(self, emit: Emit) -> None:
        try:
            await self._setup()
        except (Fatal, TwitchError) as exc:
            self.log(f"Twitch chat stopped: {exc}")
            return
        url, subscribe, delay = self.url, True, self.retry_seconds
        while not self.stop.is_set():
            try:
                next_url = await self._session(url, subscribe, emit)
                if next_url is None:  # stopped
                    return
                url, subscribe, delay = next_url, False, self.retry_seconds
                continue
            except (Fatal, NotLoggedIn) as exc:
                self.log(f"Twitch chat stopped: {exc}")
                return
            except TwitchError as exc:
                if not transient(exc):
                    self.log(f"Twitch chat stopped: {exc}")
                    return
                self.log(f"Twitch chat: {exc}; reconnecting in {delay:.0f}s")
            except Exception as exc:  # network: the socket closed, DNS, timeouts
                self.log(f"Twitch chat: {type(exc).__name__}: {exc}; reconnecting in "
                         f"{delay:.0f}s"[:200])
            await sleep_unless_stopped(delay, self.stop)
            url, subscribe = self.url, True
            delay = min(delay * 2, self.max_retry_seconds)

    async def _session(self, url: str, subscribe: bool, emit: Emit) -> str | None:
        """One WebSocket session. Returns a reconnect URL, or None once stopped."""
        loop = asyncio.get_running_loop()
        ws = await self.connect(url)
        try:
            quiet_limit = 10 + self.keepalive_slack  # until the welcome says otherwise
            last = loop.time()
            while True:
                if self.stop.is_set():
                    return None
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
                except TimeoutError:
                    if loop.time() - last > quiet_limit:
                        raise Dropped("no message or keepalive from Twitch") from None
                    continue
                last = loop.time()
                frame = classify(json.loads(raw))
                if frame.kind == "welcome":
                    quiet_limit = frame.keepalive + self.keepalive_slack
                    if subscribe:
                        await asyncio.to_thread(self.api.subscribe_chat, frame.session_id,
                                                self.broadcaster_id, self.sender_id)
                elif frame.kind == "chat" and frame.chat and frame.chat.text:
                    # Twitch may deliver a notification twice (same message id).
                    if frame.message_id and frame.message_id in self._seen:
                        continue
                    self._seen.append(frame.message_id)
                    emit(frame.chat)
                elif frame.kind == "reconnect" and frame.url:
                    return frame.url
                elif frame.kind == "revoked":
                    raise Fatal(f"Twitch ended the chat subscription ({frame.reason})")
        finally:
            await ws.close()
