"""Chat commands, independent of the streaming platform.

Each platform is an adapter that yields `ChatMessage`s and, where the platform lets a
bot post, can reply. The commands themselves (`answer`) are pure and know nothing
about platforms, so `!progress` works the same on TikTok, Twitch or YouTube.

Answers are also drawn on stream (`ChatAnswerEvent`). That matters on TikTok: it has
no official API for LIVE chat, and the unofficial readers can't post, so an on-screen
answer is the only reply viewers there would see.

Adapters: `console` (type chat lines in the terminal, to test commands and overlays),
`tiktok` (`chat_tiktok.py`, unofficial, read-only) and `twitch` (`chat_twitch.py`,
official API, replies in chat). Several run at once when a stream goes to more than
one platform (`--chat tiktok,twitch`).
"""

from __future__ import annotations

import asyncio
import queue
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pokepipe.cards import rarity
from pokepipe.cards.models import Card
from pokepipe.live.bus import LiveSnapshot

MAX_ANSWER = 140  # characters: one overlay line, and fits every platform's chat


@dataclass(frozen=True)
class ChatMessage:
    platform: str
    user: str
    text: str
    id: str | None = None  # the platform's message id, where replies can thread on it


class ChatAdapter(Protocol):
    platform: str
    can_reply: bool

    def messages(self) -> Iterator[ChatMessage]: ...

    def reply(self, text: str, to: ChatMessage) -> None: ...


Emit = Callable[[ChatMessage], None]


def pump(run: Callable[[Emit], Awaitable[None]], stop: threading.Event,
         name: str) -> Iterator[ChatMessage]:
    """Messages from an asyncio client, as a plain iterator.

    Platform libraries are asyncio-based; the rest of live mode is threads. `run(emit)`
    runs on its own event loop in a worker thread and calls `emit` for each message;
    this yields them until `run` returns or `stop` is set."""
    inbox: queue.Queue[ChatMessage | None] = queue.Queue()

    async def main() -> None:
        try:
            await run(inbox.put)
        finally:
            inbox.put(None)

    worker = threading.Thread(target=lambda: asyncio.run(main()), daemon=True, name=name)
    worker.start()
    while True:
        try:
            item = inbox.get(timeout=0.5)
        except queue.Empty:
            if stop.is_set():
                worker.join(timeout=3)  # let it close its connection cleanly
                return
            continue
        if item is None:
            return
        yield item


async def until_stopped(work: Awaitable[None], stop: threading.Event,
                        on_stop: Callable[[], Awaitable[None]]) -> bool:
    """Await `work` until it ends; True if it was cut short because `stop` was set
    (then `on_stop` closes the connection first)."""
    task = asyncio.ensure_future(work)
    while not task.done():
        if stop.is_set():
            await on_stop()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return True
        await asyncio.wait({task}, timeout=0.25)
    task.result()  # re-raise what ended it
    return False


async def sleep_unless_stopped(seconds: float, stop: threading.Event) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + seconds
    while not stop.is_set() and loop.time() < end:
        await asyncio.sleep(min(0.1, seconds))


class ConsoleChat:
    """Reads chat lines from the terminal: `name: !progress` or just `!progress`."""

    platform = "console"
    can_reply = False

    def __init__(self, stream=None) -> None:
        self.stream = stream or sys.stdin

    def messages(self) -> Iterator[ChatMessage]:
        for line in self.stream:
            user, sep, text = line.strip().partition(":")
            if not sep or " " in user.strip():
                user, text = "you", line.strip()
            if text.strip():
                yield ChatMessage(self.platform, user.strip(), text.strip())

    def reply(self, text: str, to: ChatMessage) -> None:
        print(f"[chat] @{to.user} {text}")


@dataclass(frozen=True)
class ChatOptions:
    """What adapters may need, from settings and the command line."""

    tiktok_user: str | None = None
    tiktok_sign_api_key: str | None = None
    twitch_client_id: str | None = None
    twitch_channel: str | None = None  # default: the signed-in account's channel
    twitch_token_path: Path | None = None
    stop: threading.Event = field(default_factory=threading.Event)
    log: Callable[[str], None] = print


class ChatSetupError(ValueError):
    pass


def _console(_opts: ChatOptions) -> ChatAdapter:
    return ConsoleChat()


def _tiktok(opts: ChatOptions) -> ChatAdapter:
    from pokepipe.live.chat_tiktok import TikTokChat

    if not opts.tiktok_user:
        raise ChatSetupError("TikTok chat needs your @handle: --tiktok-user or LIVE_TIKTOK_USER")
    return TikTokChat(opts.tiktok_user, stop=opts.stop, log=opts.log,
                      sign_api_key=opts.tiktok_sign_api_key)


def _twitch(opts: ChatOptions) -> ChatAdapter:
    from pokepipe.live.chat_twitch import TwitchChat
    from pokepipe.live.twitch_api import NotLoggedIn, TokenStore, TwitchApi

    if opts.twitch_token_path is None:
        raise ChatSetupError("no Twitch token path configured")
    try:
        api = TwitchApi(opts.twitch_client_id, TokenStore(opts.twitch_token_path))
    except NotLoggedIn as exc:
        raise ChatSetupError(str(exc)) from exc
    if not opts.twitch_token_path.exists():
        raise ChatSetupError("not signed in to Twitch: run `pokepipe live twitch-login`")
    return TwitchChat(api, opts.twitch_channel, stop=opts.stop, log=opts.log)


ADAPTERS: dict[str, Callable[[ChatOptions], ChatAdapter]] = {
    "console": _console, "tiktok": _tiktok, "twitch": _twitch,
}


def make_adapters(spec: str, opts: ChatOptions) -> list[ChatAdapter]:
    """`"tiktok,console"` -> adapters; `"none"` or `""` -> none."""
    names = [n.strip().lower() for n in spec.split(",") if n.strip()]
    if names in ([], ["none"]):
        return []
    unknown = [n for n in names if n not in ADAPTERS]
    if unknown:
        raise ChatSetupError(f"unknown chat {', '.join(unknown)}; choose from "
                             f"none, {', '.join(ADAPTERS)}")
    return [ADAPTERS[n](opts) for n in dict.fromkeys(names)]


# --- commands -----------------------------------------------------------------------


@dataclass
class ChatContext:
    """Read-only data the commands answer from."""

    snapshot: Callable[[], LiveSnapshot]
    cards: dict[str, Card]
    owned_card_ids: frozenset[str]
    cooldown: float = 10.0  # seconds per command, so chat can't flood the overlay
    clock: Callable[[], float] = time.monotonic
    _last: dict[str, float] = field(default_factory=dict)


def _progress(ctx: ChatContext, _arg: str) -> str:
    p = ctx.snapshot().progress
    if p is None:
        return "No set progress yet."
    pct = 100 * p.owned / p.total if p.total else 0
    return (f"{p.set_name}: {p.owned}/{p.total} cards ({pct:.0f}%), "
            f"+{p.new_this_stream} new this stream")


def _pulls(ctx: ChatContext, _arg: str) -> str:
    counted = ctx.snapshot().counted()
    if not counted:
        return "No cards pulled yet this stream."
    hits = sorted((r for r in counted if r.hit), key=lambda r: -rarity.rank(r.rarity))
    best = ", ".join(f"{r.name} ({r.rarity})" for r in hits[:3]) or "no hits yet"
    return f"{len(counted)} cards this stream, {len(hits)} hits: {best}"


def _missing(ctx: ChatContext, arg: str) -> str:
    snap = ctx.snapshot()
    owned = ctx.owned_card_ids | {r.card_id for r in snap.counted()}
    missing = [c for c in ctx.cards.values() if c.id not in owned]
    if arg.strip().lower() in ("hits", "hit"):
        missing = [c for c in missing if rarity.is_special(c.rarity)]
    if not missing:
        return "Nothing missing. Set complete!"
    top = sorted(missing, key=lambda c: -rarity.rank(c.rarity))[:3]
    names = ", ".join(f"{c.name} #{c.number}" for c in top)
    return f"{len(missing)} still missing. Chase: {names}"


def _card(ctx: ChatContext, arg: str) -> str:
    query = arg.strip().lower()
    if len(query) < 3:
        return "Usage: !card <name>"
    matches = [c for c in ctx.cards.values() if query in c.name.lower()]
    if not matches:
        return f"No card called {arg.strip()!r} in this set."
    pulled = {r.card_id for r in ctx.snapshot().counted()}
    parts = []
    for c in sorted(matches, key=lambda c: -rarity.rank(c.rarity))[:3]:
        state = ("pulled today" if c.id in pulled else
                 "owned" if c.id in ctx.owned_card_ids else "missing")
        parts.append(f"{c.name} #{c.number} {c.rarity or ''}: {state}".replace("  ", " "))
    return "; ".join(parts)


def _help(_ctx: ChatContext, _arg: str) -> str:
    return "Commands: " + " ".join(f"!{name}" for name in COMMANDS)


COMMANDS: dict[str, Callable[[ChatContext, str], str]] = {
    "progress": _progress, "pulls": _pulls, "missing": _missing, "card": _card,
    "commands": _help,
}


def answer(ctx: ChatContext, msg: ChatMessage) -> tuple[str, str] | None:
    """(command, answer) for a chat command, or None (not a command, or cooling down)."""
    text = msg.text.strip()
    if not text.startswith("!"):
        return None
    name, _, arg = text[1:].partition(" ")
    name = name.lower()
    handler = COMMANDS.get(name)
    if handler is None:
        return None
    now = ctx.clock()
    if now - ctx._last.get(name, float("-inf")) < ctx.cooldown:
        return None
    ctx._last[name] = now
    reply = handler(ctx, arg)
    return name, reply if len(reply) <= MAX_ANSWER else reply[:MAX_ANSWER - 1] + "…"
