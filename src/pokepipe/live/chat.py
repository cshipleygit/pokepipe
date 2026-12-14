"""Chat commands, independent of the streaming platform.

Each platform is an adapter that yields `ChatMessage`s and, where the platform lets a
bot post, can reply. The commands themselves (`answer`) are pure and know nothing
about platforms, so `!progress` works the same on TikTok, Twitch or YouTube.

Answers are also drawn on stream (`ChatAnswerEvent`). That matters on TikTok: it has
no official API for LIVE chat, and the unofficial readers can't post, so an on-screen
answer is the only reply viewers there would see.

Adapters here: `console` (type chat lines in the terminal, to test commands and
overlays). Platform adapters (TikTok, Twitch, YouTube) implement the same protocol.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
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


class ChatAdapter(Protocol):
    platform: str
    can_reply: bool

    def messages(self) -> Iterator[ChatMessage]: ...

    def reply(self, text: str) -> None: ...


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

    def reply(self, text: str) -> None:
        print(f"[chat] {text}")


ADAPTERS: dict[str, Callable[[], ChatAdapter]] = {"console": ConsoleChat}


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
