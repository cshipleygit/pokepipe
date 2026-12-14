"""What the live engine tells the outside world, independent of any streaming platform.

The overlays are web pages that OBS draws *into the video*, so they look the same on
TikTok, Twitch, YouTube or several at once. Only chat differs by platform, and it
goes through adapters (`chat.py`). Everything the engine knows is one of these
events: the overlays, the streamer's dock and the session log all read the same
stream, and `session.json` is rebuilt from it.

Prices may appear on stream (they're the same market prices as the post price tags).
What the creator paid never does (the guard test scans this package too).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field


class RevealEvent(BaseModel):
    """A card on camera. Sent when it first qualifies, again whenever the judgement
    changes while it is held up, and once more with `final=True` when it is put away.
    Overlays show a card only once `trusted` (see review.auto.trust)."""

    type: Literal["reveal"] = "reveal"
    id: int = Field(description="stable per card showing in this session")
    card_id: str
    name: str
    number: str
    rarity: str | None
    hit: bool = Field(description="Double Rare or better (cards.rarity.is_special)")
    image: str = Field(description="URL of the reference scan on the live server")
    price_usd: float | None = Field(None, description="market price of its base printing")
    new_card: bool = Field(description="this card number isn't in the collection yet")
    repeat: bool = Field(False, description="already shown in this pack: a re-show")
    pack: int | None = Field(None, description="1-based pack; None until it is a pack")
    position: int | None = Field(None, description="1-based card number within the pack")
    trusted: bool
    why_not: str = ""
    confidence: float
    lead: float | None
    final: bool = False
    decided_by: Literal["auto", "you"] = "auto"  # "you": fixed from the dock
    rejected: bool = Field(False, description="the streamer said it isn't a card")
    detected_card_id: str = Field("", description="what detection saw, before any fix")
    time: float = Field(description="seconds since the stream started")


class PackEvent(BaseModel):
    type: Literal["pack"] = "pack"
    phase: Literal["opened", "closed"]
    index: int
    cards: int
    expected: int
    time: float


class ProgressEvent(BaseModel):
    """Card-number progress (any printing). Master-set progress needs reverse holos,
    which only the post-stream review settles, so the stream shows card numbers."""

    type: Literal["progress"] = "progress"
    set_name: str
    owned: int
    total: int
    base_owned: int
    base_total: int
    new_this_stream: int


class MilestoneEvent(BaseModel):
    """Progress crossed a line worth celebrating on stream."""

    type: Literal["milestone"] = "milestone"
    kind: Literal["count", "base", "full", "hits"]
    title: str
    detail: str = ""
    time: float = 0.0


class ChaseCard(BaseModel):
    card_id: str
    name: str
    number: str
    rarity: str | None
    image: str
    price_usd: float | None = None


class ChaseEvent(BaseModel):
    """The rarest cards still missing (the chase board), re-sent when one is pulled."""

    type: Literal["chase"] = "chase"
    cards: list[ChaseCard]
    hits_left: int
    hits_total: int
    pulled: str | None = Field(None, description="card_id just crossed off, if any")


class GameEvent(BaseModel):
    """The "call the rare slot" round (games.py): open / locked / settled / void."""

    type: Literal["game"] = "game"
    round: int
    phase: Literal["open", "locked", "settled", "void"]
    pack: int | None = None
    guesses: int = 0
    tally: dict[str, int] = Field(default_factory=dict)  # option label -> guesses
    answer: str | None = None  # the rare slot's rarity, once settled
    card: str | None = None
    winners: list[dict] = Field(default_factory=list)  # {user, points}
    leaderboard: list[dict] = Field(default_factory=list)
    note: str = ""


class PollOption(BaseModel):
    label: str
    votes: int = 0


class PollEvent(BaseModel):
    """A chat poll (polls.py): sent on start, on every vote, and on close."""

    type: Literal["poll"] = "poll"
    number: int
    phase: Literal["open", "closed"]
    question: str
    options: list[PollOption]
    total: int = 0
    winner: str | None = None  # an option's label, or "tie"; once closed


class CohostEvent(BaseModel):
    """A spoken co-host line (cohost.py), played by the `widgets=voice` source."""

    type: Literal["cohost"] = "cohost"
    reveal_id: int
    card: str
    text: str
    audio: str | None = None  # URL on the live server; None: subtitle only


class ChatAnswerEvent(BaseModel):
    """A chat command's answer, drawn on stream. Works on platforms where a bot can't
    post in chat (TikTok): everyone watching sees it, whatever app they watch in."""

    type: Literal["chat_answer"] = "chat_answer"
    platform: str
    user: str
    command: str
    text: str


class StatusEvent(BaseModel):
    type: Literal["status"] = "status"
    state: Literal["starting", "live", "behind", "ended"]
    message: str = ""
    time: float = 0.0


LiveEvent = Annotated[
    RevealEvent | PackEvent | ProgressEvent | MilestoneEvent | ChaseEvent | GameEvent
    | CohostEvent | PollEvent | ChatAnswerEvent | StatusEvent,
    Field(discriminator="type"),
]


class Envelope(BaseModel):
    """An event with its sequence number, as stored in events.jsonl and sent over SSE."""

    seq: int
    event: LiveEvent
