"""AI co-host: a short spoken reaction when a hit is named on stream. Off by default.

When a Double Rare or better is first named on stream (trusted, not a re-show), Claude
writes one spoken line from facts pokepipe computed: card, rarity, market price if
known, new for the collection, set progress, pack. Nothing it isn't given, and never
what the creator paid. The creator's narration style guide (`config/style.md`) sets
the voice. ElevenLabs reads it (cached by text, like the posts' voiceovers), and the
overlay's `widgets=voice` browser source plays it with a subtitle. Add exactly one
such source in OBS: two canvases would otherwise play the line twice.

Latency: a line lands about 3-6 s after the card is named (Claude at low effort,
then speech), so it reacts after the creator rather than with them.

Cost: each line is one small Claude call (~$0.01) plus ~80 characters of speech. A
per-stream cap (`LIVE_COHOST_MAX_USD`, default $1) is checked before every call; once
it's reached the co-host stops for the stream. Every line, with its cost, goes to
`cohost.json` in the session folder. Hits that pile up (a god pack) are spoken in
order, and one more than 30 s stale is skipped: a late reaction is worse than none.

The model call follows the narration stage's shape (`narration/script.py`): the
official SDK, server-side fallbacks on a refusal, refusals and truncation handled.
"""

from __future__ import annotations

import queue
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from pokepipe.live.events import CohostEvent, RevealEvent

MAX_WORDS = 16
STALE_SECONDS = 30.0
SAFE_NAME = re.compile(r"^[0-9]{3,6}-[a-z0-9-]{1,60}\.mp3$")

SYSTEM = """You are the co-host voice on a Pokémon TCG pack-opening livestream. A card \
detector has just confirmed a hit on camera. Write ONE short spoken reaction line \
(at most {max_words} words) for text-to-speech.

Rules:
- Use only the facts given. Never invent a card, a price, a rarity or a number.
- Mention the price only if one is given, and only as the card's market price.
- Plain spoken English: no emoji, no hashtags, no stage directions, no quotes.
- Don't repeat the wording of the recent lines.
Reply with the line only.

The creator's style guide (match its tone and words):
{style}"""


class CohostFacts(BaseModel):
    card: str
    rarity: str | None
    number: str
    price_usd: float | None = None
    new_card: bool = False
    pack: int | None = None
    rare_slot: bool = False
    owned: int | None = None
    total: int | None = None
    set_name: str = ""
    hits_this_stream: int = 0
    recent_lines: list[str] = []

    def prompt(self) -> str:
        lines = [f"Card: {self.card} #{self.number} ({self.rarity or 'unknown rarity'})"]
        if self.price_usd is not None:
            lines.append(f"Market price: ${self.price_usd:.2f}")
        lines.append("New to the collection: " + ("yes" if self.new_card else "no, a duplicate"))
        if self.pack:
            lines.append(f"Pack {self.pack}" + (", the rare slot" if self.rare_slot else ""))
        if self.owned is not None and self.total:
            lines.append(f"{self.set_name} progress: {self.owned}/{self.total} cards")
        lines.append(f"Hits so far this stream: {self.hits_this_stream}")
        if self.recent_lines:
            lines.append("Recent lines (don't repeat): " + " | ".join(self.recent_lines))
        return "\n".join(lines)


def clean_line(text: str, max_words: int = MAX_WORDS) -> str:
    """One spoken line: first line only, quotes stripped, capped at max_words."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = line.strip().strip('"“”').strip()
    words = line.split()
    if len(words) > max_words:
        line = " ".join(words[:max_words]).rstrip(",;:") + "!"
    return line


class CohostError(RuntimeError):
    pass


@dataclass
class ClaudeLineWriter:
    """Writes a line with Claude. Returns (line, cost in USD)."""

    client: object
    style: str = ""
    model: str = "claude-opus-5-5"
    effort: str = "low"  # a one-liner: lowest latency
    usd_per_mtok_in: float = 4.0
    usd_per_mtok_out: float = 20.0
    estimate_usd: float = 0.02  # what one call may cost, for the budget check

    def __call__(self, facts: CohostFacts) -> tuple[str, float]:
        from pokepipe.narration.script import FALLBACK_BETA

        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,  # room for thinking at low effort; the line itself is short
            betas=[FALLBACK_BETA],
            fallbacks="default",
            output_config={"effort": self.effort},
            system=[{"type": "text", "cache_control": {"type": "ephemeral"},
                     "text": SYSTEM.format(max_words=MAX_WORDS,
                                           style=self.style.strip() or "(none given)")}],
            messages=[{"role": "user", "content": facts.prompt()}],
        )
        usage = response.usage
        cost = (usage.input_tokens * self.usd_per_mtok_in
                + usage.output_tokens * self.usd_per_mtok_out) / 1_000_000
        if response.stop_reason == "refusal":
            raise CohostError("the model declined this line (refusal)")
        text = "".join(b.text for b in response.content if b.type == "text")
        line = clean_line(text)
        if not line:
            raise CohostError(f"no line in the response (stop: {response.stop_reason})")
        return line, cost


@dataclass
class ElevenLabsSpeaker:
    """Speaks a line with ElevenLabs, cached by text. Returns (mp3 bytes, cost)."""

    client: object  # narration.voice.ElevenLabsClient
    settings: object  # narration.voice.VoiceSettings
    cache: object  # narration.voice.VoiceCache

    def estimate(self, text: str) -> float:
        return self.settings.cost(len(text))

    def __call__(self, text: str) -> tuple[bytes, float]:
        key = self.cache.key(text, self.settings)
        hit = self.cache.get(key)
        if hit is not None:
            return hit[0], 0.0
        audio, alignment = self.client.synthesize(text, self.settings)
        self.cache.put(key, audio, alignment)
        return audio, self.settings.cost(len(text))


class CohostLine(BaseModel):
    reveal_id: int
    card: str
    text: str
    audio: str | None = None
    usd: float = 0.0
    error: str = ""


class CohostLog(BaseModel):
    """`cohost.json` in the session folder."""

    max_usd: float
    spent_usd: float = 0.0
    lines: list[CohostLine] = []
    stopped: str = ""


@dataclass
class Cohost:
    write: Callable[[CohostFacts], tuple[str, float]]
    speak: Callable[[str], tuple[bytes, float]] | None  # None: subtitles only
    publish: Callable[[CohostEvent], object]
    folder: Path  # the session folder; audio goes to <folder>/cohost/
    snapshot: Callable[[], object]  # bus.snapshot, for progress and recent hits
    max_usd: float = 1.0
    line_estimate: float = 0.02
    speech_estimate: Callable[[str], float] = lambda text: 0.0
    clock: Callable[[], float] = time.monotonic
    log: Callable[[str], None] = print
    state: CohostLog = field(init=False)
    _queue: queue.Queue = field(default_factory=queue.Queue)
    _seen: set[int] = field(default_factory=set)
    _worker: threading.Thread | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.state = CohostLog(max_usd=self.max_usd)

    # --- bus side ----------------------------------------------------------------------

    def on_event(self, event) -> None:
        if (isinstance(event, RevealEvent) and event.hit and event.trusted and not event.repeat
                and not event.rejected and event.id not in self._seen):
            self._seen.add(event.id)
            self._queue.put((self.clock(), event))

    def start(self) -> None:
        self._worker = threading.Thread(target=self._loop, daemon=True, name="cohost")
        self._worker.start()

    def stop(self, timeout: float = 15.0) -> CohostLog:
        self._queue.put(None)
        if self._worker is not None:
            self._worker.join(timeout)
        self._save()
        return self.state

    # --- worker ------------------------------------------------------------------------

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            queued_at, event = item
            if self.state.stopped:
                continue
            if self.clock() - queued_at > STALE_SECONDS:
                self.log(f"co-host: skipped {event.name} (too late to react)")
                continue
            self.say(event)

    def _facts(self, event: RevealEvent) -> CohostFacts:
        snap = self.snapshot()
        progress = getattr(snap, "progress", None)
        reveals = getattr(snap, "reveals", {}) or {}
        hits = sum(1 for r in reveals.values() if r.hit and r.trusted and not r.repeat)
        pack = (getattr(snap, "packs", {}) or {}).get(event.pack) if event.pack else None
        rare_slot = bool(pack and event.position and event.position == pack.expected)
        return CohostFacts(
            card=event.name, rarity=event.rarity, number=event.number,
            price_usd=event.price_usd, new_card=event.new_card, pack=event.pack,
            rare_slot=rare_slot, owned=progress.owned if progress else None,
            total=progress.total if progress else None,
            set_name=progress.set_name if progress else "", hits_this_stream=hits,
            recent_lines=[line.text for line in self.state.lines[-3:] if line.text],
        )

    def _afford(self, usd: float) -> bool:
        if self.state.spent_usd + usd > self.max_usd:
            self.state.stopped = (f"stopped at ${self.state.spent_usd:.2f}: the next line "
                                  f"would pass LIVE_COHOST_MAX_USD (${self.max_usd:.2f})")
            self.log(f"co-host: {self.state.stopped}")
            return False
        return True

    def say(self, event: RevealEvent) -> CohostLine | None:
        """Write, voice and publish one line (worker thread; public for tests)."""
        if not self._afford(self.line_estimate):
            return None
        line = CohostLine(reveal_id=event.id, card=event.name, text="")
        try:
            line.text, cost = self.write(self._facts(event))
            line.usd += cost
            self.state.spent_usd += cost
            if self.speak is not None and self._afford(self.speech_estimate(line.text)):
                audio, cost = self.speak(line.text)
                line.usd += cost
                self.state.spent_usd += cost
                slug = re.sub(r"[^a-z0-9]+", "-", event.card_id.lower()).strip("-")[:40]
                name = f"{event.id:03d}-{slug or 'card'}.mp3"
                path = self.folder / "cohost" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(audio)
                line.audio = name
        except Exception as exc:  # noqa: BLE001 — the stream goes on without the line
            line.error = f"{type(exc).__name__}: {exc}"[:200]
            self.log(f"co-host: {event.name}: {line.error}")
        with self._lock:
            self.state.lines.append(line)
        self._save()
        if line.text:
            self.publish(CohostEvent(reveal_id=event.id, card=event.name, text=line.text,
                                     audio=f"/cohost/{line.audio}" if line.audio else None))
        return line

    def _save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        with self._lock:
            text = self.state.model_dump_json(indent=2)
        (self.folder / "cohost.json").write_text(text, encoding="utf-8")
