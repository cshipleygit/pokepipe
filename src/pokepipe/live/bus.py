"""Event bus between the engine (a worker thread) and the web server (asyncio).

Every event gets a sequence number, goes to `events.jsonl`, updates a snapshot and is
fanned out to subscribers. An overlay that (re)loads mid-stream (OBS refreshes browser
sources when a scene is shown) fetches the snapshot, then subscribes from its `seq`,
so it neither misses an event nor replays the alert animations.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field, TypeAdapter

from pokepipe.live.events import (
    ChaseEvent,
    ChatAnswerEvent,
    Envelope,
    GameEvent,
    LiveEvent,
    MilestoneEvent,
    PackEvent,
    PollEvent,
    ProgressEvent,
    RevealEvent,
    StatusEvent,
)

_EVENT = TypeAdapter(LiveEvent)


class LiveSnapshot(BaseModel):
    """Everything an overlay needs to draw the current state: a fold over the events."""

    seq: int = 0
    status: StatusEvent = Field(default_factory=lambda: StatusEvent(state="starting"))
    progress: ProgressEvent | None = None
    packs: dict[int, PackEvent] = Field(default_factory=dict)
    reveals: dict[int, RevealEvent] = Field(default_factory=dict)
    answers: list[ChatAnswerEvent] = Field(default_factory=list)
    chase: ChaseEvent | None = None
    milestones: list[MilestoneEvent] = Field(default_factory=list)
    game: GameEvent | None = None
    games: list[GameEvent] = Field(default_factory=list)  # finished rounds
    poll: PollEvent | None = None

    def apply(self, env: Envelope) -> None:
        self.seq = env.seq
        e = env.event
        if isinstance(e, RevealEvent):
            self.reveals[e.id] = e
        elif isinstance(e, PackEvent):
            self.packs[e.index] = e
        elif isinstance(e, ProgressEvent):
            self.progress = e
        elif isinstance(e, StatusEvent):
            self.status = e
        elif isinstance(e, ChatAnswerEvent):
            self.answers = [*self.answers, e][-5:]
        elif isinstance(e, ChaseEvent):
            self.chase = e
        elif isinstance(e, MilestoneEvent):
            self.milestones = [*self.milestones, e]
        elif isinstance(e, PollEvent):
            self.poll = e
        elif isinstance(e, GameEvent):
            self.game = e
            if e.phase in ("settled", "void"):
                self.games = [*self.games, e]

    def counted(self) -> list[RevealEvent]:
        """Cards that count as pulls this stream: trusted, not re-shows."""
        return [r for r in self.reveals.values() if r.trusted and not r.repeat]

    def needs_check(self) -> list[RevealEvent]:
        """Finished showings the stream never named: the streamer's dock lists them.
        Re-shows are left out: they're the same card again, not another one to check."""
        return [r for r in self.reveals.values()
                if r.final and not r.trusted and not r.repeat and not r.rejected]

    @classmethod
    def replay(cls, path: Path) -> LiveSnapshot:
        snap = cls()
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                snap.apply(Envelope.model_validate_json(line))
        return snap


class EventBus:
    def __init__(self, log_path: Path | None = None, history: int = 2000) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._snapshot = LiveSnapshot()
        self._history: deque[Envelope] = deque(maxlen=history)
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []
        # In-process listeners (games, the co-host), called on the publishing thread
        # after the lock is released, so they may publish in turn.
        self._listeners: list[Callable[[BaseModel], None]] = []
        self.listener_errors: list[str] = []
        self._log = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = log_path.open("a", encoding="utf-8")

    def publish(self, event: BaseModel) -> Envelope:
        with self._lock:
            self._seq += 1
            env = Envelope(seq=self._seq, event=_EVENT.validate_python(event))
            self._snapshot.apply(env)
            self._history.append(env)
            if self._log:
                self._log.write(env.model_dump_json() + "\n")
                self._log.flush()
            subscribers = list(self._subscribers)
        for loop, queue in subscribers:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, env)
            except RuntimeError:  # that subscriber's loop has shut down
                self._drop(queue)
        for listener in list(self._listeners):
            try:
                listener(env.event)
            except Exception as exc:  # noqa: BLE001 — a listener's bug must not stop detection
                self.listener_errors.append(f"{getattr(listener, '__qualname__', listener)}: "
                                            f"{type(exc).__name__}: {exc}"[:300])
                print(f"[live] listener failed: {self.listener_errors[-1]}", file=sys.stderr)
        return env

    def listen(self, listener: Callable[[BaseModel], None]) -> None:
        self._listeners.append(listener)

    def snapshot(self) -> LiveSnapshot:
        with self._lock:
            return self._snapshot.model_copy(deep=True)

    def since(self, seq: int) -> list[Envelope]:
        with self._lock:
            return [e for e in self._history if e.seq > seq]

    def subscribe(self) -> asyncio.Queue:
        """Call from inside the server's event loop."""
        queue: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subscribers.append((asyncio.get_running_loop(), queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._drop(queue)

    def _drop(self, queue: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers = [(lp, q) for lp, q in self._subscribers if q is not queue]

    def close(self) -> None:
        with self._lock:
            if self._log:
                self._log.close()
                self._log = None
