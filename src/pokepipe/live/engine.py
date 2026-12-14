"""The live loop: frames → CLIP matches → segments → events.

Runs in one worker thread. Matching uses small batches (2 frames = 0.5 s at 4 fps)
so the GPU stays busy without adding much delay; a reveal reaches the overlay about
1 s after the card is in the shot. If matching falls behind the feed, a `behind`
status says so (OBS encodes on the 3060's separate NVENC chip, so this shouldn't happen).

Every frame's top matches are kept, so the session can be written out at the end in
the same formats offline detection uses (`session.py`).
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Protocol

from pokepipe.detection.frames import Frame
from pokepipe.detection.matcher import FrameResult
from pokepipe.live.bus import EventBus
from pokepipe.live.chat import ChatAdapter, ChatContext, answer
from pokepipe.live.events import ChatAnswerEvent, StatusEvent
from pokepipe.live.segmenter import LiveSegmenter
from pokepipe.live.tracker import Fix, FixError, LiveTracker


class Matcher(Protocol):
    def match_batch(self, frames: list[Frame]) -> list[FrameResult]: ...


def batched(frames: Iterable[Frame], size: int,
            stop: threading.Event | None = None) -> Iterator[list[Frame]]:
    batch: list[Frame] = []
    for frame in frames:
        if stop is not None and stop.is_set():
            break
        batch.append(frame)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


class LiveEngine:
    def __init__(self, matcher: Matcher, segmenter: LiveSegmenter, tracker: LiveTracker,
                 bus: EventBus, batch_size: int = 2, behind_after: float = 3.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.matcher = matcher
        self.segmenter = segmenter
        self.tracker = tracker
        self.bus = bus
        self.batch_size = batch_size
        self.behind_after = behind_after
        self.clock = clock
        self.results: list[FrameResult] = []
        self.max_lag = 0.0
        # Fixes from the dock (server thread), applied here between batches so the
        # tracker is only ever touched by this thread.
        self.fixes: queue.Queue[Fix] = queue.Queue()

    def _publish(self, events) -> None:
        for event in events:
            self.bus.publish(event)

    def apply_fixes(self, now: float) -> None:
        while True:
            try:
                fix = self.fixes.get_nowait()
            except queue.Empty:
                return
            try:
                self._publish(self.tracker.correct(fix, now))
            except FixError as exc:
                self.bus.publish(StatusEvent(state="live", message=f"fix ignored: {exc}",
                                             time=round(now, 2)))

    def step(self, result: FrameResult) -> None:
        """One matched frame through the segmenter and tracker."""
        self.results.append(result)
        for change in self.segmenter.push(result):
            self._publish(self.tracker.on_change(change, result.time))
        self._publish(self.tracker.tick(result.time))

    def run(self, frames: Iterable[Frame], stop: threading.Event | None = None) -> None:
        """Process frames until the feed ends, `stop` is set or Ctrl+C. The session is
        closed properly in every case (open cards and the pack are finalised)."""
        self.bus.publish(StatusEvent(state="live", message="watching for cards"))
        self._publish(self.tracker.start())
        try:
            self._loop(frames, stop)
        finally:
            self.finish()

    def _loop(self, frames: Iterable[Frame], stop: threading.Event | None) -> None:
        t0: float | None = None
        behind = False
        now = 0.0
        for batch in batched(frames, self.batch_size, stop):
            if t0 is None:  # wall-clock moment of feed time 0
                t0 = self.clock() - batch[0].time
            for result in self.matcher.match_batch(batch):
                self.step(result)
                now = result.time
            self.apply_fixes(now)
            # How far the newest processed frame trails the feed.
            lag = self.clock() - t0 - now
            self.max_lag = max(self.max_lag, lag)
            if (lag > self.behind_after) != behind:
                behind = not behind
                self.bus.publish(StatusEvent(
                    state="behind" if behind else "live", time=round(now, 2),
                    message=f"detection {lag:.1f}s behind the feed" if behind else
                    "caught up"))

    def finish(self) -> None:
        last = self.results[-1].time if self.results else 0.0
        self.apply_fixes(last)
        for change in self.segmenter.flush():
            self._publish(self.tracker.on_change(change, last))
        self._publish(self.tracker.finish(last))
        self.bus.publish(StatusEvent(state="ended", time=round(last, 2),
                                     message="stream ended"))

def run_chat(adapter: ChatAdapter, ctx: ChatContext, bus: EventBus,
             stop: threading.Event | None = None) -> None:
    """Answer chat commands until the adapter ends or `stop` is set. Every answer is
    drawn on stream; it's also posted in chat where the platform allows a bot to."""
    for msg in adapter.messages():
        if stop is not None and stop.is_set():
            return
        result = answer(ctx, msg)
        if result is None:
            continue
        command, text = result
        bus.publish(ChatAnswerEvent(platform=msg.platform, user=msg.user,
                                    command=command, text=text))
        if adapter.can_reply:
            try:
                adapter.reply(text, msg)
            except Exception as exc:  # a failed reply must not stop the chat
                bus.publish(StatusEvent(state="live", message=f"{msg.platform} reply "
                                        f"failed: {exc}"[:200]))
