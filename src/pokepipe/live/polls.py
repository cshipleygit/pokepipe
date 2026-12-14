"""Chat polls: "what do we open next?", voted on from every connected platform.

The streamer starts a poll from the dock (2-5 options) and closes it when ready.
Viewers vote with `!vote <number>` (or the start of an option's name); one vote per
viewer per platform, and a later vote replaces an earlier one. Votes are quiet in
chat (no answer, no cooldown); the `widgets=poll` overlay shows the tally live and
the winner when it closes.

The dock (server thread) and chat (chat threads) both touch a poll, so it has a lock.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from pokepipe.live.events import PollEvent, PollOption

MAX_OPTIONS = 5
MAX_LABEL = 40
MAX_QUESTION = 80


class PollError(ValueError):
    pass


class PollBox:
    def __init__(self, publish: Callable[[PollEvent], object]) -> None:
        self.publish = publish
        self._lock = threading.Lock()
        self._number = 0
        self._question = ""
        self._options: list[str] = []
        self._votes: dict[tuple[str, str], int] = {}
        self._open = False

    def start(self, question: str, options: list[str]) -> PollEvent:
        question = " ".join(question.split())[:MAX_QUESTION]
        options = [" ".join(o.split())[:MAX_LABEL] for o in options if o.strip()]
        if not question:
            raise PollError("ask a question")
        if not 2 <= len(options) <= MAX_OPTIONS:
            raise PollError(f"give 2 to {MAX_OPTIONS} options")
        if len({o.lower() for o in options}) != len(options):
            raise PollError("options must differ")
        with self._lock:
            self._number += 1
            self._question, self._options = question, options
            self._votes, self._open = {}, True
            event = self._event()
        self.publish(event)
        return event

    def vote(self, platform: str, user: str, arg: str) -> bool:
        """Record a vote; False if no poll is open or the choice isn't an option."""
        choice = arg.strip().lower()
        with self._lock:
            if not self._open or not choice:
                return False
            if choice.isdigit() and 1 <= int(choice) <= len(self._options):
                index = int(choice) - 1
            else:
                matches = [i for i, o in enumerate(self._options) if o.lower().startswith(choice)]
                if len(matches) != 1:
                    return False
                index = matches[0]
            self._votes[(platform, user)] = index
            event = self._event()
        self.publish(event)
        return True

    def close(self) -> PollEvent:
        with self._lock:
            if not self._open:
                raise PollError("no poll is open")
            self._open = False
            event = self._event()
        self.publish(event)
        return event

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    def _event(self) -> PollEvent:
        counts = [0] * len(self._options)
        for index in self._votes.values():
            counts[index] += 1
        winner = None
        if not self._open and any(counts):
            top = max(counts)
            leaders = [i for i, n in enumerate(counts) if n == top]
            winner = self._options[leaders[0]] if len(leaders) == 1 else "tie"
        return PollEvent(number=self._number, phase="open" if self._open else "closed",
                         question=self._question,
                         options=[PollOption(label=o, votes=n)
                                  for o, n in zip(self._options, counts, strict=True)],
                         total=len(self._votes), winner=winner)
