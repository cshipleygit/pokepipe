"""The "call the rare slot" game: chat guesses what the last card of each pack will be.

Free to play, points only. No entry costs anything, and nothing of value is won, so
it stays a game and never becomes a wager.

A round runs for the next pack:
- **open**: chat guesses with `!guess <rarity>` (`rare`, `dr`, `ur`, `ir`, `sir`,
  `hr`, `mhr`, `ace`, or `hit` for any Double Rare and up). A later guess from the same
  viewer replaces their earlier one.
- **locked** once the second-to-last card of the pack is on camera (slot 9 of 10).
- **settled** when the rare slot (the pack's last card) is named on stream: an exact
  rarity scores by how rare it is, `hit` scores 1 if the card is Double Rare or
  better. A pack that ends short, or whose last card the stream couldn't name, is
  **void**. Then the next round opens.

The game listens to the bus (packs and reveals, engine thread) and to chat (chat
threads), so it guards its state with a lock and publishes `GameEvent`s.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from pokepipe.cards import rarity
from pokepipe.live.events import GameEvent, PackEvent, RevealEvent

# chat word -> (label shown on stream, rarity it names; None = any hit)
OPTIONS: dict[str, tuple[str, str | None]] = {
    "rare": ("Rare", "Rare"), "r": ("Rare", "Rare"),
    "holo": ("Rare Holo", "Rare Holo"),
    "dr": ("Double Rare", "Double Rare"), "double": ("Double Rare", "Double Rare"),
    "ur": ("Ultra Rare", "Ultra Rare"), "ultra": ("Ultra Rare", "Ultra Rare"),
    "ir": ("Illustration Rare", "Illustration Rare"),
    "sir": ("Special Illustration Rare", "Special Illustration Rare"),
    "hr": ("Hyper Rare", "Hyper Rare"), "hyper": ("Hyper Rare", "Hyper Rare"),
    "gold": ("Hyper Rare", "Hyper Rare"),
    "mhr": ("Mega Hyper Rare", "Mega Hyper Rare"),
    "ace": ("ACE SPEC Rare", "ACE SPEC Rare"),
    "hit": ("Any hit", None),
}
# Points for an exact call, by how rarely that rarity lands in the rare slot.
POINTS = {"Rare": 1, "Rare Holo": 1, "Double Rare": 2, "ACE SPEC Rare": 3,
          "Illustration Rare": 3, "Ultra Rare": 3, "Special Illustration Rare": 5,
          "Hyper Rare": 8, "Mega Hyper Rare": 10}
HIT_POINTS = 1


def points(guess: str | None, actual: str | None) -> int:
    """Points for a guess (a rarity, or None for "any hit") given the card's rarity."""
    if guess is None:
        return HIT_POINTS if rarity.is_special(actual) else 0
    if guess == actual:
        return POINTS.get(guess, 3)
    return 0


@dataclass
class _Round:
    number: int
    pack: int | None = None
    expected: int = 10
    phase: str = "open"  # open | locked | settled | void
    guesses: dict[tuple[str, str], str] = field(default_factory=dict)  # (platform, user)


class RareSlotGame:
    def __init__(self, publish: Callable[[GameEvent], object]) -> None:
        self.publish = publish
        self._lock = threading.Lock()
        self._round = _Round(1)
        self._scores: Counter[tuple[str, str]] = Counter()
        self._last_pack = 0  # newest pack a round has finished on

    # --- chat side ----------------------------------------------------------------------

    def guess(self, platform: str, user: str, word: str) -> bool:
        """Record a guess; False if it isn't one, or guesses are closed."""
        option = OPTIONS.get(word.strip().lower())
        if option is None:
            return False
        with self._lock:
            if self._round.phase != "open":
                return False
            self._round.guesses[(platform, user)] = option[0]
            event = self._event()
        self.publish(event)
        return True

    def score(self, platform: str, user: str) -> int:
        with self._lock:
            return self._scores[(platform, user)]

    def leaderboard(self, n: int = 5) -> list[tuple[str, int]]:
        with self._lock:
            return [(user, pts) for (_p, user), pts in self._scores.most_common(n)]

    # --- stream side (a bus listener) ---------------------------------------------------

    def start(self) -> None:
        with self._lock:
            event = self._event()
        self.publish(event)

    def on_event(self, event) -> None:
        with self._lock:
            out = self._step(event)
        for e in out:
            self.publish(e)

    def _step(self, event) -> list[GameEvent]:
        r = self._round
        if isinstance(event, PackEvent):
            # A dock fix re-sends an older pack as "opened": that pack already had its
            # round, so attaching to it again could settle (and score) it twice.
            if event.phase == "opened" and r.pack is None and event.index > self._last_pack:
                r.pack, r.expected = event.index, event.expected
                return [self._event()]
            if event.phase == "closed" and event.index == r.pack and r.phase in ("open",
                                                                                  "locked"):
                return self._finish(None, note="the pack ended before its rare slot")
            return []
        if not isinstance(event, RevealEvent) or event.pack != r.pack or r.pack is None:
            return []
        if event.position is None or event.repeat or event.rejected:
            return []
        if event.position == r.expected - 1 and r.phase == "open":
            r.phase = "locked"
            return [self._event()]
        if event.position == r.expected and r.phase in ("open", "locked"):
            if event.trusted:
                return self._finish(event)
            if event.final:
                return self._finish(None, note="the stream couldn't name the rare slot")
        return []

    def _finish(self, card: RevealEvent | None, note: str = "") -> list[GameEvent]:
        r = self._round
        self._last_pack = max(self._last_pack, r.pack or 0)
        winners: list[tuple[str, int]] = []
        if card is not None:
            r.phase = "settled"
            for (platform, user), label in r.guesses.items():
                wanted = next(want for lab, want in OPTIONS.values() if lab == label)
                pts = points(wanted, card.rarity)
                if pts:
                    self._scores[(platform, user)] += pts
                    winners.append((user, pts))
        else:
            r.phase = "void"
        done = self._event(card=card, winners=winners, note=note)
        self._round = _Round(r.number + 1)
        return [done, self._event()]

    def _event(self, card: RevealEvent | None = None, winners=(), note: str = "") -> GameEvent:
        r = self._round
        counts = Counter(r.guesses.values())
        return GameEvent(
            round=r.number, phase=r.phase, pack=r.pack, guesses=len(r.guesses),
            tally=dict(counts.most_common()),
            answer=card.rarity if card else None, card=card.name if card else None,
            winners=[{"user": u, "points": p} for u, p in sorted(winners, key=lambda w: -w[1])],
            leaderboard=[{"user": u, "points": p} for (_pl, u), p
                         in self._scores.most_common(5)],
            note=note,
        )
