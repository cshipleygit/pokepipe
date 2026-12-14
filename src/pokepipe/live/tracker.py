"""Live pack and collection state: segment changes in, platform-neutral events out.

Pure (no GPU, no I/O), so every rule here is unit-tested. It reuses the offline
rules wherever they apply, so the stream and the post-stream review agree:

- A segment becomes a Pull through `detection.service.pull_from_segment`, and is
  trusted on screen by `review.auto.trust`, the same test auto-review applies. An
  untrusted card is never named on stream; it goes to the streamer's dock instead.
- Basic-Energy decoys are ignored, as in detection.
- Packs split on gaps longer than `PackParams.min_gap` (8 s). A group becomes a pack
  only once it holds `min_pack_cards` different cards (3): one or two cards on their
  own are a re-show or a preview (detection/reshows.py's "satellite" rule).
- The same card again in the same group is a re-show (`repeat`), not a new slot. The
  same card in another *pack* is a second copy and counts. A card already seen this
  stream, in a group that isn't a pack yet, is a repeat until the group proves to be
  a pack; then it's re-judged as a copy.

The streamer can fix a card from the dock (`Fix`): confirm an unsure one (it's then
named on stream), say it's another card, or reject a false detection. Fixes are
applied by the engine thread between frames, recorded in `fixes`, and every count,
pack slot and re-show label is recomputed from the corrected reveals.

Known gap, on purpose: a reverse-holo copy of a card already in the pack (Tornadus in
Delta Reign's pack 10) looks like a re-show here, as it does to offline detection.
The recovery agent and the review after the stream catch it; the stream doesn't.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pokepipe.cards import rarity
from pokepipe.cards.models import Card
from pokepipe.cards.service import is_decoy
from pokepipe.detection.models import Pull
from pokepipe.detection.segment import Segment
from pokepipe.detection.service import pull_from_segment
from pokepipe.live.events import (
    ChaseCard,
    ChaseEvent,
    MilestoneEvent,
    PackEvent,
    ProgressEvent,
    RevealEvent,
)
from pokepipe.live.segmenter import SegmentChange
from pokepipe.review.auto import AutoPolicy, lead, trust

Event = RevealEvent | PackEvent | ProgressEvent | MilestoneEvent | ChaseEvent


def milestones(before: ProgressEvent, after: ProgressEvent, hits_before: tuple[int, int],
               hits_after: tuple[int, int], step: int = 25) -> list[MilestoneEvent]:
    """Lines crossed between two progress readings. Pure.

    - every `step` card numbers (25, 50, ...);
    - the base set (numbers up to the printed total) complete;
    - every hit (Double Rare and up) owned;
    - the whole set, secret rares included, complete."""
    out = []
    if step > 0 and after.owned // step > before.owned // step and after.owned < after.total:
        mark = after.owned // step * step
        out.append(MilestoneEvent(kind="count", title=f"{mark} cards!",
                                  detail=f"{after.set_name}: {after.owned}/{after.total}"))
    if after.base_total and before.base_owned < after.base_total == after.base_owned:
        out.append(MilestoneEvent(kind="base", title="Base set complete!",
                                  detail=f"All {after.base_total} of {after.set_name}"))
    owned, total = hits_after
    if total and hits_before[0] < total == owned:
        out.append(MilestoneEvent(kind="hits", title="Every hit pulled!",
                                  detail=f"All {total} hits of {after.set_name}"))
    if after.total and before.owned < after.total == after.owned:
        out.append(MilestoneEvent(kind="full", title="SET COMPLETE!",
                                  detail=f"All {after.total} cards of {after.set_name}"))
    return out


@dataclass(frozen=True)
class TrackerParams:
    pack_gap: float = 8.0  # detection.packs.PackParams.min_gap
    cards_per_pack: int = 10
    min_pack_cards: int = 3  # reshows.ReshowParams.satellite_max_cards + 1
    # A card qualifies up to ~2 s after it appears (3 frames at 4 fps + a 1 s gap), so
    # silence alone closes a pack only this much after the gap: never earlier than the
    # card's own start time would (which is what offline grouping uses).
    close_grace: float = 2.0
    # Re-send a reveal while it's held up only when confidence moves this much
    # (trust, pack or position changes are always sent).
    confidence_step: float = 0.05
    chase_size: int = 6  # cards on the chase board
    milestone_step: int = 25  # celebrate every this many card numbers


@dataclass(frozen=True)
class Fix:
    """A streamer's correction from the dock."""

    reveal_id: int
    action: Literal["confirm", "change", "reject"]
    card_id: str | None = None  # for "change"
    time: float = 0.0  # stream time it was applied (filled in by the tracker)
    start: float | None = None  # the card's showing, to match it to a pull later
    end: float | None = None
    detected_card_id: str | None = None  # what detection saw


@dataclass
class _Reveal:
    id: int
    segment: Segment
    pull: Pull
    group: _Group
    repeat: bool = False
    position: int | None = None
    trusted: bool = False
    why_not: str = ""
    counted: bool = False  # adds its card to this stream's progress
    new_card: bool = False
    final: bool = False
    card_override: str | None = None  # the streamer said it's this card
    decided: Literal["confirm", "reject"] | None = None  # the streamer's call
    sent: RevealEvent | None = None

    @property
    def rejected(self) -> bool:
        return self.decided == "reject"


@dataclass
class _Group:
    reveals: list[_Reveal] = field(default_factory=list)
    last_activity: float = 0.0
    pack: int | None = None
    closed: bool = False

    def members(self) -> list[_Reveal]:
        """Cards that take a slot (not re-shows, not rejected)."""
        return [r for r in self.reveals if not r.repeat and not r.rejected]


@dataclass(frozen=True)
class SetContext:
    """What the tracker needs to know about the set and the collection."""

    set_name: str
    cards: dict[str, Card]
    owned_card_ids: frozenset[str] = frozenset()  # any printing, from the collection
    base_card_ids: frozenset[str] = frozenset()  # numbered within the printed total
    price_of: Callable[[Card], float | None] = lambda card: None


class FixError(ValueError):
    pass


class LiveTracker:
    def __init__(self, ctx: SetContext, frame_size: tuple[int, int],
                 policy: AutoPolicy | None = None, params: TrackerParams | None = None,
                 image_url: Callable[[str], str] = lambda card_id: f"/cards/{card_id}.png",
                 ) -> None:
        self.ctx = ctx
        self.frame_size = frame_size
        self.policy = policy or AutoPolicy()
        self.params = params or TrackerParams()
        self.image_url = image_url
        self._by_key: dict[int, _Reveal] = {}
        self._groups: list[_Group] = []
        self._packs = 0
        self._hit_ids = frozenset(c for c, card in ctx.cards.items()
                                  if rarity.is_special(card.rarity))
        self.fixes: list[Fix] = []
        self._celebrated: set[str] = set()  # milestone titles already shown

    # --- public -------------------------------------------------------------------

    def session_ids(self) -> frozenset[str]:
        """Cards counted this stream (trusted or confirmed, not re-shows or rejected)."""
        return frozenset(r.pull.card_id for r in self._by_key.values() if r.counted)

    def owned_ids(self) -> frozenset[str]:
        return self.ctx.owned_card_ids | self.session_ids()

    def hits(self) -> tuple[int, int]:
        """(owned, total) Double Rare-and-up card numbers."""
        return len(self._hit_ids & self.owned_ids()), len(self._hit_ids)

    def chase(self, pulled: str | None = None) -> ChaseEvent:
        """The rarest missing cards, most valuable first within a rarity."""
        owned = self.owned_ids()
        missing = [c for c in self.ctx.cards.values() if c.id not in owned]
        missing.sort(key=lambda c: (-rarity.rank(c.rarity), -(self.ctx.price_of(c) or 0.0),
                                    c.number.zfill(4)))
        owned_hits, total_hits = self.hits()
        return ChaseEvent(
            cards=[ChaseCard(card_id=c.id, name=c.name, number=c.number, rarity=c.rarity,
                             image=self.image_url(c.id), price_usd=self.ctx.price_of(c))
                   for c in missing[:self.params.chase_size]],
            hits_left=total_hits - owned_hits, hits_total=total_hits, pulled=pulled)

    def start(self) -> list[Event]:
        """What overlays need before the first card: progress and the chase board."""
        return [self.progress(), self.chase()]

    def progress(self) -> ProgressEvent:
        session = self.session_ids()
        owned = self.ctx.owned_card_ids | session
        return ProgressEvent(
            set_name=self.ctx.set_name,
            owned=len(owned & self.ctx.cards.keys()),
            total=len(self.ctx.cards),
            base_owned=len(owned & self.ctx.base_card_ids),
            base_total=len(self.ctx.base_card_ids),
            new_this_stream=len(session - self.ctx.owned_card_ids),
        )

    def on_change(self, change: SegmentChange, now: float) -> list[Event]:
        seg = change.segment
        if is_decoy(seg.card_id) or seg.card_id not in self.ctx.cards:
            return []
        events: list[Event] = []
        if change.kind == "qualified":
            group = self._groups[-1] if self._groups else None
            if group and not group.closed and seg.start - group.last_activity > \
                    self.params.pack_gap:
                events += self._close(group, now)
            events += self._open_reveal(change, now)
        reveal = self._by_key.get(change.key)
        if reveal is None:
            return events
        reveal.segment = seg
        reveal.pull = self._pull(reveal)
        reveal.group.last_activity = max(reveal.group.last_activity, seg.end)
        reveal.final = change.kind == "closed"
        events += self._judge(reveal, now)
        return events

    def correct(self, fix: Fix, now: float) -> list[Event]:
        """Apply a streamer's fix. Raises FixError for an unknown card or reveal."""
        r = self._by_key.get(fix.reveal_id)
        if r is None:
            raise FixError(f"no card showing {fix.reveal_id}")
        before_count = len(r.group.members())
        if fix.action == "change":
            if fix.card_id not in self.ctx.cards:
                raise FixError(f"{fix.card_id!r} is not in {self.ctx.set_name}")
            r.card_override, r.decided = fix.card_id, "confirm"
            r.counted = False  # re-counted below as the right card
        elif fix.action == "confirm":
            r.decided = "confirm"
        elif fix.action == "reject":
            r.decided = "reject"
        else:
            raise FixError(f"unknown action {fix.action!r}")
        self.fixes.append(Fix(fix.reveal_id, fix.action, fix.card_id, round(now, 2),
                              round(r.segment.start, 3), round(r.segment.end, 3),
                              r.segment.card_id))
        r.pull = self._pull(r)
        events = self._relabel(r.group, now)
        if r.group.pack and len(r.group.members()) != before_count:
            events.append(self._pack_event(r.group, "closed" if r.group.closed else "opened",
                                           now))
        return events

    def tick(self, now: float) -> list[Event]:
        """Close the current group once nothing has happened for `pack_gap` seconds
        (plus the qualification grace), so the pack tracker can show it as done."""
        group = self._groups[-1] if self._groups else None
        limit = self.params.pack_gap + self.params.close_grace
        if group and not group.closed and now - group.last_activity > limit:
            return self._close(group, now)
        return []

    def finish(self, now: float) -> list[Event]:
        group = self._groups[-1] if self._groups else None
        return self._close(group, now) if group and not group.closed else []

    # --- internals ----------------------------------------------------------------

    def _pull(self, r: _Reveal) -> Pull:
        card = self.ctx.cards[r.card_override or r.segment.card_id]
        return pull_from_segment(r.segment, card, self.frame_size)

    def _open_reveal(self, change: SegmentChange, now: float) -> list[Event]:
        seg = change.segment
        group = self._groups[-1] if self._groups else None
        if group is None or group.closed:
            group = _Group(last_activity=seg.end)
            self._groups.append(group)
        reveal = _Reveal(id=change.key, segment=seg, pull=pull_from_segment(
            seg, self.ctx.cards[seg.card_id], self.frame_size), group=group)
        group.reveals.append(reveal)
        self._by_key[change.key] = reveal
        if group.pack is None and len({r.pull.card_id for r in group.reveals
                                       if not r.rejected}) >= self.params.min_pack_cards:
            self._packs += 1
            group.pack = self._packs
            # Cards that looked like re-shows of earlier packs are copies after all.
            return [self._pack_event(group, "opened", now),
                    *self._relabel(group, now, skip=reveal)]
        self._label(group)
        return []

    def _label(self, group: _Group) -> None:
        """Re-show flags and slot positions for a group, from its (corrected) cards.

        In a pack, a card is a re-show only if it already appeared in the same pack. In a
        group that isn't a pack (yet), a card seen anywhere earlier this stream is one."""
        before = self._groups[:self._groups.index(group)]
        earlier = {r.pull.card_id for g in before for r in g.reveals if not r.rejected}
        seen_here: set[str] = set()
        for r in group.reveals:
            if r.rejected:
                r.repeat, r.position = False, None
                continue
            card = r.pull.card_id
            r.repeat = card in seen_here or (group.pack is None and card in earlier)
            seen_here.add(card)
        position = 0
        for r in group.reveals:
            if group.pack is not None and not r.repeat and not r.rejected:
                position += 1
                r.position = position
            else:
                r.position = None

    def _relabel(self, group: _Group, now: float, skip: _Reveal | None = None) -> list[Event]:
        """Re-label a group and re-judge its cards (`skip`: judged by the caller)."""
        self._label(group)
        events: list[Event] = []
        for r in group.reveals:
            if r is not skip and r.sent is not None:
                events += self._judge(r, now)
        return events

    def _close(self, group: _Group, now: float) -> list[Event]:
        group.closed = True
        return [self._pack_event(group, "closed", now)] if group.pack else []

    def _pack_event(self, group: _Group, phase, now: float) -> PackEvent:
        return PackEvent(phase=phase, index=group.pack, cards=len(group.members()),
                         expected=self.params.cards_per_pack, time=round(now, 2))

    def _trust(self, r: _Reveal) -> tuple[bool, str]:
        if r.decided == "reject":
            return False, "you said this isn't a card"
        if r.decided == "confirm":
            return True, ""
        return trust(r.pull, self.policy)

    def _judge(self, r: _Reveal, now: float) -> list[Event]:
        events: list[Event] = []
        r.trusted, r.why_not = self._trust(r)
        if not r.counted:
            r.new_card = r.pull.card_id not in self.owned_ids()
        should_count = r.trusted and not r.repeat and not r.rejected
        if should_count != r.counted:
            events += self._recount(r, should_count, now)
        event = self._reveal_event(r, now)
        if r.sent is None or self._differs(r.sent, event):
            r.sent = event
            events.insert(0, event)
        return events

    def _recount(self, r: _Reveal, count: bool, now: float) -> list[Event]:
        """Count or un-count a card; announce progress, milestones and the chase board."""
        board = {c.card_id for c in self.chase().cards}
        before, hits_before = self.progress(), self.hits()
        r.counted = count
        after = self.progress()
        if after == before:
            return []
        events: list[Event] = [after]
        if after.owned > before.owned:
            for m in milestones(before, after, hits_before, self.hits(),
                                self.params.milestone_step):
                # A fix that un-counts and re-counts a card crosses the same line again.
                if m.title not in self._celebrated:
                    self._celebrated.add(m.title)
                    events.append(m.model_copy(update={"time": round(now, 2)}))
        pulled = r.pull.card_id if count and r.pull.card_id in board else None
        new_board = self.chase(pulled=pulled)
        if pulled or {c.card_id for c in new_board.cards} != board:
            events.append(new_board)
        return events

    def _differs(self, a: RevealEvent, b: RevealEvent) -> bool:
        keys = ("trusted", "repeat", "pack", "position", "final", "card_id", "new_card",
                "decided_by", "rejected")
        return any(getattr(a, k) != getattr(b, k) for k in keys) or \
            abs(a.confidence - b.confidence) >= self.params.confidence_step

    def _reveal_event(self, r: _Reveal, now: float) -> RevealEvent:
        card = self.ctx.cards[r.pull.card_id]
        return RevealEvent(
            id=r.id, card_id=card.id, name=card.name, number=card.number, rarity=card.rarity,
            hit=rarity.is_special(card.rarity), image=self.image_url(card.id),
            price_usd=self.ctx.price_of(card), new_card=r.new_card, repeat=r.repeat,
            pack=r.group.pack, position=r.position, trusted=r.trusted, why_not=r.why_not,
            confidence=r.pull.confidence, lead=lead(r.pull), final=r.final,
            decided_by="you" if r.decided else "auto", rejected=r.rejected,
            detected_card_id=r.segment.card_id, time=round(now, 2),
        )
