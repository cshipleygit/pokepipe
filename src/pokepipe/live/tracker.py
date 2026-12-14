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

Known gap, on purpose: a reverse-holo copy of a card already in the pack (Tornadus in
Delta Reign's pack 10) looks like a re-show here, as it does to offline detection.
The recovery agent and the review after the stream catch it; the stream doesn't.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from pokepipe.cards import rarity
from pokepipe.cards.models import Card
from pokepipe.cards.service import is_decoy
from pokepipe.detection.models import Pull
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


@dataclass
class _Reveal:
    id: int
    pull: Pull
    group: _Group
    repeat: bool = False
    position: int | None = None
    trusted: bool = False
    why_not: str = ""
    counted: bool = False  # added to this stream's progress
    new_card: bool = False
    final: bool = False
    sent: RevealEvent | None = None


@dataclass
class _Group:
    reveals: list[_Reveal] = field(default_factory=list)
    last_activity: float = 0.0
    pack: int | None = None
    closed: bool = False

    def members(self) -> list[_Reveal]:
        """Cards that take a slot (not re-shows)."""
        return [r for r in self.reveals if not r.repeat]


@dataclass(frozen=True)
class SetContext:
    """What the tracker needs to know about the set and the collection."""

    set_name: str
    cards: dict[str, Card]
    owned_card_ids: frozenset[str] = frozenset()  # any printing, from the collection
    base_card_ids: frozenset[str] = frozenset()  # numbered within the printed total
    price_of: Callable[[Card], float | None] = lambda card: None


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
        self._session_ids: set[str] = set()  # cards counted this stream
        self._seen: set[str] = set()  # cards shown at all this stream

    # --- public -------------------------------------------------------------------

    def owned_ids(self) -> frozenset[str]:
        return self.ctx.owned_card_ids | self._session_ids

    def hits(self) -> tuple[int, int]:
        """(owned, total) Double Rare-and-up card numbers."""
        hits = {c for c, card in self.ctx.cards.items() if rarity.is_special(card.rarity)}
        return len(hits & self.owned_ids()), len(hits)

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
        owned = self.ctx.owned_card_ids | self._session_ids
        return ProgressEvent(
            set_name=self.ctx.set_name,
            owned=len(owned & self.ctx.cards.keys()),
            total=len(self.ctx.cards),
            base_owned=len(owned & self.ctx.base_card_ids),
            base_total=len(self.ctx.base_card_ids),
            new_this_stream=len(self._session_ids - self.ctx.owned_card_ids),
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
        reveal.pull = pull_from_segment(seg, self.ctx.cards[seg.card_id], self.frame_size)
        reveal.group.last_activity = max(reveal.group.last_activity, seg.end)
        reveal.final = change.kind == "closed"
        events += self._judge(reveal, now)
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

    def _open_reveal(self, change: SegmentChange, now: float) -> list[Event]:
        events: list[Event] = []
        seg = change.segment
        group = self._groups[-1] if self._groups else None
        if group is None or group.closed:
            group = _Group(last_activity=seg.end)
            self._groups.append(group)
        reveal = _Reveal(id=change.key, pull=pull_from_segment(
            seg, self.ctx.cards[seg.card_id], self.frame_size), group=group)
        in_group = any(r.pull.card_id == seg.card_id for r in group.reveals)
        reveal.repeat = in_group or (group.pack is None and seg.card_id in self._seen)
        group.reveals.append(reveal)
        self._by_key[change.key] = reveal
        self._seen.add(seg.card_id)
        if group.pack is not None and not reveal.repeat:
            reveal.position = len(group.members())
        elif group.pack is None and len({r.pull.card_id for r in group.reveals}) \
                >= self.params.min_pack_cards:
            events += self._make_pack(group, now)
        return events

    def _make_pack(self, group: _Group, now: float) -> list[Event]:
        """The group has enough different cards to be a pack: number it, and re-judge
        cards that looked like re-shows of earlier packs (they're copies after all)."""
        self._packs += 1
        group.pack = self._packs
        seen_here: set[str] = set()
        for r in group.reveals:
            r.repeat = r.pull.card_id in seen_here
            seen_here.add(r.pull.card_id)
        for i, r in enumerate(group.members(), 1):
            r.position = i
        events: list[Event] = [self._pack_event(group, "opened", now)]
        for r in group.reveals:
            if r.sent is not None:  # the newest one is judged by the caller
                events += self._judge(r, now)
        return events

    def _close(self, group: _Group, now: float) -> list[Event]:
        group.closed = True
        return [self._pack_event(group, "closed", now)] if group.pack else []

    def _pack_event(self, group: _Group, phase, now: float) -> PackEvent:
        return PackEvent(phase=phase, index=group.pack, cards=len(group.members()),
                         expected=self.params.cards_per_pack, time=round(now, 2))

    def _judge(self, r: _Reveal, now: float) -> list[Event]:
        events: list[Event] = []
        ok, why = trust(r.pull, self.policy)
        r.trusted, r.why_not = ok, why
        card_id = r.pull.card_id
        if not r.counted:
            r.new_card = card_id not in self.ctx.owned_card_ids | self._session_ids
        if ok and not r.repeat and not r.counted:
            r.counted = True
            if card_id not in self.owned_ids():
                on_board = {c.card_id for c in self.chase().cards}
                before, hits_before = self.progress(), self.hits()
                self._session_ids.add(card_id)
                after = self.progress()
                events.append(after)
                for m in milestones(before, after, hits_before, self.hits(),
                                    self.params.milestone_step):
                    events.append(m.model_copy(update={"time": round(now, 2)}))
                if card_id in on_board:
                    events.append(self.chase(pulled=card_id))
            else:
                self._session_ids.add(card_id)
        event = self._reveal_event(r, now)
        last = r.sent
        if last is None or self._differs(last, event):
            r.sent = event
            events.insert(0, event)
        return events

    def _differs(self, a: RevealEvent, b: RevealEvent) -> bool:
        keys = ("trusted", "repeat", "pack", "position", "final", "card_id", "new_card")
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
            time=round(now, 2),
        )
