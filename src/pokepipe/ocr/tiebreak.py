"""Settle a near-tie between printings from the card's printed number.

Auto-review asks a person about a card whose CLIP match barely beats another card
(`review/auto.py`, `min_lead`). The pack slot already rules out a lookalike of another
rarity (`slot_lead`), which leaves same-rarity twins: split-art cards such as Legendary
Trench #98/#99 share most of their art and their rarity, so neither the art nor the
slot separates them. Their collector numbers differ, so the corner settles it.

The rule is deliberately narrow, because a wrong auto decision is silent:
- the vote must name a card in the video's set (`resolve` → "match"), cross-checked
  by set code and printed total;
- that card must be the one detection chose, or one of its near-tie rivals (within
  `rival_gap` of the peak score). A number naming a card CLIP didn't think close is
  more likely a misread than a rescue, so it settles nothing;
- switching to a rival is allowed only within the same rarity, so the slot layout
  and reverse holos detection inferred stay valid.

Opt-in (`OCR_TIEBREAK`, off by default) and unmeasured on real footage:
`pokepipe ocr eval <slug>` reports what it would have settled, right and wrong.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from pokepipe.cards.models import Card
from pokepipe.cards.service import is_decoy
from pokepipe.detection.models import Pull
from pokepipe.ocr.match import SetInfo, resolve
from pokepipe.ocr.models import CornerReadsFile, CornerVote
from pokepipe.ocr.vote import VotePolicy


@dataclass(frozen=True)
class TieBreakPolicy:
    rival_gap: float = 0.05  # alternatives this close to the peak score are the tie
    vote: VotePolicy = field(default_factory=VotePolicy)
    same_rarity_only: bool = True


@dataclass(frozen=True)
class TieBreak:
    card_id: str  # the card to confirm: detection's own, or the twin the number names
    note: str


def decide(pull: Pull, vote: CornerVote | None, info: SetInfo, cards: dict[str, Card],
           policy: TieBreakPolicy = TieBreakPolicy()) -> TieBreak | None:
    """The card a corner vote settles this near-tie on, or None (leave it to a person)."""
    if vote is None or pull.card_id not in cards:
        return None
    res = resolve(vote, info, policy.vote)
    if res.status != "match" or res.card_id is None:
        return None
    mine = cards[pull.card_id]
    if res.card_id == pull.card_id:
        return TieBreak(pull.card_id, f"corner OCR {res.why} agrees")
    rivals = {a.card_id for a in pull.alternatives
              if a.card_id != pull.card_id and not is_decoy(a.card_id) and a.card_id in cards
              and pull.peak_score - a.score <= policy.rival_gap}
    if res.card_id not in rivals:
        return None
    twin = cards[res.card_id]
    if policy.same_rarity_only and twin.rarity != mine.rarity:
        return None
    return TieBreak(res.card_id, f"corner OCR {res.why}: {twin.name} #{twin.number}, "
                                 f"not #{mine.number}")


Lookup = Callable[[int, Pull], CornerVote | None]


class OcrTieBreaker:
    """`review.auto`'s corner hook: votes come from `lookup(pulls.json index, pull)`,
    either saved reads (`from_reads`, for replays and `ocr eval`) or a live reader
    (`ocr.service.live_tiebreaker`, for the pipeline)."""

    def __init__(self, lookup: Lookup, info: SetInfo, cards: dict[str, Card],
                 policy: TieBreakPolicy | None = None) -> None:
        self.lookup = lookup
        self.info = info
        self.cards = cards
        self.policy = policy or TieBreakPolicy()
        self.asked: list[int] = []  # pulls.json indices it was asked about

    @classmethod
    def from_reads(cls, reads: CornerReadsFile, info: SetInfo, cards: dict[str, Card],
                   policy: TieBreakPolicy | None = None) -> OcrTieBreaker:
        by_index = reads.by_index()
        return cls(lambda i, _pull: by_index[i].vote if i in by_index else None, info, cards,
                   policy)

    def settle(self, index: int, pull: Pull) -> TieBreak | None:
        self.asked.append(index)
        return decide(pull, self.lookup(index, pull), self.info, self.cards, self.policy)
