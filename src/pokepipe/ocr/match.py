"""Map corner reads to cards, and a video's reads to the set(s) it opens.

Within one set a collector number names exactly one card, so a settled number is an
identification. The set code and printed total are cross-checks: a read that names
another set's code or total is a card from somewhere else (a reprint, a promo) or a
misread, and is never forced onto this set's card with the same number.

Set codes come from the cached set (`CardSet.ptcgo_code`). pokemontcg.io leaves it out
for some sets, and caches written before the field existed don't have it; without it
only the printed total can tie a read to a set, and `detect_sets` reports which codes
were read beside each set's reads, so the code can be checked by eye.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from pokepipe.cards.models import Card, CardSet
from pokepipe.ocr.models import CornerVote, Status
from pokepipe.ocr.parse import CardNumber
from pokepipe.ocr.vote import VotePolicy, settled_code, settled_number, settled_total


@dataclass(frozen=True)
class SetInfo:
    """What corner OCR needs to know about one cached set."""

    set_id: str
    name: str
    code: str | None
    printed_total: int
    by_number: dict[CardNumber, str]  # collector number → card id

    @classmethod
    def from_set(cls, card_set: CardSet, cards: Sequence[Card]) -> SetInfo:
        by_number: dict[CardNumber, str] = {}
        for c in cards:
            num = CardNumber.parse(c.number)
            if num is not None:
                by_number.setdefault(num, c.id)
        return cls(card_set.id, card_set.name,
                   card_set.ptcgo_code.upper() if card_set.ptcgo_code else None,
                   card_set.printed_total, by_number)

    def total_fits(self, number: CardNumber, total: CardNumber) -> bool | None:
        """Does a read printed total belong to this set? None when it can't be told:
        a prefixed subset (TG12/TG30) has its own total, which the API doesn't give."""
        if number.prefix or total.prefix or not self.printed_total:
            return None
        return total.value == self.printed_total


@dataclass(frozen=True)
class Resolution:
    status: Status
    card_id: str | None = None
    why: str = ""


def resolve(vote: CornerVote, info: SetInfo, policy: VotePolicy = VotePolicy()) -> Resolution:
    """The card in `info`'s set a vote names, or why it names none.

    - `unread`: the number isn't settled (too few frames agree).
    - `conflict`: the read's set code or printed total says another set.
    - `not_in_set`: no card in the set has that number.
    """
    number = settled_number(vote, policy)
    if number is None:
        return Resolution("unread", why=f"number not settled ({_describe(vote)})")
    code, total = settled_code(vote, policy), settled_total(vote, policy)
    if code and info.code and code != info.code:
        return Resolution("conflict", why=f"read set code {code}, {info.set_id} is {info.code}")
    if total is not None and info.total_fits(number, total) is False:
        return Resolution("conflict", why=f"read {number}/{total}, {info.set_id} prints "
                                          f"/{info.printed_total}")
    card_id = info.by_number.get(number)
    if card_id is None:
        return Resolution("not_in_set", why=f"{info.set_id} has no card #{number}")
    return Resolution("match", card_id, why=f"read #{number}"
                      + (f"/{total}" if total else "") + (f" {code}" if code else ""))


def _describe(vote: CornerVote) -> str:
    n = vote.number
    if n.value is None:
        return f"nothing read in {vote.frames} frame(s)"
    return f"#{n.value} in {n.support} of {vote.frames} frame(s), share {n.share:.2f}"


# --- which set(s) a video opens -------------------------------------------------------


@dataclass
class SetScore:
    set_id: str
    name: str
    code: str | None
    by_code: int = 0  # reads whose settled set code is this set's code
    by_total: int = 0  # other reads whose number + printed total fit this set
    codes_seen: Counter[str] = field(default_factory=Counter)  # codes read beside them

    @property
    def reads(self) -> int:
        return self.by_code + self.by_total


@dataclass
class SetDetection:
    scores: list[SetScore]  # best first, only sets with at least one read
    reads: int  # votes with a settled number or set code
    unmatched: int  # of those, reads no candidate set explains
    codes_read: Counter[str] = field(default_factory=Counter)

    def likely(self, min_reads: int = 3, min_share: float = 0.1) -> list[SetScore]:
        """Sets with enough reads to take seriously (several sets: a mixed video)."""
        return [s for s in self.scores
                if s.reads >= min_reads and s.reads >= min_share * max(self.reads, 1)]


def _evidence(vote: CornerVote, info: SetInfo, policy: VotePolicy) -> str | None:
    """'code' or 'total' when this read supports `info`'s set, None when it doesn't."""
    number, code = settled_number(vote, policy), settled_code(vote, policy)
    total = settled_total(vote, policy)
    if code is not None and info.code is not None:
        if code != info.code:
            return None
        return "code" if number is None or number in info.by_number else None
    if number is None or total is None or number not in info.by_number:
        return None
    return "total" if info.total_fits(number, total) else None


def detect_sets(votes: Sequence[CornerVote], infos: Sequence[SetInfo],
                policy: VotePolicy = VotePolicy()) -> SetDetection:
    """Vote over a video's reads for the set(s) it opens.

    A read supports a set by its code (strong: codes are unique per set) or, failing
    that, by its number + printed total (weaker: sets can share a total). Each read
    counts once per set it supports, so two sets with the same printed total and no
    known code tie, which is reported rather than guessed.
    """
    scores = {i.set_id: SetScore(i.set_id, i.name, i.code) for i in infos}
    det = SetDetection(scores=[], reads=0, unmatched=0)
    for v in votes:
        code = settled_code(v, policy)
        if settled_number(v, policy) is None and code is None:
            continue
        det.reads += 1
        if code:
            det.codes_read[code] += 1
        hits = [(i, kind) for i in infos if (kind := _evidence(v, i, policy))]
        if not hits:
            det.unmatched += 1
        for info, kind in hits:
            s = scores[info.set_id]
            if kind == "code":
                s.by_code += 1
            else:
                s.by_total += 1
            if code:
                s.codes_seen[code] += 1
    det.scores = sorted((s for s in scores.values() if s.reads),
                        key=lambda s: (-s.reads, -s.by_code, s.set_id))
    return det
