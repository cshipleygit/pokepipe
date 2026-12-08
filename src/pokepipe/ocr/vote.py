"""Combine several frames' corner reads into one answer with a confidence.

One frame's OCR is unreliable (motion blur, glare, a thumb over the text), but the
mistakes are mostly *different* from frame to frame while the truth repeats. So each
field is voted on separately, each frame's vote weighted by the OCR engine's own
confidence: a frame that read the number but lost the set code still counts for the
number. A field is **settled** only when enough frames agree (`VotePolicy`); a single
lucky frame is not an answer.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from pokepipe.ocr.models import CornerVote, FieldVote
from pokepipe.ocr.parse import CardNumber, CornerRead

MIN_WEIGHT = 0.05  # an engine score of 0 still means "it read this"


@dataclass(frozen=True)
class VotePolicy:
    """When a field counts as read. Defaults are a guess until measured on real
    footage (`pokepipe ocr eval`); the earlier experiment used a plain majority."""

    min_support: int = 2  # frames that must agree
    min_share: float = 0.6  # of the weighted votes for that field

    def settled(self, field: FieldVote) -> bool:
        return (field.value is not None and field.support >= self.min_support
                and field.share >= self.min_share)


@dataclass(frozen=True)
class FrameRead:
    read: CornerRead
    score: float = 1.0  # the OCR engine's confidence in the text (0-1)


def tally(values: Sequence[tuple[str, float]]) -> FieldVote:
    """Weighted majority of (value, weight) pairs. Ties go to more frames, then to the
    smaller value, so the result never depends on frame order."""
    weight: dict[str, float] = defaultdict(float)
    count: Counter[str] = Counter()
    for value, w in values:
        weight[value] += max(w, MIN_WEIGHT)
        count[value] += 1
    if not weight:
        return FieldVote()
    best = min(weight, key=lambda v: (-round(weight[v], 9), -count[v], v))
    return FieldVote(value=best, support=count[best],
                     share=round(weight[best] / sum(weight.values()), 3))


def vote(reads: Sequence[FrameRead]) -> CornerVote:
    def field(get) -> FieldVote:
        return tally([(str(v), r.score) for r in reads if (v := get(r.read)) is not None])

    return CornerVote(
        frames=len(reads),
        frames_with_text=sum(not r.read.empty for r in reads),
        number=field(lambda r: r.number),
        printed_total=field(lambda r: r.printed_total),
        set_code=field(lambda r: r.set_code),
        language=field(lambda r: r.language),
        texts=[r.read.text for r in reads],
    )


def settled_number(v: CornerVote, policy: VotePolicy) -> CardNumber | None:
    return CardNumber.parse(v.number.value) if policy.settled(v.number) else None


def settled_total(v: CornerVote, policy: VotePolicy) -> CardNumber | None:
    return CardNumber.parse(v.printed_total.value) if policy.settled(v.printed_total) else None


def settled_code(v: CornerVote, policy: VotePolicy) -> str | None:
    return v.set_code.value if policy.settled(v.set_code) else None
