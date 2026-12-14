"""`segment()` fed one frame at a time, for live use.

Offline detection sees the whole video before it decides anything. On a stream the
overlay has to react while the card is still in the shot, so this applies the exact
same rules as `detection.segment.segment` incrementally and reports two moments:

- **qualified**: the segment now has `min_frames` voting frames and a peak above
  `min_peak`. Frames are only ever added and the peak only rises, so a qualified
  segment is certain to be in the final output: safe to show on screen. About 0.75 s
  after the card appears at 4 fps.
- **closed**: no later frame can extend it (more than `max_gap` has passed since its
  last vote), so its numbers are final.

Between the two, every new frame of a qualified segment is reported as **grew**, so
confidence and lead can be re-judged while the card is held up.

Invariant (tested): the qualified segments, once all are closed, are exactly what
`segment()` returns for the same frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pokepipe.detection.matcher import FrameResult
from pokepipe.detection.segment import Segment, SegmentParams

ChangeKind = Literal["qualified", "grew", "closed"]


@dataclass(frozen=True)
class SegmentChange:
    kind: ChangeKind
    segment: Segment
    key: int  # stable id of the segment for this session (creation order)


class LiveSegmenter:
    def __init__(self, params: SegmentParams | None = None) -> None:
        self.params = params or SegmentParams()
        self._open: dict[int, Segment] = {}  # key -> segment that may still grow
        self._latest: dict[str, int] = {}  # card -> key of its most recent segment
        self._qualified: set[int] = set()
        self._next_key = 0

    def _qualifies(self, seg: Segment) -> bool:
        p = self.params
        return len(seg.frames) >= p.min_frames and seg.peak.best.score >= p.min_peak

    def _close_stale(self, now: float) -> list[SegmentChange]:
        """Segments whose last vote is more than max_gap ago can never be extended."""
        out = []
        for key, seg in list(self._open.items()):
            if now - seg.end > self.params.max_gap:
                del self._open[key]
                if key in self._qualified:
                    out.append(SegmentChange("closed", seg, key))
        return out

    def push(self, frame: FrameResult) -> list[SegmentChange]:
        p = self.params
        changes = self._close_stale(frame.time)
        if not (frame.best.score >= p.frame_min_score and frame.margin >= p.frame_min_margin):
            return changes
        card = frame.best.card_id
        key = self._latest.get(card)
        if key is not None and key in self._open:
            seg = self._open[key]
            seg.frames.append(frame)
        else:
            key, self._next_key = self._next_key, self._next_key + 1
            seg = Segment(card, [frame])
            self._open[key] = seg
            self._latest[card] = key
        if key in self._qualified:
            changes.append(SegmentChange("grew", seg, key))
        elif self._qualifies(seg):
            self._qualified.add(key)
            changes.append(SegmentChange("qualified", seg, key))
        return changes

    def advance(self, now: float) -> list[SegmentChange]:
        """Close what time alone has closed (no frame needed), e.g. on a stalled feed."""
        return self._close_stale(now)

    def flush(self) -> list[SegmentChange]:
        """End of stream: everything still open is final."""
        return self._close_stale(float("inf"))
