"""Decode the frames corner OCR reads: full resolution, around one reveal.

Detection samples at 960 px on the long side, where the corner text is about 10 px
tall: too small to read. So OCR decodes its own short window at the video's native
resolution (4K on the creator's phone), around the pull's best frame, and keeps only
the corner crops, so a 25 MB 4K frame is dropped as soon as it is cropped.

Where the card is: by default the pull's peak box (from detection) for every frame in
the window, which is why the window is short; the card moves. With a `CardLocator`
(detection's CLIP matcher, GPU), each frame gets its own box, which also lets the
recovery agent read a stretch of footage that has no detected pull.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from PIL import Image

from pokepipe.cards.service import is_decoy
from pokepipe.detection.frames import Frame, probe, sample_frames
from pokepipe.detection.models import Pull
from pokepipe.ocr.image import Box
from pokepipe.ocr.models import CornerVote
from pokepipe.ocr.reader import CornerReader

if TYPE_CHECKING:
    from pokepipe.detection.matcher import FrameMatcher

Decode = Callable[..., Iterator[Frame]]  # sample_frames' signature


class CardLocator(Protocol):
    def locate(self, frames: list[np.ndarray]) -> list[Box | None]:
        """Where the card is in each frame (fractions of the frame), None if no card."""
        ...


class MatcherLocator:
    """Detection's own crop-grid matcher as a locator: each frame is shrunk to the size
    detection works at, matched, and the winning crop box kept if the match is a real
    card (not a decoy Energy) scoring at least `min_score`."""

    def __init__(self, matcher: FrameMatcher, max_side: int = 960,
                 min_score: float = 0.62) -> None:
        self.matcher = matcher
        self.max_side = max_side
        self.min_score = min_score

    def locate(self, frames: list[np.ndarray]) -> list[Box | None]:
        if not frames:
            return []
        h, w = frames[0].shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        small = [Frame(i, 0.0, np.asarray(Image.fromarray(f).resize((sw, sh))))
                 for i, f in enumerate(frames)]
        out: list[Box | None] = []
        for r in self.matcher.match_batch(small):
            if r.best.score < self.min_score or is_decoy(r.best.card_id):
                out.append(None)
                continue
            x1, y1, x2, y2 = r.box
            out.append((x1 / sw, y1 / sh, x2 / sw, y2 / sh))
        return out


@dataclass(frozen=True)
class DecodeSettings:
    fps: float = 8.0
    half_window: float = 0.6  # seconds either side of the pull's best frame
    max_side: int | None = None  # None: the video's native resolution
    batch: int = 8  # frames per locator call

    def describe(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class WindowRead:
    vote: CornerVote
    frames: int  # decoded
    crops: int  # with the corner in shot
    seconds_decode: float  # decoding (and locating, if on)
    seconds_ocr: float


def pull_window(pull: Pull, half: float) -> tuple[float, float]:
    """The stretch around a pull's best frame where its peak box still fits the card:
    `half` either side of the peak, within the pull's confident frames (plus a quarter
    second), and never less than a quarter second either side."""
    lo = max(pull.start - 0.25, pull.peak_time - half)
    hi = min(pull.end + 0.25, pull.peak_time + half)
    return max(0.0, min(lo, pull.peak_time - 0.25)), max(hi, pull.peak_time + 0.25)


class VideoCornerReader:
    def __init__(self, video: Path, reader: CornerReader,
                 settings: DecodeSettings | None = None, locator: CardLocator | None = None,
                 decode: Decode = sample_frames) -> None:
        self.video = video
        self.reader = reader
        self.settings = settings or DecodeSettings()
        self.locator = locator
        self.decode = decode
        self._max_side = self.settings.max_side

    def max_side(self) -> int:
        if self._max_side is None:
            info = probe(self.video)
            self._max_side = max(info.width, info.height)
        return self._max_side

    def read_window(self, start: float, end: float, box: Box | None = None) -> WindowRead:
        """Read the corner over [start, end]. Each frame's card box comes from the
        locator if there is one (falling back to `box`), else `box` for every frame."""
        if box is None and self.locator is None:
            raise ValueError("need a card box or a locator")
        s = self.settings
        crops: list[np.ndarray] = []
        batch: list[np.ndarray] = []
        frames = 0

        def flush() -> None:
            boxes = self.locator.locate(batch) if self.locator else [None] * len(batch)
            for rgb, b in zip(batch, boxes, strict=True):
                b = b or box
                if b is not None and (c := self.reader.crop(rgb, b)) is not None:
                    crops.append(c.copy())  # drop the full frame, keep the corner
            batch.clear()

        t0 = time.perf_counter()
        for f in self.decode(self.video, fps=s.fps, max_side=self.max_side(),
                             start=max(0.0, start), duration=max(end - start, 1 / s.fps)):
            frames += 1
            batch.append(f.rgb)
            if len(batch) >= s.batch:
                flush()
        flush()
        t1 = time.perf_counter()
        vote = self.reader.read_crops(crops)
        return WindowRead(vote, frames, len(crops), t1 - t0, time.perf_counter() - t1)

    def read_pull(self, pull: Pull) -> WindowRead:
        start, end = pull_window(pull, self.settings.half_window)
        return self.read_window(start, end, pull.box)
