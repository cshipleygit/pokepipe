"""Read one reveal's corner: frames + card box → sharpest crops → OCR → parse → vote.

No video I/O here (`video.py` decodes), so the whole path runs in tests on synthetic
frames, with a scripted engine or the real one.

Cost control: OCR is the slow step (the first experiment: 456 s on the CPU for 120
reveals at about 6 frames each), and most frames of a moving card are blurred anyway.
So every candidate frame is cropped and ranked by a cheap focus measure, and only the
sharpest `frames` are sent to the engine.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from pokepipe.ocr.engine import OcrEngine, text_lines
from pokepipe.ocr.image import Box, CornerRegion, crop_corner, sharpest, sharpness, upscale
from pokepipe.ocr.models import CornerVote
from pokepipe.ocr.parse import parse_lines
from pokepipe.ocr.vote import FrameRead, vote


@dataclass(frozen=True)
class ReaderSettings:
    frames: int = 6  # sharpest frames OCR'd per reveal (the experiment used about 6)
    region: CornerRegion = field(default_factory=CornerRegion)
    min_height: int = 96  # smaller crops are upscaled to this height before OCR

    def describe(self) -> dict:
        return asdict(self)


class CornerReader:
    def __init__(self, engine: OcrEngine, settings: ReaderSettings | None = None,
                 known_codes: Iterable[str] = ()) -> None:
        self.engine = engine
        self.settings = settings or ReaderSettings()
        # Set codes accepted without a language beside them (the candidate sets').
        self.known_codes = tuple(known_codes)

    def read_crop(self, crop: np.ndarray) -> FrameRead:
        lines = text_lines(self.engine.read(upscale(crop, self.settings.min_height)))
        score = sum(s for _, s in lines) / len(lines) if lines else 0.0
        return FrameRead(parse_lines([t for t, _ in lines], self.known_codes), score)

    def crop(self, frame: np.ndarray, box: Box) -> np.ndarray | None:
        """The corner region of one frame (None if it is out of shot)."""
        return crop_corner(frame, box, self.settings.region)

    def read_crops(self, crops: Sequence[np.ndarray]) -> CornerVote:
        """OCR the sharpest `frames` crops and vote. Crops are ranked against each
        other, so pass every candidate crop of one reveal."""
        best = sharpest(list(crops), [sharpness(c) for c in crops], self.settings.frames)
        return vote([self.read_crop(c) for c in best])

    def read_frames(self, frames: Sequence[np.ndarray], boxes: Sequence[Box]) -> CornerVote:
        """Vote over the sharpest frames' corners. `boxes[i]` is where the card is in
        `frames[i]` (fractions of the frame), e.g. a pull's peak box for every frame."""
        if len(frames) != len(boxes):
            raise ValueError("one box per frame")
        crops = [c for f, b in zip(frames, boxes, strict=True)
                 if (c := self.crop(f, b)) is not None]
        return self.read_crops(crops)
