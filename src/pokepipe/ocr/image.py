"""Where a card's corner text is in a frame, and which frames are sharp enough to read.

Detection doesn't find the card's outline: it scores a coarse grid of card-shaped
crops and keeps the best one (`detection/matcher.py`). That box is close, but can be
off by a tenth of the card or more, so the corner region here is deliberately
generous (`CornerRegion`). OCR's own text detector then finds the text inside it,
and the parser ignores whatever else is in there (the illustrator line, weakness).

All of this is plain numpy on RGB arrays, so it is tested with synthetic images.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image

from pokepipe.cards.embeddings import CARD_ASPECT

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 as fractions of the frame


@dataclass(frozen=True)
class CornerRegion:
    """The area to OCR, in fractions of the card (0, 0 top-left; 1, 1 bottom-right).

    On Scarlet & Violet and Mega Evolution cards the corner line sits at about 93-98%
    of the height and runs from about 4% to 45% of the width. The defaults add margin
    on every side for the coarse box; they are a starting point to tune on real
    footage (`pokepipe ocr read --region`), not a measurement.
    """

    left: float = -0.08
    right: float = 0.62
    top: float = 0.80
    bottom: float = 1.08

    @classmethod
    def parse(cls, spec: str) -> CornerRegion:
        """From "left,right,top,bottom" (the CLI's --region)."""
        values = [float(x) for x in spec.split(",")]
        if len(values) != 4:
            raise ValueError("region needs four numbers: left,right,top,bottom")
        return cls(*values)


def card_box(box: Box, width: int, height: int, aspect: float = CARD_ASPECT) -> Box:
    """The whole card in pixels, from a detection box (fractions of the frame).

    Whole-card embeddings crop with card-shaped boxes; centre-crop ones with squares as
    wide as the card. Either way the card is as wide as the box, centred on it, so the
    card is rebuilt from the box's centre and width.
    """
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 * width, (y1 + y2) / 2 * height
    w = (x2 - x1) * width
    h = w / aspect
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def corner_pixels(box: Box, width: int, height: int,
                  region: CornerRegion = CornerRegion()) -> tuple[int, int, int, int] | None:
    """The corner region in whole pixels, clipped to the frame; None if almost nothing
    of it is in frame (a card held half out of shot)."""
    cx1, cy1, cx2, cy2 = card_box(box, width, height)
    cw, ch = cx2 - cx1, cy2 - cy1
    x1 = max(0, int(cx1 + region.left * cw))
    x2 = min(width, int(round(cx1 + region.right * cw)))
    y1 = max(0, int(cy1 + region.top * ch))
    y2 = min(height, int(round(cy1 + region.bottom * ch)))
    if x2 - x1 < 16 or y2 - y1 < 8:
        return None
    return x1, y1, x2, y2


def crop_corner(frame: np.ndarray, box: Box,
                region: CornerRegion = CornerRegion()) -> np.ndarray | None:
    h, w = frame.shape[:2]
    px = corner_pixels(box, w, h, region)
    if px is None:
        return None
    x1, y1, x2, y2 = px
    return frame[y1:y2, x1:x2]


def sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian of the grey image: high for crisp edges (readable
    text), low for motion blur and defocus. The usual cheap focus measure; only used
    to rank frames of the same card against each other."""
    g = image.astype(np.float32)
    if g.ndim == 3:
        g = g.mean(axis=2)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = (4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    return float(lap.var())


def sharpest[T](items: Sequence[T], scores: Sequence[float], k: int) -> list[T]:
    """The `k` items with the highest scores, kept in their original (time) order."""
    keep = sorted(range(len(items)), key=lambda i: (-scores[i], i))[:max(k, 0)]
    return [items[i] for i in sorted(keep)]


def upscale(image: np.ndarray, min_height: int) -> np.ndarray:
    """Enlarge a small crop (bicubic) so text reaches a height OCR handles well."""
    h, w = image.shape[:2]
    if h >= min_height or h == 0:
        return image
    f = min_height / h
    resized = Image.fromarray(image).resize((max(1, round(w * f)), min_height),
                                            Image.Resampling.BICUBIC)
    return np.asarray(resized)
