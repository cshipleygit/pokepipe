"""The OCR engine behind a protocol, so tests use a scripted fake and the engine can be
swapped (another OCR library, a GPU build) without touching parsing or voting.

The real engine is RapidOCR (PaddleOCR's models on ONNX Runtime), the one the first
experiment used. It is an optional extra (`pip install -e .[ocr]`): nothing in the
default pipeline imports it, and `ocr_available()` lets callers check first.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

RAPIDOCR_MODULE = "rapidocr_onnxruntime"
INSTALL_HINT = "corner OCR needs the optional extra: pip install -e .[ocr]"


@dataclass(frozen=True)
class TextBox:
    """One run of text the engine found: its string, confidence and pixel box."""

    text: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def height(self) -> float:
        return self.y2 - self.y1


class OcrEngine(Protocol):
    name: str

    def read(self, image: np.ndarray) -> list[TextBox]:
        """Text in an RGB image (H, W, 3) uint8."""
        ...


def ocr_available() -> bool:
    return importlib.util.find_spec(RAPIDOCR_MODULE) is not None


def text_lines(boxes: Sequence[TextBox]) -> list[tuple[str, float]]:
    """Group boxes into lines, top to bottom, each read left to right: (text, mean score).

    The engine often splits `001/165` into `001` and `/165`, or returns the boxes of
    one line out of order; a box belongs to a line when its centre is within half a
    text height of the line's.
    """
    lines: list[list[TextBox]] = []
    for b in sorted(boxes, key=lambda b: (b.cy, b.x1)):
        line = lines[-1] if lines else None
        if line and abs(b.cy - sum(x.cy for x in line) / len(line)) <= 0.5 * max(
                b.height, max(x.height for x in line)):
            line.append(b)
        else:
            lines.append([b])
    out = []
    for line in lines:
        line.sort(key=lambda b: b.x1)
        out.append((" ".join(b.text for b in line), sum(b.score for b in line) / len(line)))
    return out


class RapidOcrEngine:
    """RapidOCR via `rapidocr_onnxruntime` (models ship inside the wheel, no download).

    `use_cuda` asks ONNX Runtime for its CUDA provider, which needs the separate
    `onnxruntime-gpu` package in place of `onnxruntime`; RapidOCR falls back to the
    CPU (with a warning) when it isn't there. GPU speed is unmeasured. `use_angle_cls`
    runs the 180-degree text classifier; held cards are upright, so turning it off
    saves time, but the first experiment ran with it on.
    """

    name = RAPIDOCR_MODULE

    def __init__(self, use_cuda: bool = False, use_angle_cls: bool = True) -> None:
        if not ocr_available():
            raise RuntimeError(INSTALL_HINT)
        from rapidocr_onnxruntime import RapidOCR

        kwargs: dict = {"use_angle_cls": use_angle_cls}
        if use_cuda:
            # RapidOCR 1.x needs the model path keys alongside any det/cls/rec option
            # (None = its bundled model).
            kwargs.update(det_use_cuda=True, det_model_path=None, cls_use_cuda=True,
                          cls_model_path=None, rec_use_cuda=True, rec_model_path=None)
        self._ocr = RapidOCR(**kwargs)

    def read(self, image: np.ndarray) -> list[TextBox]:
        result, _elapsed = self._ocr(np.ascontiguousarray(image))
        out = []
        for quad, text, score in result or []:
            xs, ys = [p[0] for p in quad], [p[1] for p in quad]
            out.append(TextBox(str(text), float(score), min(xs), min(ys), max(xs), max(ys)))
        return out
