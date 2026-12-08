from __future__ import annotations

import os

# Test the public default look, never a private theme in data/brand/ (render/theme.py).
os.environ["POKEPIPE_NO_BRAND"] = "1"

import hashlib
import io
from collections.abc import Sequence

import numpy as np
import pytest
from PIL import Image


def card_payload(set_id: str, number: str, name: str, rarity: str = "Common") -> dict:
    return {
        "id": f"{set_id}-{number}",
        "name": name,
        "number": number,
        "rarity": rarity,
        "supertype": "Pokémon",
        "subtypes": ["Basic"],
        "set": {"id": set_id, "name": "Test Set"},
        "images": {
            "small": f"https://images.example/{set_id}/{number}.png",
            "large": f"https://images.example/{set_id}/{number}_hires.png",
        },
    }


def png_bytes(color: tuple[int, int, int], size=(40, 56), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color if mode == "RGB" else (*color, 255)).save(buf, "PNG")
    return buf.getvalue()


class FakeEmbedder:
    """Deterministic embedder: a vector derived from the image's mean colour, so the
    same image always embeds identically and different colours land far apart."""

    model_tag = "fake__v1"
    dim = 16

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        rows = []
        for im in images:
            mean = np.asarray(im.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))
            seed = int(hashlib.md5(mean.round().tobytes()).hexdigest()[:8], 16)
            rows.append(np.random.default_rng(seed).standard_normal(self.dim))
        v = np.asarray(rows, dtype=np.float32).reshape(-1, self.dim)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


# --- corner OCR (pokepipe.ocr) -----------------------------------------------------------


def render_card_frame(corner_text: str, frame_size=(1080, 1920), card_height=1000,
                      card_center=(0.5, 0.5), blur: float = 0.0, seed: int = 0):
    """A synthetic frame with one card held up, its corner line printed where modern
    cards print it (about 95% down, from 5% across). Returns (RGB frame, card box as
    fractions of the frame), the box shaped like detection's whole-card boxes."""
    from PIL import ImageDraw, ImageFilter, ImageFont

    w, h = frame_size
    rng = np.random.default_rng(seed)
    frame = Image.fromarray(rng.integers(60, 120, (h, w, 3), dtype=np.uint8))
    ch = card_height
    cw = round(ch * 63 / 88)
    x1, y1 = round(card_center[0] * w - cw / 2), round(card_center[1] * h - ch / 2)
    card = Image.new("RGB", (cw, ch), (240, 236, 220))
    draw = ImageDraw.Draw(card)
    draw.rectangle((0.06 * cw, 0.1 * ch, 0.94 * cw, 0.5 * ch), fill=(90, 140, 200))  # art
    font = ImageFont.load_default(size=max(10, round(0.028 * ch)))
    draw.text((0.05 * cw, 0.945 * ch), corner_text, fill=(20, 20, 20), font=font)
    if blur:
        card = card.filter(ImageFilter.GaussianBlur(blur))
    frame.paste(card, (x1, y1))
    box = (x1 / w, y1 / h, (x1 + cw) / w, (y1 + ch) / h)
    return np.asarray(frame), box


class ScriptedOcr:
    """A deterministic `OcrEngine`: returns the given text lines for each call in turn
    (the last one repeats), and records the crops it was shown."""

    name = "scripted"

    def __init__(self, *outputs):
        self.outputs = [list(o) for o in outputs] or [[]]
        self.seen: list[np.ndarray] = []

    def read(self, image):
        from pokepipe.ocr.engine import TextBox

        out = self.outputs[min(len(self.seen), len(self.outputs) - 1)]
        self.seen.append(image)
        return [TextBox(text, score, 0, 30 * i, 100, 30 * i + 20)
                for i, (text, score) in enumerate(out)]
