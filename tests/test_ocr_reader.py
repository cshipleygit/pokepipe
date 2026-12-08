"""Corner geometry, frame selection and the read path, on synthetic frames.

The engine-level tests at the bottom run the real RapidOCR on rendered text (CPU,
offline: its models ship in the wheel) and are skipped when the `ocr` extra is not
installed.
"""

import numpy as np
import pytest
from PIL import Image, ImageFilter

from pokepipe.ocr.engine import TextBox, text_lines
from pokepipe.ocr.image import (
    CornerRegion,
    card_box,
    corner_pixels,
    crop_corner,
    sharpest,
    sharpness,
    upscale,
)
from pokepipe.ocr.reader import CornerReader, ReaderSettings
from tests.conftest import ScriptedOcr, render_card_frame

# --- geometry ----------------------------------------------------------------------------


def test_card_box_is_rebuilt_from_the_box_centre_and_width():
    # a card-shaped box comes back unchanged
    x1, y1, x2, y2 = card_box((0.25, 0.25, 0.25 + 630 / 1000, 0.25 + 880 / 1000), 1000, 1000)
    assert (round(x1), round(y1), round(x2), round(y2)) == (250, 250, 880, 1130)
    # a square (centre-crop) box as wide as the card: the card extends above and below
    x1, y1, x2, y2 = card_box((0.2, 0.3, 0.4, 0.5), 1000, 1000)
    assert round(x2 - x1) == 200 and round(y2 - y1) == round(200 * 88 / 63)
    assert round((y1 + y2) / 2) == 400


def test_corner_region_is_the_bottom_left_with_margin_and_clipped():
    frame, box = render_card_frame("MEW EN 001/165")
    x1, y1, x2, y2 = corner_pixels(box, 1080, 1920)
    cx1, cy1, cx2, cy2 = card_box(box, 1080, 1920)
    assert x1 < cx1 + 0.05 * (cx2 - cx1) and x2 > cx1 + 0.45 * (cx2 - cx1)
    assert y1 < cy1 + 0.93 * (cy2 - cy1) and y2 >= cy2
    # a card held half out of the bottom of the frame: clipped, or nothing left
    assert corner_pixels((0.1, 0.5, 0.5, 1.05), 1000, 1000)[3] == 1000
    assert corner_pixels((0.1, 1.2, 0.5, 1.8), 1000, 1000) is None


def test_the_crop_contains_the_corner_text():
    frame, box = render_card_frame("MEW EN 001/165")
    crop = crop_corner(frame, box)
    dark = (crop.max(axis=2) < 40).sum()  # the text is the only near-black ink
    assert dark > 100
    assert (frame.max(axis=2) < 40).sum() == dark  # ... and all of it is in the crop


def test_region_spec_parses():
    assert CornerRegion.parse("0,0.5,0.9,1") == CornerRegion(0, 0.5, 0.9, 1)
    with pytest.raises(ValueError):
        CornerRegion.parse("0,1")


# --- frame selection ------------------------------------------------------------------------


def test_sharpness_ranks_blur_below_crisp_text():
    frame, box = render_card_frame("MEW EN 001/165")
    crisp = crop_corner(frame, box)
    blurred = np.asarray(Image.fromarray(crisp).filter(ImageFilter.GaussianBlur(3)))
    assert sharpness(crisp) > 3 * sharpness(blurred)
    assert sharpness(np.zeros((2, 2, 3), np.uint8)) == 0.0


def test_sharpest_keeps_time_order():
    assert sharpest(["a", "b", "c", "d"], [1.0, 5.0, 3.0, 5.0], 3) == ["b", "c", "d"]
    assert sharpest(["a"], [1.0], 0) == []


def test_upscale_only_enlarges_small_crops():
    small = np.zeros((24, 100, 3), np.uint8)
    assert upscale(small, 96).shape == (96, 400, 3)
    big = np.zeros((120, 100, 3), np.uint8)
    assert upscale(big, 96) is big


def test_text_lines_groups_boxes_into_reading_order():
    boxes = [TextBox("/165", 0.8, 130, 100, 170, 120), TextBox("MEW", 0.9, 0, 101, 40, 121),
             TextBox("Illus. Arita", 0.7, 0, 60, 120, 80), TextBox("001", 0.6, 90, 99, 125, 119)]
    lines = text_lines(boxes)
    assert [t for t, _ in lines] == ["Illus. Arita", "MEW 001 /165"]
    assert lines[1][1] == pytest.approx((0.8 + 0.9 + 0.6) / 3)


# --- the read path with a scripted engine -----------------------------------------------------


def test_reader_ocrs_only_the_sharpest_frames_and_votes():
    sharp = [render_card_frame("MEW EN 025/165", seed=i) for i in range(3)]
    blurry = [render_card_frame("MEW EN 025/165", blur=4, seed=i) for i in range(5)]
    frames = [f for f, _ in blurry[:3] + sharp + blurry[3:]]
    boxes = [b for _, b in blurry[:3] + sharp + blurry[3:]]
    engine = ScriptedOcr([("G MEW EN", 0.9), ("025/165", 0.9)],
                         [("025 /165", 0.8)],
                         [("026/165", 0.3)])
    reader = CornerReader(engine, ReaderSettings(frames=3))
    v = reader.read_frames(frames, boxes)
    assert len(engine.seen) == 3
    sharp_crops = [crop_corner(f, b) for f, b in sharp]
    assert all(sharpness(c) == sharpness(s) for c, s in zip(engine.seen, sharp_crops,
                                                             strict=True))
    assert (v.frames, v.number.value, v.number.support) == (3, "25", 2)
    assert v.set_code.value == "MEW" and v.texts[0] == "G MEW EN | 025/165"


def test_reader_skips_frames_where_the_corner_is_out_of_shot():
    frame, _ = render_card_frame("MEW EN 001/165")
    engine = ScriptedOcr()
    v = CornerReader(engine).read_frames([frame], [(0.1, 1.2, 0.5, 1.8)])
    assert v.frames == 0 and engine.seen == []
    with pytest.raises(ValueError):
        CornerReader(engine).read_frames([frame], [])


def test_known_codes_let_a_code_without_language_count():
    frame, box = render_card_frame("MEW 001/165")
    reader = CornerReader(ScriptedOcr([("MEW 001/165", 0.9)]), known_codes=["MEW"])
    assert reader.read_frames([frame, frame], [box, box]).set_code.value == "MEW"


# --- the real engine (optional extra) -----------------------------------------------------------


@pytest.fixture(scope="module")
def rapid():
    pytest.importorskip("rapidocr_onnxruntime")
    from pokepipe.ocr.engine import RapidOcrEngine

    return RapidOcrEngine()


@pytest.mark.ocr
@pytest.mark.parametrize("text, number, total, code", [
    ("G MEW EN 025/165", "25", "165", "MEW"),
    ("H DRI EN 112/182", "112", "182", "DRI"),
])
def test_rapidocr_reads_a_rendered_corner(rapid, text, number, total, code):
    frames = [render_card_frame(text, seed=i) for i in range(2)]
    v = CornerReader(rapid, ReaderSettings(frames=2)).read_frames(
        [f for f, _ in frames], [b for _, b in frames])
    assert (v.number.value, v.printed_total.value, v.set_code.value) == (number, total, code)


@pytest.mark.ocr
def test_rapidocr_reads_a_small_landscape_card(rapid):
    # 1080p landscape: card about 0.9 of the height, corner text about 20 px tall
    frame, box = render_card_frame("G MEW EN 006/165", frame_size=(1920, 1080),
                                   card_height=700)
    v = CornerReader(rapid, ReaderSettings(frames=1)).read_frames([frame], [box])
    assert v.number.value == "6"
