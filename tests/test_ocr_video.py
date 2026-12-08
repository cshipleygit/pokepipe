"""Reading pulls from a video: the decode window, locating the card, corner_reads.json.

ffmpeg is replaced by a fake decoder that yields rendered frames, so this runs offline
with no footage.
"""

import json

import pytest

from pokepipe.cards.cache import SetCache
from pokepipe.cards.index import Match
from pokepipe.cards.models import Card, CardSet
from pokepipe.detection.frames import Frame
from pokepipe.detection.matcher import FrameResult
from pokepipe.detection.models import DetectionParams, Pack, Pull, PullsFile
from pokepipe.ocr.models import FILENAME, load_reads
from pokepipe.ocr.reader import CornerReader, ReaderSettings
from pokepipe.ocr.service import cached_sets, read_video
from pokepipe.ocr.video import DecodeSettings, MatcherLocator, VideoCornerReader, pull_window
from tests.conftest import ScriptedOcr, render_card_frame


def make_pull(card="s-2", t=10.0, start=9.0, end=12.0, box=(0.0, 0.0, 1.0, 1.0)) -> Pull:
    return Pull(card_id=card, name="Mon", number=card.split("-")[1], start=start, end=end,
                peak_time=t, peak_score=0.85, mean_margin=0.1, frames=8, confidence=0.9,
                box=box, pack=1)


class FakeDecode:
    """Stands in for detection.frames.sample_frames: yields rendered frames and records
    what it was asked for."""

    def __init__(self, text="MEW EN 002/165", n=6):
        self.frame, self.box = render_card_frame(text)
        self.n = n
        self.calls: list[dict] = []

    def __call__(self, video, fps, max_side, start, duration):
        self.calls.append({"fps": fps, "max_side": max_side, "start": start,
                           "duration": duration})
        for i in range(self.n):
            yield Frame(i, start + i / fps, self.frame)


def test_pull_window_stays_near_the_peak_within_the_reveal():
    assert pull_window(make_pull(t=10, start=9, end=12), 0.6) == (9.4, 10.6)
    assert pull_window(make_pull(t=10, start=9.9, end=10.1), 0.6) == (9.65, 10.35)
    assert pull_window(make_pull(t=0.1, start=0, end=1), 0.6) == (0.0, 0.7)


def test_read_pull_decodes_a_short_full_resolution_window_and_votes():
    decode = FakeDecode()
    engine = ScriptedOcr([("MEW EN 002/165", 0.9)])
    reader = VideoCornerReader("v.mp4", CornerReader(engine, ReaderSettings(frames=3)),
                               DecodeSettings(fps=8, max_side=3840), decode=decode)
    w = reader.read_pull(make_pull(box=decode.box))
    assert decode.calls == [{"fps": 8, "max_side": 3840, "start": 9.4,
                             "duration": pytest.approx(1.2)}]
    assert (w.frames, w.crops, len(engine.seen)) == (6, 6, 3)
    assert w.vote.number.value == "2" and w.seconds_decode >= 0 and w.seconds_ocr >= 0
    assert engine.seen[0].base is not decode.frame  # crops are copies, frames are dropped


class FakeLocator:
    def __init__(self, boxes):
        self.boxes = list(boxes)
        self.calls = 0

    def locate(self, frames):
        self.calls += 1
        out, self.boxes = self.boxes[:len(frames)], self.boxes[len(frames):]
        return out


def test_a_locator_boxes_each_frame_and_falls_back_to_the_pull_box():
    decode = FakeDecode(n=5)
    out_of_shot = (0.1, 1.2, 0.5, 1.8)
    locator = FakeLocator([decode.box, None, out_of_shot, decode.box, None])
    reader = VideoCornerReader("v.mp4", CornerReader(ScriptedOcr()),
                               DecodeSettings(max_side=100, batch=2), locator, decode)
    assert reader.read_window(0, 1, box=decode.box).crops == 4  # None → the pull box
    assert locator.calls == 3  # batches of 2, 2, 1
    no_box = VideoCornerReader("v.mp4", CornerReader(ScriptedOcr()),
                               DecodeSettings(max_side=100), decode=decode)
    with pytest.raises(ValueError):
        no_box.read_window(0, 1)


def test_matcher_locator_maps_the_winning_crop_back_to_the_full_frame():
    class FakeMatcher:
        def __init__(self):
            self.sizes = []

        def match_batch(self, frames):
            self.sizes += [f.rgb.shape for f in frames]
            return [FrameResult(0, 0, [Match("s-2", 0.8)], (48, 96, 240, 384)),
                    FrameResult(1, 0, [Match("decoy:sve-1", 0.9)], (0, 0, 10, 10)),
                    FrameResult(2, 0, [Match("s-2", 0.5)], (0, 0, 10, 10))]

    frame, _ = render_card_frame("x", frame_size=(1080, 1920))
    m = FakeMatcher()
    boxes = MatcherLocator(m, max_side=960).locate([frame] * 3)
    assert m.sizes[0] == (960, 540, 3)
    assert boxes[0] == pytest.approx((48 / 540, 96 / 960, 240 / 540, 384 / 960))
    assert boxes[1:] == [None, None]  # a decoy Energy, a weak match


def write_video(tmp_path, pulls: list[Pull], code="MEW"):
    sets_root, vdir = tmp_path / "sets", tmp_path / "videos" / "vid"
    cards = [Card(id=f"s-{n}", name=f"Mon{n}", number=str(n), set_id="s", rarity="Common")
             for n in range(1, 11)]
    SetCache(sets_root, "s").save(CardSet(id="s", name="Test", printedTotal=165,
                                          ptcgoCode=code), cards)
    SetCache(sets_root, "sve").save(CardSet(id="sve", name="Energy"), [])
    det = PullsFile(video="v.mp4", set_id="s", model_tag="m", duration=60,
                    params=DetectionParams(fps=4, frame_min_score=0.68, frame_min_margin=0.03,
                                           max_gap=1, min_frames=3, min_peak=0.72),
                    packs=[Pack(index=1, start=0, end=30, clip_start=0, clip_end=30,
                                cards=len(pulls), expected_cards=10)],
                    pulls=pulls)
    vdir.mkdir(parents=True)
    (vdir / "pulls.json").write_text(det.model_dump_json(), encoding="utf-8")
    return sets_root, vdir


def test_read_video_saves_every_pulls_read_and_its_card(tmp_path):
    decode = FakeDecode()
    pulls = [make_pull("s-2", 5, 4, 6, decode.box), make_pull("s-3", 15, 14, 16, decode.box),
             make_pull("s-4", 25, 24, 26, decode.box)]
    sets_root, vdir = write_video(tmp_path, pulls)
    engine = ScriptedOcr(*[[("MEW EN 002/165", 0.9)]] * 2, *[[("Weakness", 0.5)]] * 2,
                         [("PAL EN 004/193", 0.9)])
    reader = VideoCornerReader("v.mp4", CornerReader(engine, ReaderSettings(frames=2)),
                               DecodeSettings(max_side=1920), decode=decode)
    seen = []
    out = read_video(vdir, sets_root, reader, on_read=seen.append)
    assert [(r.index, r.status, r.card_id) for r in out.reads] == [
        (0, "match", "s-2"), (1, "unread", None), (2, "conflict", None)]
    assert len(seen) == 3 and out.engine == "scripted"
    assert out.settings["reader"]["frames"] == 2 and out.settings["locator"] is False
    saved = load_reads(vdir)
    assert saved == out and json.loads((vdir / FILENAME).read_text())["set_id"] == "s"
    only = read_video(vdir, sets_root, reader, indices=[1])
    assert [r.index for r in only.reads] == [1]


def test_cached_sets_skips_the_decoy_set(tmp_path):
    sets_root, _ = write_video(tmp_path, [make_pull()])
    assert [s.set_id for s in cached_sets(sets_root)] == ["s"]
    assert cached_sets(tmp_path / "nowhere") == []


def test_re_reading_a_few_pulls_keeps_the_others(tmp_path):
    decode = FakeDecode()
    pulls = [make_pull("s-2", 5, 4, 6, decode.box), make_pull("s-3", 15, 14, 16, decode.box)]
    sets_root, vdir = write_video(tmp_path, pulls)

    def reader(text):
        return VideoCornerReader("v.mp4", CornerReader(ScriptedOcr([(text, 0.9)])),
                                 DecodeSettings(max_side=1920), decode=decode)

    first = read_video(vdir, sets_root, reader("MEW EN 002/165"))
    again = read_video(vdir, sets_root, reader("MEW EN 003/165"), indices=[1], keep=first)
    assert [(r.index, r.card_id) for r in again.reads] == [(0, "s-2"), (1, "s-3")]
    assert load_reads(vdir) == again
