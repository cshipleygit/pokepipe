"""Read every pull of a video (→ `corner_reads.json`), and build the live hooks.

`read_video` is the measurement step: run once per video on the PC, then everything
downstream (`ocr eval`, `ocr sets`, the tie-breaker in a replay) works from the file.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from pokepipe.cards.cache import SetCache
from pokepipe.detection.models import PullsFile
from pokepipe.ocr.engine import OcrEngine, RapidOcrEngine
from pokepipe.ocr.match import SetInfo, resolve
from pokepipe.ocr.models import FILENAME, CornerReadsFile, PullRead
from pokepipe.ocr.reader import CornerReader, ReaderSettings
from pokepipe.ocr.tiebreak import OcrTieBreaker, TieBreakPolicy
from pokepipe.ocr.video import DecodeSettings, MatcherLocator, VideoCornerReader
from pokepipe.ocr.vote import VotePolicy


def set_info(sets_root: Path, set_id: str) -> SetInfo:
    cache = SetCache(sets_root, set_id)
    return SetInfo.from_set(cache.load_set(), cache.load_cards())


def cached_sets(sets_root: Path, skip: Iterable[str] = ("sve",)) -> list[SetInfo]:
    """Every cached set, as candidates for the set vote (the decoy Energy set excluded)."""
    if not sets_root.exists():
        return []
    out = []
    for d in sorted(sets_root.iterdir()):
        cache = SetCache(sets_root, d.name)
        if d.name not in skip and cache.exists():
            out.append(SetInfo.from_set(cache.load_set(), cache.load_cards()))
    return out


def read_video(
    video_dir: Path,
    sets_root: Path,
    reader: VideoCornerReader,
    indices: Iterable[int] | None = None,
    policy: VotePolicy | None = None,
    on_read: Callable[[PullRead], None] | None = None,
    keep: CornerReadsFile | None = None,
) -> CornerReadsFile:
    """OCR the corner of each pull in `pulls.json` (or just `indices`), map each read to
    a card of the video's set, and save `corner_reads.json` (after every pull, so an
    interrupted run keeps what it read). `keep`: an earlier file whose reads of other
    pulls are kept (re-reading a few pulls while tuning); `settings` are this run's."""
    policy = policy or VotePolicy()
    det = PullsFile.model_validate_json((video_dir / "pulls.json").read_text(encoding="utf-8"))
    info = set_info(sets_root, det.set_id)
    wanted = set(range(len(det.pulls))) if indices is None else set(indices)
    out = CornerReadsFile(
        video_slug=video_dir.name, set_id=det.set_id, engine=reader.reader.engine.name,
        settings={"reader": reader.reader.settings.describe(),
                  "decode": reader.settings.describe(),
                  "vote": {"min_support": policy.min_support, "min_share": policy.min_share},
                  "locator": reader.locator is not None},
    )
    if keep is not None:
        out.reads = [r for r in keep.reads if r.index not in wanted]
    path = video_dir / FILENAME
    for i, pull in enumerate(det.pulls):
        if i not in wanted:
            continue
        w = reader.read_pull(pull)
        res = resolve(w.vote, info, policy)
        read = PullRead(index=i, pack=pull.pack, detected_card_id=pull.card_id,
                        time=pull.peak_time, vote=w.vote, status=res.status,
                        card_id=res.card_id, why=res.why,
                        seconds_decode=round(w.seconds_decode, 3),
                        seconds_ocr=round(w.seconds_ocr, 3))
        out.reads.append(read)
        out.reads.sort(key=lambda r: r.index)
        path.write_text(out.model_dump_json(indent=2), encoding="utf-8")
        if on_read:
            on_read(read)
    path.write_text(out.model_dump_json(indent=2), encoding="utf-8")
    return out


def video_reader(video: Path, engine: OcrEngine | None = None,
                 reader_settings: ReaderSettings | None = None,
                 decode: DecodeSettings | None = None, known_codes: Iterable[str] = (),
                 locator=None) -> VideoCornerReader:
    reader = CornerReader(engine or RapidOcrEngine(), reader_settings, known_codes)
    return VideoCornerReader(video, reader, decode, locator)


def self_test(engine: OcrEngine, text: str = "G MEW EN 025/165",
              height: int = 28) -> tuple[str, float]:
    """OCR a rendered corner line: (what the engine read, seconds). Checks an install
    without footage; it says nothing about accuracy on real cards."""
    import time

    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from pokepipe.ocr.engine import text_lines

    font = ImageFont.load_default(size=height)
    image = Image.new("RGB", (int(font.getlength(text)) + 40, height * 3), "white")
    ImageDraw.Draw(image).text((20, height), text, fill="black", font=font)
    t0 = time.perf_counter()
    lines = text_lines(engine.read(np.asarray(image)))
    return " | ".join(t for t, _ in lines), time.perf_counter() - t0


def live_tiebreaker(video_dir: Path, sets_root: Path, engine: OcrEngine | None = None,
                    policy: TieBreakPolicy | None = None) -> OcrTieBreaker:
    """The tie-breaker the pipeline uses when `OCR_TIEBREAK` is on: it reads a pull's
    corner from the source video only when auto-review asks about it (a handful of
    doubtful cards per video, not every reveal)."""
    det = PullsFile.model_validate_json((video_dir / "pulls.json").read_text(encoding="utf-8"))
    info = set_info(sets_root, det.set_id)
    cards = {c.id: c for c in SetCache(sets_root, det.set_id).load_cards()}
    reader = video_reader(Path(det.video), engine,
                          known_codes=[info.code] if info.code else ())
    return OcrTieBreaker(lambda _i, pull: reader.read_pull(pull).vote, info, cards, policy)


def recovery_corner(video: Path, matcher, sets_root: Path, set_id: str,
                    engine: OcrEngine | None = None) -> VideoCornerReader:
    """The recovery agent's `read_corner` (when `OCR_RECOVER` is on): its stretches have
    no detected pull, so each frame's card is located with detection's CLIP matcher
    (the scanner's, already on the GPU) before its corner is read."""
    info = set_info(sets_root, set_id)
    return video_reader(video, engine, known_codes=[info.code] if info.code else (),
                        locator=MatcherLocator(matcher))
