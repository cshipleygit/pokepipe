"""What a live session leaves on disk: `data/live/<session>/`.

- `events.jsonl`: every event, in order (written as it happens by the bus).
- `session.json`: the final snapshot (`LiveSnapshot`, a fold of events.jsonl).
- `frames.json`: every frame's top matches, the format `detect run --dump-frames`
  writes, so `review recall --frames-dir` can re-segment a stream offline.
- `fixes.json`: the streamer's corrections from the dock, with stream times, so the
  review after the stream can start from them (`handoff`).
- `pulls.json`: the same frames through offline detection's rules (segment, decoys,
  re-shows, packs, layout). For a replay it names the replayed file, so it can be
  copied into `data/videos/<slug>/` and reviewed like any video. For a capture it
  names no video: the recording OBS made has its own clock, and lining the two up
  is left to a later step (the watcher re-scans the recording today).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from pokepipe.cards.cache import SetCache
from pokepipe.detection.layout import layout_for
from pokepipe.detection.matcher import FrameResult
from pokepipe.detection.models import DetectionParams, PullsFile
from pokepipe.detection.packs import PackParams
from pokepipe.detection.reshows import merge_reshows
from pokepipe.detection.segment import SegmentParams
from pokepipe.detection.service import build_pulls, infer_slots
from pokepipe.live.bus import LiveSnapshot
from pokepipe.live.tracker import Fix


def session_id(now: datetime | None = None, name: str | None = None) -> str:
    stamp = (now or datetime.now()).strftime("%Y-%m-%d-%H%M")
    return f"{stamp}-{name}" if name else stamp


def frames_rows(results: list[FrameResult]) -> list[dict]:
    return [{"t": r.time, "top": [(m.card_id, m.score) for m in r.top]} for r in results]


def offline_pulls(results: list[FrameResult], set_id: str, sets_root: Path, model_tag: str,
                  frame_size: tuple[int, int], fps: float, video: str = "",
                  params: SegmentParams | None = None,
                  pack_params: PackParams | None = None) -> PullsFile:
    """The session's frames through exactly the offline rules."""
    params = params or SegmentParams()
    cache = SetCache(sets_root, set_id)
    cards = {c.id: c for c in cache.load_cards()}
    duration = results[-1].time + 1 / fps if results else 0.0
    pulls = build_pulls(results, cards, frame_size, params)
    pulls, packs = merge_reshows(pulls, duration, pack_params or PackParams())
    layout = infer_slots(pulls, packs, layout_for(cache.load_set().series))
    return PullsFile(video=video, set_id=set_id, model_tag=model_tag, duration=duration,
                     params=DetectionParams(fps=fps, **params.__dict__), packs=packs,
                     pulls=pulls, pack_layout=layout.name if layout else None)


def write_session(folder: Path, snapshot: LiveSnapshot, results: list[FrameResult],
                  pulls: PullsFile | None, fixes: list[Fix] | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "fixes.json").write_text(json.dumps([asdict(f) for f in fixes or []], indent=2),
                                       encoding="utf-8")
    (folder / "session.json").write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")
    (folder / "frames.json").write_text(json.dumps(frames_rows(results)), encoding="utf-8")
    if pulls is not None:
        (folder / "pulls.json").write_text(pulls.model_dump_json(indent=2), encoding="utf-8")
