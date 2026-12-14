"""Rehearsal mode: rebuilt matches reproduce a video's detections."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pokepipe.detection.models import PullsFile
from pokepipe.detection.segment import segment
from pokepipe.live.demo import ReplayMatcher, demo_frames, synthetic_results

BOX_LIVE = Path(__file__).parent / "fixtures" / "reviews" / "box-live" / "pulls.json"


def test_rebuilt_frames_segment_back_into_every_detection_and_showing():
    det = PullsFile.model_validate_json(BOX_LIVE.read_text(encoding="utf-8"))
    results = synthetic_results(det, det.params.fps)
    assert len(results) == int(det.duration * det.params.fps) + 1
    segs = segment(results)
    spans = sorted([(p.card_id, p.start) for p in det.pulls]
                   + [(p.card_id, s.start) for p in det.pulls for s in p.showings],
                   key=lambda x: x[1])
    assert len(segs) == len(spans) == 258
    assert [s.card_id for s in sorted(segs, key=lambda s: s.start)] == [c for c, _ in spans]
    peaks = {round(s.peak.time, 2): round(s.peak.best.score, 4) for s in segs}
    first = det.pulls[0]
    assert peaks[round(first.peak_time, 2)] == first.peak_score


def test_replay_matcher_and_frames():
    det = PullsFile.model_validate_json(BOX_LIVE.read_text(encoding="utf-8"))
    results = synthetic_results(det, det.params.fps)
    frames = list(demo_frames(results[:40], speed=0, start=5.0))
    assert frames[0].time == 5.0 and frames[0].rgb.shape == (1, 1, 3)
    assert ReplayMatcher(results).match_batch(frames[:2]) == results[20:22]
    assert np.all(frames[0].rgb == 0)
