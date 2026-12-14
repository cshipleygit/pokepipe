"""Rehearsal mode: play a reviewed video's detections through live mode, without the GPU.

`pokepipe live demo <slug>` rebuilds per-frame matches from the video's `pulls.json`
(each detection and each repeat showing becomes a stretch of frames voting for its
card at its recorded peak score) and feeds them through the real segmenter, tracker,
bus, server, dock, chat and co-host. No CLIP, no footage, no stream: it's for laying
out the OBS scenes, trying the dock and chat commands, and showing someone what live
mode looks like.

The scores are reconstructed, so this exercises grouping, re-shows, packs and the
on-screen flow, not detection: whether a card is trusted on stream depends on
`confidence`, which here comes from the rebuilt frames, not the real ones.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from pokepipe.cards.index import Match
from pokepipe.detection.frames import Frame
from pokepipe.detection.matcher import FrameResult
from pokepipe.detection.models import PullsFile
from pokepipe.live.source import paced

BOX = (100.0, 100.0, 300.0, 400.0)  # any card-shaped box: the tracker only scales it


def synthetic_results(pulls: PullsFile, fps: float = 4.0) -> list[FrameResult]:
    """One FrameResult per frame of the video. Pure.

    Inside a detection or showing, the frame votes for the card: the recorded peak score
    at the peak frame and 0.01 below it elsewhere, with the runner-up (the pull's best
    alternative) at least 0.031 behind so each frame clears the 0.03 vote margin. Outside
    them, frames score too low to vote."""
    n = int(pulls.duration * fps) + 1
    slots: list[FrameResult | None] = [None] * n
    for p in pulls.pulls:
        alt = p.alternatives[0] if p.alternatives else None
        runner_id = alt.card_id if alt else "none"
        for start, end, peak, peak_t in [(p.start, p.end, p.peak_score, p.peak_time),
                                         *((s.start, s.end, s.peak_score, s.peak_time)
                                           for s in p.showings)]:
            for i in range(int(round(start * fps)), min(n, int(round(end * fps)) + 1)):
                t = i / fps
                score = peak if abs(t - peak_t) < 0.5 / fps else peak - 0.01
                runner = score - max(p.mean_margin, 0.031)
                if alt is not None:
                    runner = min(runner, alt.score)
                slots[i] = FrameResult(i, t, [Match(p.card_id, score), Match(runner_id, runner)],
                                       BOX)
    return [s or FrameResult(i, i / fps, [Match("none", 0.4), Match("none-2", 0.39)], BOX)
            for i, s in enumerate(slots)]


class ReplayMatcher:
    """Stands in for `FrameMatcher`: answers each frame from the rebuilt results."""

    def __init__(self, results: list[FrameResult]) -> None:
        self.results = results

    def match_batch(self, frames: list[Frame]) -> list[FrameResult]:
        return [self.results[f.index] for f in frames]


def demo_frames(results: list[FrameResult], speed: float = 1.0,
                start: float = 0.0) -> Iterator[Frame]:
    """Placeholder frames (1×1 px) at the results' times, paced like a replay."""
    pixel = np.zeros((1, 1, 3), np.uint8)
    frames = (Frame(r.index, r.time, pixel) for r in results if r.time >= start)
    return paced(frames, speed)
