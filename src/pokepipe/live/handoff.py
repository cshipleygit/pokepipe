"""After the stream: the recording goes through the normal pipeline, carrying the dock's
fixes into its review.

Why re-detect instead of re-using the live detections: the live session's clock and
the OBS recording's clock differ by the capture's start-up delay (about a second,
not known exactly), and render zooms on a card need better timing than that. Full
detection on the recording is the source of truth, and on the RTX 3060 it runs at
about 6x real time (an hour of stream in about 10 minutes) while nobody is waiting on
it. What the live session adds:

- `pokepipe live handoff <session>` files the recording (OBS's, from `obs.json`, or
  `--recording`) as a watcher job, exactly as if it had been dropped in the inbox, and
  writes `live_fixes.json` beside it: every dock fix with the card's time span moved
  onto the recording's clock (`ObsInfo.record_offset`).
- When the watcher's auto-review step has run (`watch/pipeline.py`), the fixes are
  applied to the review as the streamer's own decisions (`apply_live_fixes`).
  `pokepipe live apply-fixes <slug>` does the same for a video run by hand.

A fix is matched to the pull of the same detected card whose showing overlaps the
fix's time span (± `tolerance`), closest first. Without an offset (OBS wasn't
connected), a fix matches only if that card was detected exactly once in the video.
Anything unmatched is reported, never guessed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pydantic import BaseModel, Field

from pokepipe.detection.models import Pull
from pokepipe.live.tracker import Fix

FIXES_FILE = "live_fixes.json"


class LiveFixes(BaseModel):
    """`data/videos/<slug>/live_fixes.json`."""

    session: str
    record_offset: float | None = None
    fixes: list[dict] = Field(default_factory=list)  # tracker.Fix fields
    applied: bool = False
    notes: list[str] = Field(default_factory=list)


class SessionMeta(BaseModel):
    """`data/live/<session>/meta.json`, written when a session starts."""

    set_id: str
    collection: str
    started_at: str
    source: str  # the replayed file or the live input


def _spans(p: Pull) -> list[tuple[float, float]]:
    return [(p.start, p.end), *((s.start, s.end) for s in p.showings)]


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Seconds between two spans; 0 if they overlap."""
    return max(0.0, max(a[0], b[0]) - min(a[1], b[1]))


def match_fixes(fixes: list[Fix], pulls: list[Pull], offset: float | None,
                tolerance: float = 3.0) -> list[tuple[Fix, int | None, str]]:
    """(fix, index into pulls or None, note) for each fix, in order. Pure.

    Several fixes of the same live card (reject, then Undo) map to the same pull, so
    the last one wins when they are applied in order."""
    out: list[tuple[Fix, int | None, str]] = []
    placed: dict[int, int] = {}  # live reveal id -> pull index
    for fix in fixes:
        label = f"{fix.detected_card_id} at {fix.start:.0f}s" if fix.start is not None \
            else f"{fix.detected_card_id}"
        if fix.reveal_id in placed:
            out.append((fix, placed[fix.reveal_id], ""))
            continue
        same = [i for i, p in enumerate(pulls) if p.card_id == fix.detected_card_id]
        if offset is None or fix.start is None:
            if len(same) == 1:
                placed[fix.reveal_id] = same[0]
                out.append((fix, same[0], "matched by card alone (no recording offset)"))
            else:
                out.append((fix, None, f"{label}: detected {len(same)} times and the "
                                       "recording offset is unknown"))
            continue
        span = (fix.start + offset, (fix.end if fix.end is not None else fix.start) + offset)
        taken = set(placed.values())
        scored = sorted((min(_distance(span, s) for s in _spans(pulls[i])), i)
                        for i in same if i not in taken)
        if scored and scored[0][0] <= tolerance:
            placed[fix.reveal_id] = scored[0][1]
            out.append((fix, scored[0][1], ""))
        else:
            out.append((fix, None, f"{label}: no detection of that card within "
                                   f"{tolerance:.0f}s on the recording"))
    return out


def apply_live_fixes(store, slug: str, complete_if_settled: bool = False) -> list[str]:
    """Apply `live_fixes.json` to the video's review (once). Returns notes for the log.

    Any edit re-opens a finished review (`ReviewStore._edit`), so a review that was
    complete before (auto-review settled everything) is completed again if no pull is
    left pending; with `complete_if_settled` (REVIEW_MODE exceptions/off) also one the
    fixes have just settled."""
    from pokepipe.review.models import PullUpdate, Status

    root = store.video_dir(slug)
    path = root / FIXES_FILE
    if not path.exists():
        return []
    doc = LiveFixes.model_validate_json(path.read_text(encoding="utf-8"))
    if doc.applied:
        return []
    fixes = [Fix(**f) for f in doc.fixes]
    det = store.detection(slug)
    state = store.load(slug)
    was_complete = state.completed
    by_index = {p.detected_index: p.id for p in state.pulls if p.detected_index is not None}
    notes, applied = [], 0
    for fix, index, note in match_fixes(fixes, det.pulls, doc.record_offset):
        if index is None or index not in by_index:
            notes.append(f"not applied: {note or 'no matching pull'}")
            continue
        if fix.action == "reject":
            change = PullUpdate(status=Status.REJECTED)
        elif fix.action == "change":
            change = PullUpdate(card_id=fix.card_id, status=Status.CONFIRMED)
        else:
            change = PullUpdate(status=Status.CONFIRMED)
        store.update(slug, by_index[index], change)
        applied += 1
        if note:
            notes.append(note)
    doc.applied, doc.notes = True, notes
    path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
    if applied and (was_complete or complete_if_settled):
        from pokepipe.review.models import Status as _Status

        if not any(p.status == _Status.PENDING for p in store.load(slug).pulls):
            store.complete(slug)
            notes.append("review complete")
    return [f"{applied} of {len(fixes)} dock fix(es) applied to the review", *notes]


def handoff(session_dir: Path, inbox, recording: Path | None = None, move: bool = False,
            log=print):
    """File the session's recording as a watcher job and leave its fixes beside it."""
    from pokepipe.live.obs import ObsInfo
    from pokepipe.watch.intake import Candidate

    meta = SessionMeta.model_validate_json((session_dir / "meta.json").read_text(
        encoding="utf-8"))
    obs_path = session_dir / "obs.json"
    obs = ObsInfo.model_validate_json(obs_path.read_text(encoding="utf-8")) \
        if obs_path.exists() else ObsInfo()
    source = recording or (Path(obs.recording) if obs.recording else None)
    if source is None:
        raise FileNotFoundError("no recording: OBS didn't record this session through "
                                "pokepipe, so pass --recording <file>")
    if not source.is_file():
        raise FileNotFoundError(f"recording not found: {source}")
    staged = source
    if not move:
        # A dot-name in the inbox is invisible to intake while the copy is written.
        staged = inbox.root / meta.set_id / f".handoff-{session_dir.name}{source.suffix}"
        staged.parent.mkdir(parents=True, exist_ok=True)
        log(f"copying {source.name} ({source.stat().st_size / 1e9:.1f} GB)…")
        shutil.copy2(source, staged)
    job = inbox.take(Candidate(staged, meta.set_id))
    fixes_path = session_dir / "fixes.json"
    fixes = json.loads(fixes_path.read_text(encoding="utf-8")) if fixes_path.exists() else []
    doc = LiveFixes(session=session_dir.name, record_offset=obs.record_offset, fixes=fixes)
    (Path(job.source).parent / FIXES_FILE).write_text(doc.model_dump_json(indent=2),
                                                      encoding="utf-8")
    return job, doc


