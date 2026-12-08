"""Freeze finished human reviews into a test set (`pokepipe review export-testset`).

A finished review plus detection output is a labelled example of every call a person
made. Copying them into `tests/fixtures/` (JSON only: no footage, frames or card
images) lets `tests/test_review_testset.py` replay the auto-reviewer against real
decisions on every test run.

`baseline.json` holds the silent errors each video is allowed. It starts at whatever
the current policy scores, and is a ratchet: lower it as the auto-reviewer improves,
and a change that lets a new mistake through fails the tests. `off_baseline.json` does
the same for `REVIEW_MODE=off`: the cards it would keep that differ from the person's
(kept wrongly + missed), so its decide-the-rest rules can't quietly get worse.
`heldout_baseline.json` holds, per confidence setting and video, the silent errors of
the leave-one-video-out check (`review fit --heldout`): a refit that would have let a
wrong pull through on footage it never saw fails the tests too.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from pokepipe.cards.cache import SetCache
from pokepipe.detection.models import PullsFile
from pokepipe.recover.models import FILENAME as RECOVERED
from pokepipe.review.auto import AutoPolicy
from pokepipe.review.heldout import evaluate
from pokepipe.review.replay import replay, replay_off
from pokepipe.review.store import ReviewStore

BASELINE = "baseline.json"
OFF_BASELINE = "off_baseline.json"
HELDOUT_BASELINE = "heldout_baseline.json"


def export(store: ReviewStore, slug: str, dest: Path, policy: AutoPolicy) -> int:
    """Copy one finished human review into `dest`; returns its silent errors now."""
    result = replay(store, slug, policy)  # also refuses unfinished / auto-decided reviews
    src = store.video_dir(slug)
    out = dest / "reviews" / slug
    out.mkdir(parents=True, exist_ok=True)
    det = PullsFile.model_validate_json((src / "pulls.json").read_text(encoding="utf-8"))
    det.video = Path(det.video.replace("\\", "/")).name  # no local paths in the repo
    (out / "pulls.json").write_text(det.model_dump_json(indent=1), encoding="utf-8")
    shutil.copyfile(src / "review.json", out / "review.json")
    if (src / RECOVERED).exists():
        shutil.copyfile(src / RECOVERED, out / RECOVERED)

    cache = SetCache(store.sets_root, det.set_id)
    sets_out = dest / "sets" / cache.dir.name
    sets_out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cache.set_path, sets_out / "set.json")
    shutil.copyfile(cache.cards_path, sets_out / "cards.json")

    off = replay_off(store, slug, policy)
    _record(dest / "reviews" / BASELINE, slug, len(result.silent_errors))
    _record(dest / "reviews" / OFF_BASELINE, slug, len(off.extra) + len(off.missing))
    return len(result.silent_errors)


def record_heldout(dest: Path, policy: AutoPolicy) -> dict[str, dict[str, int]]:
    """Re-run the leave-one-video-out check over the whole test set and freeze its silent
    errors. Every fold changes when a video is added, so this runs after an export, over
    all of them, rather than per video."""
    result = evaluate(fixture_store(dest), policy)
    out: dict[str, dict[str, int]] = {}
    for r in result.rows:
        out.setdefault(r.candidate, {})[r.slug] = r.silent_errors or 0
    path = dest / "reviews" / HELDOUT_BASELINE
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def _record(path: Path, slug: str, value: int) -> None:
    baseline = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    baseline[slug] = value
    path.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def fixture_store(root: Path) -> ReviewStore:
    return ReviewStore(root / "reviews", root / "sets")


def load_baseline(root: Path, name: str = BASELINE) -> dict:
    path = root / "reviews" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
