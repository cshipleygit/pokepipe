"""Replay the auto-reviewer against real finished reviews frozen in tests/fixtures/
(`pokepipe review export-testset`). Skipped until some are exported."""

from pathlib import Path

import pytest

from pokepipe.review.auto import AutoPolicy
from pokepipe.review.heldout import CANDIDATES, evaluate
from pokepipe.review.replay import replay, replay_off
from pokepipe.review.testset import (
    HELDOUT_BASELINE,
    OFF_BASELINE,
    export,
    fixture_store,
    load_baseline,
    record_heldout,
)

FIXTURES = Path(__file__).parent / "fixtures"
SLUGS = fixture_store(FIXTURES).slugs()


@pytest.mark.skipif(not SLUGS, reason="no reviews exported to tests/fixtures yet")
@pytest.mark.parametrize("slug", SLUGS)
def test_auto_review_makes_no_new_silent_errors_on_real_reviews(slug):
    # Default policy, no calibration file: the test set judges the rules themselves.
    result = replay(fixture_store(FIXTURES), slug, AutoPolicy())
    allowed = load_baseline(FIXTURES).get(slug, 0)
    assert len(result.silent_errors) <= allowed, "\n".join(result.silent_errors)


@pytest.mark.skipif(not SLUGS, reason="no reviews exported to tests/fixtures yet")
@pytest.mark.parametrize("slug", SLUGS)
def test_fully_automatic_review_keeps_no_more_wrong_cards_on_real_reviews(slug):
    # REVIEW_MODE=off decides everything; what it keeps may differ from the person
    # only as much as off_baseline.json allows (today: the cards nobody detected).
    result = replay_off(fixture_store(FIXTURES), slug, AutoPolicy())
    allowed = load_baseline(FIXTURES, OFF_BASELINE).get(slug, 0)
    wrong = len(result.extra) + len(result.missing)
    assert wrong <= allowed, "\n".join(["+ " + e for e in result.extra]
                                       + ["- " + m for m in result.missing])


@pytest.mark.skipif(len(SLUGS) < 2, reason="leave-one-out needs two reviewed videos")
def test_confidence_refits_make_no_silent_errors_on_the_video_they_never_saw():
    # Each video replayed with the cut-off / logistic fit learned from the others only.
    # Lowering MIN_WRONG or loosening fit() shows up here first: fitted on the
    # four videos without box-live (2 wrong pulls), the logistic cut lets box-live's
    # Custom Vest through, which is why a fit needs 3+ wrong pulls.
    result = evaluate(fixture_store(FIXTURES), AutoPolicy())
    allowed = load_baseline(FIXTURES, HELDOUT_BASELINE)
    assert {r.candidate for r in result.rows} == set(CANDIDATES)
    over = [f"{r.slug} / {r.candidate} ({r.note}): {e}" for r in result.rows
            if (r.silent_errors or 0) > allowed.get(r.candidate, {}).get(r.slug, 0)
            for e in r.replay.silent_errors]
    assert not over, "\n".join(over)


def test_export_freezes_a_review_without_local_paths(tmp_path):
    from tests.test_auto_review import SLUG, human_review, make_env, make_pack

    store, write, vdir = make_env(tmp_path / "data")
    det = write([make_pack(1, 10)])
    det.video = "C:\\Users\\chance\\Videos\\opening.mp4"
    (vdir / "pulls.json").write_text(det.model_dump_json())
    human_review(store)
    dest = tmp_path / "fixtures"
    assert export(store, SLUG, dest, AutoPolicy()) == 0
    frozen = fixture_store(dest)
    assert frozen.slugs() == [SLUG] and frozen.detection(SLUG).video == "opening.mp4"
    assert load_baseline(dest) == {SLUG: 0}
    assert replay(frozen, SLUG, AutoPolicy()).silent_errors == []
    # one finished video has no mistakes to fit on: every setting falls back, cleanly
    assert record_heldout(dest, AutoPolicy()) == {c: {SLUG: 0} for c in CANDIDATES}
