"""`pokepipe ocr eval`: corner reads scored against a finished human review."""

import pytest

from pokepipe.ocr.evaluate import evaluate, score_reads
from pokepipe.ocr.models import CornerReadsFile, PullRead
from pokepipe.ocr.parse import parse_text
from pokepipe.ocr.vote import FrameRead, vote
from pokepipe.review.auto import AutoPolicy
from pokepipe.review.models import PullUpdate, Status
from tests.test_auto_review import SLUG, human_review, make_env, make_pack


@pytest.fixture
def env(tmp_path):
    return make_env(tmp_path)


def read(index: int, card: str | None, detected: str, text: str = "",
         status: str | None = None) -> PullRead:
    v = vote([FrameRead(parse_text(text), 0.9)] * 2) if text else vote([])
    return PullRead(index=index, pack=1, detected_card_id=detected, time=10 + 2 * index,
                    vote=v, status=status or ("match" if card else "unread"), card_id=card,
                    seconds_decode=0.5, seconds_ocr=1.5)


def reads_file(*reads: PullRead) -> CornerReadsFile:
    return CornerReadsFile(video_slug=SLUG, set_id="s", engine="scripted",
                           settings={"reader": {"frames": 6}}, reads=list(reads))


def test_each_pull_is_scored_against_the_persons_decision(env):
    store, write, _ = env
    write([make_pack(1, 10)])  # cards 1 2 3 4 7 8 9 5 10 13
    human_review(store, edits=[
        lambda: store.update(SLUG, 2, PullUpdate(card_id="s-6")),      # CLIP was wrong
        lambda: store.update(SLUG, 3, PullUpdate(status=Status.REJECTED)),
    ])
    reads = reads_file(read(0, "s-1", "s-1"), read(1, "s-3", "s-2"),
                       read(2, "s-6", "s-3"), read(3, "s-4", "s-4"),
                       read(4, None, "s-7", status="conflict"))
    out = {o.index: o.outcome for o in score_reads(reads, store.load(SLUG))}
    assert out == {0: "correct", 1: "misread", 2: "correct", 3: "not_a_card", 4: "unread"}


def test_auto_decisions_and_pending_pulls_are_not_ground_truth(env):
    store, write, _ = env
    write([make_pack(1, 10)])
    state = store.initial_state(SLUG)
    state.pulls[0].status, state.pulls[0].decided_by = Status.CONFIRMED, "auto"
    store.save(state)
    reads = reads_file(read(0, "s-1", "s-1"), read(1, "s-2", "s-2"))
    assert [o.outcome for o in score_reads(reads, store.load(SLUG))] == ["undecided"] * 2


def test_evaluate_reports_accuracy_clip_disagreements_time_and_questions(env):
    store, write, _ = env
    write([make_pack(1, 10, tweak={1: {"runner_up": 0.845}})])  # #2 tied with #6
    human_review(store, edits=[lambda: store.update(SLUG, 2, PullUpdate(card_id="s-6"))])
    reads = reads_file(read(1, "s-2", "s-2", "002/015"), read(2, "s-6", "s-3", "006/015"),
                       read(0, "s-5", "s-1", "005/015"), read(3, None, "s-4"))
    rep = evaluate(store, SLUG, reads, AutoPolicy())
    assert rep.count() == {"correct": 2, "misread": 1, "unread": 1}
    assert rep.clip_correct == 3  # #3 was corrected to #6 by the person
    assert [o.index for o in rep.ocr_fixes_clip] == [2]
    assert [o.index for o in rep.ocr_breaks_clip] == [0]
    assert rep.unread_reasons() == {"unread": 1}
    assert (rep.seconds_decode, rep.seconds_ocr) == (2.0, 6.0)
    q = rep.questions
    # CLIP's mistake on #3 was a confident one: auto-review never asked, so that's a
    # silent error either way; the #2/#6 tie was asked, and the corner settles it
    assert (q.asked_without, q.asked_with, q.settled_by_corner) == (1, 0, 1)
    assert len(q.silent_errors_without) == len(q.silent_errors_with) == 1
    assert [(o.index, o.outcome) for o in q.questions] == [(1, "correct")]
    assert q.corner_says() == {"correct": 1}


def test_evaluate_without_a_finished_review_still_scores_the_reads(env):
    store, write, _ = env
    write([make_pack(1, 10)])
    rep = evaluate(store, SLUG, reads_file(read(0, "s-1", "s-1")), AutoPolicy())
    assert rep.questions is None and "isn't finished" in rep.questions_skipped
    assert rep.count() == {"undecided": 1}
