"""The corner-OCR tie-breaker, alone and as auto-review's opt-in hook."""

import pytest

from pokepipe.cards.models import Card, CardSet
from pokepipe.detection.models import Alternative
from pokepipe.ocr.match import SetInfo
from pokepipe.ocr.models import CornerReadsFile, PullRead
from pokepipe.ocr.parse import parse_text
from pokepipe.ocr.tiebreak import OcrTieBreaker, TieBreakPolicy, decide
from pokepipe.ocr.vote import FrameRead, vote
from pokepipe.review.auto import AutoPolicy, auto_review
from pokepipe.review.models import Status
from pokepipe.review.replay import replay
from tests.test_auto_review import SLUG, human_review, make_env, make_pack
from tests.test_auto_review import decide as auto_decide

TWIN = 1  # pack position of card #2 (Common), tied with #6 (another Common)


@pytest.fixture
def env(tmp_path):
    return make_env(tmp_path)


def read(text: str, frames: int = 2):
    return vote([FrameRead(parse_text(text), 0.9)] * frames)


def info_for(store) -> tuple[SetInfo, dict[str, Card]]:
    cards = store.cards("s")
    return SetInfo.from_set(CardSet(id="s", name="Test"), list(cards.values())), cards


def tied_pack(tweak=None):
    """Pack 1 with card #2 only 0.005 ahead of #6, plus `tweak` on other positions."""
    return make_pack(1, 10, tweak={TWIN: {"runner_up": 0.845}, **(tweak or {})})


def corner(store, texts: dict[int, str], policy=None) -> OcrTieBreaker:
    """A tie-breaker that 'reads' `texts[pulls.json index]` in two frames."""
    info, cards = info_for(store)
    return OcrTieBreaker(lambda i, _p: read(texts[i]) if i in texts else None, info, cards,
                         policy)


def with_corner(store, tb, mode="exceptions"):
    det = store.detection(SLUG)
    state = store.initial_state(SLUG)
    return auto_review(det, state, store.cards("s"), AutoPolicy(), mode, corner=tb)


# --- the hook in auto-review ------------------------------------------------------------


def test_without_the_hook_a_same_rarity_twin_waits_for_a_person(env):
    store, write, _ = env
    write([tied_pack()])
    res = auto_decide(store)
    assert res.state.pulls[TWIN].status == Status.PENDING and res.corner_settled == 0


def test_the_corner_confirms_detections_card(env):
    store, write, _ = env
    write([tied_pack()])
    tb = corner(store, {TWIN: "002/015"})
    res = with_corner(store, tb)
    p = res.state.pulls[TWIN]
    assert (p.status, p.card_id, p.decided_by) == (Status.CONFIRMED, "s-2", "auto")
    assert "corner OCR read #2/15 agrees" in p.auto_note and res.clean
    assert res.corner_settled == 1 and tb.asked == [TWIN]  # only the doubtful card


def test_the_corner_switches_to_the_twin_its_number_names(env):
    store, write, _ = env
    write([tied_pack()])
    res = with_corner(store, corner(store, {TWIN: "006/015"}))
    p = res.state.pulls[TWIN]
    assert (p.status, p.card_id, p.detected_card_id) == (Status.CONFIRMED, "s-6", "s-2")
    assert "Mon6 #6, not #2" in p.auto_note
    # a same-rarity swap keeps the slot layout: reverse holos as detection inferred
    assert [q.reverse_holo for q in res.state.pulls] == [i in (7, 8) for i in range(10)]


def test_a_number_clip_did_not_think_close_settles_nothing(env):
    store, write, _ = env
    write([tied_pack()])
    res = with_corner(store, corner(store, {TWIN: "009/015"}))
    assert res.state.pulls[TWIN].status == Status.PENDING and res.corner_settled == 0


def test_an_unsettled_or_missing_read_settles_nothing(env):
    store, write, _ = env
    write([tied_pack()])
    info, cards = info_for(store)
    one_frame = OcrTieBreaker(lambda i, _p: read("002/015", frames=1), info, cards)
    assert with_corner(store, one_frame).state.pulls[TWIN].status == Status.PENDING
    assert with_corner(store, corner(store, {})).state.pulls[TWIN].status == Status.PENDING


def test_a_weak_reveal_is_not_a_lookalike_question(env):
    """Low confidence asks 'was this card pulled at all', which its number can't answer."""
    store, write, _ = env
    write([tied_pack(tweak={TWIN: {"runner_up": 0.845, "conf": 0.4}})])
    tb = corner(store, {TWIN: "002/015"})
    assert with_corner(store, tb).state.pulls[TWIN].status == Status.PENDING
    assert tb.asked == []


def test_a_twin_of_another_rarity_is_only_confirmed_never_switched(env):
    """Slot 9 takes an Uncommon or an Illustration Rare, so the slot can't settle #10 U
    vs #14 IR. The number may confirm #10, but switching rarity would move the reverse
    holos, so that stays with a person."""
    store, write, _ = env
    pack = make_pack(1, 10)
    pack[8].alternatives = [Alternative(card_id="s-10", score=0.85),
                            Alternative(card_id="s-14", score=0.845)]
    write([pack])
    assert with_corner(store, corner(store, {8: "014/015"})).state.pulls[8].status \
        == Status.PENDING
    assert with_corner(store, corner(store, {8: "010/015"})).state.pulls[8].status \
        == Status.CONFIRMED
    loose = corner(store, {8: "014/015"}, TieBreakPolicy(same_rarity_only=False))
    assert with_corner(store, loose).state.pulls[8].card_id == "s-14"


def test_a_pack_with_problems_is_left_whole(env):
    store, write, _ = env
    write([make_pack(1, 10, skip=(4,), tweak={TWIN: {"runner_up": 0.845}})])  # 9 cards
    tb = corner(store, {TWIN: "002/015"})
    res = with_corner(store, tb)
    assert all(p.status == Status.PENDING for p in res.state.pulls) and tb.asked == []


def test_off_mode_uses_the_corner_before_guessing(env):
    store, write, _ = env
    write([tied_pack()])
    p = with_corner(store, corner(store, {TWIN: "006/015"}), mode="off").state.pulls[TWIN]
    assert p.card_id == "s-6" and "UNCHECKED" not in p.auto_note


def test_replay_scores_the_hook_against_the_person(env):
    store, write, _ = env
    write([tied_pack()])
    human_review(store)  # the person kept #2
    assert replay(store, SLUG, AutoPolicy()).escalated == 1
    right = replay(store, SLUG, AutoPolicy(), corner=corner(store, {TWIN: "002/015"}))
    assert (right.escalated, right.silent_errors) == (0, [])
    wrong = replay(store, SLUG, AutoPolicy(), corner=corner(store, {TWIN: "006/015"}))
    assert len(wrong.silent_errors) == 1 and "person chose Mon2" in wrong.silent_errors[0]


def test_from_reads_uses_saved_votes_by_pulls_index(env):
    store, write, _ = env
    write([tied_pack()])
    reads = CornerReadsFile(video_slug=SLUG, set_id="s", engine="scripted", reads=[
        PullRead(index=TWIN, detected_card_id="s-2", time=12, vote=read("006/015"),
                 status="match", card_id="s-6")])
    info, cards = info_for(store)
    res = with_corner(store, OcrTieBreaker.from_reads(reads, info, cards))
    assert res.state.pulls[TWIN].card_id == "s-6"


# --- decide() on its own -----------------------------------------------------------------


def test_decide_refuses_a_read_from_another_set():
    cards = {f"s-{n}": Card(id=f"s-{n}", name=f"M{n}", number=str(n), set_id="s",
                            rarity="Common") for n in (2, 6)}
    info = SetInfo.from_set(CardSet(id="s", name="S", printedTotal=15, ptcgoCode="ABC"),
                            list(cards.values()))
    pull = make_pack(1, 10, tweak={TWIN: {"runner_up": 0.845}})[TWIN]
    assert decide(pull, read("ABC EN 006/015"), info, cards).card_id == "s-6"
    assert decide(pull, read("XYZ EN 006/015"), info, cards) is None  # another set's code
    assert decide(pull, read("006/099"), info, cards) is None  # another set's total
    assert decide(pull, None, info, cards) is None
