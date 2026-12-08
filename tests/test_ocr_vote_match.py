"""Voting across frames, mapping a vote to a card, and the set vote over a video."""

from pokepipe.cards.models import Card, CardSet
from pokepipe.ocr.match import SetInfo, detect_sets, resolve
from pokepipe.ocr.parse import parse_text
from pokepipe.ocr.vote import FrameRead, VotePolicy, settled_number, tally, vote


def reads(*texts: str, score: float = 0.9) -> list[FrameRead]:
    return [FrameRead(parse_text(t), score) for t in texts]


def make_set(set_id="mew", code="MEW", printed=165, numbers=range(1, 208), name="151"):
    cards = [Card(id=f"{set_id}-{i}", name=f"Mon{i}", number=str(i), set_id=set_id)
             for i in numbers]
    return SetInfo.from_set(CardSet(id=set_id, name=name, printedTotal=printed,
                                    ptcgoCode=code), cards)


# --- voting --------------------------------------------------------------------------


def test_each_field_is_voted_on_its_own():
    v = vote(reads("MEW EN 025/165", "025/165", "MEW EN 026/165", "MEW EN", "Weakness"))
    assert (v.number.value, v.number.support) == ("25", 2)
    assert (v.set_code.value, v.set_code.support) == ("MEW", 3)
    assert v.printed_total.value == "165" and v.printed_total.share == 1.0
    assert (v.frames, v.frames_with_text) == (5, 4)


def test_votes_are_weighted_by_ocr_confidence():
    v = vote([*reads("025/165", score=0.95), *reads("026/165", "026/165", score=0.1)])
    assert v.number.value == "25"  # one confident frame beats two near-guesses
    assert v.number.share > 0.8


def test_ties_never_depend_on_frame_order():
    a = tally([("25", 0.5), ("26", 0.5)])
    b = tally([("26", 0.5), ("25", 0.5)])
    assert a == b and a.share == 0.5


def test_settled_needs_enough_agreeing_frames():
    policy = VotePolicy(min_support=2, min_share=0.6)
    assert settled_number(vote(reads("025/165")), policy) is None  # one lucky frame
    assert str(settled_number(vote(reads("025/165", "025/165")), policy)) == "25"
    split = vote(reads("025/165", "025/165", "026/165", "026/165"))
    assert settled_number(split, policy) is None  # 50/50 is not an answer
    assert vote([]).number.value is None


# --- one vote → one card ----------------------------------------------------------------


def test_a_settled_number_names_the_card():
    r = resolve(vote(reads("MEW EN 025/165", "MEW EN 025/165")), make_set())
    assert (r.status, r.card_id) == ("match", "mew-25")
    secret = resolve(vote(reads("207/165", "207/165")), make_set())
    assert secret.card_id == "mew-207"


def test_another_sets_code_or_total_is_a_conflict_not_a_match():
    other_code = resolve(vote(reads("PAL EN 025/193", "PAL EN 025/193")), make_set())
    assert other_code.status == "conflict" and "PAL" in other_code.why
    other_total = resolve(vote(reads("025/193", "025/193")), make_set())
    assert other_total.status == "conflict" and other_total.card_id is None


def test_without_a_known_code_only_the_total_cross_checks():
    info = make_set(code=None)
    assert resolve(vote(reads("XYZ EN 025/165", "XYZ EN 025/165")), info).status == "match"


def test_unread_and_numbers_the_set_does_not_have():
    assert resolve(vote(reads("Weakness", "")), make_set()).status == "unread"
    r = resolve(vote(reads("TG12/TG30", "TG12/TG30")), make_set())
    assert r.status == "not_in_set"


def test_prefixed_subsets_match_by_prefix_and_skip_the_total_check():
    cards = [Card(id="s-TG12", name="A", number="TG12", set_id="s"),
             Card(id="s-12", name="B", number="12", set_id="s")]
    info = SetInfo.from_set(CardSet(id="s", name="S", printedTotal=195), cards)
    assert resolve(vote(reads("TG12/TG30", "TG12/TG30")), info).card_id == "s-TG12"
    assert resolve(vote(reads("012/195", "012/195")), info).card_id == "s-12"


# --- which set(s) a video opens ------------------------------------------------------------


def test_detect_sets_ranks_by_code_and_total_reads():
    mew, pal = make_set(), make_set("pal", "PAL", 193, range(1, 280), "Paldea Evolved")
    votes = [vote(reads(t, t)) for t in
             ["MEW EN 001/165"] * 4 + ["005/165"] * 2 + ["PAL EN 010/193"] + ["Weak", "x2"]]
    det = detect_sets(votes, [mew, pal])
    assert [s.set_id for s in det.scores] == ["mew", "pal"]
    top = det.scores[0]
    assert (top.by_code, top.by_total, det.reads, det.unmatched) == (4, 2, 7, 0)
    assert det.codes_read == {"MEW": 4, "PAL": 1}
    assert [s.set_id for s in det.likely(min_reads=3)] == ["mew"]
    assert [s.set_id for s in det.likely(min_reads=1, min_share=0.1)] == ["mew", "pal"]


def test_detect_sets_shows_the_code_read_for_a_set_with_none_cached():
    info = make_set(code=None)
    det = detect_sets([vote(reads("MEW EN 001/165", "MEW EN 001/165"))] * 3, [info])
    assert det.scores[0].by_total == 3 and det.scores[0].codes_seen == {"MEW": 3}


def test_detect_sets_counts_reads_no_candidate_explains():
    det = detect_sets([vote(reads("SVI EN 001/198", "SVI EN 001/198"))], [make_set()])
    assert (det.reads, det.unmatched, det.scores) == (1, 1, [])
