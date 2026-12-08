"""Detector recall against finished reviews (review/recall.py)."""

import json
from pathlib import Path

import pytest

from pokepipe.cards.index import Match
from pokepipe.cards.models import Card
from pokepipe.detection.matcher import FrameResult
from pokepipe.detection.models import Pack, Pull, PullsFile, Showing
from pokepipe.detection.segment import SegmentParams
from pokepipe.recover.models import load_recovered
from pokepipe.review import recall as rc
from pokepipe.review.models import ReviewedPull, ReviewState, Status
from pokepipe.review.testset import fixture_store

FIXTURES = Path(__file__).parent / "fixtures"
STORE = fixture_store(FIXTURES)
SLUGS = STORE.slugs()


# --- the frozen reviews -----------------------------------------------------------------


@pytest.mark.skipif(not SLUGS, reason="no reviews exported to tests/fixtures yet")
@pytest.mark.parametrize("slug", SLUGS)
def test_matching_by_card_and_time_agrees_with_the_review_index(slug):
    # The time matcher is what scores a re-run pulls.json; on the original file it must
    # find exactly the cards the review links by detected_index.
    det, review = STORE.detection(slug), STORE.load(slug)
    found, kept = rc.index_recall(review)
    score = rc.score(rc.truth_cards(det, review), det.pulls)
    assert score.truth == kept
    assert len(score.found) + len(score.found_other) == found
    detected_ids = {t.review_id for t in score.found + score.found_other}
    assert detected_ids == {p.id for p in review.pulls
                            if p.detected_index is not None and p.status == Status.CONFIRMED}
    rejected = sum(p.status == Status.REJECTED for p in review.pulls
                   if p.detected_index is not None)
    assert len(score.extra) == rejected


@pytest.mark.skipif(len(SLUGS) < 5, reason="needs the five frozen reviews")
def test_the_five_reviews_give_the_readme_recall():
    total = [rc.index_recall(STORE.load(s)) for s in SLUGS]
    assert (sum(f for f, _ in total), sum(n for _, n in total)) == (486, 520)


@pytest.mark.skipif(len(SLUGS) < 5, reason="needs the five frozen reviews")
def test_misses_are_tagged_from_what_the_files_record():
    def tags(slug: str) -> dict[str, list[str]]:
        det, review = STORE.detection(slug), STORE.load(slug)
        cards, rec = STORE.cards(det.set_id), load_recovered(STORE.video_dir(slug))
        score = rc.score(rc.truth_cards(det, review), det.pulls)
        return {(d := rc.diagnose(m, det, cards, rec)).name: d.tags for m in score.missed}

    live = tags("box-live")
    assert rc.REPEAT in live["Azurill #80"]  # the reverse-slot copy folded into the first
    assert live["Darkrai #63"] == [rc.BRIDGED]  # two copies in one 17 s segment
    assert rc.FULL_PACK in live["Adventure Lantern #90"]  # a false detection made it 10
    assert live["Custom Vest #91"] == ["same-name printing (#127 Ultra Rare)"]
    assert any(t.startswith(rc.RUNNER_UP) for t in live["Legendary Trench #99"])
    assert tags("img-6084")["Tauros #77"] == [rc.NO_TRACE]


@pytest.mark.skipif(len(SLUGS) < 5, reason="needs the five frozen reviews")
def test_what_ifs_on_the_frozen_reviews():
    def total(pulls_of) -> tuple[int, int]:
        found = extra = 0
        for s in SLUGS:
            det = STORE.detection(s)
            sc = rc.score(rc.truth_cards(det, STORE.load(s)), pulls_of(det))
            found, extra = found + len(sc.found) + len(sc.found_other), extra + len(sc.extra)
        return found, extra

    assert total(lambda d: d.pulls) == (486, 4)
    # raising min_peak to 0.73 drops one wrong detection and four right ones
    assert total(lambda d: rc.raise_only(d.pulls, min_peak=0.73)) == (482, 3)
    # keeping repeats in short packs as copies finds 6 more cards and makes 3 extra
    assert total(rc.split_repeats) == (492, 7)


# --- matching rules (synthetic) ---------------------------------------------------------


def _pull(card_id: str, start: float, end: float, showings=()) -> Pull:
    return Pull(card_id=card_id, name=card_id, number="1", start=start, end=end,
                peak_time=start, peak_score=0.8, mean_margin=0.1, frames=4, confidence=0.8,
                box=(0, 0, 1, 1), pack=1,
                showings=[Showing(start=s, end=e, peak_time=s, peak_score=0.8,
                                  box=(0, 0, 1, 1), frames=3) for s, e in showings])


def _det(pulls: list[Pull], cards_in_pack: int = 10) -> PullsFile:
    return PullsFile(video="v.mp4", set_id="s", model_tag="m", duration=100,
                     params={"fps": 4, "frame_min_score": 0.68, "frame_min_margin": 0.03,
                             "max_gap": 1, "min_frames": 3, "min_peak": 0.72},
                     packs=[Pack(index=1, start=10, end=40, clip_start=0, clip_end=42,
                                 cards=cards_in_pack, expected_cards=10)],
                     pulls=pulls)


def _review(*pulls: ReviewedPull) -> ReviewState:
    return ReviewState(video_slug="v", set_id="s", pulls=list(pulls), completed=True)


def _kept(i: int, card: str, detected: int | None, t: float = 0.0, status=Status.CONFIRMED,
          was: str | None = None) -> ReviewedPull:
    return ReviewedPull(id=i, detected_index=detected, detected_card_id=was or (
        card if detected is not None else None), card_id=card, pack=1, time=t, status=status)


def test_a_copy_folded_into_its_first_showing_is_a_miss_not_a_hit():
    det = _det([_pull("a", 10, 12, showings=[(30, 32)])], cards_in_pack=9)
    truth = rc.truth_cards(det, _review(_kept(0, "a", 0), _kept(1, "a", None, t=31)))
    score = rc.score(truth, det.pulls)
    assert [t.review_id for t in score.found] == [0]
    assert [t.review_id for t in score.missed] == [1]
    # ... and kept as its own pull, both are found
    assert rc.score(truth, rc.split_repeats(det)).missed == []


def test_another_printing_at_the_right_time_counts_for_recall_not_precision():
    det = _det([_pull("u", 10, 12), _pull("x", 20, 21)])
    review = _review(_kept(0, "ur", 0, was="u"), _kept(1, "x", 1, status=Status.REJECTED))
    score = rc.score(rc.truth_cards(det, review), det.pulls)
    assert score.found_other and not score.found and not score.missed
    assert score.recall == 1.0 and score.precision == 0.0
    assert [p.card_id for p in score.extra] == ["x"]


def test_a_hand_added_card_is_looked_for_across_its_pack():
    det = _det([_pull("a", 10, 12)], cards_in_pack=9)
    truth = rc.truth_cards(det, _review(_kept(0, "a", 0), _kept(1, "b", None, t=0.0)))
    added = next(t for t in truth if not t.detected)
    assert (added.lo, added.hi) == (-2.0, 46.0)  # the rough time, plus the pack's span
    rerun = [_pull("a", 10.5, 12), _pull("b", 38, 40)]
    assert rc.score(truth, rerun).recall == 1.0


def test_a_rerun_a_little_off_in_time_still_lines_up():
    det = _det([_pull("a", 10, 12)])
    truth = rc.truth_cards(det, _review(_kept(0, "a", 0)))
    assert rc.score(truth, [_pull("a", 12.5, 14)]).found  # within the 1 s slack
    assert rc.score(truth, [_pull("a", 13.5, 15)]).missed


# --- re-segmenting dumped frames (synthetic) --------------------------------------------


CARDS = {c.id: c for c in [
    Card(id="s-1", name="Vest", number="1", set_id="s", rarity="Uncommon"),
    Card(id="s-9", name="Vest", number="9", set_id="s", rarity="Ultra Rare"),
    Card(id="s-2", name="Pidgey", number="2", set_id="s", rarity="Common"),
    Card(id="s-3", name="Rattata", number="3", set_id="s", rarity="Common"),
    Card(id="s-4", name="Weedle", number="4", set_id="s", rarity="Common"),
]}


def _reveal(t0: float, card: str, score: float, runner: str, gap: float, n: int = 8):
    return [{"t": t0 + i / 4, "top": [[card, score], [runner, score - gap], ["s-4", 0.4]]}
            for i in range(n)]


def _frames(tmp_path) -> list[FrameResult]:
    rows = (_reveal(10, "s-2", 0.80, "s-3", 0.1)  # clear
            + _reveal(14, "s-1", 0.81, "s-9", 0.004)  # the U, tied with its UR printing
            + _reveal(18, "s-3", 0.70, "s-2", 0.06))  # weak: under min_peak 0.72
    path = tmp_path / "frames.json"
    path.write_text(json.dumps(rows))  # the format `detect run --dump-frames` writes
    return rc.load_frames(path)


def _truth() -> list[rc.TruthCard]:
    return [rc.TruthCard(i, c, 1, t, t, t + 2, detected=False)
            for i, (c, t) in enumerate([("s-2", 10), ("s-1", 14), ("s-3", 18)])]


def test_lowering_thresholds_and_voting_by_name_find_what_defaults_miss(tmp_path):
    frames = _frames(tmp_path)
    default = rc.score(_truth(), rc.resegment(frames, CARDS, SegmentParams(), 100))
    assert [t.card_id for t in default.missed] == ["s-1", "s-3"]
    low = rc.score(_truth(), rc.resegment(frames, CARDS, SegmentParams(min_peak=0.68), 100))
    assert [t.card_id for t in low.missed] == ["s-1"]
    named = rc.collapse_printings(frames, CARDS)
    assert named[8].top[0] == Match("s-1", 0.81) and named[8].top[1].card_id == "s-4"
    both = rc.resegment(named, CARDS, SegmentParams(min_peak=0.68), 100)
    assert rc.score(_truth(), both).missed == []


def test_held_out_choice_is_made_without_the_video_it_is_scored_on(tmp_path):
    frames = _frames(tmp_path)
    settings = [rc.DEFAULT_SETTING, rc.Setting(SegmentParams(min_peak=0.68)),
                rc.Setting(SegmentParams(min_peak=0.68), by_name=True)]
    clean = rc.sweep(frames, _truth(), CARDS, 100, settings)
    assert [clean[s].found for s in settings] == [1, 2, 3]
    # a second video where the low cut also picks up a stray card nobody kept
    noisy_rows = json.loads((tmp_path / "frames.json").read_text()) + _reveal(
        60, "s-4", 0.70, "s-2", 0.1)
    (tmp_path / "noisy.json").write_text(json.dumps(noisy_rows))
    noisy = rc.sweep(rc.load_frames(tmp_path / "noisy.json"), _truth(), CARDS, 100, settings)
    assert [noisy[s].extra for s in settings] == [0, 1, 1]

    picks = {c.slug: c for c in rc.choose_held_out({"clean": clean, "noisy": noisy})}
    # chosen on "noisy", the low cut adds an extra detection there: defaults are kept
    assert picks["clean"].setting == rc.DEFAULT_SETTING
    # chosen on "clean", voting by name with the low cut wins, and is scored on "noisy"
    assert picks["noisy"].setting == settings[2]
    assert (picks["noisy"].default.found, picks["noisy"].chosen.found) == (1, 3)
    assert picks["noisy"].chosen.extra == 1
    slack = {c.slug: c for c in rc.choose_held_out({"clean": clean, "noisy": noisy}, 1)}
    assert slack["clean"].setting == settings[2]


def test_the_grid_always_holds_the_defaults():
    assert rc.DEFAULT_SETTING in rc.grid({"min_peak": (0.70,)})
    assert len(rc.grid()) == 2 * 3 * 4 * 3 * 2


@pytest.mark.skipif("img-6065" not in SLUGS, reason="needs the img-6065 review")
def test_cli_sweeps_dumped_frames_held_out(tmp_path):
    """End to end through `review recall --frames-dir`, on frames synthesised from a
    frozen video's own detections (the real ones come from `detect run --dump-frames`)."""
    from typer.testing import CliRunner

    from pokepipe.review.cli import app

    for slug in ("img-6065", "img-6081"):
        det = STORE.detection(slug)
        rows = []
        for p in det.pulls:
            for i in range(p.frames):
                t = p.start + (p.end - p.start) * i / max(p.frames - 1, 1)
                rows.append({"t": t, "top": [[p.card_id, p.peak_score],
                                             ["decoy:x", p.peak_score - p.mean_margin]]})
        (tmp_path / slug).mkdir()
        (tmp_path / slug / "frames.json").write_text(json.dumps(sorted(rows,
                                                                       key=lambda r: r["t"])))
    out = CliRunner().invoke(app, ["recall", "--all", "--testset", "--no-misses",
                                   "--frames-dir", str(tmp_path)], env={"COLUMNS": "200"})
    assert out.exit_code == 0, out.output
    assert "held out" in out.output and "img-6065" in out.output
    assert "40 →" in out.output  # img-6065's 40 cards, found again from its frames
