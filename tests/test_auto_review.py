import json

import pytest

from pokepipe.cards.cache import SetCache
from pokepipe.cards.models import Card, CardSet
from pokepipe.detection.models import Alternative, DetectionParams, Pack, Pull, PullsFile
from pokepipe.recover.models import RecoveredFile, Suggestion
from pokepipe.review import auto, calibrate
from pokepipe.review.auto import AutoPolicy, auto_review
from pokepipe.review.models import NewPull, PullUpdate, Status
from pokepipe.review.replay import replay
from pokepipe.review.store import ReviewStore

SLUG = "vid"
RARITY = {**{n: "Common" for n in range(1, 7)}, **{n: "Uncommon" for n in range(7, 11)},
          11: "Rare", 12: "Rare", 13: "Double Rare", 14: "Illustration Rare",
          15: "Ultra Rare"}
# a normal modern pack in reveal order: 4 C, 3 U, two reverse slots, the rare slot
PACK = [1, 2, 3, 4, 7, 8, 9, 5, 10, 13]
REVERSE_SLOTS = {7, 8}  # 0-based positions of the reverse-holo slots


def pull(n: int, pack: int, t: float, slot: int, conf: float = 0.9,
         runner_up: float = 0.6) -> Pull:
    cid = f"s-{n}"
    return Pull(
        card_id=cid, name=f"Mon{n}", number=str(n), rarity=RARITY[n], start=t, end=t + 1,
        peak_time=t, peak_score=0.85, mean_margin=0.1, frames=8, confidence=conf,
        box=(0, 0, 1, 1), pack=pack, slot=slot + 1,
        reverse_guess=slot in REVERSE_SLOTS and RARITY[n] in ("Common", "Uncommon", "Rare"),
        alternatives=[Alternative(card_id=cid, score=0.85),
                      Alternative(card_id="s-6" if n != 6 else "s-5", score=runner_up)],
    )


def make_pack(pack: int, t0: float, cards=PACK, skip=(), tweak=None) -> list[Pull]:
    tweak = tweak or {}
    return [pull(n, pack, t0 + 2 * i, i, **tweak.get(i, {}))
            for i, n in enumerate(cards) if i not in skip]


def make_env(tmp_path, names=None):
    """(store, write(packs, layouts, suggestions), video dir) for a test set of 15 cards.
    `names` renames cards ({15: "Mon13"}: two printings of one card)."""
    sets_root, videos_root = tmp_path / "sets", tmp_path / "videos"
    names = names or {}
    cards = [Card(id=f"s-{n}", name=names.get(n, f"Mon{n}"), number=str(n), set_id="s",
                  rarity=r)
             for n, r in RARITY.items()]
    SetCache(sets_root, "s").save(CardSet(id="s", name="Test"), cards)
    store = ReviewStore(videos_root, sets_root)

    def write(packs: list[list[Pull]], layouts=None, suggestions=()):
        pulls = [p for pk in packs for p in pk]
        det = PullsFile(
            video="x.mp4", set_id="s", model_tag="m", duration=600, pack_layout="modern",
            params=DetectionParams(fps=4, frame_min_score=0.68, frame_min_margin=0.03,
                                   max_gap=1, min_frames=3, min_peak=0.72),
            packs=[Pack(index=i + 1, start=pk[0].start, end=pk[-1].end, clip_start=0,
                        clip_end=1, cards=len(pk), expected_cards=10,
                        layout=(layouts or {}).get(i + 1, "full" if len(pk) == 10 else
                                                   "partial"))
                   for i, pk in enumerate(packs)],
            pulls=pulls,
        )
        vdir = videos_root / SLUG
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "pulls.json").write_text(det.model_dump_json(), encoding="utf-8")
        if suggestions:
            rec = RecoveredFile(video_slug=SLUG, model="m", suggestions=list(suggestions))
            (vdir / "recovered.json").write_text(rec.model_dump_json(), encoding="utf-8")
        return det

    return store, write, videos_root / SLUG


@pytest.fixture
def env(tmp_path):
    return make_env(tmp_path)


def decide(store, mode="exceptions", policy=AutoPolicy()):
    det = store.detection(SLUG)
    state = store.initial_state(SLUG)
    return auto_review(det, state, store.cards("s"), policy, mode)


# --- deciding ---------------------------------------------------------------------------


def test_clean_packs_are_confirmed_with_reverse_holos_kept(env):
    store, write, _ = env
    write([make_pack(1, 10), make_pack(2, 100)])
    res = decide(store)
    assert res.clean and res.confirmed == 20
    assert all(p.status == Status.CONFIRMED and p.decided_by == "auto" for p in res.state.pulls)
    assert sum(p.reverse_holo for p in res.state.pulls) == 4


def test_a_low_confidence_card_waits_alone_in_a_complete_pack(env):
    store, write, _ = env
    write([make_pack(1, 10, tweak={3: {"conf": 0.4}}), make_pack(2, 100)])
    res = decide(store)
    pack1 = [p for p in res.state.pulls if p.pack == 1]
    assert [p.status for p in pack1].count(Status.PENDING) == 1
    assert pack1[3].status == Status.PENDING and "confidence 0.40" in pack1[3].auto_note
    assert "1 other card(s)" in pack1[0].auto_note
    # the rest keep their layout reverse holos (slots 8 and 9)
    assert [p.reverse_holo for p in pack1] == [i in REVERSE_SLOTS for i in range(10)]
    assert res.confirmed == 19 and len(res.exceptions) == 1


def _rivals(alts):
    """Pack 1's slot-6 Uncommon (s-8) with these runner-ups: [(card number, score)]."""
    def tweak(pulls):
        pulls[5].alternatives = [Alternative(card_id="s-8", score=0.85),
                                 *[Alternative(card_id=f"s-{n}", score=s) for n, s in alts]]
        return pulls
    return tweak(make_pack(1, 10))


def test_a_lookalike_that_cant_be_in_the_slot_is_no_rival(env):
    """Trainer Uncommon vs its full-art: CLIP can barely tell them apart, but slot 6
    only holds Uncommons, so the IR is ruled out and the next real rival is far."""
    store, write, _ = env
    write([_rivals([(14, 0.845), (7, 0.70)])])
    res = decide(store)
    p = res.state.pulls[5]
    assert p.status == Status.CONFIRMED and res.clean
    assert "beats every card that could be in slot 6 by 0.15" in p.auto_note


def test_a_rival_that_fits_the_slot_still_needs_a_person(env):
    store, write, _ = env
    write([_rivals([(14, 0.845), (7, 0.80)])])  # another Uncommon only 0.05 behind
    res = decide(store)
    assert res.state.pulls[5].status == Status.PENDING and res.confirmed == 9
    assert res.state.pulls[5].auto_note.startswith("Mon8: only 0.005 ahead of s-14")


def test_a_weak_card_far_ahead_of_everything_is_not_a_lookalike_question(env):
    """Low confidence with a big lead means weak evidence (a re-show, a binder card),
    not two printings: the slot settles nothing, so a person still decides."""
    store, write, _ = env
    write([make_pack(1, 10, tweak={5: {"conf": 0.3, "runner_up": 0.6}})])
    assert decide(store).state.pulls[5].status == Status.PENDING


def test_slot_lead_can_be_turned_off(env):
    store, write, _ = env
    write([_rivals([(14, 0.845), (7, 0.70)])])
    assert decide(store, policy=AutoPolicy(slot_lead=0)).state.pulls[5].status == Status.PENDING


def test_when_no_listed_rival_fits_the_weakest_one_bounds_the_lead(env):
    """Only rare-slot cards were listed; any card that fits slot 6 scored below all of
    them, so the lead is at least the gap to the weakest (0.85 - 0.74 = 0.11)."""
    store, write, _ = env
    write([_rivals([(14, 0.845), (13, 0.80), (12, 0.74)])])
    assert decide(store).state.pulls[5].status == Status.CONFIRMED
    write([_rivals([(14, 0.845), (13, 0.80), (12, 0.78)])])  # bound only 0.07
    assert decide(store).state.pulls[5].status == Status.PENDING


def test_per_pack_policy_holds_the_whole_pack_for_one_doubtful_card(env):
    store, write, _ = env
    write([make_pack(1, 10, tweak={3: {"conf": 0.4}}), make_pack(2, 100)])
    res = decide(store, policy=AutoPolicy(per_card=False))
    pack1 = [p for p in res.state.pulls if p.pack == 1]
    assert all(p.status == Status.PENDING for p in pack1)
    assert "confidence 0.40" in pack1[0].auto_note
    assert res.confirmed == 10 and len(res.exceptions) == 1


def test_a_doubtful_card_in_an_incomplete_pack_still_holds_the_pack(env):
    """A missing card shifts the slots after it, so nothing in that pack is settled."""
    store, write, _ = env
    write([make_pack(1, 10, skip={8}, tweak={2: {"conf": 0.4}})])
    res = decide(store)
    assert all(p.status == Status.PENDING for p in res.state.pulls)
    note = res.state.pulls[0].auto_note
    assert "9 cards, expected 10" in note and "confidence 0.40" in note


def test_near_identical_runner_up_is_escalated(env):
    store, write, _ = env
    write([make_pack(1, 10, tweak={9: {"runner_up": 0.845}})])
    res = decide(store)
    assert not res.clean and "near-identical" in res.exceptions[0]


def test_short_pack_completed_by_a_high_confidence_suggestion(env):
    store, write, _ = env
    # slot 9 (a reverse-holo Uncommon) was missed; the agent found it
    write([make_pack(1, 10, skip={8})], suggestions=[Suggestion(
        pack=1, card_id="s-10", time=26.0, reverse_holo=True, confidence="high",
        evidence="rescan")])
    res = decide(store)
    assert res.clean and res.confirmed == 10
    added = next(p for p in res.state.pulls if p.detected_index is None)
    assert added.status == Status.CONFIRMED and added.reverse_holo
    # re-inferred over the full pack: slot 8 (Common s-5) is a reverse holo too
    assert next(p for p in res.state.pulls if p.card_id == "s-5").reverse_holo


def test_two_agent_cards_shown_together_are_escalated(env):
    """Delta Reign pack 10: Tornadus and Nidoran held up together; the agent got their
    order wrong. Two suggestions from one stretch: order unknown, ask a person."""
    store, write, _ = env
    write([make_pack(1, 10, skip={7, 8})], suggestions=[
        Suggestion(pack=1, card_id="s-5", time=24.6, reverse_holo=True, confidence="high",
                   evidence="rescan"),
        Suggestion(pack=1, card_id="s-10", time=25.4, reverse_holo=True, confidence="high",
                   evidence="rescan")])
    res = decide(store)
    assert any("order is a guess" in e for e in res.exceptions)


def test_per_pack_policy_holds_a_pack_with_a_medium_suggestion(env):
    store, write, _ = env
    write([make_pack(1, 10, skip={8})], suggestions=[Suggestion(
        pack=1, card_id="s-10", time=26.0, confidence="medium", evidence="maybe")])
    res = decide(store, policy=AutoPolicy(per_card=False))
    assert {"medium" in e for e in res.exceptions} == {True, False}
    assert all(p.status == Status.PENDING for p in res.state.pulls)


def test_medium_suggestion_confirms_the_cards_that_dont_depend_on_it(env):
    """Slot 9's Uncommon was missed and the agent is only fairly sure it found it. If
    it's wrong, the missing card could be any of slots 5-9, so the third Uncommon
    (s-9) could be the slot-8 reverse holo: it waits with the agent's card. Every
    other card's reverse holo is the same either way, so it's confirmed."""
    store, write, _ = env
    write([make_pack(1, 10, skip={8})], suggestions=[Suggestion(
        pack=1, card_id="s-10", time=26.0, confidence="medium", evidence="maybe")])
    res = decide(store)
    pending = {p.card_id for p in res.state.pulls if p.status == Status.PENDING}
    assert pending == {"s-9", "s-10"} and res.confirmed == 8
    assert "slot depends" in next(p for p in res.state.pulls if p.card_id == "s-9").auto_note
    by_card = {p.card_id: p for p in res.state.pulls}
    assert by_card["s-5"].reverse_holo and not by_card["s-13"].reverse_holo
    assert by_card["s-10"].reverse_holo  # prefilled from the full-pack fit


def test_a_wrong_medium_suggestion_cannot_flip_a_confirmed_reverse_holo(env):
    """Truth: the slot-8 Common (s-5) was missed, so the two Rares are the slot-9
    reverse holo and the rare-slot holo. The agent instead suggests a Double Rare
    after them. Trusting it would push the second Rare into slot 9 as a reverse
    holo; that card has to wait, and nothing confirmed is wrong."""
    store, write, _ = env
    cards = [1, 2, 3, 4, 7, 8, 9, 5, 11, 12]
    write([make_pack(1, 10, cards=cards, skip={7})], suggestions=[Suggestion(
        pack=1, card_id="s-13", time=29.0, confidence="medium", evidence="maybe")])
    res = decide(store)
    by_card = {p.card_id: p for p in res.state.pulls}
    assert by_card["s-12"].status == Status.PENDING  # reverse holo or not depends on it
    assert by_card["s-11"].status == Status.CONFIRMED and by_card["s-11"].reverse_holo
    # the person rejects the agent's card and adds the real one: no silent errors
    human_review(store, edits=[
        lambda: store.update(SLUG, 9, PullUpdate(status=Status.REJECTED)),
        lambda: store.add(SLUG, NewPull(card_id="s-5", pack=1, time=24.0, reverse_holo=True)),
    ])
    assert replay(store, SLUG, AutoPolicy()).silent_errors == []


def test_medium_suggestions_that_dont_complete_the_pack_hold_it(env):
    store, write, _ = env
    write([make_pack(1, 10, skip={7, 8})], suggestions=[Suggestion(
        pack=1, card_id="s-10", time=26.0, confidence="medium", evidence="maybe")])
    res = decide(store)
    assert all(p.status == Status.PENDING for p in res.state.pulls)
    assert any("8 cards, expected 10" in e for e in res.exceptions)  # 9 with the agent's


def test_no_layout_means_reverse_holos_unknown(env):
    store, write, _ = env
    write([make_pack(1, 10)], layouts={1: None})
    assert "reverse holos are unknown" in decide(store).exceptions[0]
    assert decide(store, policy=AutoPolicy(require_layout=False)).clean


def test_off_mode_decides_everything(env):
    store, write, _ = env
    write([make_pack(1, 10, skip={8}, tweak={0: {"conf": 0.3}})], suggestions=[Suggestion(
        pack=1, card_id="s-10", time=26.0, confidence="medium", evidence="maybe")])
    res = decide(store, mode="off")
    assert not any(p.status == Status.PENDING for p in res.state.pulls)
    # the agent's card completes the pack, so it's kept and the slots are re-inferred
    agent = next(p for p in res.state.pulls if p.detected_index is None)
    assert agent.status == Status.CONFIRMED and agent.reverse_holo
    assert "UNCHECKED, agent suggestion kept" in agent.auto_note
    assert not next(p for p in res.state.pulls if p.card_id == "s-9").reverse_holo
    # what the evidence settled is confirmed; whatever was left is marked UNCHECKED
    unchecked = {p.card_id for p in res.state.pulls if "UNCHECKED" in p.auto_note}
    assert unchecked == {"s-1", "s-9", "s-10"}


def test_off_mode_rejects_a_card_shown_on_its_own(env):
    store, write, _ = env
    write([make_pack(1, 10), make_pack(2, 200, cards=[13], tweak={0: {"conf": 0.3}})])
    lone = decide(store, mode="off").state.pulls[-1]
    assert lone.status == Status.REJECTED and "shown on their own" in lone.auto_note


def test_off_mode_drops_agent_cards_that_would_make_the_pack_too_long(env):
    store, write, _ = env
    write([make_pack(1, 10)], suggestions=[Suggestion(
        pack=1, card_id="s-11", time=27.0, confidence="medium", evidence="maybe")])
    res = decide(store, mode="off")
    agent = next(p for p in res.state.pulls if p.detected_index is None)
    assert agent.status == Status.REJECTED and "too long" in agent.auto_note
    assert sum(p.status == Status.CONFIRMED for p in res.state.pulls) == 10


def _printings(pulls, alts):
    """Give pulls (by position) these alternatives: {position: [(card number, score)]}."""
    for i, pairs in alts.items():
        pulls[i].alternatives = [Alternative(card_id=f"s-{n}", score=s) for n, s in pairs]
    return pulls


def test_off_mode_drops_the_weaker_of_two_printings_shown_together(tmp_path):
    """img-6084 pack 4: Wishiwashi ex's Ultra Rare in slot 9 was its Double Rare (slot
    10) shown again. Each looks like the other re-shown; only the weaker goes."""
    store, write, _ = make_env(tmp_path, names={15: "Mon13"})
    cards = [1, 2, 3, 4, 7, 8, 9, 5, 15, 13]
    pulls = make_pack(1, 10, cards=cards, tweak={8: {"conf": 0.4}, 9: {"conf": 0.5}})
    write([_printings(pulls, {8: [(15, 0.85), (13, 0.83)], 9: [(13, 0.85), (15, 0.82)]})])
    by_card = {p.card_id: p for p in decide(store, mode="off").state.pulls}
    assert by_card["s-15"].status == Status.REJECTED
    assert "re-show of Mon13 #13" in by_card["s-15"].auto_note
    assert by_card["s-13"].status == Status.CONFIRMED


def test_off_mode_reads_a_tied_ultra_rare_in_slot_9_as_its_base_printing(tmp_path):
    """box-live pack 2: Custom Vest read as its full-art UR in slot 9; it was the
    Uncommon, a reverse holo. Slot 9 has only ever held base rarities and IRs."""
    store, write, _ = make_env(tmp_path, names={15: "Mon10"})
    pulls = make_pack(1, 10, cards=[1, 2, 3, 4, 7, 8, 9, 5, 15, 13], tweak={8: {"conf": 0.45}})
    write([_printings(pulls, {8: [(15, 0.85), (10, 0.83)]})])
    vest = decide(store, mode="off").state.pulls[8]
    assert vest.card_id == "s-10" and vest.reverse_holo and vest.status == Status.CONFIRMED
    assert "slot 9 has only held base rarities" in vest.auto_note


def test_off_mode_keeps_a_tied_illustration_rare_in_slot_9(tmp_path):
    store, write, _ = make_env(tmp_path, names={14: "Mon10"})
    pulls = make_pack(1, 10, cards=[1, 2, 3, 4, 7, 8, 9, 5, 14, 13], tweak={8: {"conf": 0.45}})
    write([_printings(pulls, {8: [(14, 0.85), (10, 0.83)]})])
    assert decide(store, mode="off").state.pulls[8].card_id == "s-14"


def test_off_mode_rejects_a_hit_reshown_in_a_later_pack(env):
    """box-live pack 20: pack 10's Raikou ex shown again among pack 20's cards, so the
    pack no longer fits the layout."""
    store, write, _ = env
    reshown = [1, 2, 3, 4, 13, 7, 8, 9, 5, 12]  # the Double Rare can't be slot 5
    write([make_pack(1, 10), make_pack(2, 100, cards=reshown)], layouts={2: None})
    res = decide(store, mode="off")
    again = next(p for p in res.state.pulls if p.pack == 2 and p.card_id == "s-13")
    assert again.status == Status.REJECTED and "earlier pack" in again.auto_note
    assert sum(p.status == Status.CONFIRMED for p in res.state.pulls if p.pack == 2) == 9


# --- the pipeline step -------------------------------------------------------------------


def test_run_completes_a_clean_review(env):
    store, write, vdir = env
    write([make_pack(1, 10)])
    res = auto.run(store, SLUG, "exceptions", AutoPolicy())
    state = store.load(SLUG)
    assert res.clean and state.completed and state.auto.completed_by_auto
    assert len(state.kept()) == 10


def test_run_leaves_exceptions_pending_and_never_overwrites_a_review(env):
    store, write, vdir = env
    write([make_pack(1, 10), make_pack(2, 100, tweak={0: {"conf": 0.2}})])
    auto.run(store, SLUG, "exceptions", AutoPolicy())
    state = store.load(SLUG)
    assert not state.completed and state.auto.exceptions
    store.confirm_pack(SLUG, 2)  # a person finishes pack 2
    before = (vdir / "review.json").read_text()
    assert auto.run(store, SLUG, "exceptions", AutoPolicy()) is None
    assert (vdir / "review.json").read_text() == before
    # only pack 2's doubtful card waited for the person; the other nine were auto
    pack2 = [p.decided_by for p in store.load(SLUG).pulls if p.pack == 2]
    assert pack2 == [None] + ["auto"] * 9


def test_shadow_mode_records_predictions_but_leaves_the_review_alone(env):
    store, write, vdir = env
    write([make_pack(1, 10)])
    auto.run(store, SLUG, "shadow", AutoPolicy())
    assert not (vdir / "review.json").exists()
    shadow = json.loads((vdir / auto.SHADOW_FILE).read_text())
    assert shadow["auto"]["mode"] == "shadow" and shadow["auto"]["confirmed"] == 10
    assert auto.run(store, SLUG, "always", AutoPolicy()) is None


def test_a_human_edit_takes_over_an_auto_decision(env):
    store, write, _ = env
    write([make_pack(1, 10)])
    auto.run(store, SLUG, "exceptions", AutoPolicy())
    store.update(SLUG, 0, PullUpdate(reverse_holo=True))
    p = store.load(SLUG).pulls[0]
    assert p.decided_by is None and not store.load(SLUG).completed


# --- replay -------------------------------------------------------------------------------


def human_review(store, edits=()):
    for pack in sorted({p.pack for p in store.load(SLUG).pulls}):
        store.confirm_pack(SLUG, pack)
    for fn in edits:
        fn()
    store.complete(SLUG)


def test_replay_agrees_with_a_matching_human_review(env):
    store, write, _ = env
    write([make_pack(1, 10), make_pack(2, 100, tweak={4: {"conf": 0.3}})])
    human_review(store)
    r = replay(store, SLUG, AutoPolicy())
    assert r.silent_errors == [] and r.auto_confirmed == 19 and r.escalated == 1
    assert r.escalated_but_right == 1 and r.clean_packs == 1
    old = replay(store, SLUG, AutoPolicy(per_card=False))
    assert old.auto_confirmed == 10 and old.escalated == 10 and old.escalated_but_right == 10


def test_replay_catches_silent_errors(env):
    store, write, _ = env
    write([make_pack(1, 10)])
    human_review(store, edits=[
        lambda: store.update(SLUG, 2, PullUpdate(status=Status.REJECTED)),
        lambda: store.update(SLUG, 3, PullUpdate(card_id="s-6")),
        lambda: store.add(SLUG, NewPull(card_id="s-12", pack=1, time=30)),
    ])
    errs = replay(store, SLUG, AutoPolicy()).silent_errors
    assert len(errs) == 3
    assert any("rejected" in e for e in errs) and any("person chose Mon6" in e for e in errs)
    assert any("person added it" in e for e in errs)


def test_replay_judges_a_partly_confirmed_pack_card_by_card(env):
    """The person saw pack 1 (one card was pending): replacing that card is the review
    working, but flipping a confirmed card's reverse holo is still a silent error."""
    store, write, _ = env
    write([make_pack(1, 10, tweak={3: {"conf": 0.4}})])
    human_review(store, edits=[
        lambda: store.update(SLUG, 3, PullUpdate(status=Status.REJECTED)),
        lambda: store.add(SLUG, NewPull(card_id="s-6", pack=1, time=16.5)),
    ])
    assert replay(store, SLUG, AutoPolicy()).silent_errors == []
    store.update(SLUG, 8, PullUpdate(reverse_holo=False))
    store.complete(SLUG)
    errs = replay(store, SLUG, AutoPolicy()).silent_errors
    assert len(errs) == 1 and "reverse holo" in errs[0]


def test_replay_refuses_unfinished_or_auto_decided_reviews(env):
    store, write, _ = env
    write([make_pack(1, 10)])
    with pytest.raises(ValueError, match="isn't finished"):
        replay(store, SLUG, AutoPolicy())
    auto.run(store, SLUG, "exceptions", AutoPolicy())
    with pytest.raises(ValueError, match="auto decisions"):
        replay(store, SLUG, AutoPolicy())


# --- calibration --------------------------------------------------------------------------


def test_fit_learns_a_threshold_that_lets_no_known_error_through(env):
    store, write, _ = env
    weak = {i: {"conf": 0.3, "runner_up": 0.84} for i in (0, 4, 9)}
    write([make_pack(1, 10, tweak=weak), make_pack(2, 100), make_pack(3, 200)])
    det = store.detection(SLUG)
    for d in det.pulls:  # the weak ones also have weak scores
        if d.confidence < 0.5:
            d.peak_score, d.mean_margin, d.frames = 0.73, 0.01, 3
    (store.video_dir(SLUG) / "pulls.json").write_text(det.model_dump_json())
    human_review(store, edits=[
        lambda: store.update(SLUG, 0, PullUpdate(status=Status.REJECTED)),
        lambda: store.update(SLUG, 4, PullUpdate(card_id="s-6")),
        lambda: store.update(SLUG, 9, PullUpdate(status=Status.REJECTED)),
    ])
    data = calibrate.examples(store.detection(SLUG), store.load(SLUG))
    assert len(data) == 30 and sum(not e.right for e in data) == 3
    cal = calibrate.fit(data)
    wrong = [p for i, p in enumerate(det.pulls) if i in (0, 4, 9)]
    right = [p for i, p in enumerate(det.pulls) if i not in (0, 4, 9)]
    assert all(cal.probability(p) < cal.threshold for p in wrong)
    assert all(cal.probability(p) >= cal.threshold for p in right)
    path = store.videos_root / "cal.json"
    cal.save(path)
    assert calibrate.Calibration.load(path).threshold == cal.threshold
    # the auto-reviewer uses it in place of the raw confidence
    res = decide(store, policy=AutoPolicy(min_confidence=0.0, min_lead=0.0, calibration=cal))
    assert {p.pack for p in res.state.pulls if p.status == Status.PENDING} == {1}
    table = calibrate.threshold_table(data, [0.25, 0.5])
    assert table == [(0.25, 3, 0), (0.5, 0, 0)]


def test_fit_needs_some_mistakes_to_learn_from(env):
    store, write, _ = env
    write([make_pack(1, 10)])
    human_review(store)
    with pytest.raises(ValueError, match="need"):
        calibrate.fit(calibrate.examples(store.detection(SLUG), store.load(SLUG)))
