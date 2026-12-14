"""'Call the rare slot': scoring, round phases, voids, and the chat commands."""

from __future__ import annotations

from pokepipe.live.bus import EventBus
from pokepipe.live.chat import ChatContext, ChatMessage, answer
from pokepipe.live.events import GameEvent, PackEvent, RevealEvent
from pokepipe.live.games import RareSlotGame, points


def reveal(position, rarity="Common", pack=1, trusted=True, final=False, name="Card",
           repeat=False, rejected=False, rid=None):
    return RevealEvent(id=rid if rid is not None else position, card_id=f"s-{position}",
                       name=name, number=str(position), rarity=rarity, hit=False, image="",
                       new_card=False, pack=pack, position=position, trusted=trusted,
                       confidence=0.9, lead=0.2, final=final, repeat=repeat,
                       rejected=rejected, time=float(position))


def opened(index=1, expected=10):
    return PackEvent(phase="opened", index=index, cards=3, expected=expected, time=0)


def closed(index=1, cards=10):
    return PackEvent(phase="closed", index=index, cards=cards, expected=10, time=0)


def setup():
    events: list[GameEvent] = []
    game = RareSlotGame(events.append)
    game.start()
    return game, events


def test_points_reward_rarer_calls():
    assert points("Ultra Rare", "Ultra Rare") == 3
    assert points("Special Illustration Rare", "Special Illustration Rare") == 5
    assert points("Hyper Rare", "Ultra Rare") == 0
    assert points(None, "Double Rare") == 1 and points(None, "Rare") == 0


def test_a_round_opens_locks_at_slot_nine_and_settles_on_the_rare_slot():
    game, events = setup()
    assert events[-1].phase == "open" and events[-1].pack is None
    assert game.guess("twitch", "ash", "ur") and game.guess("tiktok", "misty", "SIR")
    assert game.guess("tiktok", "brock", "hit") and not game.guess("tiktok", "x", "banana")
    assert game.guess("twitch", "ash", "dr")  # changes their mind
    game.on_event(opened())
    for pos in range(1, 9):
        game.on_event(reveal(pos))
    assert events[-1].pack == 1 and events[-1].tally == {
        "Double Rare": 1, "Special Illustration Rare": 1, "Any hit": 1}
    game.on_event(reveal(9, "Uncommon"))
    assert events[-1].phase == "locked"
    assert not game.guess("twitch", "late", "ur")  # too late
    game.on_event(reveal(10, "Double Rare", trusted=False))  # not named yet: wait
    assert events[-1].phase == "locked"
    game.on_event(reveal(10, "Double Rare", name="Raichu ex"))
    settled = next(e for e in events if e.phase == "settled")
    assert (settled.answer, settled.card) == ("Double Rare", "Raichu ex")
    assert settled.winners == [{"user": "ash", "points": 2}, {"user": "brock", "points": 1}]
    assert events[-1].phase == "open" and events[-1].round == 2 and events[-1].guesses == 0
    assert game.score("twitch", "ash") == 2 and game.leaderboard() == [("ash", 2), ("brock", 1)]


def test_short_packs_and_unreadable_rare_slots_void_the_round():
    game, events = setup()
    game.guess("twitch", "ash", "ur")
    game.on_event(opened())
    game.on_event(closed(cards=8))
    assert [e.phase for e in events[-2:]] == ["void", "open"]
    assert "ended before" in events[-2].note and game.score("twitch", "ash") == 0

    game.on_event(opened(index=2))
    game.on_event(reveal(10, "Ultra Rare", pack=2, trusted=False, final=True))
    assert events[-2].phase == "void" and "couldn't name" in events[-2].note


def test_other_packs_reshows_and_rejected_cards_are_ignored():
    game, events = setup()
    game.on_event(opened(index=1))
    game.on_event(reveal(9, pack=2))  # another pack
    game.on_event(reveal(9, repeat=True))
    game.on_event(reveal(9, rejected=True))
    assert events[-1].phase == "open"
    game.on_event(opened(index=2))  # the round already belongs to pack 1
    assert events[-1].pack == 1


def test_bus_listener_drives_the_game():
    bus = EventBus()
    game = RareSlotGame(bus.publish)
    bus.listen(game.on_event)
    game.start()
    game.guess("console", "you", "ir")
    bus.publish(opened())
    bus.publish(reveal(9))
    bus.publish(reveal(10, "Illustration Rare"))
    snap = bus.snapshot()
    assert snap.games[-1].phase == "settled" and snap.games[-1].winners[0]["points"] == 3
    assert snap.game.phase == "open" and snap.game.round == 2


def test_guess_is_quiet_and_score_answers():
    game, _ = setup()
    t = iter(range(0, 1000, 20))
    ctx = ChatContext(lambda: None, {}, frozenset(), game=game, clock=lambda: next(t))
    msg = lambda text, user="ash": ChatMessage("twitch", user, text)  # noqa: E731
    assert answer(ctx, msg("!guess sir")) is None
    assert answer(ctx, msg("!guess sir", "misty")) is None  # no cooldown between viewers
    assert game._round.guesses == {("twitch", "ash"): "Special Illustration Rare",
                                   ("twitch", "misty"): "Special Illustration Rare"}
    assert answer(ctx, msg("!guess pikachu"))[1].startswith("Call the rare slot: !guess")
    assert answer(ctx, msg("!score")) == ("score", "Rare-slot calls: you 0 pts. Top: nobody yet")
    assert "!guess" in answer(ctx, msg("!commands"))[1]
    no_game = ChatContext(lambda: None, {}, frozenset())
    assert answer(no_game, msg("!guess sir"))[1] == "No game running."


def test_a_fix_reopening_a_settled_pack_does_not_score_it_twice():
    game, events = setup()
    game.guess("twitch", "ash", "ur")
    game.on_event(opened(index=1))
    game.on_event(reveal(9))
    game.on_event(reveal(10, "Ultra Rare"))
    assert game.score("twitch", "ash") == 3
    game.guess("twitch", "ash", "ur")  # their guess for the next pack
    game.on_event(opened(index=1))  # a dock fix re-sent pack 1
    game.on_event(reveal(10, "Ultra Rare"))
    assert game.score("twitch", "ash") == 3 and events[-1].pack is None
    game.on_event(opened(index=2))  # the next real pack takes the round
    assert events[-1].pack == 2
