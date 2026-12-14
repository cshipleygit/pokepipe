"""Chat polls: starting, voting from several platforms, closing, the API and !vote."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from pokepipe.live.bus import EventBus
from pokepipe.live.chat import ChatContext, ChatMessage, answer
from pokepipe.live.events import PollEvent
from pokepipe.live.polls import PollBox, PollError
from pokepipe.live.server import create_app


def box():
    events: list[PollEvent] = []
    return PollBox(events.append), events


def test_a_poll_needs_a_question_and_two_to_five_distinct_options():
    poll, _ = box()
    for q, opts in [("", ["a", "b"]), ("Next?", ["only"]), ("Next?", list("abcdef")),
                    ("Next?", ["ETB", "etb"])]:
        with pytest.raises(PollError):
            poll.start(q, opts)
    event = poll.start("  What   next? ", ["Booster bundle", "", "Elite Trainer Box"])
    assert event.question == "What next?" and [o.label for o in event.options] == [
        "Booster bundle", "Elite Trainer Box"]


def test_votes_by_number_or_name_one_per_viewer_per_platform():
    poll, events = box()
    poll.start("Next?", ["Booster bundle", "Elite Trainer Box", "Loose packs"])
    assert poll.vote("twitch", "ash", "2") and poll.vote("tiktok", "ash", "elite")
    assert poll.vote("twitch", "misty", "BOOSTER") and poll.vote("twitch", "misty", "3")
    assert not poll.vote("twitch", "x", "9") and not poll.vote("twitch", "x", "")
    assert [o.votes for o in events[-1].options] == [0, 2, 1] and events[-1].total == 3
    closed = poll.close()
    assert closed.phase == "closed" and closed.winner == "Elite Trainer Box"
    assert not poll.vote("twitch", "late", "1")
    with pytest.raises(PollError):
        poll.close()


def test_an_ambiguous_name_is_not_a_vote():
    poll, _ = box()
    poll.start("Next?", ["Booster bundle", "Booster box"])
    assert not poll.vote("twitch", "x", "booster") and poll.vote("twitch", "x", "booster bo")


def test_a_tie_and_an_empty_poll():
    poll, _ = box()
    poll.start("Next?", ["A pack", "B pack"])
    poll.vote("twitch", "a", "1")
    poll.vote("twitch", "b", "2")
    assert poll.close().winner == "tie"
    poll.start("Again?", ["Yes", "No"])
    assert poll.close().winner is None


def test_vote_is_quiet_in_chat_and_reaches_the_poll():
    poll, events = box()
    poll.start("Next?", ["Bundle", "ETB"])
    ctx = ChatContext(lambda: None, {}, frozenset(), poll=poll)
    assert answer(ctx, ChatMessage("tiktok", "dawn", "!vote 2")) is None
    assert answer(ctx, ChatMessage("tiktok", "may", "!vote 2")) is None  # no cooldown
    assert events[-1].options[1].votes == 2
    assert answer(ChatContext(lambda: None, {}, frozenset()),
                  ChatMessage("tiktok", "x", "!vote 1")) is None  # no poll: ignored


def test_poll_api_starts_and_closes_with_the_header(tmp_path):
    bus = EventBus()
    poll = PollBox(bus.publish)
    client = TestClient(create_app(bus, lambda c: tmp_path / "x", {}, poll=poll))
    h = {"X-Pokepipe": "1"}
    body = {"question": "Next?", "options": ["Bundle", "ETB"]}
    assert client.post("/api/poll", json=body).status_code == 403
    assert client.post("/api/poll", json={"question": "Next?", "options": ["x"]},
                       headers=h).status_code == 422
    assert client.post("/api/poll", json=body, headers=h).status_code == 201
    poll.vote("twitch", "ash", "2")
    r = client.post("/api/poll/close", headers=h)
    assert r.status_code == 200 and r.json()["winner"] == "ETB"
    assert client.post("/api/poll/close", headers=h).status_code == 409
    assert bus.snapshot().poll.phase == "closed"
    no_chat = TestClient(create_app(EventBus(), lambda c: tmp_path / "x", {}))
    assert no_chat.post("/api/poll", json=body, headers=h).status_code == 409
