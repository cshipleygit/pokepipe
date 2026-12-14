"""AI co-host: line cleaning, facts, budget, staleness, and the Claude call shape (fake
client; no network)."""

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from pokepipe.live.bus import EventBus, LiveSnapshot
from pokepipe.live.cohost import (
    ClaudeLineWriter,
    Cohost,
    CohostError,
    CohostFacts,
    clean_line,
)
from pokepipe.live.events import CohostEvent, PackEvent, ProgressEvent, RevealEvent
from pokepipe.live.server import create_app


def hit(rid=1, **kw):
    base = dict(id=rid, card_id="me6-125", name="Aarune", number="125", rarity="Ultra Rare",
                hit=True, image="", price_usd=18.4, new_card=True, pack=3, position=10,
                trusted=True, confidence=0.8, lead=0.1, time=440.0)
    return RevealEvent(**{**base, **kw})


def test_clean_line_keeps_one_short_spoken_line():
    assert clean_line('"What a pull, Aarune!"\nextra') == "What a pull, Aarune!"
    long = " ".join(["word"] * 30)
    assert len(clean_line(long).split()) == 16 and clean_line(long).endswith("!")
    assert clean_line("   ") == ""


def test_facts_state_only_what_is_known():
    f = CohostFacts(card="Aarune", rarity="Ultra Rare", number="125", price_usd=18.4,
                    new_card=True, pack=3, rare_slot=True, owned=100, total=141,
                    set_name="Delta Reign", hits_this_stream=2, recent_lines=["Big one!"])
    text = f.prompt()
    assert "Market price: $18.40" in text and "the rare slot" in text and "100/141" in text
    assert "Big one!" in text
    bare = CohostFacts(card="X", rarity=None, number="1").prompt()
    assert "price" not in bare.lower() and "progress" not in bare


def make(tmp_path, write=None, speak=None, max_usd=1.0, clock=None):
    published = []
    snap = LiveSnapshot()
    snap.progress = ProgressEvent(set_name="Delta Reign", owned=100, total=141, base_owned=90,
                                  base_total=130, new_this_stream=2)
    snap.packs[3] = PackEvent(phase="opened", index=3, cards=10, expected=10, time=0)
    snap.reveals[1] = hit()
    seen_facts = []

    def default_write(facts):
        seen_facts.append(facts)
        return f"{facts.card}! What a hit!", 0.01

    host = Cohost(write or default_write, speak, published.append, tmp_path, lambda: snap,
                  max_usd=max_usd, line_estimate=0.02, log=lambda _: None,
                  clock=clock or (lambda: 0.0))
    return host, published, seen_facts


def test_a_hit_becomes_a_spoken_line_with_its_facts(tmp_path):
    host, published, facts = make(tmp_path, speak=lambda text: (b"mp3", 0.03))
    line = host.say(hit())
    assert line.text == "Aarune! What a hit!" and line.usd == pytest.approx(0.04)
    assert facts[0].rare_slot and facts[0].owned == 100 and facts[0].hits_this_stream == 1
    assert (tmp_path / "cohost" / "001-me6-125.mp3").read_bytes() == b"mp3"
    assert published == [CohostEvent(reveal_id=1, card="Aarune", text="Aarune! What a hit!",
                                     audio="/cohost/001-me6-125.mp3")]
    assert '"spent_usd": 0.04' in (tmp_path / "cohost.json").read_text()


def test_only_new_trusted_hits_are_queued(tmp_path):
    host, _, _ = make(tmp_path)
    for e in [hit(1), hit(1), hit(2, hit=False), hit(3, trusted=False), hit(4, repeat=True),
              hit(5, rejected=True), hit(6)]:
        host.on_event(e)
    queued = []
    while not host._queue.empty():
        queued.append(host._queue.get()[1].id)
    assert queued == [1, 6]


def test_the_budget_stops_the_cohost_before_it_overspends(tmp_path):
    host, published, _ = make(tmp_path, max_usd=0.025)
    assert host.say(hit(1)).text  # 0.00 spent + 0.02 estimate fits under 0.025
    assert host.say(hit(2)) is None  # 0.01 spent + 0.02 estimate would pass it
    assert host.state.stopped.startswith("stopped at $0.01")
    assert len(published) == 1


def test_stale_hits_are_skipped_and_failures_logged(tmp_path):
    now = [0.0]
    host, published, _ = make(tmp_path, clock=lambda: now[0])
    host.on_event(hit(1))
    now[0] = 45.0  # the worker got to it too late
    host.start()
    log = host.stop()
    assert log.lines == [] and published == []

    def broken(facts):
        raise CohostError("the model declined this line (refusal)")

    host2, published2, _ = make(tmp_path / "b", write=broken)
    line = host2.say(hit(1))
    assert "refusal" in line.error and published2 == []


def test_worker_speaks_queued_hits_in_order(tmp_path):
    host, published, _ = make(tmp_path)
    host.start()
    host.on_event(hit(1))
    host.on_event(hit(2, name="Groudon"))
    host.stop()
    assert [e.card for e in published] == ["Aarune", "Groudon"]
    assert all(e.audio is None for e in published)  # no speaker: subtitles only


class FakeClaude:
    def __init__(self, stop_reason="end_turn", text="Aarune! Huge!"):
        self.calls = []
        self.response = NS(stop_reason=stop_reason, usage=NS(input_tokens=1000, output_tokens=200),
                           content=[NS(type="thinking", thinking=""), NS(type="text", text=text)])
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        return self.response


def test_claude_writer_call_shape_and_cost():
    client = FakeClaude()
    line, cost = ClaudeLineWriter(client, style="Hype but kind.")(
        CohostFacts(card="Aarune", rarity="Ultra Rare", number="125"))
    assert line == "Aarune! Huge!" and cost == pytest.approx((1000 * 4 + 200 * 20) / 1e6)
    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5" and call["fallbacks"] == "default"
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["output_config"] == {"effort": "low"}
    assert "thinking" not in call and "temperature" not in call
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "Hype but kind." in call["system"][0]["text"]
    with pytest.raises(CohostError, match="refusal"):
        ClaudeLineWriter(FakeClaude(stop_reason="refusal"))(
            CohostFacts(card="X", rarity=None, number="1"))


def test_cohost_audio_route_serves_only_its_own_files(tmp_path):
    (tmp_path / "001-me6-125.mp3").write_bytes(b"mp3")
    (tmp_path / "secret.txt").write_text("x")
    client = TestClient(create_app(EventBus(), lambda c: tmp_path / "x.png", {},
                                   cohost_dir=tmp_path))
    assert client.get("/cohost/001-me6-125.mp3").content == b"mp3"
    assert client.get("/cohost/secret.txt").status_code == 404
    assert client.get("/cohost/..%2Fsecret.txt").status_code == 404
