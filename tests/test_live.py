"""Stage 9 (live): incremental segmenter, tracker rules, bus, engine, server, chat, source.

No GPU, no ffmpeg, no network: matches are synthetic `FrameResult`s, as in
test_detection.py.
"""

from __future__ import annotations

import asyncio
import io
import json
import random
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient

from pokepipe.cards.cache import SetCache
from pokepipe.cards.index import Match
from pokepipe.cards.models import Card, CardSet
from pokepipe.detection.frames import Frame
from pokepipe.detection.matcher import FrameResult
from pokepipe.detection.segment import SegmentParams, segment
from pokepipe.detection.service import build_pulls
from pokepipe.live import source
from pokepipe.live.bus import EventBus, LiveSnapshot
from pokepipe.live.chat import ChatContext, ChatMessage, ConsoleChat, answer
from pokepipe.live.engine import LiveEngine, run_chat
from pokepipe.live.events import (
    ChatAnswerEvent,
    Envelope,
    PackEvent,
    ProgressEvent,
    RevealEvent,
    StatusEvent,
)
from pokepipe.live.segmenter import LiveSegmenter
from pokepipe.live.server import create_app, event_stream
from pokepipe.live.service import set_context
from pokepipe.live.session import offline_pulls, write_session
from pokepipe.live.tracker import LiveTracker, SetContext

FPS = 4
CARDS = {
    f"s-{n}": Card(id=f"s-{n}", name=name, number=str(n), set_id="s", rarity=rarity)
    for n, name, rarity in [
        (1, "Pichu", "Common"), (2, "Plusle", "Common"), (3, "Minun", "Common"),
        (4, "Emolga", "Uncommon"), (5, "Raichu", "Rare"),
        (6, "Pikachu ex", "Special Illustration Rare"),
    ]
}
SIZE = (540, 960)


def fr(t: float, card: str, score: float = 0.85, runner_up: float = 0.62,
       runner: str = "s-99") -> FrameResult:
    return FrameResult(round(t * FPS), t, [Match(card, score), Match(runner, runner_up)],
                       (100.0, 100.0, 400.0, 520.0))


def blank(t: float) -> FrameResult:
    return fr(t, "s-1", 0.40, 0.39)


def show(card: str, start: float, seconds: float = 2.0, **kw) -> list[FrameResult]:
    """A card held up for `seconds`: one voting frame every 1/FPS s."""
    n = int(seconds * FPS)
    return [fr(start + i / FPS, card, **kw) for i in range(n)]


def feed(frames: list[FrameResult], until: float | None = None) -> list[FrameResult]:
    """Fill the gaps with non-voting frames so time advances like a real feed."""
    by_t = {round(f.time * FPS): f for f in frames}
    end = until if until is not None else max(f.time for f in frames) + 3
    return [by_t.get(i, blank(i / FPS)) for i in range(int(end * FPS) + 1)]


def ctx(owned=(), prices=None) -> SetContext:
    prices = prices or {}
    return SetContext(set_name="Sparks", cards=CARDS, owned_card_ids=frozenset(owned),
                      base_card_ids=frozenset(c for c in CARDS if c != "s-6"),
                      price_of=lambda card: prices.get(card.id))


def drive(frames: list[FrameResult], tracker: LiveTracker | None = None):
    """Run frames through segmenter + tracker; return (events, tracker)."""
    tracker = tracker or LiveTracker(ctx(), SIZE)
    seg = LiveSegmenter()
    events = []
    for f in frames:
        for change in seg.push(f):
            events += tracker.on_change(change, f.time)
        events += tracker.tick(f.time)
    last = frames[-1].time
    for change in seg.flush():
        events += tracker.on_change(change, last)
    events += tracker.finish(last)
    return events, tracker


def final_reveals(events) -> dict[int, RevealEvent]:
    out = {}
    for e in events:
        if isinstance(e, RevealEvent):
            out[e.id] = e
    return out


# --- segmenter --------------------------------------------------------------------------


def _random_frames(rng: random.Random, n: int) -> list[FrameResult]:
    cards = ["s-1", "s-2", "s-3"]
    frames, card = [], rng.choice(cards)
    for i in range(n):
        if rng.random() < 0.15:
            card = rng.choice(cards)
        score = rng.choice([0.5, 0.66, 0.69, 0.71, 0.74, 0.8])
        margin = rng.choice([0.0, 0.02, 0.031, 0.05, 0.1])
        t = i / FPS + (rng.random() * 0.5 if rng.random() < 0.1 else 0)  # some jitter
        frames.append(FrameResult(i, round(t, 3), [Match(card, score),
                                                   Match("x", score - margin)], (0, 0, 1, 1)))
    frames.sort(key=lambda f: f.time)
    return frames


@pytest.mark.parametrize("seed", range(40))
def test_live_segmenter_ends_with_exactly_the_offline_segments(seed):
    frames = _random_frames(random.Random(seed), 300)
    live = LiveSegmenter()
    closed = []
    for f in frames:
        closed += [c.segment for c in live.push(f) if c.kind == "closed"]
    closed += [c.segment for c in live.flush() if c.kind == "closed"]
    batch = segment(frames)
    key = [(s.card_id, s.start, s.end, len(s.frames)) for s in batch]
    assert sorted((s.card_id, s.start, s.end, len(s.frames)) for s in closed) == sorted(key)


def test_a_segment_qualifies_once_as_soon_as_it_is_certain_then_grows_then_closes():
    seg = LiveSegmenter()
    kinds = []
    for f in feed(show("s-1", 1.0, 2.0), until=5):
        kinds += [(c.kind, f.time) for c in seg.push(f)]
    assert kinds[0] == ("qualified", 1.5)  # the 3rd frame: 0.5 s after the card appeared
    assert [k for k, _ in kinds].count("qualified") == 1
    assert {k for k, _ in kinds[1:-1]} == {"grew"}
    assert kinds[-1][0] == "closed" and kinds[-1][1] > 2.75 + SegmentParams().max_gap


def test_flicker_never_qualifies_and_is_never_reported():
    seg = LiveSegmenter()
    changes = [c for f in feed(show("s-1", 1.0, 0.5), until=4) for c in seg.push(f)]
    assert changes == [] and seg.flush() == []


# --- tracker ----------------------------------------------------------------------------


def _pack(cards: list[str], start: float, every: float = 3.0) -> list[FrameResult]:
    return [f for i, c in enumerate(cards) for f in show(c, start + i * every)]


def test_cards_become_a_numbered_pack_once_three_different_cards_are_seen():
    events, _ = drive(feed(_pack(["s-1", "s-2", "s-3", "s-4"], 1.0)))
    packs = [e for e in events if isinstance(e, PackEvent)]
    assert [(p.phase, p.index, p.cards) for p in packs] == [("opened", 1, 3), ("closed", 1, 4)]
    reveals = final_reveals(events)
    assert [(r.card_id, r.pack, r.position) for r in reveals.values()] == [
        ("s-1", 1, 1), ("s-2", 1, 2), ("s-3", 1, 3), ("s-4", 1, 4)]
    # the first two were re-sent once the pack was numbered
    first = [e for e in events if isinstance(e, RevealEvent) and e.card_id == "s-1"]
    assert first[0].pack is None and first[-1].pack == 1


def test_packs_split_on_an_eight_second_gap():
    frames = _pack(["s-1", "s-2", "s-3"], 1.0) + _pack(["s-4", "s-5", "s-1"], 30.0)
    events, _ = drive(feed(frames))
    opened = [e.index for e in events if isinstance(e, PackEvent) and e.phase == "opened"]
    assert opened == [1, 2]
    reveals = final_reveals(events).values()
    assert [r.pack for r in reveals] == [1, 1, 1, 2, 2, 2]
    # s-1 in pack 2 is a second copy, not a re-show
    assert not any(r.repeat for r in reveals)


def test_silence_closes_the_pack_only_after_the_gap_plus_grace():
    events, _ = drive(feed(_pack(["s-1", "s-2", "s-3"], 1.0), until=30))
    closed = next(e for e in events if isinstance(e, PackEvent) and e.phase == "closed")
    last_card_end = 1.0 + 2 * 3.0 + 1.75
    assert closed.time > last_card_end + 8.0 + 2.0
    assert closed.time < last_card_end + 8.0 + 2.0 + 0.5


def test_the_same_card_again_in_a_pack_is_a_reshow():
    frames = _pack(["s-1", "s-2", "s-3"], 1.0) + show("s-2", 12.0)
    events, _ = drive(feed(frames))
    reveals = list(final_reveals(events).values())
    assert [(r.card_id, r.repeat, r.position) for r in reveals] == [
        ("s-1", False, 1), ("s-2", False, 2), ("s-3", False, 3), ("s-2", True, None)]
    assert [e for e in events if isinstance(e, PackEvent)][-1].cards == 3


def test_an_unsure_reshow_is_not_another_card_to_check():
    frames = _pack(["s-1", "s-2", "s-3"], 1.0) + show("s-2", 12.0, score=0.73, runner_up=0.69)
    events, _ = drive(feed(frames))
    snap = LiveSnapshot()
    for i, e in enumerate(events, 1):
        snap.apply(Envelope(seq=i, event=e))
    again = list(snap.reveals.values())[-1]
    assert again.repeat and not again.trusted and snap.needs_check() == []


def test_a_hit_held_up_again_after_its_pack_is_a_reshow_and_no_pack():
    frames = _pack(["s-1", "s-2", "s-6"], 1.0) + show("s-6", 25.0)
    events, tracker = drive(feed(frames))
    again = list(final_reveals(events).values())[-1]
    assert again.card_id == "s-6" and again.repeat and again.pack is None
    assert tracker.progress().owned == 3  # counted once


def test_untrusted_cards_are_never_counted_and_wait_for_a_check():
    frames = _pack(["s-1", "s-2"], 1.0) + show("s-3", 7.0, score=0.73, runner_up=0.69)
    events, tracker = drive(feed(frames))
    unsure = final_reveals(events)[2]
    assert not unsure.trusted and unsure.final and "s-3" not in str(tracker.progress())
    assert "Minun" in unsure.why_not
    assert tracker.progress().owned == 2
    snap = LiveSnapshot()
    for i, e in enumerate(events, 1):
        snap.apply(Envelope(seq=i, event=e))
    assert [r.card_id for r in snap.needs_check()] == ["s-3"]


def test_new_card_and_progress_follow_the_collection():
    tracker = LiveTracker(ctx(owned={"s-1"}, prices={"s-6": 120.0}), SIZE)
    events, _ = drive(feed(_pack(["s-1", "s-2", "s-6"], 1.0)), tracker)
    reveals = {r.card_id: r for r in final_reveals(events).values()}
    assert not reveals["s-1"].new_card and reveals["s-2"].new_card and reveals["s-6"].new_card
    assert reveals["s-6"].hit and reveals["s-6"].price_usd == 120.0
    assert reveals["s-1"].price_usd is None
    last = [e for e in events if isinstance(e, ProgressEvent)][-1]
    assert (last.owned, last.total, last.base_owned, last.base_total, last.new_this_stream) == \
        (3, 6, 2, 5, 2)


def test_decoys_and_cards_outside_the_set_are_ignored():
    frames = _pack(["decoy:sve-1", "s-1", "s-2", "s-3"], 1.0)
    events, _ = drive(feed(frames))
    assert [r.card_id for r in final_reveals(events).values()] == ["s-1", "s-2", "s-3"]


def test_a_card_held_up_is_not_resent_every_frame():
    events, _ = drive(feed(show("s-1", 1.0, 8.0)))
    reveals = [e for e in events if isinstance(e, RevealEvent)]
    assert 2 <= len(reveals) <= 6  # qualified, a few confidence steps, final
    assert reveals[-1].final


# --- bus --------------------------------------------------------------------------------


def test_bus_numbers_logs_and_folds_events(tmp_path):
    bus = EventBus(tmp_path / "events.jsonl")
    events, _ = drive(feed(_pack(["s-1", "s-2", "s-3"], 1.0)))
    for e in events:
        bus.publish(e)
    bus.publish(ChatAnswerEvent(platform="console", user="a", command="pulls", text="hi"))
    bus.close()
    snap = bus.snapshot()
    assert snap.seq == len(events) + 1
    assert [e.seq for e in bus.since(snap.seq - 2)] == [snap.seq - 1, snap.seq]
    replayed = LiveSnapshot.replay(tmp_path / "events.jsonl")
    assert replayed == snap
    assert len(snap.counted()) == 3 and snap.packs[1].phase == "closed"


def test_bus_rejects_things_that_are_not_events():
    with pytest.raises(ValueError):
        EventBus().publish(Card(id="s-1", name="x", number="1", set_id="s"))


# --- engine -----------------------------------------------------------------------------


class FakeMatcher:
    def __init__(self, results: list[FrameResult]) -> None:
        self.by_index = {r.index: r for r in results}

    def match_batch(self, frames):
        return [self.by_index[f.index] for f in frames]


def frames_for(results):
    return [Frame(r.index, r.time, np.zeros((2, 2, 3), np.uint8)) for r in results]


def test_engine_runs_a_feed_end_to_end_and_closes_the_session():
    results = feed(_pack(["s-1", "s-2", "s-6"], 1.0))
    bus = EventBus()
    engine = LiveEngine(FakeMatcher(results), LiveSegmenter(), LiveTracker(ctx(), SIZE), bus,
                        clock=lambda: 0.0)
    engine.run(frames_for(results))
    snap = bus.snapshot()
    assert snap.status.state == "ended"
    assert [r.name for r in snap.counted()] == ["Pichu", "Plusle", "Pikachu ex"]
    assert all(r.final for r in snap.reveals.values())
    assert len(engine.results) == len(results)


def test_engine_reports_when_it_falls_behind_and_when_it_catches_up():
    results = feed(show("s-1", 1.0), until=6)
    ticks = iter([0.0] + [5.0] * 4 + [0.0] * 100)  # slow, then fast

    bus = EventBus()
    engine = LiveEngine(FakeMatcher(results), LiveSegmenter(), LiveTracker(ctx(), SIZE), bus,
                        clock=lambda: next(ticks), behind_after=3.0)
    engine.run(frames_for(results))
    states = [env.event.state for env in bus.since(0) if isinstance(env.event, StatusEvent)]
    assert states == ["live", "behind", "live", "ended"]


def test_engine_finishes_the_session_on_ctrl_c():
    results = feed(show("s-1", 1.0), until=10)

    def interrupted():
        for i, f in enumerate(frames_for(results)):
            if i == 14:
                raise KeyboardInterrupt
            yield f

    bus = EventBus()
    engine = LiveEngine(FakeMatcher(results), LiveSegmenter(), LiveTracker(ctx(), SIZE), bus,
                        clock=lambda: 0.0)
    with pytest.raises(KeyboardInterrupt):
        engine.run(interrupted())
    snap = bus.snapshot()
    assert snap.status.state == "ended" and all(r.final for r in snap.reveals.values())


def test_stop_event_ends_the_loop():
    results = feed(show("s-1", 1.0), until=10)
    stop = threading.Event()
    stop.set()
    bus = EventBus()
    engine = LiveEngine(FakeMatcher(results), LiveSegmenter(), LiveTracker(ctx(), SIZE), bus,
                        clock=lambda: 0.0)
    engine.run(frames_for(results), stop)
    assert engine.results == [] and bus.snapshot().status.state == "ended"


# --- session files ----------------------------------------------------------------------


def _cached_set(tmp_path):
    sets_root = tmp_path / "sets"
    SetCache(sets_root, "s").save(
        CardSet(id="s", name="Sparks", series="Scarlet & Violet", printedTotal=5, total=6),
        list(CARDS.values()))
    return sets_root


def test_session_pulls_are_offline_detection_on_the_same_frames(tmp_path):
    sets_root = _cached_set(tmp_path)
    results = feed(_pack(["s-1", "s-2", "s-3", "s-2"], 1.0))
    pulls = offline_pulls(results, "s", sets_root, "fake__v1", SIZE, FPS, video="x.mp4")
    expected = build_pulls(results, CARDS, SIZE, SegmentParams())
    assert [p.card_id for p in expected] == ["s-1", "s-2", "s-3", "s-2"]
    # offline rules merge the in-pack re-show, as the stream did
    assert [p.card_id for p in pulls.pulls] == ["s-1", "s-2", "s-3"]
    assert len(pulls.pulls[1].showings) == 1 and pulls.video == "x.mp4"

    bus = EventBus()
    write_session(tmp_path / "sess", bus.snapshot(), results, pulls)
    rows = json.loads((tmp_path / "sess" / "frames.json").read_text())
    assert len(rows) == len(results) and set(rows[0]) == {"t", "top"}
    assert (tmp_path / "sess" / "pulls.json").exists()


def test_set_context_reads_owned_cards_and_prices(tmp_path):
    from pokepipe.collection.models import Collection, Contribution
    from pokepipe.collection.service import CollectionStore

    sets_root = _cached_set(tmp_path)
    store = CollectionStore(tmp_path / "collection")
    store.save(Collection(name="main", set_id="s", contributions={
        "v": Contribution(source="v", slots=["s-2/normal", "s-5/reverse"])}))
    prices = tmp_path / "prices"
    prices.mkdir()
    (prices / "s.csv").write_text("card_id,variant,usd,source,as_of\n"
                                  "s-6,holo,99.5,hand,2026-12-01\n")
    c = set_context(sets_root, "s", tmp_path / "collection", "main", prices)
    assert c.owned_card_ids == {"s-2", "s-5"} and c.set_name == "Sparks"
    assert c.price_of(CARDS["s-6"]) == 99.5 and c.price_of(CARDS["s-1"]) is None
    assert "s-6" not in c.base_card_ids and len(c.base_card_ids) == 5


# --- server -----------------------------------------------------------------------------


def test_server_serves_state_pages_and_only_the_sets_card_images(tmp_path):
    (tmp_path / "s-1.png").write_bytes(b"png")
    bus = EventBus()
    bus.publish(StatusEvent(state="live"))
    app = create_app(bus, lambda cid: tmp_path / f"{cid}.png",
                     {k: v for k, v in CARDS.items() if k in ("s-1", "s-2")})
    client = TestClient(app)
    assert client.get("/api/state").json()["status"]["state"] == "live"
    for page in ("/", "/overlay", "/dock", "/static/overlay.js", "/static/live.js",
                 "/static/live.css"):
        r = client.get(page)
        assert r.status_code == 200, page
    assert client.get("/overlay").headers["cache-control"] == "no-cache"
    assert client.get("/cards/s-1.png").content == b"png"
    assert client.get("/cards/s-2.png").status_code == 404  # in the set, no image
    assert client.get("/cards/..%2Fsecret.png").status_code == 404


def test_event_stream_sends_history_after_since_then_live_events():
    bus = EventBus()
    for state in ("starting", "live"):
        bus.publish(StatusEvent(state=state))

    async def collect():
        out = []
        calls = 0

        async def disconnected():
            nonlocal calls
            calls += 1
            return calls > 3

        stream = event_stream(bus, since=1, disconnected=disconnected, keepalive=0.05)
        out.append(await anext(stream))  # history: seq 2
        threading.Thread(target=bus.publish, args=(StatusEvent(state="ended"),)).start()
        async for chunk in stream:
            out.append(chunk)
        return out

    chunks = asyncio.run(collect())
    data = [json.loads(c.split("data: ", 1)[1]) for c in chunks if "data: " in c]
    assert [d["seq"] for d in data] == [2, 3]
    assert data[1]["event"]["state"] == "ended"


# --- chat -------------------------------------------------------------------------------


def _chat_ctx(events, owned=(), clock=None):
    snap = LiveSnapshot()
    for i, e in enumerate(events, 1):
        snap.apply(Envelope(seq=i, event=e))
    t = iter(range(0, 10_000, 20))
    return ChatContext(lambda: snap, CARDS, frozenset(owned), clock=clock or (lambda: next(t)))


def test_chat_commands_answer_from_the_stream_and_collection():
    events, _ = drive(feed(_pack(["s-1", "s-2", "s-6"], 1.0)),
                      LiveTracker(ctx(owned={"s-4"}), SIZE))
    c = _chat_ctx(events, owned={"s-4"})

    def ask(text):
        return answer(c, ChatMessage("console", "ash", text))

    assert ask("!progress") == ("progress", "Sparks: 4/6 cards (67%), +3 new this stream")
    assert ask("!pulls")[1] == "3 cards this stream, 1 hits: Pikachu ex (Special Illustration Rare)"
    assert ask("!missing")[1] == "2 still missing. Chase: Raichu #5, Minun #3"
    assert ask("!missing hits")[1] == "Nothing missing. Set complete!"
    assert ask("!card pika")[1] == "Pikachu ex #6 Special Illustration Rare: pulled today"
    assert ask("!card emol")[1] == "Emolga #4 Uncommon: owned"
    assert ask("!card zz")[1] == "Usage: !card <name>"
    assert ask("!commands")[1].startswith("Commands: !progress")
    assert ask("hello") is None and ask("!nope") is None


def test_chat_commands_cool_down_and_answers_fit_one_line():
    now = [0.0]
    c = _chat_ctx([], clock=lambda: now[0])
    msg = ChatMessage("console", "a", "!progress")
    assert answer(c, msg) is not None
    now[0] = 5.0
    assert answer(c, msg) is None
    now[0] = 11.0
    assert answer(c, msg) is not None
    long = {f"s-{i}": Card(id=f"s-{i}", name=f"Longname{i}" * 3, number=str(i), set_id="s",
                           rarity="Ultra Rare") for i in range(50)}
    c2 = ChatContext(lambda: LiveSnapshot(), long, frozenset())
    _, text = answer(c2, ChatMessage("console", "a", "!missing"))
    assert len(text) <= 140


def test_console_chat_and_run_chat_put_answers_on_stream():
    adapter = ConsoleChat(io.StringIO("misty: !progress\njust chatting\n!pulls\n"))
    msgs = list(adapter.messages())
    assert [(m.user, m.text) for m in msgs] == [("misty", "!progress"), ("you", "just chatting"),
                                                 ("you", "!pulls")]
    bus = EventBus()
    bus.publish(ProgressEvent(set_name="Sparks", owned=1, total=6, base_owned=1, base_total=5,
                              new_this_stream=1))
    adapter = ConsoleChat(io.StringIO("misty: !progress\njust chatting\n"))
    run_chat(adapter, ChatContext(bus.snapshot, CARDS, frozenset()), bus)
    answers = bus.snapshot().answers
    assert [(a.user, a.command) for a in answers] == [("misty", "progress")]


# --- source -----------------------------------------------------------------------------


def test_paced_replay_waits_for_each_frames_time():
    now = [100.0]
    slept = []

    def sleep(s):
        slept.append(round(s, 3))
        now[0] += s

    frames = [Frame(i, i * 0.25, np.zeros((1, 1, 3), np.uint8)) for i in range(4)]
    out = list(source.paced(iter(frames), speed=2.0, clock=lambda: now[0], sleep=sleep))
    assert len(out) == 4 and slept == [0.125, 0.125, 0.125]
    assert list(source.paced(iter(frames), speed=0, clock=lambda: 0, sleep=sleep)) == frames


def test_raw_frames_sizes_and_ffmpeg_input_args():
    w, h = 4, 2
    raw = bytes(range(w * h * 3)) * 2 + b"\x00" * 5  # two frames and a partial one
    frames = list(source.read_raw(io.BytesIO(raw), (w, h), 4.0))
    assert [(f.index, f.time, f.rgb.shape) for f in frames] == [(0, 0.0, (2, 4, 3)),
                                                                 (1, 0.25, (2, 4, 3))]
    assert source.parse_size("1080x1920") == (1080, 1920)
    with pytest.raises(ValueError):
        source.parse_size("big")
    assert source.out_size((1080, 1920)) == (540, 960)
    assert source.out_size((640, 360)) == (640, 360)
    args = source.input_args("video=OBS Virtual Camera", "dshow")
    assert args[-4:] == ["-f", "dshow", "-i", "video=OBS Virtual Camera"]
    assert "-rtbufsize" in args and "-f" not in source.input_args("srt://x", None)


# --- milestones and the chase board ----------------------------------------------------


def _progress(owned, total=200, base_owned=0, base_total=150):
    return ProgressEvent(set_name="Sparks", owned=owned, total=total, base_owned=base_owned,
                         base_total=base_total, new_this_stream=0)


def test_milestones_mark_each_line_crossed_once():
    from pokepipe.live.tracker import milestones

    kinds = lambda b, a, hb=(0, 5), ha=(0, 5): [m.kind for m in milestones(b, a, hb, ha)]  # noqa: E731
    assert kinds(_progress(24), _progress(25)) == ["count"]
    assert milestones(_progress(24), _progress(26), (0, 5), (0, 5))[0].title == "25 cards!"
    assert kinds(_progress(25), _progress(26)) == []
    assert kinds(_progress(40, base_owned=149), _progress(41, base_owned=150)) == ["base"]
    assert kinds(_progress(60), _progress(61), (4, 5), (5, 5)) == ["hits"]
    assert kinds(_progress(199, base_owned=150), _progress(200, base_owned=150)) == ["full"]
    assert kinds(_progress(199, base_owned=149), _progress(200, base_owned=150),
                 (4, 5), (5, 5)) == ["base", "hits", "full"]  # no "200 cards!" beside "full"


def test_chase_board_ranks_rarest_then_priciest_and_crosses_off_pulls():
    from pokepipe.live.events import ChaseEvent, MilestoneEvent

    tracker = LiveTracker(ctx(owned={"s-2"}, prices={"s-3": 2.0}), SIZE)
    first = tracker.chase()
    assert [c.card_id for c in first.cards] == ["s-6", "s-5", "s-4", "s-3", "s-1"]
    assert (first.hits_left, first.hits_total) == (1, 1)
    events, _ = drive(feed(_pack(["s-1", "s-3", "s-6"], 1.0)), tracker)
    chases = [e for e in events if isinstance(e, ChaseEvent)]
    assert [c.pulled for c in chases] == ["s-1", "s-3", "s-6"]
    assert [c.card_id for c in chases[-1].cards] == ["s-5", "s-4"] and chases[-1].hits_left == 0
    hits = [e for e in events if isinstance(e, MilestoneEvent)]
    assert [m.kind for m in hits] == ["hits"] and hits[0].time > 0


def test_completing_the_set_on_stream_celebrates_base_hits_and_full():
    from pokepipe.live.events import MilestoneEvent

    tracker = LiveTracker(ctx(owned={"s-1", "s-2", "s-3"}), SIZE)
    events, _ = drive(feed(_pack(["s-4", "s-5", "s-6"], 1.0)), tracker)
    assert [e.kind for e in events if isinstance(e, MilestoneEvent)] == ["base", "hits", "full"]
    snap = LiveSnapshot()
    for i, e in enumerate([*tracker.start(), *events], 1):
        snap.apply(Envelope(seq=i, event=e))
    assert snap.chase.cards == [] and len(snap.milestones) == 3


# --- dock fixes -------------------------------------------------------------------------


def _fixed(frames, fixes, owned=()):
    """Drive frames, then apply fixes as the engine would; return (events, snapshot)."""
    from pokepipe.live.tracker import Fix

    tracker = LiveTracker(ctx(owned=owned), SIZE)
    events, _ = drive(feed(frames), tracker)
    for reveal_id, action, card in fixes:
        events += tracker.correct(Fix(reveal_id, action, card), now=99.0)
    snap = LiveSnapshot()
    for i, e in enumerate([*tracker.start()[:0], *events], 1):
        snap.apply(Envelope(seq=i, event=e))
    return events, snap, tracker


def test_confirming_an_unsure_card_names_it_and_counts_it():
    frames = _pack(["s-1", "s-2"], 1.0) + show("s-3", 7.0, score=0.73, runner_up=0.69)
    _, snap, tracker = _fixed(frames, [(2, "confirm", None)])
    r = snap.reveals[2]
    assert r.trusted and r.decided_by == "you" and r.why_not == ""
    assert snap.needs_check() == [] and snap.progress.owned == 3
    assert tracker.fixes[0].start == 7.0 and tracker.fixes[0].detected_card_id == "s-3"


def test_rejecting_a_card_frees_its_slot_and_its_count():
    frames = _pack(["s-1", "s-4", "s-2", "s-3"], 1.0)
    events, snap, _ = _fixed(frames, [(1, "reject", None)])
    assert snap.reveals[1].rejected and not snap.reveals[1].trusted
    assert [(r.card_id, r.position) for r in sorted(snap.reveals.values(), key=lambda r: r.id)
            if not r.rejected] == [("s-1", 1), ("s-2", 2), ("s-3", 3)]
    assert snap.packs[1].cards == 3 and snap.progress.owned == 3
    assert "s-4" in [c.card_id for c in snap.chase.cards]  # back on the board
    assert snap.needs_check() == []


def test_changing_a_card_moves_the_count_to_the_right_card():
    frames = _pack(["s-1", "s-2", "s-3"], 1.0)
    _, snap, _ = _fixed(frames, [(1, "change", "s-6")])
    r = snap.reveals[1]
    assert (r.card_id, r.detected_card_id, r.hit, r.trusted) == ("s-6", "s-2", True, True)
    assert snap.progress.owned == 3 and snap.progress.new_this_stream == 3
    assert "s-2" not in {x.card_id for x in snap.counted()}


def test_rejecting_the_first_copy_makes_the_reshow_a_member():
    frames = _pack(["s-1", "s-2", "s-3"], 1.0) + show("s-2", 12.0)
    _, snap, _ = _fixed(frames, [(1, "reject", None)])
    again = snap.reveals[3]
    assert not again.repeat and again.position == 3 and again.trusted
    assert snap.progress.owned == 3


def test_bad_fixes_are_refused():
    from pokepipe.live.tracker import Fix, FixError

    tracker = LiveTracker(ctx(), SIZE)
    drive(feed(_pack(["s-1", "s-2", "s-3"], 1.0)), tracker)
    with pytest.raises(FixError):
        tracker.correct(Fix(99, "confirm"), 1.0)
    with pytest.raises(FixError):
        tracker.correct(Fix(0, "change", "zz-1"), 1.0)


def test_the_engine_applies_queued_fixes_between_batches():
    from pokepipe.live.tracker import Fix

    results = feed(_pack(["s-1", "s-2", "s-3"], 1.0), until=14)
    bus = EventBus()
    tracker = LiveTracker(ctx(), SIZE)
    engine = LiveEngine(FakeMatcher(results), LiveSegmenter(), tracker, bus, clock=lambda: 0.0)

    def frames():
        for i, f in enumerate(frames_for(results)):
            if i == 40:  # mid-stream: the dock rejects the second card, and a bad fix
                engine.fixes.put(Fix(1, "reject"))
                engine.fixes.put(Fix(77, "confirm"))
            yield f

    engine.run(frames())
    snap = bus.snapshot()
    assert snap.reveals[1].rejected and snap.packs[1].cards == 2
    assert any("fix ignored" in env.event.message for env in bus.since(0)
               if isinstance(env.event, StatusEvent))
    assert [f.reveal_id for f in tracker.fixes] == [1]


def test_fix_api_checks_header_card_and_session_state(tmp_path):
    from pokepipe.live.tracker import Fix

    got: list[Fix] = []
    bus = EventBus()
    events, _ = drive(feed(_pack(["s-1", "s-2", "s-3"], 1.0)))
    for e in events:
        bus.publish(e)
    bus.publish(StatusEvent(state="live"))
    client = TestClient(create_app(bus, lambda cid: tmp_path / "x.png", CARDS, on_fix=got.append))
    h = {"X-Pokepipe": "1"}
    assert client.post("/api/reveals/1/fix", json={"action": "reject"}).status_code == 403
    assert client.post("/api/reveals/9/fix", json={"action": "reject"},
                       headers=h).status_code == 404
    assert client.post("/api/reveals/1/fix", json={"action": "change", "card_id": "zz"},
                       headers=h).status_code == 422
    assert client.post("/api/reveals/1/fix", json={"action": "smash"}, headers=h).status_code == 422
    r = client.post("/api/reveals/1/fix", json={"action": "change", "card_id": "s-6"}, headers=h)
    assert r.status_code == 202 and got == [Fix(1, "change", "s-6")]
    assert client.post("/api/reveals/1/fix", json={"action": "confirm", "card_id": "s-6"},
                       headers=h).status_code == 202 and got[-1] == Fix(1, "confirm", None)
    assert [c["id"] for c in client.get("/api/cards").json()][:2] == ["s-4", "s-3"]
    bus.publish(StatusEvent(state="ended"))
    assert client.post("/api/reveals/1/fix", json={"action": "reject"},
                       headers=h).status_code == 409


def test_fixes_are_saved_with_the_session(tmp_path):
    from pokepipe.live.tracker import Fix

    write_session(tmp_path, LiveSnapshot(), [], None,
                  [Fix(3, "change", "s-6", 12.0, 10.0, 11.5, "s-2")])
    saved = json.loads((tmp_path / "fixes.json").read_text())
    assert saved == [{"reveal_id": 3, "action": "change", "card_id": "s-6", "time": 12.0,
                      "start": 10.0, "end": 11.5, "detected_card_id": "s-2"}]


def test_a_failing_listener_does_not_stop_the_publisher():
    bus = EventBus()
    got = []

    def broken(event):
        raise RuntimeError("bug in a listener")

    bus.listen(broken)
    bus.listen(got.append)
    bus.publish(StatusEvent(state="live"))  # must not raise into the engine thread
    assert len(got) == 1 and "bug in a listener" in bus.listener_errors[0]


def test_a_milestone_is_celebrated_once_even_after_a_fix_recounts_it():
    from pokepipe.live.events import MilestoneEvent
    from pokepipe.live.tracker import Fix

    tracker = LiveTracker(ctx(owned={"s-1", "s-2", "s-3", "s-4", "s-5"}), SIZE)
    events, _ = drive(feed(_pack(["s-1", "s-2", "s-6"], 1.0)), tracker)
    assert [e.kind for e in events if isinstance(e, MilestoneEvent)] == ["hits", "full"]
    again = tracker.correct(Fix(2, "reject"), 50.0) + tracker.correct(Fix(2, "confirm"), 51.0)
    assert not [e for e in again if isinstance(e, MilestoneEvent)]
    assert tracker.progress().owned == 6
