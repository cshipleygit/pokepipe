"""OBS control (fake obs-websocket server) and the post-stream handoff: matching dock
fixes to the recording's pulls, applying them to the review, filing the recording."""

from __future__ import annotations

import base64
import hashlib
import json
import queue

import pytest

from pokepipe.cards.cache import SetCache
from pokepipe.cards.models import Card, CardSet
from pokepipe.detection.models import DetectionParams, Pack, Pull, PullsFile, Showing
from pokepipe.live.events import RevealEvent
from pokepipe.live.handoff import (
    FIXES_FILE,
    LiveFixes,
    SessionMeta,
    apply_live_fixes,
    handoff,
    match_fixes,
)
from pokepipe.live.obs import ObsClient, ObsError, ObsRecorder, auth_string
from pokepipe.live.tracker import Fix
from pokepipe.review.models import Status
from pokepipe.review.store import ReviewStore
from pokepipe.watch.intake import Inbox, JobStore

# --- OBS --------------------------------------------------------------------------------


def test_auth_string_follows_the_protocol():
    # The same computation as the simpleobsws client library, written independently.
    pw, salt, challenge = "supersecretpassword", "lM1Gnc", "+IxH4C"
    secret = base64.b64encode(hashlib.sha256((pw + salt).encode()).digest())
    expected = base64.b64encode(hashlib.sha256(secret + challenge.encode()).digest()).decode()
    assert auth_string(pw, salt, challenge) == expected


class FakeObs:
    """A scripted obs-websocket server: Hello, Identify check, request handlers."""

    def __init__(self, password=None, handlers=None):
        self.password = password
        self.handlers = handlers or {}
        self.out: queue.Queue = queue.Queue()
        self.requests: list[str] = []
        self.closed = False
        hello = {"rpcVersion": 1, "obsWebSocketVersion": "5.5.2"}
        if password:
            hello["authentication"] = {"challenge": "ch", "salt": "sa"}
        self.out.put({"op": 0, "d": hello})

    def __call__(self, url):
        return self

    def send(self, message):
        msg = json.loads(message)
        d = msg["d"]
        if msg["op"] == 1:
            if self.password and d.get("authentication") != auth_string(self.password, "sa",
                                                                        "ch"):
                self.out.put(ConnectionError("closed: authentication failed"))
                return
            assert d["eventSubscriptions"] == 0 and d["rpcVersion"] == 1
            self.out.put({"op": 2, "d": {"negotiatedRpcVersion": 1}})
        elif msg["op"] == 6:
            self.requests.append(d["requestType"])
            handler = self.handlers.get(d["requestType"], {})
            if callable(handler):
                handler = handler()
            status = {"result": True, "code": 100}
            if isinstance(handler, Exception):
                status, handler = {"result": False, "code": 501, "comment": str(handler)}, {}
            self.out.put({"op": 7, "d": {"requestType": d["requestType"],
                                         "requestId": "other", "requestStatus": status}})
            self.out.put({"op": 7, "d": {"requestType": d["requestType"],
                                         "requestId": d["requestId"], "requestStatus": status,
                                         "responseData": handler}})

    def recv(self, timeout=None):
        item = self.out.get(timeout=1)
        if isinstance(item, Exception):
            raise item
        return json.dumps(item)

    def close(self):
        self.closed = True


def test_client_identifies_with_the_password_and_matches_responses_by_id():
    fake = FakeObs("pw", {"GetRecordStatus": {"outputActive": True, "outputDuration": 1500}})
    client = ObsClient(password="pw", connect=fake).open()
    assert client.request("GetRecordStatus")["outputDuration"] == 1500
    fake2 = FakeObs("pw", {"StartRecord": RuntimeError("already recording")})
    with pytest.raises(ObsError, match="already recording"):
        ObsClient(password="pw", connect=fake2).open().request("StartRecord")


def test_wrong_or_missing_password_is_explained():
    with pytest.raises(ObsError, match="OBS_WEBSOCKET_PASSWORD"):
        ObsClient(password=None, connect=FakeObs("pw")).open()
    with pytest.raises(ObsError, match="refused"):
        ObsClient(password="nope", connect=FakeObs("pw")).open()


def _hit(rid=1, hit=True, trusted=True):
    return RevealEvent(id=rid, card_id="s-6", name="Pikachu ex", number="6",
                       rarity="Special Illustration Rare", hit=hit, image="",
                       new_card=True, trusted=trusted, confidence=0.9, lead=0.2, time=42.0)


def test_recorder_starts_recording_reads_the_offset_clips_hits_and_stops():
    states = iter([{"outputActive": False}, {"outputActive": False},
                   {"outputActive": True, "outputDuration": 2340}])
    fake = FakeObs(handlers={
        "GetRecordStatus": lambda: next(states),
        "GetReplayBufferStatus": {"outputActive": False},
        "GetLastReplayBufferReplay": {"savedReplayPath": "C:/obs/Replay 1.mkv"},
        "StopRecord": {"outputPath": "C:/obs/stream.mkv"},
    })
    rec = ObsRecorder(ObsClient(connect=fake).open(), record=True, clips=True,
                      log=lambda _: None, sleep=lambda _: None)
    info = rec.start()
    assert info.started_recording and info.record_offset == 2.34
    assert "StartReplayBuffer" in fake.requests
    rec.on_event(_hit())
    rec.on_event(_hit())  # the same hit again: one clip
    rec.on_event(_hit(rid=2, hit=False))
    rec.on_event(_hit(rid=3, trusted=False))
    info = rec.stop()
    assert [c.path for c in info.clips] == ["C:/obs/Replay 1.mkv"]
    assert fake.requests.count("SaveReplayBuffer") == 1
    assert info.recording == "C:/obs/stream.mkv"


def test_recorder_without_recording_or_replay_buffer_notes_why():
    fake = FakeObs(handlers={"GetRecordStatus": {"outputActive": False},
                             "GetReplayBufferStatus": {"outputActive": False},
                             "StartReplayBuffer": RuntimeError("replay buffer not enabled")})
    rec = ObsRecorder(ObsClient(connect=fake).open(), clips=True, log=lambda _: None,
                      sleep=lambda _: None)
    info = rec.start()
    assert info.record_offset is None and not rec.clips
    assert any("--recording" in n for n in info.notes)
    assert any("Replay Buffer" in n for n in info.notes)
    assert rec.stop().recording is None and "StopRecord" not in fake.requests


# --- matching fixes -------------------------------------------------------------------


def pull(card, start, end=None, showings=(), pack=1):
    end = end if end is not None else start + 1.5
    return Pull(card_id=card, name=card, number=card.split("-")[1], rarity="Common",
                start=start, end=end, peak_time=start + 0.5, peak_score=0.8, mean_margin=0.1,
                frames=6, confidence=0.8, box=(0, 0, 1, 1), pack=pack,
                showings=[Showing(start=a, end=b, peak_time=a, peak_score=0.8,
                                  box=(0, 0, 1, 1), frames=4) for a, b in showings])


def fix(rid, action, start, card="s-2", new=None):
    return Fix(rid, action, new, start + 3, start, start + 1.2, card)


def test_fixes_match_the_closest_showing_of_the_same_card_on_the_recording():
    pulls = [pull("s-2", 100), pull("s-1", 103), pull("s-2", 400), pull("s-3", 700,
                                                                       showings=[(760, 762)])]
    fixes = [fix(1, "reject", 395), fix(2, "confirm", 98), fix(3, "confirm", 755, "s-3"),
             fix(1, "confirm", 395), fix(4, "reject", 200)]
    got = match_fixes(fixes, pulls, offset=5.0)
    assert [i for _, i, _ in got] == [2, 0, 3, 2, None]
    assert "no detection" in got[-1][2]


def test_without_an_offset_only_unique_cards_match():
    pulls = [pull("s-2", 100), pull("s-2", 400), pull("s-3", 700)]
    got = match_fixes([fix(1, "reject", 50), fix(2, "confirm", 50, "s-3")], pulls, None)
    assert [i for _, i, _ in got] == [None, 2]
    assert "detected 2 times" in got[0][2] and "card alone" in got[1][2]


# --- applying fixes to a review ---------------------------------------------------------

CARDS = [Card(id=f"s-{n}", name=f"Card {n}", number=str(n), set_id="s", rarity="Common")
         for n in range(1, 7)]


def _video(tmp_path, pulls):
    sets_root, videos = tmp_path / "sets", tmp_path / "videos"
    SetCache(sets_root, "s").save(CardSet(id="s", name="Sparks", printedTotal=6, total=6), CARDS)
    det = PullsFile(video="v.mkv", set_id="s", model_tag="x", duration=800,
                    params=DetectionParams(fps=4, frame_min_score=0.68, frame_min_margin=0.03,
                                           max_gap=1, min_frames=3, min_peak=0.72),
                    packs=[Pack(index=1, start=0, end=800, clip_start=0, clip_end=800,
                                cards=len(pulls), expected_cards=10)], pulls=pulls)
    (videos / "v").mkdir(parents=True)
    (videos / "v" / "pulls.json").write_text(det.model_dump_json())
    return ReviewStore(videos, sets_root)


def _write_fixes(store, fixes, offset=5.0):
    doc = LiveFixes(session="s1", record_offset=offset,
                    fixes=[f.__dict__ for f in fixes])
    (store.video_dir("v") / FIXES_FILE).write_text(doc.model_dump_json())


def test_fixes_become_review_decisions_once(tmp_path):
    store = _video(tmp_path, [pull("s-2", 100), pull("s-1", 103), pull("s-2", 400)])
    _write_fixes(store, [fix(1, "reject", 395), fix(2, "change", 98, new="s-5"),
                         fix(3, "confirm", 600, "s-4")])
    notes = apply_live_fixes(store, "v")
    assert notes[0] == "2 of 3 dock fix(es) applied to the review"
    assert any("not applied" in n for n in notes)
    state = store.load("v")
    by = {p.detected_index: p for p in state.pulls}
    assert by[2].status == Status.REJECTED and by[2].decided_by is None
    assert (by[0].status, by[0].card_id, by[0].detected_card_id) == (Status.CONFIRMED, "s-5",
                                                                     "s-2")
    assert by[1].status == Status.PENDING
    assert apply_live_fixes(store, "v") == []  # applied once
    saved = LiveFixes.model_validate_json((store.video_dir("v") / FIXES_FILE).read_text())
    assert saved.applied and saved.notes


def test_a_settled_review_is_completed_again(tmp_path):
    from pokepipe.review.models import PullUpdate

    store = _video(tmp_path, [pull("s-2", 100), pull("s-1", 103)])
    for i in (0, 1):
        store.update("v", i, PullUpdate(status=Status.CONFIRMED))
    store.complete("v")
    _write_fixes(store, [fix(1, "reject", 98)])
    notes = apply_live_fixes(store, "v")
    assert "review complete" in notes and store.load("v").completed

    store2 = _video(tmp_path / "b", [pull("s-2", 100), pull("s-1", 103)])
    _write_fixes(store2, [fix(1, "reject", 98)])
    apply_live_fixes(store2, "v")
    assert not store2.load("v").completed  # pull 1 still pending for a person


# --- filing the recording ---------------------------------------------------------------


def _session(tmp_path, obs=None):
    folder = tmp_path / "live" / "2026-12-14-2100"
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(SessionMeta(set_id="s", collection="main",
                                                  started_at="t", source="x").model_dump_json())
    (folder / "fixes.json").write_text(json.dumps([fix(1, "reject", 50).__dict__]))
    if obs is not None:
        (folder / "obs.json").write_text(json.dumps(obs))
    return folder


def test_handoff_files_a_copy_of_the_recording_with_its_fixes(tmp_path):
    rec = tmp_path / "obs" / "stream.mkv"
    rec.parent.mkdir()
    rec.write_bytes(b"video")
    folder = _session(tmp_path, {"record_offset": 12.5, "recording": str(rec)})
    inbox = Inbox(tmp_path / "inbox", JobStore(tmp_path / "videos"))
    job, doc = handoff(folder, inbox, log=lambda _: None)
    assert rec.exists()  # copied, not moved
    assert job.set_id == "s" and job.source.endswith("source.mkv")
    assert (tmp_path / "videos" / job.slug / "source.mkv").read_bytes() == b"video"
    saved = LiveFixes.model_validate_json((tmp_path / "videos" / job.slug / FIXES_FILE)
                                          .read_text())
    assert saved.record_offset == 12.5 and saved.fixes[0]["action"] == "reject"
    assert not list((tmp_path / "inbox").rglob("*.mkv"))  # nothing left for intake


def test_handoff_needs_a_recording(tmp_path):
    folder = _session(tmp_path)
    inbox = Inbox(tmp_path / "inbox", JobStore(tmp_path / "videos"))
    with pytest.raises(FileNotFoundError, match="--recording"):
        handoff(folder, inbox)
    other = tmp_path / "mine.mp4"
    other.write_bytes(b"v")
    job, doc = handoff(folder, inbox, recording=other, move=True, log=lambda _: None)
    assert not other.exists() and doc.record_offset is None
