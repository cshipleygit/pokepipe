from pokepipe.cards.cache import SetCache
from pokepipe.cards.models import Card, CardSet
from pokepipe.config import Settings
from pokepipe.preflight import Level, check_set, elevenlabs_room, run_all


def test_elevenlabs_room_counts_videos_of_narration():
    assert elevenlabs_room({"character_count": 0, "character_limit": 30000}, 3).level == Level.OK
    assert elevenlabs_room({"character_count": 25000, "character_limit": 30000},
                           3).level == Level.WARN
    low = elevenlabs_room({"character_count": 29000, "character_limit": 30000}, 1)
    assert low.level == Level.FAIL and "top up" in low.detail


def test_set_check_explains_what_to_run(tmp_path):
    s = Settings(data_dir=tmp_path, _env_file=None)
    assert "cards fetch sv9" in check_set(s, "sv9").detail
    cache = SetCache(s.sets_dir, "sv9")
    cache.save(CardSet(id="sv9", name="Journey Together", series="Scarlet & Violet"),
               [Card(id="sv9-1", name="A", number="1", set_id="sv9")])
    assert "cards embed sv9" in check_set(s, "sv9").detail
    tag = f"{s.clip_model}__{s.clip_pretrained}__full"
    cache.index_path(tag).parent.mkdir(parents=True)
    cache.index_path(tag).write_bytes(b"")
    assert check_set(s, "sv9").level == Level.OK
    other = SetCache(s.sets_dir, "old")
    other.save(CardSet(id="old", name="Old", series="Sun & Moon"), [])
    other.index_path(tag).parent.mkdir(parents=True)
    other.index_path(tag).write_bytes(b"")
    assert "unverified" in check_set(s, "old").detail


def test_offline_run_never_raises(tmp_path):
    checks = run_all(Settings(data_dir=tmp_path, _env_file=None), None, 2, online=False)
    assert {c.name for c in checks} >= {"GPU", "ffmpeg", "Card set", "Disk", "Review"}


# --- live mode (pokepipe.live.preflight) ----------------------------------------------


def test_live_port_and_camera_checks():
    import socket

    from pokepipe.live.preflight import camera_listed, check_capture, check_port

    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert check_port(port).level == Level.FAIL
    assert check_port(port).level == Level.OK
    listing = '[dshow @ 0x1] "OBS Virtual Camera" (video)\n[dshow @ 0x1] "Mic" (audio)'
    assert camera_listed(listing) and not camera_listed('"OBS Virtual Camera" (audio)')
    win = check_capture(list_devices=lambda: listing, platform="win32")
    assert win.level == Level.OK
    none = check_capture(list_devices=lambda: '"USB Webcam" (video)', platform="win32")
    assert none.level == Level.WARN and "Start Virtual Camera" in none.detail


def test_live_chat_checks_say_what_to_do(tmp_path, monkeypatch):
    import pokepipe.live.preflight as lp

    s = Settings(data_dir=tmp_path, _env_file=None)
    monkeypatch.setattr(lp, "_has", lambda m: False)
    assert "tiktok-live" in lp.check_tiktok(s).detail
    assert "[twitch]" in lp.check_twitch(s, online=False).detail
    monkeypatch.setattr(lp, "_has", lambda m: True)
    assert "LIVE_TIKTOK_USER" in lp.check_tiktok(s).detail
    ok = lp.check_tiktok(s.model_copy(update={"live_tiktok_user": "@ash"}))
    assert ok.level == Level.OK and ok.detail.startswith("reads @ash ")
    assert "TWITCH_CLIENT_ID" in lp.check_twitch(s, online=False).detail
    s2 = s.model_copy(update={"twitch_client_id": "cid"})
    assert "twitch-login" in lp.check_twitch(s2, online=False).detail
    s2.twitch_token_path.parent.mkdir(parents=True)
    s2.twitch_token_path.write_text("{}")
    assert lp.check_twitch(s2, online=False).level == Level.OK


def test_live_obs_check_reports_recording_and_replay_buffer(tmp_path):
    from pokepipe.live.preflight import check_obs
    from tests.test_live_handoff import FakeObs

    s = Settings(data_dir=tmp_path, _env_file=None)
    fake = FakeObs(handlers={"GetRecordStatus": {"outputActive": False},
                             "GetReplayBufferStatus": {"outputActive": True}})
    c = check_obs(s, connect=fake)
    assert c.level == Level.OK and "not recording" in c.detail and "replay buffer on" in c.detail
    assert fake.closed
    bad = check_obs(s, connect=FakeObs(password="pw"))
    assert bad.level == Level.FAIL and "OBS_WEBSOCKET_PASSWORD" in bad.detail


def test_run_live_only_checks_what_was_asked(tmp_path, monkeypatch):
    import pokepipe.live.preflight as lp

    monkeypatch.setattr(lp, "check_gpu", lambda: lp.Check("GPU", Level.OK, "fake"))
    monkeypatch.setattr(lp, "check_capture", lambda: lp.Check("Capture", Level.OK, "fake"))
    s = Settings(data_dir=tmp_path, _env_file=None)
    names = [c.name for c in lp.run_live(s, None, [], obs=False, cohost=False, online=False)]
    assert names == ["GPU", "Capture", "Card set", "Overlay port"]
    names = [c.name for c in lp.run_live(s, None, ["twitch"], obs=True, cohost=True,
                                         online=False)]
    assert names[-2:] == ["Twitch chat", "Co-host"]  # OBS needs online
