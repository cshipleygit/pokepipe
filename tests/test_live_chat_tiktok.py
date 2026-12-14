"""TikTok LIVE chat adapter with a fake connection: no network, no TikTokLive needed."""

from __future__ import annotations

import asyncio
import threading

import pytest

from pokepipe.live.chat import ChatOptions, ChatSetupError, ConsoleChat, make_adapters
from pokepipe.live.chat_tiktok import Fatal, TikTokChat, explain


class UserOfflineError(Exception):  # same name as the library's, which `explain` keys on
    pass


class FakeConnection:
    """Scripted rooms: each connect pops one script. A script is a list of comments
    to send then end, an exception to raise, or "hold" to stay open until closed."""

    def __init__(self, scripts: list) -> None:
        self.scripts = scripts
        self.calls: list[str] = []
        self.closed = 0

    def __call__(self, unique_id, on_comment, on_connect, sign_api_key):
        self.calls.append(unique_id)
        script = self.scripts.pop(0) if self.scripts else "hold"
        outer = self

        class Conn:
            async def run(self):
                if isinstance(script, BaseException):
                    raise script
                on_connect()
                if script == "hold":
                    await asyncio.Event().wait()
                for user, text in script:
                    on_comment(user, text)
                    await asyncio.sleep(0)

            async def close(self):
                outer.closed += 1

        return Conn()


def collect(chat: TikTokChat, n: int, timeout: float = 5.0) -> list:
    out = []
    done = threading.Event()

    def read():
        for msg in chat.messages():
            out.append(msg)
            if len(out) == n:
                done.set()
                return
        done.set()

    threading.Thread(target=read, daemon=True).start()
    done.wait(timeout)
    chat.stop.set()
    return out


def test_comments_become_chat_messages_and_offline_is_retried_quietly():
    logs = []
    fake = FakeConnection([UserOfflineError("offline"), UserOfflineError("offline"),
                           [("Misty", "!progress"), ("Brock", "  "), ("Brock", "!pulls")]])
    chat = TikTokChat("@ashk", log=logs.append, retry_seconds=0.01, connect=fake)
    msgs = collect(chat, 2)
    assert [(m.platform, m.user, m.text) for m in msgs] == [
        ("tiktok", "Misty", "!progress"), ("tiktok", "Brock", "!pulls")]
    assert fake.calls[:3] == ["ashk"] * 3  # the @ is dropped
    assert logs[0] == "TikTok chat: not live yet; retrying in 0s"  # once, not every retry
    assert logs[1] == "TikTok chat: connected to @ashk"
    assert not chat.can_reply


def test_stop_closes_an_open_connection_and_ends_messages():
    fake = FakeConnection(["hold"])
    chat = TikTokChat("ashk", log=lambda _: None, connect=fake)
    ended = threading.Event()

    def read():
        list(chat.messages())
        ended.set()

    threading.Thread(target=read, daemon=True).start()
    for _ in range(50):
        if fake.calls:
            break
        threading.Event().wait(0.02)
    chat.stop.set()
    assert ended.wait(5) and fake.closed == 1


def test_a_fatal_error_ends_the_chat_without_retrying():
    logs = []
    fake = FakeConnection([Fatal("no TikTok user 'nobody'")])
    chat = TikTokChat("nobody", log=logs.append, retry_seconds=0.01, connect=fake)
    assert collect(chat, 1) == []
    assert fake.calls == ["nobody"] and "no TikTok user" in logs[-1]


def test_explain_names_the_common_failures():
    assert explain(UserOfflineError()) == "not live yet"
    rate = type("SignatureRateLimitError", (Exception,), {})()
    assert "TIKTOK_SIGN_API_KEY" in explain(rate)
    assert explain(ValueError("boom")) == "ValueError: boom"


def test_make_adapters_parses_the_list_and_checks_setup():
    assert make_adapters("none", ChatOptions()) == []
    assert make_adapters("", ChatOptions()) == []
    both = make_adapters("tiktok, console,console", ChatOptions(tiktok_user="@ashk"))
    assert [a.platform for a in both] == ["tiktok", "console"]
    assert isinstance(both[1], ConsoleChat)
    with pytest.raises(ChatSetupError, match="@handle"):
        make_adapters("tiktok", ChatOptions())
    with pytest.raises(ChatSetupError, match="unknown chat youtube"):
        make_adapters("youtube", ChatOptions())


def test_display_name_prefers_the_nickname_then_the_handle():
    from types import SimpleNamespace as NS

    from pokepipe.live.chat_tiktok import display_name

    assert display_name(NS(nickname="Misty", display_id="misty01")) == "Misty"
    assert display_name(NS(nickname="", display_id="brock")) == "brock"
    assert display_name(NS(nick_name="Ash", unique_id="ash")) == "Ash"  # older releases
    assert display_name(None) == "viewer" and display_name(NS()) == "viewer"


def test_real_library_events_reach_the_adapter():
    """Runs only with the extra installed: guards against TikTokLive renaming things."""
    pytest.importorskip("TikTokLive")
    from TikTokLive.events import CommentEvent, ConnectEvent
    from TikTokLive.proto.custom_proto import ExtendedUser

    from pokepipe.live.chat_tiktok import TikTokLiveConnection

    got, connected = [], []
    conn = TikTokLiveConnection("someone", lambda u, t: got.append((u, t)),
                                lambda: connected.append(True), None)
    events = [CommentEvent(user=ExtendedUser(nickname="Misty", display_id="misty01"),
                           content="!progress"),
              CommentEvent(user=ExtendedUser(display_id="brock"), content="!pulls")]

    async def deliver():
        for handler in conn.client.listeners(CommentEvent.get_type()):
            for event in events:
                await handler(event)
        for handler in conn.client.listeners(ConnectEvent.get_type()):
            await handler(None)

    asyncio.run(deliver())
    assert got == [("Misty", "!progress"), ("brock", "!pulls")] and connected == [True]
