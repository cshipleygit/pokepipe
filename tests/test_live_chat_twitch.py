"""Twitch chat: sign-in and Helix calls (HTTP mocked with `responses`), EventSub message
handling (pure), and the session loop with scripted fake sockets. No network."""

from __future__ import annotations

import asyncio
import json
import threading
from urllib.parse import parse_qs

import pytest
import responses

from pokepipe.live.chat import ChatMessage, ChatOptions, ChatSetupError, make_adapters
from pokepipe.live.chat_twitch import TwitchChat, classify
from pokepipe.live.twitch_api import (
    DEVICE_GRANT,
    HELIX,
    ID,
    DeviceCode,
    NotLoggedIn,
    Token,
    TokenStore,
    TwitchApi,
    TwitchError,
)

SCOPES = ["user:read:chat", "user:write:chat"]


def form(call) -> dict:
    return {k: v[0] for k, v in parse_qs(call.request.body).items()}


def saved_token(tmp_path, **kw) -> TokenStore:
    store = TokenStore(tmp_path / "twitch" / "token.json")
    store.save(Token(**{"access_token": "old", "refresh_token": "r1", "expires_at": 0,
                        "scopes": SCOPES, "login": "ashk", "user_id": "42", **kw}))
    return store


def api(tmp_path, store=None) -> TwitchApi:
    return TwitchApi("cid", store or TokenStore(tmp_path / "t.json"), clock=lambda: 1000.0,
                     sleep=lambda s: None)


# --- sign-in --------------------------------------------------------------------------


@responses.activate
def test_device_login_polls_until_entered_then_saves_who_signed_in(tmp_path):
    responses.post(f"{ID}/device", json={
        "device_code": "dev1", "user_code": "ABCD-EFGH", "expires_in": 1800, "interval": 5,
        "verification_uri": "https://www.twitch.tv/activate?public=true&device-code=ABCDEFGH"})
    responses.post(f"{ID}/token", status=400,
                   json={"status": 400, "message": "authorization_pending"})
    responses.post(f"{ID}/token", status=400, json={"status": 400, "message": "slow_down"})
    responses.post(f"{ID}/token", json={"access_token": "a1", "refresh_token": "r1",
                                        "expires_in": 14000, "scope": SCOPES})
    responses.get(f"{ID}/validate", json={"login": "ashk", "user_id": "42", "scopes": SCOPES})
    slept = []
    t = TwitchApi("cid", TokenStore(tmp_path / "t.json"), clock=lambda: 1000.0,
                  sleep=slept.append)
    code = t.start_device_login()
    assert code.user_code == "ABCD-EFGH"
    assert form(responses.calls[0]) == {"client_id": "cid",
                                        "scopes": "user:read:chat user:write:chat"}
    token = t.wait_for_login(code)
    assert (token.login, token.user_id, token.access_token) == ("ashk", "42", "a1")
    assert slept == [5, 5, 10]  # slow_down adds 5 s
    poll = form(responses.calls[1])
    assert poll["grant_type"] == DEVICE_GRANT and poll["device_code"] == "dev1"
    assert "client_secret" not in poll  # public client: no secret on the PC
    assert TokenStore(tmp_path / "t.json").load().refresh_token == "r1"


@responses.activate
def test_device_login_reports_a_refusal_and_an_expired_code(tmp_path):
    responses.post(f"{ID}/token", status=400, json={"status": 400, "message": "access_denied"})
    with pytest.raises(TwitchError, match="access_denied"):
        api(tmp_path).wait_for_login(DeviceCode("d", "U", "https://x", 60, 5))
    now = [0.0]

    def sleep(s):
        now[0] += s

    t = TwitchApi("cid", TokenStore(tmp_path / "t.json"), clock=lambda: now[0], sleep=sleep)
    responses.replace(responses.POST, f"{ID}/token", status=400,
                      json={"status": 400, "message": "authorization_pending"})
    with pytest.raises(TwitchError, match="expired"):
        t.wait_for_login(DeviceCode("d", "U", "https://x", 12, 5))


def test_no_client_id_explains_the_setup(tmp_path):
    with pytest.raises(NotLoggedIn, match="Public"):
        TwitchApi(None, TokenStore(tmp_path / "t.json"))


@responses.activate
def test_an_expired_token_is_refreshed_and_the_new_refresh_token_saved(tmp_path):
    store = saved_token(tmp_path)
    responses.get(f"{ID}/validate", status=401, json={"status": 401, "message": "invalid"})
    responses.post(f"{ID}/token", json={"access_token": "a2", "refresh_token": "r2",
                                        "expires_in": 14000, "scope": SCOPES})
    responses.get(f"{ID}/validate", json={"login": "ashk", "user_id": "42", "scopes": SCOPES})
    token = api(tmp_path, store).token()
    assert token.access_token == "a2"
    refresh = form(responses.calls[1])
    assert refresh == {"client_id": "cid", "grant_type": "refresh_token", "refresh_token": "r1"}
    assert store.load().refresh_token == "r2"  # single-use: the new one is kept


@responses.activate
def test_a_refused_refresh_asks_to_sign_in_again(tmp_path):
    store = saved_token(tmp_path)
    responses.get(f"{ID}/validate", status=401, json={"status": 401, "message": "invalid"})
    responses.post(f"{ID}/token", status=400, json={"status": 400,
                                                    "message": "Invalid refresh token"})
    with pytest.raises(NotLoggedIn, match="twitch-login"):
        api(tmp_path, store).token()
    with pytest.raises(NotLoggedIn, match="twitch-login"):
        api(tmp_path).token()  # never signed in


# --- Helix ----------------------------------------------------------------------------


def _signed_in(tmp_path) -> TwitchApi:
    t = api(tmp_path, saved_token(tmp_path, access_token="a1"))
    t._token = t.store.load()
    return t


@responses.activate
def test_send_chat_replies_in_thread_and_reports_drops(tmp_path):
    t = _signed_in(tmp_path)
    responses.post(f"{HELIX}/chat/messages", json={"data": [{"message_id": "m", "is_sent": True}]})
    responses.post(f"{HELIX}/chat/messages", json={"data": [{
        "message_id": "", "is_sent": False,
        "drop_reason": {"code": "msg_rejected", "message": "held by AutoMod"}}]})
    assert t.send_chat("1", "42", "x" * 600, reply_to="abc").sent
    body = json.loads(responses.calls[0].request.body)
    assert body == {"broadcaster_id": "1", "sender_id": "42", "message": "x" * 500,
                    "reply_parent_message_id": "abc"}
    headers = responses.calls[0].request.headers
    assert headers["Authorization"] == "Bearer a1" and headers["Client-Id"] == "cid"
    dropped = t.send_chat("1", "42", "hi")
    assert not dropped.sent and dropped.reason == "held by AutoMod"
    assert "reply_parent_message_id" not in json.loads(responses.calls[1].request.body)


@responses.activate
def test_helix_refreshes_once_on_401_and_retries(tmp_path):
    t = _signed_in(tmp_path)
    responses.post(f"{HELIX}/eventsub/subscriptions", status=401,
                   json={"status": 401, "message": "Invalid OAuth token"})
    responses.post(f"{ID}/token", json={"access_token": "a2", "refresh_token": "r2",
                                        "expires_in": 100, "scope": SCOPES})
    responses.post(f"{HELIX}/eventsub/subscriptions", status=202, json={"data": [{}]})
    t.subscribe_chat("sess1", "1", "42")
    sub = json.loads(responses.calls[2].request.body)
    assert sub == {"type": "channel.chat.message", "version": "1",
                   "condition": {"broadcaster_user_id": "1", "user_id": "42"},
                   "transport": {"method": "websocket", "session_id": "sess1"}}
    assert responses.calls[2].request.headers["Authorization"] == "Bearer a2"


def test_a_token_another_thread_refreshed_is_not_refreshed_again(tmp_path):
    t = _signed_in(tmp_path)
    t._token.access_token = "already-new"
    t.refresh = lambda: pytest.fail("refreshed twice")  # type: ignore[method-assign]
    t._refresh_unless_done("a1")


@responses.activate
def test_user_lookup_and_unknown_channels(tmp_path):
    t = _signed_in(tmp_path)
    responses.get(f"{HELIX}/users", json={"data": [{"id": "7", "login": "misty"}]})
    responses.get(f"{HELIX}/users", json={"data": []})
    assert t.user("@Misty")["id"] == "7"
    assert responses.calls[0].request.params == {"login": "misty"}
    with pytest.raises(TwitchError, match="no Twitch channel"):
        t.user("nobody")


# --- EventSub messages ----------------------------------------------------------------


def welcome(session="s1", keepalive=10):
    return {"metadata": {"message_id": f"w-{session}", "message_type": "session_welcome"},
            "payload": {"session": {"id": session, "status": "connected",
                                    "keepalive_timeout_seconds": keepalive}}}


def chat(text, user="Misty", mid="n1", msg_id="m1"):
    return {"metadata": {"message_id": mid, "message_type": "notification",
                         "subscription_type": "channel.chat.message"},
            "payload": {"subscription": {"type": "channel.chat.message"},
                        "event": {"chatter_user_login": user.lower(), "chatter_user_name": user,
                                  "message_id": msg_id, "message": {"text": text}}}}


def keepalive(mid):
    return {"metadata": {"message_id": mid, "message_type": "session_keepalive"}, "payload": {}}


def reconnect(url, mid="rc"):
    return {"metadata": {"message_id": mid, "message_type": "session_reconnect"},
            "payload": {"session": {"id": "s1", "reconnect_url": url}}}


def revoked(mid="rv"):
    return {"metadata": {"message_id": mid, "message_type": "revocation"},
            "payload": {"subscription": {"type": "channel.chat.message",
                                         "status": "authorization_revoked"}}}


def test_classify_reads_every_message_type():
    w = classify(welcome("abc", 30))
    assert (w.kind, w.session_id, w.keepalive) == ("welcome", "abc", 30.0)
    assert classify(welcome("abc", 0)).keepalive == 0.0
    c = classify(chat("!progress"))
    assert c.kind == "chat" and c.chat == ChatMessage("twitch", "Misty", "!progress", "m1")
    assert classify(keepalive("k")).kind == "keepalive"
    assert classify(reconnect("wss://x")).url == "wss://x"
    assert classify(revoked()).reason == "authorization_revoked"
    assert classify({"metadata": {"message_type": "notification"},
                     "payload": {"subscription": {"type": "channel.follow"}}}).kind == "other"
    assert classify({}).kind == "other"


# --- the session loop -----------------------------------------------------------------


class FakeSocket:
    def __init__(self, script):
        self.queue: asyncio.Queue = asyncio.Queue()
        for item in script:
            self.queue.put_nowait(item)
        self.closed = False

    async def recv(self):
        item = await self.queue.get()  # an empty script stays silent (keepalive test)
        if isinstance(item, BaseException):
            raise item
        return json.dumps(item)

    async def close(self):
        self.closed = True


class FakeApi:
    def __init__(self, scopes=SCOPES, login="ashk"):
        self.tok = Token("a", "r", 0, list(scopes), login, "42")
        self.subscribed: list[tuple] = []
        self.sent: list[tuple] = []

    def token(self):
        return self.tok

    def user(self, login):
        if login == "nobody":
            raise TwitchError("no Twitch channel called 'nobody'", 400)
        return {"id": "7"}

    def subscribe_chat(self, session_id, broadcaster_id, user_id):
        self.subscribed.append((session_id, broadcaster_id, user_id))

    def send_chat(self, broadcaster_id, sender_id, message, reply_to=None):
        from pokepipe.live.twitch_api import SendResult

        self.sent.append((broadcaster_id, sender_id, message, reply_to))
        return SendResult(True)


def run_chat_until(chat_: TwitchChat, n: int, timeout=5.0) -> list[ChatMessage]:
    got, done = [], threading.Event()

    def read():
        for msg in chat_.messages():
            got.append(msg)
            if len(got) == n:
                break
        done.set()

    threading.Thread(target=read, daemon=True).start()
    done.wait(timeout)
    chat_.stop.set()
    return got


def make(scripts, api_=None, **kw):
    sockets, urls = [], []

    async def connect(url):
        urls.append(url)
        sock = FakeSocket(scripts.pop(0) if scripts else [])
        sockets.append(sock)
        return sock

    logs = []
    c = TwitchChat(api_ or FakeApi(), connect=connect, log=logs.append, url="wss://start",
                   retry_seconds=0.01, **kw)
    return c, sockets, urls, logs


def test_welcome_subscribes_and_chat_flows_without_duplicates():
    fake = FakeApi()
    c, sockets, _, logs = make([[welcome("s1"), chat("!progress"), chat("!progress"),
                                 keepalive("k1"), chat("!pulls", mid="n2", msg_id="m2")]], fake)
    got = run_chat_until(c, 2)
    assert [m.text for m in got] == ["!progress", "!pulls"]  # the repeat delivery dropped
    assert fake.subscribed == [("s1", "42", "42")]  # own channel: broadcaster = reader
    assert c.can_reply and "reading #ashk as ashk" in logs[0]
    c.reply("Sparks: 4/6 cards", got[0])
    assert fake.sent == [("42", "42", "Sparks: 4/6 cards", "m1")]


def test_another_channel_is_looked_up():
    fake = FakeApi()
    c, *_ = make([[welcome("s1"), chat("!card pika")]], fake, channel="#Misty")
    run_chat_until(c, 1)
    assert fake.subscribed == [("s1", "7", "42")]


def test_a_silent_socket_is_replaced_and_resubscribed():
    fake = FakeApi()
    c, sockets, urls, logs = make([[welcome("s1", keepalive=1)],
                                   [welcome("s2"), chat("!pulls")]], fake, keepalive_slack=0.3)
    got = run_chat_until(c, 1)
    assert [m.text for m in got] == ["!pulls"]
    assert urls == ["wss://start", "wss://start"] and sockets[0].closed
    assert [s for s, *_ in fake.subscribed] == ["s1", "s2"]
    assert any("no message or keepalive" in line for line in logs)


def test_session_reconnect_moves_without_resubscribing():
    fake = FakeApi()
    c, sockets, urls, _ = make([[welcome("s1"), reconnect("wss://moved")],
                                [welcome("s1b"), chat("!progress")]], fake)
    got = run_chat_until(c, 1)
    assert [m.text for m in got] == ["!progress"]
    assert urls == ["wss://start", "wss://moved"] and sockets[0].closed
    assert fake.subscribed == [("s1", "42", "42")]  # subscriptions carry over


def test_a_closed_socket_retries_from_the_start():
    fake = FakeApi()
    c, _, urls, logs = make([[welcome("s1"), ConnectionError("reset")],
                             [welcome("s2"), chat("!pulls")]], fake)
    assert [m.text for m in run_chat_until(c, 1)] == ["!pulls"]
    assert urls == ["wss://start", "wss://start"]
    assert any("ConnectionError: reset" in line for line in logs)


def test_revocation_and_setup_problems_stop_twitch_chat():
    c, _, urls, logs = make([[welcome("s1"), revoked()]])
    assert run_chat_until(c, 1) == [] and urls == ["wss://start"]
    assert "authorization_revoked" in logs[-1]

    c, _, urls, logs = make([], FakeApi(scopes=["user:write:chat"]))
    assert run_chat_until(c, 1) == [] and urls == [] and "user:read:chat" in logs[-1]

    c, _, urls, logs = make([], channel="nobody")
    assert run_chat_until(c, 1) == [] and "no Twitch channel" in logs[-1]


def test_read_only_without_the_write_scope():
    c, _, _, logs = make([[welcome("s1"), chat("!pulls")]], FakeApi(scopes=["user:read:chat"]))
    run_chat_until(c, 1)
    assert not c.can_reply and "read-only" in logs[0]


def test_stop_closes_the_socket():
    c, sockets, _, _ = make([[welcome("s1")]])
    ended = threading.Event()

    def read():
        list(c.messages())
        ended.set()

    threading.Thread(target=read, daemon=True).start()
    for _ in range(100):
        if sockets:
            break
        threading.Event().wait(0.02)
    c.stop.set()
    assert ended.wait(5) and sockets[0].closed


# --- registry -------------------------------------------------------------------------


def test_twitch_needs_a_client_id_and_a_sign_in(tmp_path):
    path = tmp_path / "twitch" / "token.json"
    with pytest.raises(ChatSetupError, match="TWITCH_CLIENT_ID"):
        make_adapters("twitch", ChatOptions(twitch_token_path=path))
    with pytest.raises(ChatSetupError, match="twitch-login"):
        make_adapters("twitch", ChatOptions(twitch_client_id="cid", twitch_token_path=path))
    saved_token(tmp_path)
    (adapter,) = make_adapters("twitch", ChatOptions(twitch_client_id="cid",
                                                     twitch_token_path=path,
                                                     twitch_channel="#misty"))
    assert adapter.platform == "twitch" and adapter.channel == "misty"
