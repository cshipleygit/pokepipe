"""Twitch sign-in and the two Helix calls live chat needs. The only module that knows
Twitch's URLs, field names and auth rules.

Path: Twitch's recommended chat integration (EventSub for reading, the Send Chat
Message API for writing) rather than IRC, which Twitch keeps running but no longer
develops.

- **Sign-in: device code flow**, made for apps without a browser redirect (a CLI).
  `live twitch-login` prints a code; the creator enters it at twitch.tv/activate on
  any device. The app is registered as a *public* client (no secret on the PC), so
  refresh tokens are single-use: every refresh returns a new one, which is saved.
  Tokens in `data/twitch/token.json` (gitignored), validated on start.
- **Scopes:** `user:read:chat` (receive chat over EventSub as this user) and
  `user:write:chat` (post replies as this user). The signed-in account can be the
  creator's own or a separate bot account.
- **Reading:** an EventSub WebSocket session subscribes to `channel.chat.message`
  (condition: the channel's `broadcaster_user_id` and the reader's `user_id`).
- **Writing:** `POST /helix/chat/messages`, at most 500 characters, optionally as a
  reply to a message (`reply_parent_message_id`). Twitch may drop a message (AutoMod,
  rate limits); the drop reason is returned, not raised.

Written from Twitch's documented API (2026-12), not yet run against Twitch: the first
`live twitch-login` and stream are the check.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests

ID = "https://id.twitch.tv/oauth2"
HELIX = "https://api.twitch.tv/helix"
EVENTSUB_WS = "wss://eventsub.wss.twitch.tv/ws"
SCOPES = ("user:read:chat", "user:write:chat")
DEVICE_GRANT = "urn:ietf:params:oauth:grant-type:device_code"
MAX_MESSAGE = 500
TIMEOUT = 15


class TwitchError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status  # HTTP status, when Twitch answered


class NotLoggedIn(TwitchError):
    pass


class Unauthorized(TwitchError):
    """401 from Helix: the access token expired or was revoked."""


@dataclass
class Token:
    access_token: str
    refresh_token: str
    expires_at: float
    scopes: list[str] = field(default_factory=list)
    login: str = ""
    user_id: str = ""

    @classmethod
    def from_response(cls, data: dict, now: float, previous: Token | None = None) -> Token:
        return cls(
            access_token=data["access_token"],
            refresh_token=data.get("refresh_token") or (previous.refresh_token
                                                        if previous else ""),
            expires_at=now + float(data.get("expires_in", 0)),
            scopes=list(data.get("scope") or (previous.scopes if previous else [])),
            login=previous.login if previous else "",
            user_id=previous.user_id if previous else "",
        )

    def can(self, scope: str) -> bool:
        return scope in self.scopes


class TokenStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> Token | None:
        if not self.path.exists():
            return None
        return Token(**json.loads(self.path.read_text(encoding="utf-8")))

    def save(self, token: Token) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(token), indent=2), encoding="utf-8")
        tmp.replace(self.path)


@dataclass(frozen=True)
class DeviceCode:
    device_code: str
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int


@dataclass(frozen=True)
class SendResult:
    sent: bool
    reason: str = ""


class TwitchApi:
    def __init__(self, client_id: str | None, store: TokenStore,
                 session: requests.Session | None = None,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if not client_id:
            raise NotLoggedIn("TWITCH_CLIENT_ID is not set: register an app (client type "
                              "Public) at dev.twitch.tv/console and put its Client ID in .env")
        self.client_id = client_id
        self.store = store
        self.http = session or requests.Session()
        self.clock = clock
        self.sleep = sleep
        self._token: Token | None = None
        # Chat replies and the EventSub session call from different threads, and a
        # public client's refresh token works once: only one thread may refresh.
        self._refresh_lock = threading.Lock()

    # --- sign-in ----------------------------------------------------------------------

    def start_device_login(self, scopes: tuple[str, ...] = SCOPES) -> DeviceCode:
        r = self.http.post(f"{ID}/device", data={"client_id": self.client_id,
                                                 "scopes": " ".join(scopes)}, timeout=TIMEOUT)
        data = _json(r, "device code request")
        return DeviceCode(data["device_code"], data["user_code"], data["verification_uri"],
                          int(data.get("expires_in", 1800)), int(data.get("interval", 5)))

    def wait_for_login(self, code: DeviceCode, scopes: tuple[str, ...] = SCOPES) -> Token:
        """Poll until the person enters the code (or it expires), then save the token."""
        interval = max(1, code.interval)
        deadline = self.clock() + code.expires_in
        while self.clock() < deadline:
            self.sleep(interval)
            r = self.http.post(f"{ID}/token", data={
                "client_id": self.client_id, "scopes": " ".join(scopes),
                "device_code": code.device_code, "grant_type": DEVICE_GRANT}, timeout=TIMEOUT)
            if r.ok:
                token = Token.from_response(r.json(), self.clock())
                return self._identify_and_save(token)
            message = _message(r)
            if message == "authorization_pending":
                continue
            if message == "slow_down":
                interval += 5
                continue
            raise TwitchError(f"Twitch sign-in failed: {message}")
        raise TwitchError("the sign-in code expired before it was entered")

    def _identify_and_save(self, token: Token) -> Token:
        info = self.validate(token)
        if info is None:
            raise TwitchError("Twitch returned a token it then refused")
        token.login, token.user_id = info.get("login", ""), str(info.get("user_id", ""))
        token.scopes = list(info.get("scopes") or token.scopes)
        self.store.save(token)
        self._token = token
        return token

    def validate(self, token: Token) -> dict | None:
        """GET /oauth2/validate: who the token is for and its scopes; None if invalid."""
        r = self.http.get(f"{ID}/validate",
                          headers={"Authorization": f"OAuth {token.access_token}"},
                          timeout=TIMEOUT)
        if r.status_code == 401:
            return None
        return _json(r, "token check")

    def refresh(self) -> Token:
        token = self._token or self.store.load()
        if token is None or not token.refresh_token:
            raise NotLoggedIn("not signed in to Twitch: run `pokepipe live twitch-login`")
        r = self.http.post(f"{ID}/token", data={
            "client_id": self.client_id, "grant_type": "refresh_token",
            "refresh_token": token.refresh_token}, timeout=TIMEOUT)
        if not r.ok:
            raise NotLoggedIn(f"Twitch sign-in expired ({_message(r)}): run "
                              "`pokepipe live twitch-login` again")
        new = Token.from_response(r.json(), self.clock(), previous=token)
        self.store.save(new)  # public clients: the old refresh token is now spent
        self._token = new
        return new

    def _refresh_unless_done(self, rejected: str) -> None:
        """Refresh after a 401, unless another thread already replaced that token."""
        with self._refresh_lock:
            if self._token is not None and self._token.access_token != rejected:
                return
            self.refresh()

    def token(self) -> Token:
        """A working token: loaded, validated, refreshed if Twitch refuses it."""
        token = self._token or self.store.load()
        if token is None:
            raise NotLoggedIn("not signed in to Twitch: run `pokepipe live twitch-login`")
        info = self.validate(token)
        if info is None:
            token = self.refresh()
            info = self.validate(token)
            if info is None:
                raise NotLoggedIn("Twitch refused a fresh token: run "
                                  "`pokepipe live twitch-login` again")
        token.login = info.get("login", token.login)
        token.user_id = str(info.get("user_id", token.user_id))
        token.scopes = list(info.get("scopes") or token.scopes)
        self._token = token
        return token

    # --- Helix ------------------------------------------------------------------------

    def _helix(self, method: str, path: str, **kw) -> requests.Response:
        """One retry after a refresh if the access token has expired."""
        for attempt in (1, 2):
            token = self._token or self.token()
            r = self.http.request(method, f"{HELIX}/{path}", timeout=TIMEOUT, headers={
                "Authorization": f"Bearer {token.access_token}", "Client-Id": self.client_id,
            }, **kw)
            if r.status_code != 401 or attempt == 2:
                return r
            self._refresh_unless_done(token.access_token)
        raise AssertionError("unreachable")

    def user(self, login: str) -> dict:
        r = self._helix("GET", "users", params={"login": login.lstrip("@").lower()})
        users = _json(r, "user lookup").get("data") or []
        if not users:
            raise TwitchError(f"no Twitch channel called {login!r}")
        return users[0]

    def subscribe_chat(self, session_id: str, broadcaster_id: str, user_id: str) -> None:
        r = self._helix("POST", "eventsub/subscriptions", json={
            "type": "channel.chat.message", "version": "1",
            "condition": {"broadcaster_user_id": broadcaster_id, "user_id": user_id},
            "transport": {"method": "websocket", "session_id": session_id},
        })
        _json(r, "chat subscription")

    def send_chat(self, broadcaster_id: str, sender_id: str, message: str,
                  reply_to: str | None = None) -> SendResult:
        body = {"broadcaster_id": broadcaster_id, "sender_id": sender_id,
                "message": message[:MAX_MESSAGE]}
        if reply_to:
            body["reply_parent_message_id"] = reply_to
        r = self._helix("POST", "chat/messages", json=body)
        data = (_json(r, "chat message").get("data") or [{}])[0]
        drop = data.get("drop_reason") or {}
        return SendResult(bool(data.get("is_sent")), drop.get("message") or drop.get("code") or "")


def _message(r: requests.Response) -> str:
    try:
        data = r.json()
    except ValueError:
        return f"HTTP {r.status_code}"
    return str(data.get("message") or data.get("error") or f"HTTP {r.status_code}")


def _json(r: requests.Response, what: str) -> dict:
    if r.status_code == 401:
        raise Unauthorized(f"Twitch refused the {what}: {_message(r)}", 401)
    if not r.ok:
        raise TwitchError(f"Twitch {what} failed: {_message(r)}", r.status_code)
    return r.json() if r.content else {}
