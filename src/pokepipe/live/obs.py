"""OBS over obs-websocket v5 (built into OBS 28+): recording and hit clips.

Protocol, per obsproject/obs-websocket `docs/generated/protocol.md` (checked
2026-12-14): the server opens with `Hello` (op 0, with an `authentication`
challenge + salt if a password is set); the client answers `Identify` (op 1:
`rpcVersion` 1, the auth string, `eventSubscriptions`); the server confirms with
`Identified` (op 2). Requests are op 6 (`requestType`, `requestId`, `requestData`),
answered by op 7 with `requestStatus.result` and `responseData`. Subscribing to no
events (0) keeps the socket quiet, so every message after Identify is a response.

What live mode uses it for:
- **Where the stream is in the recording.** `GetRecordStatus.outputDuration` at the
  moment live detection starts = the recording's time at stream time 0. The handoff
  uses it to place the dock's fixes on the recording (to within a few seconds).
- **Recording with the session** (`--obs-record`): `StartRecord` at the start,
  `StopRecord` at the end, which returns the file's path.
- **Clips of hits** (`--obs-clips`): a few seconds after a hit is named on stream,
  `SaveReplayBuffer`, then `GetLastReplayBufferReplay` for the file. The replay
  buffer's length is set in OBS (Settings → Output → Replay Buffer); 30 s catches the
  rip, the reveal and the reaction.

Enable the server in OBS: Tools → WebSocket Server Settings; the password goes in
`.env` as `OBS_WEBSOCKET_PASSWORD`. Needs `websockets`: `pip install -e .[live]`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel

RPC_VERSION = 1


class ObsError(RuntimeError):
    pass


def auth_string(password: str, salt: str, challenge: str) -> str:
    """base64(sha256(base64(sha256(password + salt)) + challenge)), per the protocol."""
    secret = base64.b64encode(hashlib.sha256((password + salt).encode()).digest()).decode()
    return base64.b64encode(hashlib.sha256((secret + challenge).encode()).digest()).decode()


class Socket(Protocol):
    def send(self, message: str) -> None: ...

    def recv(self, timeout: float | None = None) -> str: ...

    def close(self) -> None: ...


def websocket_connect(url: str) -> Socket:
    try:
        from websockets.sync.client import connect
    except ImportError as exc:
        raise ObsError("OBS control needs `websockets`: pip install -e .[live]") from exc
    try:
        return connect(url, open_timeout=5)
    except OSError as exc:
        raise ObsError(f"can't reach OBS at {url} ({exc}): is OBS open, with Tools → "
                       "WebSocket Server Settings → Enable turned on?") from exc


class ObsClient:
    def __init__(self, url: str = "ws://127.0.0.1:4455", password: str | None = None,
                 connect: Callable[[str], Socket] = websocket_connect,
                 timeout: float = 5.0) -> None:
        self.url = url
        self.password = password
        self.connect = connect
        self.timeout = timeout
        self._ws: Socket | None = None
        self._lock = threading.Lock()  # the recorder's worker and the main thread share it

    def _recv(self) -> dict:
        assert self._ws is not None
        return json.loads(self._ws.recv(timeout=self.timeout))

    def open(self) -> ObsClient:
        ws = self.connect(self.url)
        self._ws = ws
        hello = self._recv()
        if hello.get("op") != 0:
            raise ObsError(f"expected Hello from OBS, got op {hello.get('op')}")
        identify: dict = {"rpcVersion": RPC_VERSION, "eventSubscriptions": 0}
        challenge = (hello.get("d") or {}).get("authentication")
        if challenge:
            if not self.password:
                raise ObsError("OBS asks for a password: set OBS_WEBSOCKET_PASSWORD")
            identify["authentication"] = auth_string(self.password, challenge["salt"],
                                                     challenge["challenge"])
        ws.send(json.dumps({"op": 1, "d": identify}))
        try:
            reply = self._recv()
        except Exception as exc:  # OBS closes the socket on a wrong password
            raise ObsError("OBS refused the connection: check OBS_WEBSOCKET_PASSWORD") from exc
        if reply.get("op") != 2:
            raise ObsError(f"OBS didn't accept Identify (op {reply.get('op')})")
        return self

    def request(self, request_type: str, data: dict | None = None) -> dict:
        with self._lock:
            if self._ws is None:
                raise ObsError("not connected to OBS")
            rid = uuid.uuid4().hex
            body: dict = {"requestType": request_type, "requestId": rid}
            if data:
                body["requestData"] = data
            self._ws.send(json.dumps({"op": 6, "d": body}))
            while True:
                msg = self._recv()
                d = msg.get("d") or {}
                if msg.get("op") == 7 and d.get("requestId") == rid:
                    break
            status = d.get("requestStatus") or {}
            if not status.get("result"):
                raise ObsError(f"OBS {request_type} failed: "
                               f"{status.get('comment') or status.get('code')}")
            return d.get("responseData") or {}

    def close(self) -> None:
        with self._lock:
            if self._ws is not None:
                self._ws.close()
                self._ws = None


class Clip(BaseModel):
    reveal_id: int
    card_id: str
    name: str
    time: float  # stream time of the hit
    path: str


class ObsInfo(BaseModel):
    """`obs.json` in the session folder: what the handoff needs from OBS."""

    record_offset: float | None = None  # recording time at stream time 0, seconds
    recording: str | None = None  # file path, if we stopped the recording
    started_recording: bool = False
    clips: list[Clip] = []
    notes: list[str] = []


@dataclass
class ObsRecorder:
    client: ObsClient
    record: bool = False  # start/stop the recording with the session
    clips: bool = False  # save the replay buffer after hits
    clip_delay: float = 6.0  # seconds after the hit is named: keep the reaction
    log: Callable[[str], None] = print
    sleep: Callable[[float], None] = time.sleep
    info: ObsInfo = field(default_factory=ObsInfo)
    _queue: queue.Queue = field(default_factory=queue.Queue)
    _clipped: set[int] = field(default_factory=set)
    _worker: threading.Thread | None = None

    def start(self) -> ObsInfo:
        """Call right before live detection starts (stream time 0)."""
        status = self.client.request("GetRecordStatus")
        if not status.get("outputActive") and self.record:
            self.client.request("StartRecord")
            self.info.started_recording = True
            for _ in range(20):  # recording starts asynchronously
                status = self.client.request("GetRecordStatus")
                if status.get("outputActive"):
                    break
                self.sleep(0.25)
        if status.get("outputActive"):
            self.info.record_offset = round(float(status.get("outputDuration") or 0) / 1000, 3)
            self.log(f"OBS: recording, stream starts at {self.info.record_offset:.1f}s in it")
        else:
            self._note("OBS isn't recording: the handoff will need --recording")
        if self.clips:
            if not self.client.request("GetReplayBufferStatus").get("outputActive"):
                try:
                    self.client.request("StartReplayBuffer")
                except ObsError as exc:
                    self._note(f"no hit clips: {exc} (turn on Replay Buffer in OBS: "
                               "Settings → Output)")
                    self.clips = False
            if self.clips:
                self._worker = threading.Thread(target=self._clip_loop, daemon=True,
                                                name="obs-clips")
                self._worker.start()
        return self.info

    def on_event(self, event) -> None:
        """Bus listener: queue a clip for each hit the first time it's named."""
        from pokepipe.live.events import RevealEvent

        if (self.clips and isinstance(event, RevealEvent) and event.hit and event.trusted
                and not event.repeat and not event.rejected and event.id not in self._clipped):
            self._clipped.add(event.id)
            self._queue.put(event)

    def _clip_loop(self) -> None:
        while True:
            event = self._queue.get()
            if event is None:
                return
            self.sleep(self.clip_delay)
            try:
                self.client.request("SaveReplayBuffer")
                self.sleep(1.0)  # the file is written after the request returns
                path = self.client.request("GetLastReplayBufferReplay").get("savedReplayPath")
            except ObsError as exc:
                self._note(f"clip of {event.name} failed: {exc}")
                continue
            if path:
                self.info.clips.append(Clip(reveal_id=event.id, card_id=event.card_id,
                                            name=event.name, time=event.time, path=path))
                self.log(f"OBS: saved a clip of {event.name} → {path}")

    def stop(self) -> ObsInfo:
        if self._worker is not None:
            self._queue.put(None)
            self._worker.join(timeout=self.clip_delay + 10)
        if self.info.started_recording:
            try:
                self.info.recording = self.client.request("StopRecord").get("outputPath")
                self.log(f"OBS: recording saved → {self.info.recording}")
            except ObsError as exc:
                self._note(f"couldn't stop the recording: {exc}")
        return self.info

    def _note(self, text: str) -> None:
        self.info.notes.append(text)
        self.log(f"OBS: {text}")
