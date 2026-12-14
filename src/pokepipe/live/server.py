"""Web server for the live overlays (OBS browser sources) and the streamer's dock.

Listens on 127.0.0.1 only: OBS runs on the same PC, and nothing here needs the network.
Pages are platform-neutral. OBS draws them into the video, so the same overlay is on
every platform the stream goes to.

- `/overlay?widgets=alert,pack,progress,chat&layout=vertical|horizontal` (transparent)
- `/dock`: what the stream didn't name, for the streamer (an OBS custom dock)
- `/api/state`: the current snapshot; `/events?since=N`: server-sent events after N
- `/cards/<id>.png`: reference scans of the set's cards
- `POST /api/reveals/<id>/fix`: the dock's corrections, queued for the engine
- `POST /api/poll`, `POST /api/poll/close`: chat polls started from the dock

Writes need the `X-Pokepipe: 1` header, as in the control room: a web page on another
site can't add it without a CORS preflight this server never approves, so a page open
in the PC's browser can't send fixes to this loopback-only server.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pokepipe.cards.models import Card
from pokepipe.live.bus import EventBus
from pokepipe.live.tracker import Fix

STATIC_DIR = Path(__file__).parent / "static"
NO_CACHE = {"Cache-Control": "no-cache"}
CSRF_HEADER = "x-pokepipe"


class PollBody(BaseModel):
    question: str
    options: list[str]


class FixBody(BaseModel):
    action: Literal["confirm", "change", "reject"]
    card_id: str | None = None


async def event_stream(bus: EventBus, since: int,
                       disconnected: Callable[[], Awaitable[bool]],
                       keepalive: float = 15.0) -> AsyncIterator[str]:
    """SSE lines: everything after `since` from history, then live events. Subscribes
    before reading history so nothing published in between is lost."""
    queue = bus.subscribe()
    try:
        last = since
        for env in bus.since(since):
            last = env.seq
            yield f"id: {env.seq}\ndata: {env.model_dump_json()}\n\n"
        while not await disconnected():
            try:
                env = await asyncio.wait_for(queue.get(), timeout=keepalive)
            except TimeoutError:
                yield ": keep-alive\n\n"
                continue
            if env.seq > last:
                last = env.seq
                yield f"id: {env.seq}\ndata: {env.model_dump_json()}\n\n"
    finally:
        bus.unsubscribe(queue)


def create_app(bus: EventBus, image_path: Callable[[str], Path], cards: dict[str, Card],
               on_fix: Callable[[Fix], None] | None = None,
               cohost_dir: Path | None = None, poll=None) -> FastAPI:
    """`image_path` maps a card id to its scan (`SetCache.image_path`); `on_fix` queues
    a dock correction for the engine (None: fixes are refused)."""
    app = FastAPI(title="pokepipe live", docs_url=None, redoc_url=None)
    card_ids = set(cards)
    card_list = sorted(
        ({"id": c.id, "name": c.name, "number": c.number, "rarity": c.rarity}
         for c in cards.values()), key=lambda c: (c["name"], c["number"]))

    def page(name: str) -> FileResponse:
        return FileResponse(STATIC_DIR / name, headers=NO_CACHE)

    @app.get("/")
    def index():
        return page("index.html")

    @app.get("/overlay")
    def overlay():
        return page("overlay.html")

    @app.get("/dock")
    def dock():
        return page("dock.html")

    @app.get("/api/state")
    def state():
        return JSONResponse(bus.snapshot().model_dump(mode="json"), headers=NO_CACHE)

    @app.get("/events")
    async def events(request: Request, since: int = 0):
        return StreamingResponse(
            event_stream(bus, since, request.is_disconnected),
            media_type="text/event-stream",
            headers={**NO_CACHE, "X-Accel-Buffering": "no"},
        )

    @app.get("/api/cards")
    def card_choices():
        """The set's checklist, for the dock's "it's another card" picker."""
        return card_list

    @app.post("/api/reveals/{reveal_id}/fix", status_code=202)
    def fix(reveal_id: int, body: FixBody, request: Request):
        if request.headers.get(CSRF_HEADER) != "1":
            raise HTTPException(403, "missing X-Pokepipe header")
        if on_fix is None:
            raise HTTPException(409, "this session doesn't take fixes")
        snap = bus.snapshot()
        if snap.status.state == "ended":
            raise HTTPException(409, "the session has ended: fix it in the review")
        if reveal_id not in snap.reveals:
            raise HTTPException(404, "no such card showing")
        if body.action == "change" and body.card_id not in card_ids:
            raise HTTPException(422, "pick a card from this set")
        on_fix(Fix(reveal_id, body.action, body.card_id if body.action == "change" else None))
        return {"queued": True}

    @app.get("/cards/{card_id}.png")
    def card_image(card_id: str):
        # Only ids from the set's checklist, so the path can't leave the images folder.
        if card_id not in card_ids or not (path := image_path(card_id)).is_file():
            raise HTTPException(404, "no such card image")
        return FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    def _writable(request: Request) -> None:
        if request.headers.get(CSRF_HEADER) != "1":
            raise HTTPException(403, "missing X-Pokepipe header")
        if poll is None:
            raise HTTPException(409, "polls need a chat: start `live run` with --chat")

    @app.post("/api/poll", status_code=201)
    def start_poll(body: PollBody, request: Request):
        from pokepipe.live.polls import PollError

        _writable(request)
        try:
            return poll.start(body.question, body.options).model_dump()
        except PollError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/poll/close")
    def close_poll(request: Request):
        from pokepipe.live.polls import PollError

        _writable(request)
        try:
            return poll.close().model_dump()
        except PollError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/cohost/{name}")
    def cohost_audio(name: str):
        from pokepipe.live.cohost import SAFE_NAME

        # Only names the co-host writes (NNN-card-id.mp3), so the path stays in its folder.
        if cohost_dir is None or not SAFE_NAME.match(name) or \
                not (path := cohost_dir / name).is_file():
            raise HTTPException(404, "no such line")
        return FileResponse(path, media_type="audio/mpeg")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
