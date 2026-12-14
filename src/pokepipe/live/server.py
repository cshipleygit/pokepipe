"""Web server for the live overlays (OBS browser sources) and the streamer's dock.

Listens on 127.0.0.1 only: OBS runs on the same PC, and nothing here needs the network.
Pages are platform-neutral. OBS draws them into the video, so the same overlay is on
every platform the stream goes to.

- `/overlay?widgets=alert,pack,progress,chat&layout=vertical|horizontal` (transparent)
- `/dock`: what the stream didn't name, for the streamer (an OBS custom dock)
- `/api/state`: the current snapshot; `/events?since=N`: server-sent events after N
- `/cards/<id>.png`: reference scans of the set's cards
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from pokepipe.live.bus import EventBus

STATIC_DIR = Path(__file__).parent / "static"
NO_CACHE = {"Cache-Control": "no-cache"}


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


def create_app(bus: EventBus, image_path: Callable[[str], Path], card_ids: set[str]) -> FastAPI:
    """`image_path` maps a card id to its scan (`SetCache.image_path`)."""
    app = FastAPI(title="pokepipe live", docs_url=None, redoc_url=None)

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

    @app.get("/cards/{card_id}.png")
    def card_image(card_id: str):
        # Only ids from the set's checklist, so the path can't leave the images folder.
        if card_id not in card_ids or not (path := image_path(card_id)).is_file():
            raise HTTPException(404, "no such card image")
        return FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
