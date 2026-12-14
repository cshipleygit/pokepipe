"""Root CLI. Each pipeline stage registers its own sub-command group."""

import sys
from typing import TextIO

import typer

from pokepipe.cards.cli import app as cards_app
from pokepipe.collection.cli import app as collection_app
from pokepipe.control.cli import app as ui_app
from pokepipe.detection.cli import app as detect_app
from pokepipe.live.cli import app as live_app
from pokepipe.mcp_server.cli import app as mcp_app
from pokepipe.narration.cli import app as narrate_app
from pokepipe.ocr.cli import app as ocr_app
from pokepipe.pricefind.cli import app as prices_app
from pokepipe.recover.cli import app as recover_app
from pokepipe.render.cli import app as render_app
from pokepipe.review.cli import app as review_app
from pokepipe.tiktok.cli import app as tiktok_app
from pokepipe.watch.cli import app as watch_app


def use_utf8(*streams: TextIO) -> None:
    """Switch console streams to UTF-8 so card names (Pokémon, Nidoran♀) and arrows
    print anywhere.

    On Windows, Python encodes stdout with the console's code page (cp1252) when it
    is piped or run from Git Bash, and any character outside it raised
    UnicodeEncodeError mid-command (seen on `tiktok status`). Unencodable characters
    are replaced rather than raised, so output can never crash a command.
    """
    for stream in streams:
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


use_utf8(sys.stdout, sys.stderr)

app = typer.Typer(help="Pokémon pack-opening → TikTok shorts pipeline.", no_args_is_help=True)
app.add_typer(cards_app, name="cards")
app.add_typer(detect_app, name="detect")
app.add_typer(recover_app, name="recover")
app.add_typer(review_app, name="review")
app.add_typer(collection_app, name="collection")
app.add_typer(prices_app, name="prices")
app.add_typer(narrate_app, name="narrate")
app.add_typer(render_app, name="render")
app.add_typer(watch_app, name="watch")
app.add_typer(tiktok_app, name="tiktok")
app.add_typer(ui_app, name="ui")
app.add_typer(mcp_app, name="mcp")
app.add_typer(ocr_app, name="ocr")
app.add_typer(live_app, name="live")



@app.command()
def preflight(
    set_id: str = typer.Option(None, "--set", help="the set you're about to open"),
    videos: int = typer.Option(3, help="how many videos you plan to record"),
    online: bool = typer.Option(True, "--online/--offline", help="check the API keys too"),
    live: bool = typer.Option(False, "--live", help="check a livestream setup instead"),
    chat: str = typer.Option(None, help="With --live: chats to check (default LIVE_CHAT)"),
    obs: bool = typer.Option(False, "--obs", help="With --live: check OBS's WebSocket"),
    cohost: bool = typer.Option(False, "--cohost", help="With --live: check the co-host's keys"),
    port: int = typer.Option(8820, help="With --live: the overlay port"),
):
    """Check the GPU, ffmpeg, API keys, voice credits, card data and disk before a
    recording day (or, with --live, everything a livestream needs)."""
    from rich.console import Console
    from rich.table import Table

    from pokepipe.config import get_settings
    from pokepipe.preflight import Level, run_all

    colour = {Level.OK: "green", Level.WARN: "yellow", Level.FAIL: "red"}
    s = get_settings()
    if live:
        from pokepipe.live.preflight import run_live

        chats = [c.strip().lower() for c in (chat or s.live_chat).split(",") if c.strip()]
        checks = run_live(s, set_id, chats, obs, cohost, port, online)
    else:
        checks = run_all(s, set_id, videos, online)
    table = Table("check", "", "detail")
    for c in checks:
        table.add_row(c.name, f"[{colour[c.level]}]{c.level.value}[/]", c.detail)
    Console().print(table)
    if any(c.level == Level.FAIL for c in checks):
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
