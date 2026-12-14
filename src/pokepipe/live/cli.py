"""`pokepipe live ...` — stage 9: card detection during a livestream."""

from __future__ import annotations

import threading
import webbrowser
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from pokepipe.config import get_settings
from pokepipe.live import source

app = typer.Typer(help="Stage 9: detect cards during a livestream; overlays for OBS.")
console = Console()


def _ts(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    return f"{int(m)}:{s:04.1f}"


@app.command()
def run(
    set_id: str = typer.Option(..., "--set", help="Set being opened, e.g. me6"),
    replay: Path = typer.Option(None, exists=True, dir_okay=False,
                                help="Replay a recorded video instead of a live feed"),
    speed: float = typer.Option(1.0, help="Replay speed (0 = as fast as the GPU goes)"),
    start: float = typer.Option(0.0, help="Replay from this many seconds in"),
    input_: str = typer.Option(None, "--input",
                               help='Live source for ffmpeg, e.g. "video=OBS Virtual Camera"'),
    fmt: str = typer.Option(None, "--format", help="ffmpeg input format, e.g. dshow"),
    size: str = typer.Option(None, help="Source size like 1080x1920 (default: ask ffprobe)"),
    collection: str = typer.Option(None, help="Collection for NEW / progress (default: "
                                   "WATCH_COLLECTION)"),
    chat: str = typer.Option(None, help="Chat to answer, comma-separated: none, console, "
                             "tiktok, twitch (default: LIVE_CHAT)"),
    tiktok_user: str = typer.Option(None, help="Your TikTok @handle (default: "
                                    "LIVE_TIKTOK_USER)"),
    twitch_channel: str = typer.Option(None, help="Twitch channel to read (default: "
                                       "LIVE_TWITCH_CHANNEL, else the signed-in account's)"),
    port: int = typer.Option(8820, help="Overlay server port (127.0.0.1)"),
    name: str = typer.Option(None, help="Session name (default: date and time)"),
    fps: float = typer.Option(4.0, help="Frames per second to match"),
    open_page: bool = typer.Option(True, "--open/--no-open", help="Open the overlay links"),
    game: bool = typer.Option(True, "--game/--no-game",
                              help="Chat plays 'call the rare slot' (!guess, !score)"),
    cohost: bool = typer.Option(False, "--cohost/--no-cohost",
                                help="AI co-host: a spoken line when a hit is named "
                                "(Claude + ElevenLabs, capped by LIVE_COHOST_MAX_USD)"),
    obs: bool = typer.Option(False, "--obs/--no-obs",
                             help="Talk to OBS: note where the stream is in its recording"),
    obs_record: bool = typer.Option(False, help="With --obs: start/stop OBS's recording "
                                    "with the session"),
    obs_clips: bool = typer.Option(False, help="With --obs: save a replay-buffer clip of "
                                   "each hit"),
):
    """Watch a live feed (or replay a video), name cards as they're revealed, and serve
    overlays for OBS at http://127.0.0.1:PORT/. Ctrl+C ends the session."""
    from pokepipe.cards import service as cards_service
    from pokepipe.cards.cache import SetCache
    from pokepipe.cards.embeddings import OpenClipEmbedder
    from pokepipe.detection.frames import probe, scaled_size
    from pokepipe.detection.matcher import FrameMatcher
    from pokepipe.live.bus import EventBus
    from pokepipe.live.engine import LiveEngine
    from pokepipe.live.handoff import SessionMeta
    from pokepipe.live.segmenter import LiveSegmenter
    from pokepipe.live.service import set_context
    from pokepipe.live.session import offline_pulls, session_id, write_session
    from pokepipe.live.tracker import LiveTracker

    if (replay is None) == (input_ is None):
        console.print("[red]give exactly one of --replay FILE or --input SOURCE[/]")
        raise typer.Exit(1)
    s = get_settings()
    stop = threading.Event()
    adapters = _adapters(s, chat, tiktok_user, twitch_channel, stop)
    ctx = set_context(s.sets_dir, set_id, s.data_dir / "collection",
                      collection or s.watch_collection, s.prices_dir)
    if replay is not None:
        frame_size = scaled_size(probe(replay), 960)
        frames = source.replay_frames(replay, fps=fps, speed=speed, start=start)
    else:
        src_size = source.parse_size(size) if size else source.probe_size(input_, fmt)
        frame_size = source.out_size(src_size)
        frames = source.capture_frames(input_, fmt, fps=fps, size=src_size)

    folder = s.data_dir / "live" / session_id(name=name)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").write_text(SessionMeta(
        set_id=set_id, collection=collection or s.watch_collection,
        started_at=datetime.now().isoformat(timespec="seconds"),
        source=str(replay.resolve()) if replay else f"{fmt or ''} {input_}".strip(),
    ).model_dump_json(indent=2), encoding="utf-8")
    bus = EventBus(folder / "events.jsonl")
    cache = SetCache(s.sets_dir, set_id)
    console.print("Loading CLIP…")
    embedder = OpenClipEmbedder(s.clip_model, s.clip_pretrained, fit=s.clip_fit)
    index = cards_service.load_index(s.sets_dir, set_id, embedder.model_tag)
    tracker = LiveTracker(ctx, frame_size, s.auto_policy())
    engine = LiveEngine(FrameMatcher(embedder, index), LiveSegmenter(), tracker, bus)
    voice = _start_extras(s, bus, ctx, engine, cache, folder, port, adapters, game, cohost,
                          stop)

    recorder = None
    if obs or obs_record or obs_clips:
        from pokepipe.live.obs import ObsClient, ObsError, ObsRecorder

        try:
            client = ObsClient(s.obs_websocket_url, s.obs_websocket_password).open()
            recorder = ObsRecorder(client, record=obs_record, clips=obs_clips,
                                   log=lambda msg: console.print(f"[dim]{msg}[/]"))
            bus.listen(recorder.on_event)
        except ObsError as exc:
            console.print(f"[yellow]OBS: {exc}; carrying on without it[/]")

    url = f"http://127.0.0.1:{port}/"
    console.print(f"[bold]Live[/] on {embedder.device}: overlays and dock at {url} · "
                  f"session {folder.name} · Ctrl+C to end")
    if open_page:
        webbrowser.open(url)
    if recorder is not None:
        recorder.start()
    try:
        engine.run(frames, stop)
    except KeyboardInterrupt:
        console.print("Ending the session…")
    finally:
        stop.set()
        if voice is not None:
            log = voice.stop()
            console.print(f"Co-host: {sum(1 for x in log.lines if x.text)} line(s), "
                          f"${log.spent_usd:.2f}" + (f" ({log.stopped})" if log.stopped else ""))
        if recorder is not None:
            info = recorder.stop()
            (folder / "obs.json").write_text(info.model_dump_json(indent=2), encoding="utf-8")
            recorder.client.close()

    pulls = offline_pulls(engine.results, set_id, s.sets_dir, index.model_tag, frame_size,
                          fps, video=str(replay.resolve()) if replay else "")
    write_session(folder, bus.snapshot(), engine.results, pulls, tracker.fixes)
    bus.close()
    _print_summary(bus.snapshot(), engine.max_lag)
    console.print(f"→ {folder}")
    console.print(f"Next: [bold]pokepipe live handoff {folder.name}[/] files the recording "
                  "for detection and review, with your dock fixes.")


@app.command()
def demo(
    slug: str = typer.Argument(None, help="A video in data/videos with a pulls.json"),
    pulls: Path = typer.Option(None, exists=True, dir_okay=False,
                               help="Or any pulls.json (e.g. tests/fixtures/reviews/...)"),
    speed: float = typer.Option(4.0, help="Playback speed (1 = real time)"),
    start: float = typer.Option(0.0, help="Start this many seconds in"),
    collection: str = typer.Option(None, help="Collection for NEW / progress (default: "
                                   "WATCH_COLLECTION)"),
    chat: str = typer.Option("console", help="Chat to answer: console (type in this "
                             "terminal), none, tiktok, twitch"),
    tiktok_user: str = typer.Option(None, help="Your TikTok @handle"),
    twitch_channel: str = typer.Option(None, help="Twitch channel to read"),
    game: bool = typer.Option(True, "--game/--no-game", help="Rare-slot game"),
    cohost: bool = typer.Option(False, "--cohost/--no-cohost",
                                help="AI co-host (spends real API money)"),
    port: int = typer.Option(8820, help="Overlay server port (127.0.0.1)"),
    open_page: bool = typer.Option(True, "--open/--no-open", help="Open the overlay links"),
):
    """Rehearse live mode with no GPU and no stream: a reviewed video's detections play
    through the real overlays, dock and chat, so you can lay out OBS and try it all."""
    from pokepipe.cards.cache import SetCache
    from pokepipe.detection.models import PullsFile
    from pokepipe.live.bus import EventBus
    from pokepipe.live.demo import ReplayMatcher, demo_frames, synthetic_results
    from pokepipe.live.engine import LiveEngine
    from pokepipe.live.segmenter import LiveSegmenter
    from pokepipe.live.service import set_context
    from pokepipe.live.session import session_id
    from pokepipe.live.tracker import LiveTracker

    s = get_settings()
    path = pulls or (s.videos_dir / slug / "pulls.json" if slug else None)
    if path is None or not path.exists():
        console.print("[red]give a video slug with a pulls.json, or --pulls FILE[/]")
        raise typer.Exit(1)
    det = PullsFile.model_validate_json(path.read_text(encoding="utf-8"))
    if not SetCache(s.sets_dir, det.set_id).exists():
        console.print(f"[red]set {det.set_id} isn't cached: pokepipe cards fetch "
                      f"{det.set_id}[/]")
        raise typer.Exit(1)
    stop = threading.Event()
    adapters = _adapters(s, chat, tiktok_user, twitch_channel, stop)
    ctx = set_context(s.sets_dir, det.set_id, s.data_dir / "collection",
                      collection or s.watch_collection, s.prices_dir)
    results = synthetic_results(det, det.params.fps)
    folder = s.data_dir / "live" / session_id(name=f"demo-{path.parent.name}")
    bus = EventBus(folder / "events.jsonl")
    engine = LiveEngine(ReplayMatcher(results), LiveSegmenter(),
                        LiveTracker(ctx, (540, 960), s.auto_policy()), bus)
    voice = _start_extras(s, bus, ctx, engine, SetCache(s.sets_dir, det.set_id), folder,
                          port, adapters, game, cohost, stop)
    url = f"http://127.0.0.1:{port}/"
    console.print(f"[bold]Demo[/] of {path.parent.name} at {speed:g}x: overlays and dock at "
                  f"{url} · Ctrl+C to end"
                  + (" · type chat lines here (e.g. !guess ur, !progress)"
                     if "console" in (chat or "") else ""))
    if open_page:
        webbrowser.open(url)
    try:
        engine.run(demo_frames(results, speed, start), stop)
    except KeyboardInterrupt:
        console.print("Ending the demo…")
    finally:
        stop.set()
        if voice is not None:
            voice.stop()
    bus.close()
    _print_summary(bus.snapshot())


def _adapters(s, chat, tiktok_user, twitch_channel, stop):
    from pokepipe.live.chat import ChatOptions, ChatSetupError, make_adapters

    try:
        return make_adapters(chat or s.live_chat, ChatOptions(
            tiktok_user=tiktok_user or s.live_tiktok_user,
            tiktok_sign_api_key=s.tiktok_sign_api_key,
            twitch_client_id=s.twitch_client_id,
            twitch_channel=twitch_channel or s.live_twitch_channel,
            twitch_token_path=s.twitch_token_path, stop=stop,
            log=lambda msg: console.print(f"[dim]{msg}[/]")))
    except ChatSetupError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc


def _start_extras(s, bus, ctx, engine, cache, folder: Path, port: int, adapters, game: bool,
                  cohost: bool, stop):
    """Everything around the engine, shared by `run` and `demo`: the overlay server,
    polls and the rare-slot game (with any chat), one thread per chat platform, and the
    co-host. Returns the co-host (or None) so the caller can stop it."""
    import uvicorn

    from pokepipe.live.chat import ChatContext
    from pokepipe.live.engine import run_chat
    from pokepipe.live.server import create_app

    poll_box = rare_slot = None
    if adapters:
        from pokepipe.live.polls import PollBox

        poll_box = PollBox(bus.publish)
    server = uvicorn.Server(uvicorn.Config(
        create_app(bus, cache.image_path, ctx.cards, on_fix=engine.fixes.put,
                   cohost_dir=folder / "cohost", poll=poll_box),
        host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True, name="live-server").start()
    if game and adapters:
        from pokepipe.live.games import RareSlotGame

        rare_slot = RareSlotGame(bus.publish)
        bus.listen(rare_slot.on_event)
        rare_slot.start()
    # One cooldown per platform, so a busy TikTok chat can't starve Twitch's answers.
    for adapter in adapters:
        chat_ctx = ChatContext(bus.snapshot, ctx.cards, ctx.owned_card_ids, game=rare_slot,
                               poll=poll_box)
        threading.Thread(target=run_chat, args=(adapter, chat_ctx, bus, stop), daemon=True,
                         name=f"live-chat-{adapter.platform}").start()
    return _start_cohost(s, bus, folder) if cohost else None


def _start_cohost(s, bus, folder: Path):
    """The AI co-host, if its keys are set; None (with a note) otherwise."""
    from pokepipe.live.cohost import ClaudeLineWriter, Cohost, ElevenLabsSpeaker
    from pokepipe.narration.script import anthropic_client

    style = s.style_guide.read_text(encoding="utf-8") if s.style_guide.exists() else ""
    writer = ClaudeLineWriter(anthropic_client(s.anthropic_api_key, s.anthropic_workspace_id),
                              style=style, model=s.live_cohost_model,
                              effort=s.live_cohost_effort)
    speaker = None
    if s.live_cohost_voice and s.elevenlabs_api_key and s.elevenlabs_voice_id:
        from pokepipe.narration.voice import ElevenLabsClient, VoiceCache, VoiceSettings

        speaker = ElevenLabsSpeaker(
            ElevenLabsClient(s.elevenlabs_api_key),
            VoiceSettings(voice_id=s.elevenlabs_voice_id, model_id=s.elevenlabs_model_id,
                          usd_per_1k_chars=s.elevenlabs_usd_per_1k_chars),
            VoiceCache(s.data_dir / "tts_cache"))
    elif s.live_cohost_voice:
        console.print("[yellow]Co-host: no ElevenLabs key/voice set: subtitles only[/]")
    host = Cohost(writer, speaker, bus.publish, folder, bus.snapshot,
                  max_usd=s.live_cohost_max_usd, line_estimate=writer.estimate_usd,
                  speech_estimate=speaker.estimate if speaker else (lambda text: 0.0),
                  log=lambda msg: console.print(f"[dim]{msg}[/]"))
    bus.listen(host.on_event)
    host.start()
    console.print(f"Co-host on ({s.live_cohost_model}, up to ${s.live_cohost_max_usd:.2f}). "
                  "Add the /overlay?widgets=voice source to OBS once.")
    return host


def _print_summary(snap, max_lag: float | None = None) -> None:
    counted = snap.counted()
    table = Table("pack", "time", "card", "rarity", "new", "price")
    for r in sorted(counted, key=lambda r: r.id):
        table.add_row(str(r.pack or "-"), _ts(r.time), f"{r.name} #{r.number}",
                      r.rarity or "", "yes" if r.new_card else "",
                      f"${r.price_usd:.2f}" if r.price_usd is not None else "")
    console.print(table)
    check = snap.needs_check()
    console.print(f"{len(counted)} cards named on stream in {len(snap.packs)} packs, "
                  f"{len(check)} left for review"
                  + (f", worst lag {max_lag:.1f}s" if max_lag is not None else ""))
    for r in check:
        console.print(f"  [yellow]?[/] {_ts(r.time)} {r.why_not}")


@app.command()
def summary(session: str):
    """What a finished session named on stream, from data/live/<session>/events.jsonl."""
    from pokepipe.live.bus import LiveSnapshot

    path = get_settings().data_dir / "live" / session / "events.jsonl"
    if not path.exists():
        console.print(f"[red]no session {session!r}[/]")
        raise typer.Exit(1)
    _print_summary(LiveSnapshot.replay(path))


@app.command()
def devices():
    """List video devices ffmpeg can capture (Windows: OBS Virtual Camera, capture cards)."""
    console.print(source.list_dshow_devices())


@app.command("twitch-login")
def twitch_login():
    """Sign in to Twitch for live chat (once): enter the code shown at twitch.tv/activate."""
    from pokepipe.live.twitch_api import TokenStore, TwitchApi, TwitchError

    s = get_settings()
    try:
        api = TwitchApi(s.twitch_client_id, TokenStore(s.twitch_token_path))
        code = api.start_device_login()
        console.print(f"Open [bold]{code.verification_uri}[/] and enter "
                      f"[bold]{code.user_code}[/] (valid {code.expires_in // 60} min)…")
        webbrowser.open(code.verification_uri)
        token = api.wait_for_login(code)
    except TwitchError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print(f"Signed in as [bold]{token.login}[/] ({', '.join(token.scopes)}) → "
                  f"{s.twitch_token_path}")


@app.command("twitch-status")
def twitch_status():
    """Who live chat is signed in to Twitch as, and with which permissions."""
    from pokepipe.live.twitch_api import TokenStore, TwitchApi, TwitchError

    s = get_settings()
    try:
        token = TwitchApi(s.twitch_client_id, TokenStore(s.twitch_token_path)).token()
    except TwitchError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print(f"Signed in as [bold]{token.login}[/] (id {token.user_id}); scopes: "
                  f"{', '.join(token.scopes) or 'none'}")


@app.command()
def handoff(
    session: str,
    recording: Path = typer.Option(None, exists=True, dir_okay=False,
                                   help="The stream's recording (default: the one OBS "
                                   "made through --obs-record)"),
    move: bool = typer.Option(False, help="Move the recording instead of copying it"),
):
    """After a stream: file its recording for the watcher (detection, review, posts),
    with your dock fixes carried into the review."""
    from pokepipe.live.handoff import handoff as do_handoff
    from pokepipe.watch.intake import Inbox, JobStore

    s = get_settings()
    folder = s.data_dir / "live" / session
    if not (folder / "meta.json").exists():
        console.print(f"[red]no session {session!r} in {folder.parent}[/]")
        raise typer.Exit(1)
    inbox = Inbox(s.inbox_dir, JobStore(s.videos_dir), s.watch_default_set)
    try:
        job, doc = do_handoff(folder, inbox, recording, move,
                              log=lambda m: console.print(f"[dim]{m}[/]"))
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    offset = (f"recording offset {doc.record_offset:.1f}s" if doc.record_offset is not None
              else "no recording offset: fixes match by card alone")
    console.print(f"Filed as [bold]{job.slug}[/] ({offset}). `pokepipe watch run` detects "
                  f"it; {len(doc.fixes)} dock fix(es) will be applied to its review.")


@app.command("apply-fixes")
def apply_fixes(slug: str):
    """Apply a handed-off session's dock fixes to a video's review (the watcher does this
    itself after auto-review; this is for videos run stage by stage)."""
    from pokepipe.live.handoff import apply_live_fixes
    from pokepipe.review.store import ReviewStore

    s = get_settings()
    notes = apply_live_fixes(ReviewStore(s.videos_dir, s.sets_dir), slug,
                             s.review_mode in ("exceptions", "off"))
    for note in notes or ["nothing to apply (no live_fixes.json, or already applied)"]:
        console.print(note)
