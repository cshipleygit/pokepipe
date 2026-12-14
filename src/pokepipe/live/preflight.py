"""`pokepipe preflight --live`: check what a livestream needs, before going live.

Same contract as `pokepipe.preflight`: independent checks, OK / WARN / FAIL with what
to do, read-only and free. Online checks only read state: Twitch's token check (which
may refresh an expired token, as any start would), OBS status requests, a model lookup.
"""

from __future__ import annotations

import importlib.util
import shutil
import socket
import sys

from pokepipe.config import Settings
from pokepipe.preflight import Check, Level, check_anthropic, check_gpu, check_set

OBS_CAMERA = "OBS Virtual Camera"


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def check_port(port: int) -> Check:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return Check("Overlay port", Level.FAIL, f"127.0.0.1:{port} is in use: close the "
                         "other program, or run with --port")
    return Check("Overlay port", Level.OK, f"127.0.0.1:{port} free")


def camera_listed(devices_text: str, name: str = OBS_CAMERA) -> bool:
    """Whether ffmpeg's DirectShow device list names a video device. Pure."""
    return any(name.lower() in line.lower() and "video" in line.lower()
               for line in devices_text.splitlines())


def check_capture(list_devices=None, platform: str = sys.platform) -> Check:
    if not shutil.which("ffmpeg"):
        return Check("Capture", Level.FAIL, "ffmpeg not on PATH")
    if platform != "win32":
        return Check("Capture", Level.OK, "ffmpeg found (DirectShow check is Windows-only)")
    from pokepipe.live.source import list_dshow_devices

    text = (list_devices or list_dshow_devices)()
    if camera_listed(text):
        return Check("Capture", Level.OK, f"{OBS_CAMERA} available to ffmpeg")
    return Check("Capture", Level.WARN, f"no {OBS_CAMERA}: in OBS, Start Virtual Camera once "
                 "(or pass a capture card with --input; see `pokepipe live devices`)")


def check_tiktok(s: Settings) -> Check:
    if not _has("TikTokLive"):
        return Check("TikTok chat", Level.FAIL, "pip install -e .[tiktok-live]")
    if not s.live_tiktok_user:
        return Check("TikTok chat", Level.FAIL, "set LIVE_TIKTOK_USER (your @handle) in .env")
    note = "" if s.tiktok_sign_api_key else " (free signing tier; TIKTOK_SIGN_API_KEY raises it)"
    return Check("TikTok chat", Level.OK, f"reads @{s.live_tiktok_user.lstrip('@')}{note}")


def check_twitch(s: Settings, online: bool) -> Check:
    if not _has("websockets"):
        return Check("Twitch chat", Level.FAIL, "pip install -e .[twitch]")
    if not s.twitch_client_id:
        return Check("Twitch chat", Level.FAIL, "set TWITCH_CLIENT_ID (a Public app at "
                     "dev.twitch.tv/console)")
    if not s.twitch_token_path.exists():
        return Check("Twitch chat", Level.FAIL, "run `pokepipe live twitch-login`")
    if not online:
        return Check("Twitch chat", Level.OK, "signed in (not checked online)")
    try:
        from pokepipe.live.twitch_api import TokenStore, TwitchApi

        token = TwitchApi(s.twitch_client_id, TokenStore(s.twitch_token_path)).token()
    except Exception as exc:  # noqa: BLE001 — any failure is the answer
        return Check("Twitch chat", Level.FAIL, str(exc)[:200])
    missing = [x for x in ("user:read:chat", "user:write:chat") if not token.can(x)]
    channel = s.live_twitch_channel or token.login
    if "user:read:chat" in missing:
        return Check("Twitch chat", Level.FAIL, "sign-in can't read chat: run "
                     "`pokepipe live twitch-login` again")
    if missing:
        return Check("Twitch chat", Level.WARN, f"reads #{channel} as {token.login}, but can't "
                     "reply (no user:write:chat): answers will be on stream only")
    return Check("Twitch chat", Level.OK, f"reads and replies in #{channel} as {token.login}")


def check_obs(s: Settings, connect=None) -> Check:
    try:
        from pokepipe.live.obs import ObsClient

        kw = {"connect": connect} if connect else {}
        client = ObsClient(s.obs_websocket_url, s.obs_websocket_password, **kw).open()
        try:
            recording = client.request("GetRecordStatus").get("outputActive")
            replay = client.request("GetReplayBufferStatus").get("outputActive")
        finally:
            client.close()
    except Exception as exc:  # noqa: BLE001
        return Check("OBS", Level.FAIL, str(exc)[:200])
    notes = ["recording now" if recording else "not recording (--obs-record starts it)",
             "replay buffer on" if replay else "replay buffer off (--obs-clips tries to start "
             "it; enable it in Settings → Output)"]
    return Check("OBS", Level.OK, "connected; " + "; ".join(notes))


def check_cohost(s: Settings, online: bool) -> Check:
    if online:
        anthropic = check_anthropic(s.model_copy(update={"narration": True,
                                                         "script_model": s.live_cohost_model}))
        if anthropic.level == Level.FAIL:
            return Check("Co-host", Level.FAIL, f"Claude: {anthropic.detail}")
    if not (s.elevenlabs_api_key and s.elevenlabs_voice_id) and s.live_cohost_voice:
        return Check("Co-host", Level.WARN, "no ElevenLabs key/voice: subtitles only")
    return Check("Co-host", Level.OK, f"{s.live_cohost_model}, up to "
                 f"${s.live_cohost_max_usd:.2f} per stream")


def run_live(s: Settings, set_id: str | None, chats: list[str], obs: bool, cohost: bool,
             port: int = 8820, online: bool = True) -> list[Check]:
    out: list[Check] = []

    def safe(name, fn, *args):
        try:
            out.append(fn(*args))
        except Exception as exc:  # noqa: BLE001 — a broken check must not hide the rest
            out.append(Check(name, Level.FAIL, str(exc)[:200]))

    safe("GPU", check_gpu)
    safe("Capture", check_capture)
    out.append(check_set(s, set_id))
    safe("Overlay port", check_port, port)
    if "tiktok" in chats:
        safe("TikTok chat", check_tiktok, s)
    if "twitch" in chats:
        safe("Twitch chat", check_twitch, s, online)
    if obs and online:
        safe("OBS", check_obs, s)
    if cohost:
        safe("Co-host", check_cohost, s, online)
    return out
