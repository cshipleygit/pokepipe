"""Where live frames come from.

- **Replay** a recorded video at real speed (or faster). This is how the live mode is
  developed and checked without going live: `box-live` is a real 1-hour stream with
  a finished review, so a replay can be scored against what a person decided.
- **Capture** from anything ffmpeg can open. The usual setup on Windows is OBS's
  Virtual Camera (`--format dshow --input "video=OBS Virtual Camera"`), so detection
  sees the same picture the stream sends, whatever platform that is. A capture card
  works the same way. A network feed works too (`--input srt://127.0.0.1:9000`).

Both yield `detection.frames.Frame`s at `fps`, longest side 960 px, like offline
detection, so the matcher and its calibration apply unchanged. A frame's time is its
position in the feed (index / fps), as offline, not the moment it was read: if the
GPU falls behind, the clock stays right and the engine reports the lag.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from pokepipe.detection.frames import Frame, require_tool, sample_frames


def paced(frames: Iterator[Frame], speed: float = 1.0,
          clock: Callable[[], float] = time.monotonic,
          sleep: Callable[[float], None] = time.sleep) -> Iterator[Frame]:
    """Hold each frame back until its time in the video has come (replay at `speed`x).
    speed <= 0 means as fast as possible."""
    t0 = None
    first = 0.0
    for frame in frames:
        if speed > 0:
            if t0 is None:
                t0, first = clock(), frame.time
            wait = t0 + (frame.time - first) / speed - clock()
            if wait > 0:
                sleep(wait)
        yield frame


def replay_frames(video: Path, fps: float = 4.0, speed: float = 1.0, start: float = 0.0,
                  max_side: int = 960) -> Iterator[Frame]:
    return paced(sample_frames(video, fps=fps, max_side=max_side, start=start), speed)


def input_args(source: str, fmt: str | None) -> list[str]:
    """ffmpeg input options for a live source, with low-latency settings."""
    args = ["-fflags", "nobuffer", "-flags", "low_delay"]
    if fmt == "dshow":
        args += ["-rtbufsize", "256M"]  # a slow consumer must not stall the camera
    if fmt:
        args += ["-f", fmt]
    return args + ["-i", source]


def probe_size(source: str, fmt: str | None, timeout: float = 15.0) -> tuple[int, int]:
    """Width and height of a live source, as ffprobe reports them."""
    cmd = [require_tool("ffprobe"), "-v", "error", *([] if not fmt else ["-f", fmt]),
           "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json",
           "-i", source]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
    stream = json.loads(out.stdout)["streams"][0]
    return int(stream["width"]), int(stream["height"])


def parse_size(text: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", text)
    if not m:
        raise ValueError(f"size must look like 1080x1920, got {text!r}")
    return int(m.group(1)), int(m.group(2))


def out_size(size: tuple[int, int], max_side: int = 960) -> tuple[int, int]:
    w, h = size
    scale = min(1.0, max_side / max(w, h))
    return int(round(w * scale / 2) * 2), int(round(h * scale / 2) * 2)


def capture_cmd(source: str, fmt: str | None, fps: float, size: tuple[int, int]) -> list[str]:
    w, h = size
    return [require_tool("ffmpeg"), "-v", "error", "-nostdin", *input_args(source, fmt),
            "-an", "-vf", f"fps={fps},scale={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-"]


def read_raw(stream, size: tuple[int, int], fps: float) -> Iterator[Frame]:
    """Frames from a raw RGB24 byte stream (an ffmpeg pipe)."""
    w, h = size
    n = w * h * 3
    index = 0
    while True:
        buf = stream.read(n)
        if len(buf) < n:
            return
        yield Frame(index, index / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3))
        index += 1


def capture_frames(source: str, fmt: str | None = None, fps: float = 4.0,
                   size: tuple[int, int] | None = None, max_side: int = 960) -> Iterator[Frame]:
    """Frames from a live source until it ends or the consumer stops."""
    size = out_size(size or probe_size(source, fmt), max_side)
    proc = subprocess.Popen(capture_cmd(source, fmt, fps, size), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    try:
        yielded = False
        for frame in read_raw(proc.stdout, size, fps):
            yielded = True
            yield frame
        if not yielded:
            proc.wait(timeout=5)
            err = proc.stderr.read().decode("utf-8", "replace").strip()
            raise RuntimeError(f"no frames from {source!r}: {err[-600:]}")
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()


def list_dshow_devices() -> str:
    """ffmpeg's list of DirectShow video devices (Windows): OBS Virtual Camera, capture
    cards, webcams. ffmpeg prints it on stderr and exits with an error by design."""
    out = subprocess.run([require_tool("ffmpeg"), "-hide_banner", "-list_devices", "true",
                          "-f", "dshow", "-i", "dummy"], capture_output=True, text=True)
    return out.stderr
