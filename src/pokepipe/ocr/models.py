"""On-disk records of corner OCR (`data/videos/<slug>/corner_reads.json`).

Reading a video's corners is the slow part (decode at full resolution, OCR on several
frames per reveal), so it is done once and saved. Everything downstream (scoring it
against a review, the set vote, the auto-review tie-breaker in a replay) reads this
file and costs nothing to re-run.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

FILENAME = "corner_reads.json"

Status = Literal["match", "unread", "not_in_set", "conflict"]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class FieldVote(BaseModel):
    """One field's majority across frames: the value, how many frames read it, and its
    share of the OCR-confidence-weighted votes of the frames that read that field."""

    value: str | None = None
    support: int = 0
    share: float = 0.0


class CornerVote(BaseModel):
    """What a reveal's corner says, voted over its sharpest frames."""

    frames: int = Field(0, description="frames OCR'd")
    frames_with_text: int = Field(0, description="frames that gave a number or a set code")
    number: FieldVote = Field(default_factory=FieldVote)
    printed_total: FieldVote = Field(default_factory=FieldVote)
    set_code: FieldVote = Field(default_factory=FieldVote)
    language: FieldVote = Field(default_factory=FieldVote)
    texts: list[str] = Field(default_factory=list, description="cleaned OCR text per frame")


class PullRead(BaseModel):
    """Corner OCR of one detected pull, and what it maps to in the video's set."""

    index: int = Field(description="index into pulls.json")
    pack: int | None = None
    detected_card_id: str
    time: float
    vote: CornerVote
    status: Status
    card_id: str | None = Field(None, description="the card the read names in this set")
    why: str = ""
    seconds_decode: float = 0.0
    seconds_ocr: float = 0.0


class CornerReadsFile(BaseModel):
    video_slug: str
    set_id: str
    engine: str
    settings: dict = Field(default_factory=dict, description="reader settings used")
    reads: list[PullRead] = Field(default_factory=list)
    created_at: str = Field(default_factory=_now)

    def by_index(self) -> dict[int, PullRead]:
        return {r.index: r for r in self.reads}


def load_reads(video_dir: Path) -> CornerReadsFile | None:
    path = video_dir / FILENAME
    if not path.exists():
        return None
    return CornerReadsFile.model_validate_json(path.read_text(encoding="utf-8"))
