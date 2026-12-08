"""On-disk records of the price finder: one run file per run, plus an audit log.

A *run* (`data/prices/runs/<run_id>.json`) is everything one price search produced:
the printings that needed a price, every quote the tools returned, the agent's
proposals with the code checks run on each, and each person's decision. It is the
state the CLI edits while the graph waits for approval, like `review.json` for
the pipeline's review.

The price sheet (`data/prices/<set>.csv`, see `cards/prices.py`) is only written
once a person has decided every proposal and the run is resumed.

`data/prices/audit.jsonl` is append-only: one line per event (proposed, checked,
approved, edited, rejected, written). The run file is rewritten as decisions are made;
the audit log keeps the history of who decided what, and when.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def key(card_id: str, variant: str) -> str:
    """One printing, as used in tables and the audit log."""
    return f"{card_id}/{variant}"


class Target(BaseModel):
    """A printing with no price in the price book (API or sheet)."""

    card_id: str
    name: str
    number: str
    rarity: str | None
    variant: str
    pulls: list[str] = Field(default_factory=list, description="video pull ids, if any")

    @property
    def key(self) -> str:
        return key(self.card_id, self.variant)


class Quote(BaseModel):
    """One observed price from a source. `id` is assigned by the tools (q1, q2, ...),
    so proposals can cite their evidence and the checks can follow the citation."""

    id: str = ""
    source: str = Field(description="where the number was observed")
    card_id: str
    variant: str
    amount: float
    currency: str = "USD"
    kind: str = Field(description="market, mid, low, sold, listing, trend ...")
    as_of: str | None = None
    url: str | None = None
    note: str = ""


class Check(BaseModel):
    name: str
    ok: bool
    severity: Literal["block", "warn"] = "block"
    detail: str = ""

    @property
    def blocks(self) -> bool:
        return not self.ok and self.severity == "block"


Status = Literal["pending", "approved", "rejected"]


class Proposal(BaseModel):
    id: int
    card_id: str
    variant: str
    usd: float = Field(description="the agent's proposed price")
    confidence: Literal["high", "medium", "low"]
    reason: str
    evidence: list[str] = Field(default_factory=list, description="cited quote ids")
    checks: list[Check] = Field(default_factory=list)
    status: Status = "pending"
    decided_by: Literal["checks", "person"] | None = None
    decided_at: str | None = None
    note: str = Field("", description="the person's note, or why the checks rejected it")
    final_usd: float | None = Field(None, description="the price written to the sheet")

    @property
    def key(self) -> str:
        return key(self.card_id, self.variant)

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if not c.ok and c.severity == "warn"]

    @property
    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.blocks]


class Skip(BaseModel):
    card_id: str
    variant: str
    why: str


class ToolCall(BaseModel):
    name: str
    input: dict
    ok: bool = True


Stage = Literal["proposing", "awaiting_approval", "done", "failed"]


class PriceRun(BaseModel):
    run_id: str
    set_id: str
    video_slug: str | None = None
    stage: Stage = "proposing"
    targets: list[Target] = Field(default_factory=list)
    quotes: list[Quote] = Field(default_factory=list)
    proposals: list[Proposal] = Field(default_factory=list)
    skipped: list[Skip] = Field(default_factory=list)
    proposed: bool = Field(False, description="the agent step finished (even with nothing)")
    checked: bool = False
    notes: str = ""
    model: str = ""
    turns: int = 0
    usd: float = 0.0
    tool_calls: list[ToolCall] = Field(default_factory=list)
    error: str | None = None
    rows_written: int = 0
    created_at: str = Field(default_factory=_now)
    written_at: str | None = None

    @property
    def pending(self) -> list[Proposal]:
        return [p for p in self.proposals if p.status == "pending"]

    @property
    def approved(self) -> list[Proposal]:
        return [p for p in self.proposals if p.status == "approved"]

    def proposal(self, pid: int) -> Proposal:
        for p in self.proposals:
            if p.id == pid:
                return p
        raise KeyError(pid)

    def quote_map(self) -> dict[str, Quote]:
        return {q.id: q for q in self.quotes}


AuditKind = Literal["started", "proposed", "checked", "approved", "edited", "rejected",
                    "written", "failed"]


class AuditEvent(BaseModel):
    at: str = Field(default_factory=_now)
    run_id: str
    event: AuditKind
    by: Literal["agent", "checks", "person", "system"]
    printing: str | None = None
    usd: float | None = None
    detail: str = ""
