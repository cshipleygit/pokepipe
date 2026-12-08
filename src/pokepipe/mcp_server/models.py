"""What the MCP tools return.

Each model's JSON schema is published to the chat client as the tool's output schema,
so field descriptions are written for the model reading them as much as for people.
Lists that can grow with the data say how many items exist and whether the list was
cut short (`truncated`), so the client never mistakes a page for the whole answer.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from pokepipe.collection.models import Progress


class ProgressView(BaseModel):
    """Owned/total at the three levels collectors talk about."""

    master_owned: int = Field(description="printings owned (normal, holo, reverse, ...)")
    master_total: int
    master_pct: float
    full_owned: int = Field(description="card numbers owned in any printing, secret rares too")
    full_total: int
    base_owned: int = Field(description="card numbers owned up to the printed set total")
    base_total: int
    summary: str = Field(description="one line, ready to quote")

    @classmethod
    def of(cls, p: Progress) -> ProgressView:
        pct = round(p.master_pct, 1)
        return cls(
            master_owned=p.master_owned, master_total=p.master_total, master_pct=pct,
            full_owned=p.full_owned, full_total=p.full_total,
            base_owned=p.base_owned, base_total=p.base_total,
            summary=(f"master {p.master_owned}/{p.master_total} ({pct}%) · cards "
                     f"{p.full_owned}/{p.full_total} · base {p.base_owned}/{p.base_total}"),
        )


# --- collections -------------------------------------------------------------------------


class SetRef(BaseModel):
    set_id: str
    name: str
    release_date: str = ""


class CollectionSetSummary(BaseModel):
    collection: str = Field(description="collection name; 'main' is the real one")
    set_id: str
    set_name: str
    progress: ProgressView | None = Field(None, description="None if the set isn't cached")
    videos_applied: int
    manual_copies: int = Field(description="copies recorded by hand (`collection add`)")
    copies: int = Field(description="every copy owned, duplicates included")
    last_applied_at: str | None = None
    note: str = ""


class CollectionsOverview(BaseModel):
    collections: list[CollectionSetSummary]
    cached_sets: list[SetRef] = Field(description="sets whose checklist is on disk")


class RarityRow(BaseModel):
    rarity: str
    printing: str = Field(description="'reverse' rows are counted apart from the base printing")
    owned: int
    total: int


class SourceRow(BaseModel):
    source: str = Field(description="video slug, or 'manual'")
    copies: int
    applied_at: str


class SetProgress(BaseModel):
    collection: str
    set_id: str
    set_name: str
    printed_total: int
    progress: ProgressView
    copies: int
    duplicates: int = Field(description="copies beyond the first of each printing")
    by_rarity: list[RarityRow]
    sources: list[SourceRow]


class MissingSlot(BaseModel):
    card_id: str
    number: str
    name: str
    rarity: str | None
    printing: str


class MissingCards(BaseModel):
    collection: str
    set_id: str
    set_name: str
    filters: str = Field(description="the filters applied, in words")
    missing_total: int = Field(description="every printing not owned, before filters")
    matched: int = Field(description="missing printings that pass the filters")
    truncated: bool
    cards: list[MissingSlot]


# --- videos ------------------------------------------------------------------------------


class PulledCard(BaseModel):
    pull_id: str = Field(description="'p<pack>-<n>': n-th card revealed in that pack")
    pack: int
    number: str
    name: str
    rarity: str | None
    printing: str
    new: bool = Field(description="first copy of this printing in the collection")
    new_card: bool = Field(description="first copy of this card number in any printing")
    hit: bool = Field(description="Double Rare or better (a chase card)")
    usd: float | None = Field(None, description="market value from values.json, if priced")


class PackSummary(BaseModel):
    index: int
    new_slots: int
    value_usd: float | None = None
    master_after: str = Field(description="master-set count after this pack")


class VideoValueSummary(BaseModel):
    total_usd: float
    priced: int
    unpriced: int
    unpriced_hits: list[str] = Field(description="hits with no price (pull ids + names)")


class VideoPulls(BaseModel):
    slug: str
    collection: str
    set_id: str
    set_name: str
    pulls_total: int
    new_printings: int
    new_cards: int
    hits: list[PulledCard] = Field(description="every chase card, always listed in full")
    packs: list[PackSummary]
    before: ProgressView
    after: ProgressView
    value: VideoValueSummary | None = Field(
        None, description="None until `pokepipe collection value <slug>` has run")
    filter: str
    truncated: bool
    pulls: list[PulledCard]
    warnings: list[str]


class Event(BaseModel):
    at: str
    status: str
    message: str


class VideoStatus(BaseModel):
    slug: str
    set_id: str
    set_name: str
    status: str = Field(description="queued, detecting, awaiting_review, collecting, "
                        "narrating, rendering, done or failed")
    step: str = Field(description="the step in words; for a failure, the step that failed")
    watcher_job: bool = Field(description="False: run by hand, status inferred from files")
    error: str | None = None
    started_at: str | None = None
    updated_at: str | None = None
    message: str = ""
    packs: int | None = None
    pulls: int | None = None
    review_pending: int = 0
    review_completed: bool = False
    auto_review: str | None = Field(None, description="what the auto-reviewer did")
    api_cost_usd: float = Field(description="script + voice spend so far (costs.json)")
    posts_planned: int = 0
    posts_rendered: list[int] = Field(default_factory=list)
    drafts_sent: list[int] = Field(default_factory=list,
                                   description="posts already sent to the TikTok inbox")
    value_usd: float | None = None
    next_step: str = Field("", description="what the user would do next, if anything")
    history: list[Event] = Field(default_factory=list,
                                 description="latest status changes (single-video view only)")


class InboxFile(BaseModel):
    name: str
    set_id: str | None
    size_mb: float


class PipelineStatus(BaseModel):
    videos_total: int
    by_status: dict[str, int]
    truncated: bool
    videos: list[VideoStatus] = Field(description="newest first")
    inbox_waiting: list[InboxFile] = Field(description="dropped in the inbox, not taken yet")


class ActivityItem(BaseModel):
    at: str
    kind: str = Field(description="job, review, collection or tiktok")
    slug: str | None = None
    summary: str


class RecentActivity(BaseModel):
    truncated: bool
    items: list[ActivityItem] = Field(description="newest first")
