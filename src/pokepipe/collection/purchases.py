"""What the products opened in a video cost: the cost side of profit/loss.

A video can open several products (an Elite Trainer Box, a booster bundle, three loose
packs), so each is one `Purchase` with a quantity and a unit cost in the currency it
was paid in. They are stored per video in `data/purchases/<slug>.json`.

Why not in `data/videos/<slug>/` with everything else: that folder is what narration,
captions, rendering and TikTok drafts read. What the creator paid is private and
belongs in the control room and the CLI only, never in a video, so it lives where no
video-making code looks (tests/test_pnl_guard.py holds that line).

Costs are never converted with a guessed exchange rate. A cost in another currency
counts towards P/L only once its `usd_rate` (USD per unit of that currency, as paid,
e.g. from the card statement) is recorded; until then P/L reports it as unconverted.
"""

from __future__ import annotations

import re
import secrets
import threading
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import BaseModel, Field, field_validator, model_validator

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,79}$")  # the slugs intake makes
USD = "USD"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class PurchaseIn(BaseModel):
    """One product as entered (CLI or control room), before it gets an id."""

    product: str = Field(min_length=1, max_length=80, description="e.g. 'Elite Trainer Box'")
    quantity: int = Field(1, ge=1, le=1000)
    unit_cost: float = Field(ge=0, le=100_000, description="price paid for one, tax included")
    currency: str = Field(USD, description="ISO 4217 code of what was paid")
    usd_rate: float | None = Field(
        None, gt=0, description="USD per 1 unit of `currency`; needed when it isn't USD")
    store: str | None = Field(None, max_length=80, description="where it was bought")
    bought_on: date | None = None
    note: str | None = Field(None, max_length=200)

    @field_validator("product", "store", "note", mode="before")
    @classmethod
    def _strip(cls, v: object) -> object:
        if isinstance(v, str):
            v = v.strip()
            return v or None
        return v

    @field_validator("currency", mode="before")
    @classmethod
    def _currency(cls, v: object) -> object:
        if isinstance(v, str):
            v = v.strip().upper() or USD
            if not re.fullmatch(r"[A-Z]{3}", v):
                raise ValueError("currency must be a 3-letter code such as USD, EUR or GBP")
        return v

    @model_validator(mode="after")
    def _usd_needs_no_rate(self) -> PurchaseIn:
        if self.currency == USD:
            self.usd_rate = None  # a rate on a USD cost would only invite confusion
        return self

    @property
    def total(self) -> float:
        """What was paid for all of them, in `currency`."""
        return round(self.unit_cost * self.quantity, 2)

    @property
    def usd(self) -> float | None:
        """The total in USD, or None when it can't be known without guessing a rate."""
        if self.currency == USD:
            return self.total
        if self.usd_rate is None:
            return None
        return round(self.total * self.usd_rate, 2)


class Purchase(PurchaseIn):
    id: str = Field(description="short handle for removing it")
    added_at: str = Field(default_factory=_now)


class VideoPurchases(BaseModel):
    """data/purchases/<slug>.json"""

    video_slug: str
    purchases: list[Purchase] = Field(default_factory=list)


class PurchaseError(ValueError):
    pass


class PurchaseStore:
    """One JSON file per video under `root` (data/purchases/). Safe to call from the
    control room's worker threads: every read-modify-write holds one lock."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()

    def path(self, slug: str) -> Path:
        if not SLUG_RE.match(slug):
            raise PurchaseError(f"not a video slug: {slug!r}")
        return self.root / f"{slug}.json"

    def load(self, slug: str) -> VideoPurchases:
        path = self.path(slug)
        if not path.exists():
            return VideoPurchases(video_slug=slug)
        return VideoPurchases.model_validate_json(path.read_text(encoding="utf-8"))

    def add(self, slug: str, item: PurchaseIn) -> Purchase:
        with self._lock:
            record = self.load(slug)
            taken = {p.id for p in record.purchases}
            pid = secrets.token_hex(3)
            while pid in taken:
                pid = secrets.token_hex(3)
            purchase = Purchase(id=pid, **item.model_dump())
            record.purchases.append(purchase)
            self._save(record)
            return purchase

    def remove(self, slug: str, purchase_id: str) -> Purchase:
        with self._lock:
            record = self.load(slug)
            for p in record.purchases:
                if p.id == purchase_id:
                    record.purchases.remove(p)
                    self._save(record)
                    return p
        raise PurchaseError(f"{slug} has no cost with id {purchase_id!r}")

    def _save(self, record: VideoPurchases) -> None:
        path = self.path(record.video_slug)
        if not record.purchases:
            path.unlink(missing_ok=True)  # nothing recorded = no file, same as never added
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)
