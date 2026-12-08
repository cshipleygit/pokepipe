"""Profit/loss: what a video's pulls are worth minus what its products cost.

**Value** is `values.json` (`pokepipe collection value <slug>`): every kept pull priced
at its exact printing, from your price sheet (`data/prices/<set>.csv`) if it has the
card, else TCGplayer's *market* price via pokemontcg.io. That is the same number the
price tags use. It is what the cards are worth on the market, not what a store would
pay for them. Pulls with no price add nothing, so with any unpriced pull the value (and
the net) is a **lower bound**, and it is labelled as such.

**Cost** is the purchases recorded for the video (purchases.py), in USD.

Nothing missing is ever counted as zero: a video with no values.json, no cost recorded
or a cost in another currency without a USD rate has no net at all, and says why. A
**series** is one master-set run, i.e. one set in one named collection (the same
`<collection>/<set>` the videos are applied to, so trial runs in `--name test` stay
out). Its totals add up only the videos whose net is known and list the rest.

P/L is for the creator's eyes (CLI and control room). It is deliberately kept out of
everything that makes or posts a video; see tests/test_pnl_guard.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, ValidationError

from pokepipe.collection.models import Collection
from pokepipe.collection.purchases import Purchase, PurchaseStore
from pokepipe.collection.service import MANUAL, CollectionStore
from pokepipe.collection.values import VideoValues

if TYPE_CHECKING:
    from pokepipe.config import Settings

PRICE_BASIS = ("market value of each pull's exact printing: your price sheet, else "
               "TCGplayer market via pokemontcg.io (values.json)")

Status = Literal["complete", "partial", "missing"]


class VideoPnl(BaseModel):
    video_slug: str
    set_id: str | None = None
    value_usd: float | None = Field(None, description="priced pulls only; None = not valued")
    priced: int = 0
    unpriced: int = 0
    valued_at: str | None = None
    cost_usd: float | None = Field(None, description="None = no cost, or one not in USD")
    purchases: list[Purchase] = Field(default_factory=list)
    unconverted: list[str] = Field(default_factory=list, description="ids with no USD rate")
    net_usd: float | None = None
    roi_pct: float | None = None
    value_is_lower_bound: bool = False
    status: Status = "missing"
    problems: list[str] = Field(default_factory=list)


class SeriesPnl(BaseModel):
    collection: str
    set_id: str
    videos: list[VideoPnl]
    counted: list[str] = Field(description="slugs whose net is known and in the totals")
    cost_usd: float = 0.0
    value_usd: float = 0.0
    net_usd: float | None = None
    roi_pct: float | None = None
    unpriced: int = 0
    value_is_lower_bound: bool = False
    status: Status = "missing"
    problems: list[str] = Field(default_factory=list)


# --- pure ----------------------------------------------------------------------------


def _roi(net: float | None, cost: float | None) -> float | None:
    return round(100 * net / cost, 1) if net is not None and cost else None


def video_pnl(
    slug: str,
    values: VideoValues | None,
    purchases: list[Purchase],
    values_stale: bool = False,
) -> VideoPnl:
    """One video's P/L. `values_stale`: collection.json changed after values.json was
    written (an edited review re-applied), so the value may be out of date."""
    problems: list[str] = []
    if values is None:
        problems.append(f"not valued yet: run `pokepipe collection value {slug}`")
    else:
        if values.unpriced:
            problems.append(f"{values.unpriced} pull{'s' if values.unpriced != 1 else ''} "
                            "without a price: the value is a lower bound")
        if values_stale:
            problems.append("collection.json changed after values.json: re-run "
                            f"`pokepipe collection value {slug}`")
    if not purchases:
        problems.append("no cost recorded")
    unconverted = [p for p in purchases if p.usd is None]
    if unconverted:
        codes = ", ".join(sorted({p.currency for p in unconverted}))
        problems.append(f"{len(unconverted)} cost{'s' if len(unconverted) != 1 else ''} in "
                        f"{codes} without a USD rate")

    cost = round(sum(p.usd or 0.0 for p in purchases), 2) \
        if purchases and not unconverted else None
    value = values.total_usd if values else None
    net = round(value - cost, 2) if value is not None and cost is not None else None
    status: Status = "missing" if net is None else "partial" if problems else "complete"
    return VideoPnl(
        video_slug=slug, set_id=values.set_id if values else None, value_usd=value,
        priced=values.priced if values else 0, unpriced=values.unpriced if values else 0,
        valued_at=values.created_at if values else None, cost_usd=cost,
        purchases=purchases, unconverted=[p.id for p in unconverted], net_usd=net,
        roi_pct=_roi(net, cost), value_is_lower_bound=bool(values and values.unpriced),
        status=status, problems=problems,
    )


def series_members(collection: Collection) -> list[str]:
    """The videos in a master-set run, in the order they were applied."""
    contribs = [c for k, c in collection.contributions.items() if k != MANUAL]
    return [c.source for c in sorted(contribs, key=lambda c: c.applied_at)]


def series_pnl(collection: str, set_id: str, videos: list[VideoPnl]) -> SeriesPnl:
    """Totals over the videos whose net is known; every other video is named with the
    reason it was left out, so a total never quietly treats a missing cost as free."""
    counted = [v for v in videos if v.net_usd is not None]
    left_out = [v for v in videos if v.net_usd is None]
    cost = round(sum(v.cost_usd or 0.0 for v in counted), 2)
    value = round(sum(v.value_usd or 0.0 for v in counted), 2)
    net = round(value - cost, 2) if counted else None
    unpriced = sum(v.unpriced for v in counted)

    problems = []
    if not videos:
        problems.append("no videos applied to this collection yet")
    for v in left_out:
        why = [p for p in v.problems if "lower bound" not in p]
        problems.append(f"{v.video_slug} left out: {'; '.join(why)}")
    if unpriced:
        problems.append(f"{unpriced} counted pull{'s' if unpriced != 1 else ''} without a "
                        "price: the value is a lower bound")
    status: Status = ("missing" if net is None
                      else "complete" if all(v.status == "complete" for v in videos)
                      else "partial")
    return SeriesPnl(
        collection=collection, set_id=set_id, videos=videos,
        counted=[v.video_slug for v in counted], cost_usd=cost, value_usd=value,
        net_usd=net, roi_pct=_roi(net, cost), unpriced=unpriced,
        value_is_lower_bound=unpriced > 0, status=status, problems=problems,
    )


# --- reading it from disk ------------------------------------------------------------


class Ledger:
    """Where P/L's inputs live: values.json in each video folder, purchases in
    data/purchases/, series membership in data/collection/<name>/<set>.json.
    Reads only; recording costs goes through `purchases`."""

    def __init__(self, videos_dir: Path, purchases: PurchaseStore,
                 collections: CollectionStore, collection: str = "main") -> None:
        self.videos_dir = videos_dir
        self.purchases = purchases
        self.collections = collections
        self.collection = collection

    @classmethod
    def from_settings(cls, s: Settings, collection: str | None = None) -> Ledger:
        return cls(s.videos_dir, PurchaseStore(s.purchases_dir),
                   CollectionStore(s.data_dir / "collection"), collection or s.watch_collection)

    def has_video(self, slug: str) -> bool:
        try:
            self.purchases.path(slug)  # validates the slug before it touches a path
        except ValueError:
            return False
        return (self.videos_dir / slug).is_dir()

    def _values(self, slug: str) -> tuple[VideoValues | None, bool]:
        vdir = self.videos_dir / slug
        path = vdir / "values.json"
        try:
            values = VideoValues.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError):
            return None, False
        report = vdir / "collection.json"
        stale = report.exists() and report.stat().st_mtime > path.stat().st_mtime + 1
        return values, stale

    def video(self, slug: str) -> VideoPnl:
        values, stale = self._values(slug)
        return video_pnl(slug, values, self.purchases.load(slug).purchases, stale)

    def series(self, set_id: str) -> SeriesPnl:
        members = series_members(self.collections.load(self.collection, set_id))
        return series_pnl(self.collection, set_id, [self.video(s) for s in members])

    def all_series(self) -> list[SeriesPnl]:
        return [self.series(set_id) for set_id in self.collections.set_ids(self.collection)]
