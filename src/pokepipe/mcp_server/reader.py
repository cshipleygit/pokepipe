"""Every MCP tool, as a plain method that only reads the data directory.

`PipelineReader` answers questions from the files each stage already writes
(collection/<name>/<set>.json, videos/<slug>/{job,pulls,review,collection,values,
posts,costs}.json, posts/<n>/tiktok.json, sets/<id>/{set,cards}.json). It never calls a
store's `save`, a stage's service function or the network, so a chat client can ask
anything without being able to change the collection, spend API budget or start work.
`tests/test_mcp_server.py` checks this by calling every registered tool on a populated
data dir and comparing the directory tree before and after.

The methods take typed, annotated arguments because the SDK turns their signatures into
the tools' input schemas (server.py). The summarising logic underneath (rarity
breakdown, rarity filter, inferred status, next step) is in pure module-level functions
so it is tested without files.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationError

from pokepipe.cards.cache import SetCache
from pokepipe.cards.models import Card, CardSet
from pokepipe.cards.rarity import is_special, rank
from pokepipe.collection.master import MasterSet
from pokepipe.collection.models import Collection, VideoReport
from pokepipe.collection.service import NAME_RE, CollectionStore
from pokepipe.collection.values import VideoValues, unpriced_hits
from pokepipe.control.dashboard import STEPS, inbox_waiting, job_view, step_index
from pokepipe.mcp_server.models import (
    ActivityItem,
    CollectionSetSummary,
    CollectionsOverview,
    Event,
    InboxFile,
    MissingCards,
    MissingSlot,
    PackSummary,
    PipelineStatus,
    ProgressView,
    PulledCard,
    RarityRow,
    RecentActivity,
    SetProgress,
    SetRef,
    SourceRow,
    VideoPulls,
    VideoStatus,
    VideoValueSummary,
)
from pokepipe.narration.models import PostPlan
from pokepipe.review.models import ReviewState
from pokepipe.review.store import SLUG_RE
from pokepipe.watch.models import Job, Status

SET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,40}$")
# cards.service.DECOY_SET (basic Energies cached for detection, not a set anyone
# collects); not imported from there because that module loads torch.
HIDDEN_SETS = {"sve"}
HITS = "hits"  # the `rarity` filter value meaning "Double Rare and above"
MANUAL = "manual"

# Output bounds: the default suits a chat answer, the maximum keeps one tool result
# well inside a model's context even for a booster box (36 packs, ~360 pulls).
MISSING_DEFAULT, MISSING_MAX = 60, 400
PULLS_DEFAULT, PULLS_MAX = 120, 400
VIDEOS_DEFAULT, VIDEOS_MAX = 20, 100
ACTIVITY_DEFAULT, ACTIVITY_MAX = 25, 100
SOURCES_MAX = 50

Variant = Literal["normal", "holo", "reverse", "1st-edition", "1st-edition-holo"]

SetArg = Annotated[str, Field(
    min_length=1, max_length=80,
    description="Set id (e.g. 'sv3pt5') or set name (e.g. '151'); see list_collections.")]
CollectionArg = Annotated[str, Field(
    min_length=1, max_length=41,
    description="Collection name. 'main' is the real collection; others are trial runs.")]
SlugArg = Annotated[str, Field(
    min_length=1, max_length=81, description="Video slug, as listed by pipeline_status.")]


class QueryError(ValueError):
    """A question the data can't answer as asked (unknown set, slug, ...). The message is
    shown to the chat client, so it says what exists instead."""


def _clamp(n: int, hi: int) -> int:
    return max(1, min(int(n), hi))


def _read_model[M: BaseModel](path: Path, model: type[M]) -> M | None:
    """A stage's JSON file, or None if it is missing or unreadable (mid-write, older
    schema): a status question should degrade, not fail, on one odd file."""
    try:
        return model.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError):
        return None


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _when(at: str | None) -> datetime:
    """Sort key for ISO timestamps written by different stages (naive ones are UTC)."""
    try:
        dt = datetime.fromisoformat(at or "")
    except ValueError:
        return datetime.min.replace(tzinfo=UTC)
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def _mtime_iso(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")
    except OSError:
        return None


# --- pure helpers --------------------------------------------------------------------------


def rarity_breakdown(master: MasterSet, counts: Counter[str]) -> list[RarityRow]:
    """Owned/total per rarity, with reverse holos counted apart from the base printing
    (collectors chase "the reverse set" separately). Rarest first."""
    owned: Counter[tuple[str, str]] = Counter()
    total: Counter[tuple[str, str]] = Counter()
    for card in master.cards:
        for v in card.variant_list():
            key = (card.rarity or "?", "reverse" if v == "reverse" else "base")
            total[key] += 1
            owned[key] += counts[f"{card.id}/{v}"] > 0
    order = sorted(total, key=lambda k: (-rank(k[0]), k[0], k[1] == "reverse"))
    return [RarityRow(rarity=r, printing=p, owned=owned[(r, p)], total=total[(r, p)])
            for r, p in order]


def rarity_filter(rarity: str | None, cards: list[Card]):
    """Predicate for the `rarity` argument: None (all), 'hits' (Double Rare and above),
    or a rarity name present in the set, matched case-insensitively."""
    if rarity is None or not rarity.strip():
        return lambda card: True
    wanted = rarity.strip().casefold()
    if wanted in (HITS, "hit", "chase"):
        return lambda card: is_special(card.rarity)
    names = sorted({c.rarity for c in cards if c.rarity}, key=lambda r: (rank(r), r))
    match = next((r for r in names if r.casefold() == wanted), None)
    if match is None:
        raise QueryError(f"no rarity {rarity!r} in this set. Rarities: {', '.join(names)}, "
                         f"or '{HITS}' for Double Rare and above")
    return lambda card: card.rarity == match


def infer_status(review: ReviewState | None, has_report: bool, planned: int,
                 rendered: int) -> Status:
    """Where a video run by hand (no watcher job.json) is, judged from its files, in
    the watcher's terms so both kinds read the same."""
    if review is None or not review.completed:
        return Status.AWAITING_REVIEW
    if not has_report:
        return Status.COLLECTING
    if planned and rendered >= planned:
        return Status.DONE
    return Status.RENDERING if rendered else Status.NARRATING


def next_step(v: VideoStatus, failed_at: str | None) -> str:
    """The one thing the user could do next, phrased as a command they would run.
    Suggestions only: the server itself never runs anything."""
    slug = v.slug
    if v.status == Status.FAILED:
        return (f"failed at {failed_at or 'an unknown stage'}: fix the cause, then run "
                f"`pokepipe watch retry {slug}`")
    if v.status == Status.AWAITING_REVIEW:
        return (f"finish the review ({v.review_pending} pull(s) pending) on the review page, "
                "http://127.0.0.1:8765 while `pokepipe watch run` or `review serve` runs")
    if v.status == Status.DONE:
        unsent = [n for n in v.posts_rendered if n not in v.drafts_sent]
        if unsent:
            return f"send posts {unsent} to TikTok: `pokepipe tiktok draft {slug}`"
        return "posts sent as drafts: finish them in the TikTok app" if v.drafts_sent else ""
    if v.watcher_job:
        return "nothing: the watcher works on it while `pokepipe watch run` runs"
    return {
        Status.COLLECTING: f"`pokepipe collection apply {slug}`",
        Status.NARRATING: f"`pokepipe narrate script {slug}` then `narrate voice {slug}`",
        Status.RENDERING: f"`pokepipe render post {slug}`",
    }.get(v.status, "")


def _auto_summary(review: ReviewState | None) -> str | None:
    a = review.auto if review else None
    if a is None:
        return None
    done = ", finished the review itself" if a.completed_by_auto else ""
    return f"{a.mode}: {a.confirmed} confirmed, {len(a.exceptions)} exception(s){done}"


# --- the reader ---------------------------------------------------------------------------


class PipelineReader:
    """Read-only view of one data directory. Holds paths only, never data, so every
    answer reflects the files as they are when the question is asked."""

    def __init__(self, data_dir: Path, inbox: Path | None = None) -> None:
        self.data_dir = data_dir
        self.sets_root = data_dir / "sets"
        self.videos_root = data_dir / "videos"
        self.collections_root = data_dir / "collection"
        self.inbox = inbox or data_dir / "inbox"
        self._collections = CollectionStore(self.collections_root)

    # --- lookups shared by the tools -------------------------------------------------------

    def cached_sets(self) -> list[CardSet]:
        out = []
        for meta in sorted(self.sets_root.glob("*/set.json")):
            card_set = _read_model(meta, CardSet)
            if (card_set and card_set.id not in HIDDEN_SETS
                    and (meta.parent / "cards.json").exists()):
                out.append(card_set)
        return out

    def set_names(self) -> dict[str, str]:
        return {s.id: s.name for s in self.cached_sets()}

    def resolve_set(self, ref: str) -> CardSet:
        """A set by id, else by name (exact, then a unique partial match), so a chat
        client can pass what the user said ("151") as well as the id."""
        ref = ref.strip()
        if SET_ID_RE.match(ref.lower()):
            cache = SetCache(self.sets_root, ref.lower())
            if cache.exists():
                return cache.load_set()
        sets = self.cached_sets()
        key = ref.casefold()
        exact = [s for s in sets if s.name.casefold() == key]
        partial = [s for s in sets if key and key in s.name.casefold()]
        found = exact or partial
        if len(found) == 1:
            return found[0]
        listing = ", ".join(f"{s.id} ({s.name})" for s in sets[:30]) or "none"
        if len(found) > 1:
            raise QueryError(f"{ref!r} matches several sets: "
                             + ", ".join(f"{s.id} ({s.name})" for s in found))
        raise QueryError(f"no cached set {ref!r}. Cached sets: {listing}")

    def master(self, card_set: CardSet) -> MasterSet:
        cache = SetCache(self.sets_root, card_set.id)
        cards = sorted(cache.load_cards(), key=lambda c: c.sort_key())
        return MasterSet(card_set, cards)

    def collection_names(self) -> list[str]:
        if not self.collections_root.exists():
            return []
        return sorted(p.name for p in self.collections_root.iterdir()
                      if p.is_dir() and NAME_RE.match(p.name))

    def load_collection(self, name: str, set_id: str) -> Collection:
        """`main` always exists (empty until a video is applied); any other name must
        be one that was created, so a typo isn't answered with "you own nothing"."""
        if not NAME_RE.match(name):
            raise QueryError(f"bad collection name {name!r}")
        known = self.collection_names()
        if name != "main" and name not in known:
            raise QueryError(f"no collection {name!r}. Collections: "
                             f"{', '.join(known) or 'none yet'}")
        return self._collections.load(name, set_id)

    def video_dir(self, slug: str) -> Path:
        slug = slug.strip()
        path = self.videos_root / slug
        if SLUG_RE.match(slug) and ((path / "job.json").exists()
                                    or (path / "pulls.json").exists()):
            return path
        recent = [p.name for p in self._video_dirs()[:10]]
        raise QueryError(f"no video {slug!r}. Recent videos: {', '.join(recent) or 'none'}")

    def _video_dirs(self) -> list[Path]:
        """Video folders with any pipeline output, newest first."""
        if not self.videos_root.exists():
            return []
        dirs = [p for p in self.videos_root.iterdir()
                if p.is_dir() and SLUG_RE.match(p.name)
                and ((p / "job.json").exists() or (p / "pulls.json").exists())]
        return sorted(dirs, key=lambda p: _when(self._started_at(p)), reverse=True)

    def _started_at(self, video_dir: Path) -> str | None:
        job = _read_model(video_dir / "job.json", Job)
        if job and job.history:
            return job.history[0].at
        return _mtime_iso(video_dir / "pulls.json")

    # --- tools ---------------------------------------------------------------------------

    def list_collections(
        self,
        collection: Annotated[str | None, Field(
            description="Only this collection; omit for all of them.")] = None,
    ) -> CollectionsOverview:
        """Every (collection, set) pair with progress, plus the sets cached on disk."""
        names = self.collection_names()
        if collection is not None:
            if collection not in names:
                raise QueryError(f"no collection {collection!r}. Collections: "
                                 f"{', '.join(names) or 'none yet'}")
            names = [collection]
        masters: dict[str, MasterSet | None] = {}
        rows = []
        for name in names:
            for path in sorted((self.collections_root / name).glob("*.json")):
                coll = _read_model(path, Collection)
                if coll is None:
                    continue
                rows.append(self._summary(coll, masters))
        sets = [SetRef(set_id=s.id, name=s.name, release_date=s.release_date)
                for s in self.cached_sets()]
        return CollectionsOverview(collections=rows, cached_sets=sets)

    def _summary(self, coll: Collection, masters: dict[str, MasterSet | None]
                 ) -> CollectionSetSummary:
        if coll.set_id not in masters:
            cache = SetCache(self.sets_root, coll.set_id)
            masters[coll.set_id] = self.master(cache.load_set()) if cache.exists() else None
        master = masters[coll.set_id]
        counts = coll.counts()
        videos = [c for k, c in coll.contributions.items() if k != MANUAL]
        manual = coll.contributions.get(MANUAL)
        return CollectionSetSummary(
            collection=coll.name, set_id=coll.set_id,
            set_name=master.card_set.name if master else coll.set_id,
            progress=ProgressView.of(master.progress(counts)) if master else None,
            videos_applied=len(videos),
            manual_copies=len(manual.slots) if manual else 0,
            copies=sum(counts.values()),
            last_applied_at=max((c.applied_at for c in videos), default=None, key=_when),
            note="" if master else f"set {coll.set_id} isn't cached, so totals are unknown",
        )

    def set_progress(self, set_id: SetArg, collection: CollectionArg = "main") -> SetProgress:
        """Master/full/base progress for one set, by rarity, with where the cards came from."""
        card_set = self.resolve_set(set_id)
        master = self.master(card_set)
        coll = self.load_collection(collection, card_set.id)
        counts = coll.counts()
        sources = sorted(coll.contributions.values(), key=lambda c: _when(c.applied_at),
                         reverse=True)
        return SetProgress(
            collection=collection, set_id=card_set.id, set_name=card_set.name,
            printed_total=card_set.printed_total,
            progress=ProgressView.of(master.progress(counts)),
            copies=sum(counts.values()),
            duplicates=sum(n - 1 for n in counts.values() if n > 1),
            by_rarity=rarity_breakdown(master, counts),
            sources=[SourceRow(source=c.source, copies=len(c.slots), applied_at=c.applied_at)
                     for c in sources[:SOURCES_MAX]],
        )

    def missing_cards(
        self,
        set_id: SetArg,
        collection: CollectionArg = "main",
        variant: Annotated[Variant | None, Field(
            description="Only this printing, e.g. 'reverse' for the reverse-holo set.")] = None,
        rarity: Annotated[str | None, Field(
            max_length=60,
            description="Only this rarity (e.g. 'Illustration Rare'), or 'hits' for "
                        "Double Rare and above.")] = None,
        limit: Annotated[int, Field(ge=1, le=MISSING_MAX)] = MISSING_DEFAULT,
    ) -> MissingCards:
        """Printings of a set not owned yet, in collector-number order."""
        card_set = self.resolve_set(set_id)
        master = self.master(card_set)
        counts = self.load_collection(collection, card_set.id).counts()
        keep = rarity_filter(rarity, master.cards)
        missing = master.missing(counts)
        matched = [(c, v) for c, v in missing if (variant is None or v == variant) and keep(c)]
        limit = _clamp(limit, MISSING_MAX)
        filters = ", ".join(x for x in (f"printing={variant}" if variant else "",
                                        f"rarity={rarity}" if rarity else "") if x) or "none"
        return MissingCards(
            collection=collection, set_id=card_set.id, set_name=card_set.name,
            filters=filters, missing_total=len(missing), matched=len(matched),
            truncated=len(matched) > limit,
            cards=[MissingSlot(card_id=c.id, number=c.number, name=c.name, rarity=c.rarity,
                               printing=v) for c, v in matched[:limit]],
        )

    def video_pulls(
        self,
        slug: SlugArg,
        only: Annotated[Literal["all", "hits", "new"], Field(
            description="'hits' = chase cards, 'new' = printings new to the collection")] = "all",
        limit: Annotated[int, Field(ge=1, le=PULLS_MAX)] = PULLS_DEFAULT,
    ) -> VideoPulls:
        """What one video pulled, what was new, its chase hits and its market value."""
        from pokepipe.narration.script import pull_ids  # the p<pack>-<n> ids used everywhere

        vdir = self.video_dir(slug)
        report = _read_model(vdir / "collection.json", VideoReport)
        if report is None:
            status = self._video_status(vdir, self.set_names(), detail=False)
            raise QueryError(
                f"video {vdir.name!r} has no collection report yet (status: {status.status}; "
                f"next: {status.next_step or 'wait'}). Its cards are known once the review "
                "is finished and the video is added to the collection.")
        values = _read_model(vdir / "values.json", VideoValues)
        usd = {x.pull_id: x.usd for x in values.pulls} if values else {}
        cards = [
            PulledCard(pull_id=pid, pack=p.pack, number=p.number, name=p.name,
                       rarity=p.rarity, printing=p.variant, new=p.new, new_card=p.new_card,
                       hit=is_special(p.rarity), usd=usd.get(pid))
            for pid, p in pull_ids(report).items()
        ]
        chosen = {"all": cards, "hits": [c for c in cards if c.hit],
                  "new": [c for c in cards if c.new]}[only]
        limit = _clamp(limit, PULLS_MAX)
        per_pack = values.per_pack_usd if values else {}
        return VideoPulls(
            slug=vdir.name, collection=report.collection, set_id=report.set_id,
            set_name=report.set_name, pulls_total=len(cards),
            new_printings=sum(c.new for c in cards), new_cards=sum(c.new_card for c in cards),
            hits=[c for c in cards if c.hit],
            packs=[PackSummary(index=p.index, new_slots=p.new_slots,
                               value_usd=per_pack.get(p.index),
                               master_after=f"{p.progress_after.master_owned}/"
                                            f"{p.progress_after.master_total}")
                   for p in report.packs],
            before=ProgressView.of(report.before), after=ProgressView.of(report.after),
            value=VideoValueSummary(
                total_usd=values.total_usd, priced=values.priced, unpriced=values.unpriced,
                unpriced_hits=[f"{x.pull_id} {x.name}" for x in unpriced_hits(values)],
            ) if values else None,
            filter=only, truncated=len(chosen) > limit, pulls=chosen[:limit],
            warnings=report.warnings,
        )

    def pipeline_status(
        self,
        slug: Annotated[str | None, Field(
            max_length=81, description="One video in detail (with history); omit for all.")
        ] = None,
        status: Annotated[Literal[
            "queued", "detecting", "awaiting_review", "collecting", "narrating",
            "rendering", "done", "failed"] | None, Field(
            description="Only videos in this state, e.g. 'failed'.")] = None,
        limit: Annotated[int, Field(ge=1, le=VIDEOS_MAX)] = VIDEOS_DEFAULT,
    ) -> PipelineStatus:
        """Where each video is: status, failures, review, posts rendered and drafts sent."""
        names = self.set_names()
        if slug is not None:
            videos = [self._video_status(self.video_dir(slug), names, detail=True)]
        else:
            videos = [self._video_status(d, names, detail=False) for d in self._video_dirs()]
        by_status = dict(Counter(v.status for v in videos))
        if status is not None:
            videos = [v for v in videos if v.status == status]
        limit = _clamp(limit, VIDEOS_MAX)
        inbox = [InboxFile(name=f["name"], set_id=f["set_id"],
                           size_mb=round(f["size"] / 1e6, 1)) for f in inbox_waiting(self.inbox)]
        return PipelineStatus(videos_total=sum(by_status.values()), by_status=by_status,
                              truncated=len(videos) > limit, videos=videos[:limit],
                              inbox_waiting=inbox[:VIDEOS_MAX])

    def _video_status(self, vdir: Path, names: dict[str, str], detail: bool) -> VideoStatus:
        """The control room's view of a video (dashboard.job_view), plus posts planned,
        drafts sent and value. A video run by hand gets a status inferred from its files."""
        from pokepipe.tiktok.service import RECORD

        review = _read_model(vdir / "review.json", ReviewState)
        plan = _read_model(vdir / "posts.json", PostPlan)
        values = _read_model(vdir / "values.json", VideoValues)
        job = _read_model(vdir / "job.json", Job)
        rendered = sorted(int(d.name) for d in (vdir / "posts").glob("*")
                          if d.name.isdigit() and (d / "post.mp4").exists())
        watcher = job is not None
        if job is None:
            set_id = (review.set_id if review
                      else str(_read_json(vdir / "pulls.json").get("set_id", "?")))
            status = infer_status(review, (vdir / "collection.json").exists(),
                                  len(plan.posts) if plan else 0, len(rendered))
            job = Job(slug=vdir.name, source="", set_id=set_id, status=status)
        view = job_view(job, vdir, names)
        v = VideoStatus(
            slug=job.slug, set_id=job.set_id, set_name=view["set_name"],
            status=job.status.value, step=STEPS[step_index(job)][1], watcher_job=watcher,
            error=job.error, started_at=view["started_at"] or _mtime_iso(vdir / "pulls.json"),
            updated_at=view["updated_at"], message=view["message"],
            packs=view["packs"], pulls=view["pulls"],
            review_pending=view["review_pending"], review_completed=view["review_completed"],
            auto_review=_auto_summary(review), api_cost_usd=view["cost_usd"],
            posts_planned=len(plan.posts) if plan else 0, posts_rendered=rendered,
            drafts_sent=[n for n in rendered if (vdir / "posts" / str(n) / RECORD).exists()],
            value_usd=values.total_usd if values else None,
            history=[Event(at=e.at, status=e.status.value, message=e.message[:300])
                     for e in job.history[-8:]] if detail else [],
        )
        v.next_step = next_step(v, job.failed_at.value if job.failed_at else None)
        return v

    def recent_activity(
        self,
        slug: Annotated[str | None, Field(
            max_length=81, description="Only this video's activity; omit for everything.")
        ] = None,
        limit: Annotated[int, Field(ge=1, le=ACTIVITY_MAX)] = ACTIVITY_DEFAULT,
    ) -> RecentActivity:
        """A merged timeline: job status changes, finished reviews, videos added to a
        collection, manual additions and drafts sent to TikTok."""
        from pokepipe.tiktok.service import RECORD

        dirs = [self.video_dir(slug)] if slug is not None else self._video_dirs()
        items: list[ActivityItem] = []
        for vdir in dirs:
            job = _read_model(vdir / "job.json", Job)
            for e in job.history if job else []:
                text = f"{e.status.value}" + (f": {e.message[:200]}" if e.message else "")
                items.append(ActivityItem(at=e.at, kind="job", slug=vdir.name, summary=text))
            review = _read_model(vdir / "review.json", ReviewState)
            if review and review.completed:
                by = " by the auto-reviewer" if review.auto and review.auto.completed_by_auto \
                    else ""
                items.append(ActivityItem(
                    at=review.updated_at, kind="review", slug=vdir.name,
                    summary=f"review finished{by}: {len(review.kept())} cards kept"))
            for rec in sorted((vdir / "posts").glob(f"*/{RECORD}")):
                sent_at = _read_json(rec).get("sent_at")
                if sent_at:
                    items.append(ActivityItem(
                        at=sent_at, kind="tiktok", slug=vdir.name,
                        summary=f"post {rec.parent.name} sent to the TikTok inbox as a draft"))
        for name in self.collection_names():
            for path in sorted((self.collections_root / name).glob("*.json")):
                coll = _read_model(path, Collection)
                for c in coll.contributions.values() if coll else []:
                    if slug is not None and c.source != slug:
                        continue
                    what = ("manual copies recorded" if c.source == MANUAL
                            else f"{c.source} added")
                    items.append(ActivityItem(
                        at=c.applied_at, kind="collection",
                        slug=None if c.source == MANUAL else c.source,
                        summary=f"{what} to {name}/{coll.set_id}: {len(c.slots)} copies"))
        items.sort(key=lambda i: _when(i.at), reverse=True)
        limit = _clamp(limit, ACTIVITY_MAX)
        return RecentActivity(truncated=len(items) > limit, items=items[:limit])
