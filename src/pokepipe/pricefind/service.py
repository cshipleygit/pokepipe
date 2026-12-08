"""The price finder's steps, each a plain function over a run file.

    create_run → propose (the model) → check (code) → [a person decides] → write

`graph.py` wires them into a checkpointed LangGraph graph with the approval as an
`interrupt()`; these functions hold the logic so each step is testable on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from pokepipe.cards.cache import SetCache
from pokepipe.cards.models import Card, CardSet
from pokepipe.cards.prices import Price, PriceBook, upsert_sheet
from pokepipe.pricefind.agent import PriceAgentSettings, build_price_agent, kickoff
from pokepipe.pricefind.checks import CheckRules, apply_checks, parse_day
from pokepipe.pricefind.models import (
    AuditEvent,
    PriceRun,
    Proposal,
    Skip,
    Target,
    _now,
)
from pokepipe.pricefind.sources import PriceSource
from pokepipe.pricefind.store import PriceStore
from pokepipe.pricefind.tools import PriceTools


@dataclass
class SetContext:
    """What every step needs to know about the set, loaded fresh per step so a sheet
    edited meanwhile is taken into account."""

    card_set: CardSet
    cards: dict[str, Card]
    book: PriceBook


def load_context(sets_root: Path, prices_dir: Path, set_id: str) -> SetContext:
    cache = SetCache(sets_root, set_id)
    if not cache.exists():
        raise FileNotFoundError(f"set {set_id!r} is not cached: run `pokepipe cards fetch`")
    return SetContext(cache.load_set(), {c.id: c for c in cache.load_cards()},
                      PriceBook.load(sets_root, set_id, prices_dir))


def create_run(store: PriceStore, set_id: str, targets: list[Target], limit: int,
               video_slug: str | None = None) -> PriceRun:
    """A new run file for the first `limit` targets (rarest first)."""
    run = PriceRun(run_id=store.new_run_id(video_slug or set_id), set_id=set_id,
                   video_slug=video_slug, targets=targets[:limit])
    left = len(targets) - len(run.targets)
    if left:
        run.notes = f"{left} more unpriced printings left for a later run (limit {limit})"
    store.save(run)
    store.log(AuditEvent(run_id=run.run_id, event="started", by="system",
                         detail=f"{len(run.targets)} printings to price"
                                + (f", video {video_slug}" if video_slug else "")))
    return run


# --- the model step --------------------------------------------------------------------


def _drafts(raw: list[dict], start: int) -> tuple[list[Proposal], list[Skip]]:
    """Agent drafts → numbered proposals. A draft that doesn't even parse is kept as a
    skip with the reason, so it is visible rather than dropped."""
    proposals, broken = [], []
    for d in raw:
        try:
            proposals.append(Proposal.model_validate(
                {**d, "id": start + len(proposals), "status": "pending"}))
        except ValidationError as exc:
            broken.append(Skip(card_id=str(d.get("card_id", "?")),
                               variant=str(d.get("variant", "?")),
                               why=f"malformed proposal: {exc.errors()[0]['msg']}"))
    return proposals, broken


def propose(run: PriceRun, ctx: SetContext, client, sources: list[PriceSource],
            settings: PriceAgentSettings, today: date) -> PriceRun:
    """Run the agent on the run's targets and record its drafts (unchecked).

    A budget stop, refusal or turn limit ends the search with whatever was found and
    the reason in `error`. An exception (network, API) propagates, so the graph stops
    at this step and `resume` retries it.
    """
    run.model = settings.model
    if run.targets:
        tools = PriceTools(ctx.cards, run.targets, ctx.book, sources)
        graph = build_price_agent(client, tools, settings)
        state = graph.invoke(
            {"messages": [kickoff(ctx.card_set.name, run.targets, today.isoformat())]},
            {"recursion_limit": 4 * settings.max_turns + 4})
        proposals, broken = _drafts(state.get("proposals", []), 1)
        run.quotes = tools.quotes
        run.proposals = proposals
        run.skipped = [*state.get("skipped", []), *broken]
        run.notes = "\n".join(x for x in (run.notes, state.get("notes", "")) if x)
        run.turns = state.get("turns", 0)
        run.usd = round(state.get("usd", 0.0), 4)
        run.tool_calls = state.get("calls", [])
        run.error = state.get("error") or (None if state.get("done")
                                           else "turn limit reached")
    covered = {p.key for p in run.proposals} | {f"{s.card_id}/{s.variant}" for s in run.skipped}
    run.skipped += [Skip(card_id=t.card_id, variant=t.variant,
                         why="not addressed by the agent")
                    for t in run.targets if t.key not in covered]
    run.proposed = True
    return run


def proposal_events(run: PriceRun) -> list[AuditEvent]:
    out = [AuditEvent(run_id=run.run_id, event="proposed", by="agent", printing=p.key,
                      usd=p.usd, detail=f"{p.confidence}: {p.reason} [{', '.join(p.evidence)}]")
           for p in run.proposals]
    out += [AuditEvent(run_id=run.run_id, event="proposed", by="agent",
                       printing=f"{s.card_id}/{s.variant}", detail=f"skipped: {s.why}")
            for s in run.skipped]
    if run.error:
        out.append(AuditEvent(run_id=run.run_id, event="proposed", by="system",
                              detail=f"search stopped early: {run.error}"))
    return out


# --- the code step -----------------------------------------------------------------------


def check(run: PriceRun, ctx: SetContext, today: date,
          rules: CheckRules = CheckRules()) -> PriceRun:
    apply_checks(run.proposals, run.targets, run.quotes, ctx.book, ctx.cards, today, rules)
    run.checked = True
    run.stage = "awaiting_approval"
    return run


def check_events(run: PriceRun) -> list[AuditEvent]:
    out = []
    for p in run.proposals:
        if p.decided_by == "checks":
            detail = f"rejected: {p.note}"
        else:
            warns = "; ".join(f"{c.name}: {c.detail}" for c in p.warnings)
            detail = "passed" + (f" with warnings: {warns}" if warns else "")
        out.append(AuditEvent(run_id=run.run_id, event="checked", by="checks",
                              printing=p.key, usd=p.usd, detail=detail))
    return out


# --- writing the sheet ---------------------------------------------------------------------


def sheet_row(run: PriceRun, p: Proposal) -> Price:
    """The sheet row for an approved proposal. The source names where the number came
    from and the run that proposed it; `as_of` is when it was observed."""
    assert p.final_usd is not None
    tag = f"price-finder {run.run_id}"
    if p.final_usd != p.usd:  # the person's own number
        decided = (p.decided_at or _now())[:10]
        return Price(card_id=p.card_id, variant=p.variant, usd=p.final_usd,
                     source=f"set by hand ({tag}" + (f": {p.note})" if p.note else ")"),
                     as_of=decided)
    quotes = run.quote_map()
    exact = [quotes[q] for q in p.evidence
             if q in quotes and quotes[q].card_id == p.card_id
             and quotes[q].variant == p.variant and quotes[q].currency == "USD"]
    sources = sorted({f"{q.source} {q.kind}" for q in exact})
    days = [d for d in (parse_day(q.as_of) for q in exact) if d]
    return Price(card_id=p.card_id, variant=p.variant, usd=p.final_usd,
                 source=f"{'; '.join(sources)} ({tag}, approved)",
                 as_of=max(days).isoformat() if days else (p.decided_at or _now())[:10])


def write(run: PriceRun, store: PriceStore, sheets_dir: Path) -> PriceRun:
    """Write every approved row to `<sheets_dir>/<set_id>.csv`. Only reached once
    nothing is pending; rejected proposals write nothing."""
    rows = [sheet_row(run, p) for p in run.approved]
    events = []
    if rows:
        replaced = {(r.card_id, r.variant): r for r in
                    upsert_sheet(sheets_dir / f"{run.set_id}.csv", rows)}
        for r in rows:
            old = replaced.get((r.card_id, r.variant))
            events.append(AuditEvent(
                run_id=run.run_id, event="written", by="system",
                printing=f"{r.card_id}/{r.variant}", usd=r.usd,
                detail=f"{r.source}, as of {r.as_of}"
                       + (f"; replaced ${old.usd:.2f} ({old.source})" if old else "")))
    run.rows_written = len(rows)
    run.stage, run.written_at = "done", _now()
    store.log(*events, AuditEvent(run_id=run.run_id, event="written", by="system",
                                  detail=f"{len(rows)} rows to {run.set_id}.csv"))
    return run


