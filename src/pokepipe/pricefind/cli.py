"""`pokepipe prices ...` — find prices for unpriced cards, approve them, write the sheet.

    pokepipe prices find <slug> | --set <id>   agent proposes rows, checks run, then waits
    pokepipe prices pending                    runs waiting for you
    pokepipe prices show <run>                 proposals, evidence, checks
    pokepipe prices approve <run> [ids] | --all
    pokepipe prices edit <run> <id> --usd 12.50 [--note ...]
    pokepipe prices reject <run> <ids> [--reason ...]
    pokepipe prices resume <run>               writes the approved rows to the sheet
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from pokepipe.config import get_settings

app = typer.Typer(help="Price finder: an agent proposes price-sheet rows; you approve them.")
console = Console()

STATUS_STYLE = {"pending": "yellow", "approved": "green", "rejected": "red"}


def _store():
    from pokepipe.pricefind.store import PriceStore

    return PriceStore(get_settings().prices_dir)


def _finder(live: bool = True):
    from pokepipe.cards.api import PokemonTCGClient
    from pokepipe.narration.script import anthropic_client
    from pokepipe.pricefind.agent import PriceAgentSettings
    from pokepipe.pricefind.graph import PriceFinder, open_checkpointer
    from pokepipe.pricefind.service import load_context
    from pokepipe.pricefind.sources import PokemonTCGSource, QuotesFileSource

    s = get_settings()

    def sources(set_id: str):
        out = [QuotesFileSource(s.price_quotes_dir, set_id)]
        if live and s.price_live_lookup:
            out.insert(0, PokemonTCGSource(
                PokemonTCGClient(s.pokemontcg_base_url, api_key=s.pokemontcg_api_key)))
        return out

    return PriceFinder(
        store=_store(),
        context=lambda set_id: load_context(s.sets_dir, s.prices_dir, set_id),
        client=lambda: anthropic_client(s.anthropic_api_key, s.anthropic_workspace_id),
        sources=sources,
        checkpointer=open_checkpointer(s.price_checkpoints),
        sheets_dir=s.prices_dir,
        settings=PriceAgentSettings(model=s.price_model, effort=s.price_effort,
                                    max_turns=s.price_max_turns, max_usd=s.price_max_usd),
    )


def _fail(message: str) -> None:
    console.print(f"[red]{message}[/]")
    raise typer.Exit(1)


def _show(run) -> None:
    quotes = run.quote_map()
    names = {t.key: f"{t.name} #{t.number}" for t in run.targets}
    table = Table("#", "card", "printing", "usd", "conf", "status", "evidence",
                  "checks / reason")
    for p in run.proposals:
        ev = ", ".join(
            f"{q.id} {q.kind} {q.currency} {q.amount:g}" if (q := quotes.get(i)) else i
            for i in p.evidence)
        if p.status == "rejected" and p.decided_by == "checks":
            why = f"[red]{p.note}[/]"
        else:
            why = "; ".join(f"[yellow]{c.name}: {c.detail}[/]" for c in p.warnings)
            why = "\n".join(x for x in (p.reason, why, p.note) if x)
        price = f"${p.usd:,.2f}"
        if p.final_usd is not None and p.final_usd != p.usd:
            price = f"[s]{price}[/] ${p.final_usd:,.2f}"
        who = f" ({p.decided_by})" if p.decided_by else ""
        table.add_row(str(p.id), names.get(p.key, p.card_id), p.variant, price, p.confidence,
                      f"[{STATUS_STYLE[p.status]}]{p.status}{who}[/]", ev, why)
    console.print(table)
    for sk in run.skipped:
        console.print(f"[dim]skipped {sk.card_id}/{sk.variant}: {sk.why}[/]")
    console.print(f"{run.run_id}: {run.stage}, {len(run.targets)} printings, "
                  f"{len(run.quotes)} quotes, {run.turns} turns, ${run.usd:.3f}")
    if run.notes:
        console.print(f"[dim]{run.notes}[/]")
    if run.error:
        console.print(f"[yellow]{run.error}[/]")


def _next_step(run) -> None:
    if run.stage == "awaiting_approval":
        if run.pending:
            console.print(f"{len(run.pending)} waiting for you: "
                          f"`pokepipe prices approve {run.run_id} --all`, or approve / edit /"
                          " reject by number")
        else:
            console.print(f"Every proposal is decided: `pokepipe prices resume {run.run_id}` "
                          f"writes {len(run.approved)} rows to the price sheet")
    elif run.stage == "done":
        console.print(f"[green]{run.rows_written} rows written to "
                      f"{get_settings().prices_dir / (run.set_id + '.csv')}[/]")
    elif run.stage == "failed":
        console.print(f"`pokepipe prices resume {run.run_id}` retries the failed step")


@app.command()
def find(
    slug: str = typer.Argument(None, help="a video with a collection.json (its pulls)"),
    set_id: str = typer.Option(None, "--set", help="every unpriced card of a set instead"),
    include_all: bool = typer.Option(False, "--all", help="commons, uncommons and reverse "
                                                          "holos too (default: hits only)"),
    limit: int = typer.Option(None, help="max printings in this run (PRICE_MAX_TARGETS)"),
    live: bool = typer.Option(True, "--live/--offline",
                              help="--offline: the quotes file only, no pokemontcg.io"),
):
    """Find prices for unpriced cards: the agent proposes rows, the checks vet them,
    then the run waits for your approval."""
    from pokepipe.narration.service import NarrationError, VideoFiles
    from pokepipe.pricefind.service import create_run, load_context
    from pokepipe.pricefind.targets import set_targets, video_targets

    s = get_settings()
    if slug and set_id:
        _fail("give a video slug or --set, not both")
    if not slug and not set_id:
        _fail("give a video slug or --set")
    report = None
    if slug:
        try:
            report = VideoFiles(s.videos_dir / slug).load_report()
        except NarrationError as exc:
            _fail(str(exc))
        set_id = report.set_id
    try:
        ctx = load_context(s.sets_dir, s.prices_dir, set_id)
    except FileNotFoundError as exc:
        _fail(str(exc))
    targets = (video_targets(report, ctx.book, ctx.cards, include_all) if report
               else set_targets(ctx.cards, ctx.book, include_all))
    if not targets:
        console.print("[green]Nothing to price: every targeted printing has a price.[/]")
        return
    store = _store()
    run = create_run(store, set_id, targets, limit or s.price_max_targets, slug)
    console.print(f"Run {run.run_id}: looking for prices of {len(run.targets)} printings...")
    run = _finder(live).advance(run.run_id)
    _show(run)
    _next_step(run)


@app.command()
def pending():
    """Runs waiting for approval (or that failed), with what's left to decide."""
    runs = [r for r in _store().runs() if r.stage in ("awaiting_approval", "failed",
                                                      "proposing")]
    if not runs:
        console.print("No price runs waiting.")
        return
    table = Table()
    table.add_column("run", no_wrap=True)  # the id is what you type next
    for header in ("set", "video", "stage", "pending", "approved", "rejected"):
        table.add_column(header)
    for r in runs:
        rejected = sum(p.status == "rejected" for p in r.proposals)
        table.add_row(r.run_id, r.set_id, r.video_slug or "", r.stage, str(len(r.pending)),
                      str(len(r.approved)), str(rejected))
    console.print(table)


@app.command()
def show(run_id: str):
    """A run's proposals with their evidence, check results and decisions."""
    from pokepipe.pricefind.store import PriceError

    try:
        run = _store().load(run_id)
    except PriceError as exc:
        _fail(str(exc))
    _show(run)
    _next_step(run)


def _decide(action) -> None:
    from pokepipe.pricefind.store import PriceError

    try:
        action()
    except PriceError as exc:
        _fail(str(exc))


@app.command()
def approve(
    run_id: str,
    ids: list[int] = typer.Argument(None, help="proposal numbers (see `prices show`)"),
    approve_all: bool = typer.Option(False, "--all", help="every pending proposal"),
    note: str = typer.Option("", help="kept in the run and the audit log"),
):
    """Approve proposals at the price the agent proposed."""
    if not ids and not approve_all:
        _fail("name proposal numbers, or pass --all")
    store = _store()
    _decide(lambda: store.approve(run_id, None if approve_all else ids, note))
    _next_step(store.load(run_id))


@app.command()
def edit(
    run_id: str,
    pid: int = typer.Argument(..., help="proposal number"),
    usd: float = typer.Option(..., help="your price, in USD"),
    note: str = typer.Option("", help="where your number comes from"),
):
    """Approve a proposal at your own price (also for one the checks rejected)."""
    store = _store()
    _decide(lambda: store.edit(run_id, pid, usd, note))
    _next_step(store.load(run_id))


@app.command()
def reject(
    run_id: str,
    ids: list[int] = typer.Argument(..., help="proposal numbers"),
    reason: str = typer.Option("", help="kept in the run and the audit log"),
):
    """Reject proposals: nothing is written for them."""
    store = _store()
    _decide(lambda: store.reject(run_id, ids, reason))
    _next_step(store.load(run_id))


@app.command()
def resume(run_id: str):
    """Continue a run: write the approved rows once nothing is pending, or retry a
    step that failed."""
    from pokepipe.pricefind.store import PriceError

    try:
        run = _store().load(run_id)
    except PriceError as exc:
        _fail(str(exc))
    if run.stage == "done":
        console.print(f"{run_id} is done ({run.rows_written} rows written)")
        return
    if run.stage == "awaiting_approval" and run.pending:
        _fail(f"{len(run.pending)} proposals still pending: approve, edit or reject them first")
    run = _finder().advance(run_id)
    if run.stage != "done":
        _show(run)
    _next_step(run)
