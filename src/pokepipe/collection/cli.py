"""`pokepipe collection ...` — stage 4 commands."""

from __future__ import annotations

from collections import Counter

import typer
from rich.console import Console
from rich.table import Table

from pokepipe.collection import service
from pokepipe.collection.models import Progress
from pokepipe.config import get_settings
from pokepipe.review.store import ReviewStore

app = typer.Typer(help="Stage 4: master-set progress, updated from reviewed videos.")
console = Console()

NameOpt = typer.Option("main", "--name", "-n", help="Collection name (use e.g. 'test' for trials)")


def _stores():
    s = get_settings()
    return (
        service.CollectionStore(s.data_dir / "collection"),
        ReviewStore(s.data_dir / "videos", s.sets_dir),
        s.sets_dir,
    )


def _fmt(p: Progress) -> str:
    return (f"master {p.master_owned}/{p.master_total} ({p.master_pct:.1f}%) · "
            f"cards {p.full_owned}/{p.full_total} · base {p.base_owned}/{p.base_total}")


def _run(fn):
    try:
        return fn()
    except service.CollectionError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc


@app.command()
def apply(slug: str, name: str = NameOpt):
    """Add a finished review's pulls to a collection (re-running replaces them)."""
    store, reviews, sets_root = _stores()
    report = _run(lambda: service.apply_video(store, reviews, sets_root, slug, name))

    table = Table("pack", "new", "master after")
    for p in report.packs:
        a = p.progress_after
        table.add_row(str(p.index), f"+{p.new_slots}", f"{a.master_owned}/{a.master_total}")
    console.print(table)
    hits = [p for p in report.pulls if p.new and p.rarity not in ("Common", "Uncommon")]
    if hits:
        console.print("New rares & up: " + ", ".join(
            f"{p.name} ({p.rarity}{', reverse' if p.variant == 'reverse' else ''})" for p in hits))
    for w in report.warnings:
        console.print(f"[yellow]warning:[/] {w}")
    console.print(f"[bold]{report.set_name}[/] ({name}): +{report.new_count} new")
    console.print(f"  before: {_fmt(report.before)}")
    console.print(f"  after:  {_fmt(report.after)}")


@app.command()
def status(set_id: str, name: str = NameOpt):
    """Master-set progress for a set, broken down by rarity."""
    store, _, sets_root = _stores()
    master = _run(lambda: service.load_master(sets_root, set_id))
    coll = store.load(name, set_id)
    counts = coll.counts()
    console.print(f"[bold]{master.card_set.name}[/] ({name}): {_fmt(master.progress(counts))}")

    owned: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for card in master.cards:
        for v in card.variant_list():
            key = f"{card.rarity or '?'}{' (reverse)' if v == 'reverse' else ''}"
            total[key] += 1
            owned[key] += counts[f"{card.id}/{v}"] > 0
    table = Table("rarity / printing", "owned", "total")
    for key in total:
        table.add_row(key, str(owned[key]), str(total[key]))
    console.print(table)
    sources = ", ".join(f"{k} ({len(c.slots)})" for k, c in coll.contributions.items()) or "none"
    console.print(f"Sources: {sources}")


@app.command()
def missing(
    set_id: str,
    name: str = NameOpt,
    variant: str = typer.Option(None, help="Only this printing: normal, holo, reverse"),
):
    """List master-set slots you don't own yet."""
    store, _, sets_root = _stores()
    master = _run(lambda: service.load_master(sets_root, set_id))
    rows = master.missing(store.load(name, set_id).counts(), variant)
    table = Table("no.", "card", "rarity", "printing")
    for card, v in rows:
        table.add_row(card.number, card.name, card.rarity or "", v)
    console.print(table)
    console.print(f"{len(rows)} missing")


@app.command()
def add(
    set_id: str,
    card_id: str,
    variant: str = typer.Option(None, help="normal, holo or reverse (default: base printing)"),
    count: int = typer.Option(1, help="Copies to add; negative removes manual copies"),
    name: str = NameOpt,
):
    """Record cards you own from outside the videos (e.g. your existing binder)."""
    store, _, sets_root = _stores()
    s = _run(lambda: service.adjust_manual(store, sets_root, set_id, card_id, variant, count, name))
    console.print(f"{'Added' if count >= 0 else 'Removed'} {abs(count)} × {s}")


@app.command()
def remove(slug: str, name: str = NameOpt):
    """Undo a video's contribution to a collection."""
    store, reviews, _ = _stores()
    set_id = reviews.load(slug).set_id
    if service.remove_video(store, set_id, slug, name):
        console.print(f"Removed {slug} from {name}/{set_id}")
    else:
        console.print(f"{slug} was not applied to {name}/{set_id}")


@app.command()
def value(slug: str):
    """Price every pull of a video (exact printing) → data/videos/<slug>/values.json.
    Prices come from data/prices/<set>.csv, then pokemontcg.io's TCGplayer market."""
    from pokepipe.cards.prices import PriceBook
    from pokepipe.collection.values import unpriced_hits, write_values
    from pokepipe.narration.service import NarrationError, VideoFiles

    s = get_settings()
    files = VideoFiles(s.videos_dir / slug)
    try:
        report = files.load_report()
    except NarrationError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    book = PriceBook.load(s.sets_dir, report.set_id, s.prices_dir)
    values = write_values(files.root, report, book)
    table = Table("pull", "card", "printing", "price", "source")
    for x in sorted((x for x in values.pulls if x.usd is not None), key=lambda x: -x.usd):
        table.add_row(x.pull_id, x.name, x.variant, f"${x.usd:,.2f}", f"{x.source} {x.as_of or ''}")
    console.print(table)
    console.print(f"Total ${values.total_usd:,.2f} from {values.priced} priced pulls "
                  f"({values.unpriced} unpriced) → {files.root / 'values.json'}")
    missing = unpriced_hits(values)
    for x in missing:
        console.print(f"[yellow]no price for hit {x.pull_id} {x.name} ({x.variant}): add it "
                      f"to {s.prices_dir / (report.set_id + '.csv')}[/]")
    if missing:
        console.print(f"or let the price finder propose rows: `pokepipe prices find {slug}`")


# --- profit / loss (private: never shown in a video) ----------------------------------

cost_app = typer.Typer(help="What the products opened in a video cost (private, for P/L).")
app.add_typer(cost_app, name="cost")


def _ledger(name: str | None = None):
    from pokepipe.collection.pnl import Ledger

    return Ledger.from_settings(get_settings(), name)


def _money(usd: float | None, signed: bool = False) -> str:
    if usd is None:
        return "—"
    if not signed:
        return f"${usd:,.2f}"
    colour = "green" if usd >= 0 else "red"
    return f"[{colour}]{'+' if usd >= 0 else '−'}${abs(usd):,.2f}[/]"


def _paid(p) -> str:
    each = f" ({p.quantity} × {p.unit_cost:,.2f})" if p.quantity > 1 else ""
    if p.currency == "USD":
        return f"${p.total:,.2f}{each}"
    usd = f" = ${p.usd:,.2f}" if p.usd is not None else " [yellow](no USD rate)[/]"
    return f"{p.total:,.2f} {p.currency}{each}{usd}"


def _costs_table(purchases) -> Table:
    table = Table("id", "product", "paid", "store", "bought")
    for p in purchases:
        table.add_row(p.id, p.product, _paid(p), p.store or "", str(p.bought_on or ""))
    return table


@cost_app.command("add")
def cost_add(
    slug: str,
    product: str = typer.Argument(..., help="e.g. 'Elite Trainer Box', 'Booster bundle'"),
    unit_cost: float = typer.Argument(..., help="Price paid for one, tax included"),
    qty: int = typer.Option(1, "--qty", "-q", help="How many of this product"),
    currency: str = typer.Option("USD", help="Currency paid in (ISO code)"),
    usd_rate: float = typer.Option(None, help="USD per 1 unit of --currency, as charged "
                                              "(needed for P/L when not USD)"),
    store: str = typer.Option(None, help="Where it was bought"),
    bought_on: str = typer.Option(None, "--date", help="When it was bought (YYYY-MM-DD)"),
    note: str = typer.Option(None),
):
    """Record a product opened in a video (one line per product; several are fine)."""
    from pydantic import ValidationError

    from pokepipe.collection.purchases import PurchaseIn

    ledger = _ledger()
    if not ledger.has_video(slug):
        console.print(f"[red]no video {slug!r} in {ledger.videos_dir}[/]")
        raise typer.Exit(1)
    try:
        item = PurchaseIn(product=product, unit_cost=unit_cost, quantity=qty,
                          currency=currency, usd_rate=usd_rate, store=store,
                          bought_on=bought_on, note=note)
    except ValidationError as exc:
        for err in exc.errors():
            console.print(f"[red]{'.'.join(map(str, err['loc']))}: {err['msg']}[/]")
        raise typer.Exit(1) from exc
    p = ledger.purchases.add(slug, item)
    console.print(f"Recorded {p.product}: {_paid(p)} (id {p.id}) → "
                  f"{ledger.purchases.path(slug)}")
    if p.usd is None:
        console.print("[yellow]P/L leaves it out until it has a USD rate: remove it and "
                      "add it again with --usd-rate[/]")


@cost_app.command("list")
def cost_list(slug: str):
    """What was recorded for a video."""
    from pokepipe.collection.purchases import PurchaseError

    try:
        purchases = _ledger().purchases.load(slug).purchases
    except PurchaseError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    if not purchases:
        console.print(f"No cost recorded for {slug}.")
        return
    console.print(_costs_table(purchases))


@cost_app.command("remove")
def cost_remove(slug: str, purchase_id: str = typer.Argument(..., help="id from `cost list`")):
    """Remove one recorded product."""
    from pokepipe.collection.purchases import PurchaseError

    try:
        p = _ledger().purchases.remove(slug, purchase_id)
    except PurchaseError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    console.print(f"Removed {p.product} ({_paid(p)}) from {slug}")


def _video_report(v) -> None:
    from pokepipe.collection.pnl import PRICE_BASIS

    if v.purchases:
        console.print(_costs_table(v.purchases))
    rows = Table(show_header=False, box=None)
    rows.add_row("value", _money(v.value_usd) + (" (at least)" if v.value_is_lower_bound
                                                else ""),
                 f"{v.priced} priced, {v.unpriced} unpriced pulls")
    rows.add_row("cost", _money(v.cost_usd), f"{len(v.purchases)} product line(s)")
    rows.add_row("net", _money(v.net_usd, signed=True)
                 + (" (at least)" if v.net_usd is not None and v.value_is_lower_bound else ""),
                 f"{v.roi_pct:+.1f}% on cost" if v.roi_pct is not None else "")
    console.print(rows)
    console.print(f"[dim]value = {PRICE_BASIS}[/]")
    for problem in v.problems:
        console.print(f"[yellow]· {problem}[/]")


@app.command()
def pnl(
    slug: str = typer.Argument(None, help="One video; omit for every series"),
    series: str = typer.Option(None, "--series", "-s", help="A set id: every video of "
                                                            "that set in the collection"),
    name: str = NameOpt,
):
    """Profit/loss: value pulled minus what the products cost, per video or per series
    (a series = one set's videos in a collection). Private: never shown in a video."""
    ledger = _ledger(name)
    if slug:
        if not ledger.has_video(slug):
            console.print(f"[red]no video {slug!r} in {ledger.videos_dir}[/]")
            raise typer.Exit(1)
        console.print(f"[bold]{slug}[/]")
        _video_report(ledger.video(slug))
        return

    all_series = _run(lambda: [ledger.series(series)] if series else ledger.all_series())
    if not all_series:
        console.print(f"No videos applied to collection {name!r} yet.")
        return
    for s in all_series:
        table = Table("video", "cost", "value", "net", "ROI", "note",
                      title=f"{s.set_id} ({s.collection})", title_justify="left")
        for v in s.videos:
            table.add_row(v.video_slug, _money(v.cost_usd),
                          _money(v.value_usd) + ("+" if v.value_is_lower_bound else ""),
                          _money(v.net_usd, signed=True),
                          f"{v.roi_pct:+.1f}%" if v.roi_pct is not None else "",
                          "" if v.status == "complete" else "; ".join(
                              p.split(":")[0] for p in v.problems))
        table.add_section()
        table.add_row(f"total ({len(s.counted)} of {len(s.videos)})", _money(s.cost_usd),
                      _money(s.value_usd) + ("+" if s.value_is_lower_bound else ""),
                      _money(s.net_usd, signed=True),
                      f"{s.roi_pct:+.1f}%" if s.roi_pct is not None else "", "")
        console.print(table)
        for problem in s.problems:
            console.print(f"[yellow]· {problem}[/]")
    console.print("[dim]value+ = at least: some pulls have no price yet. Totals count only "
                  "videos with both a value and a cost.[/]")
