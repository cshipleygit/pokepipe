"""Code checks on every proposed price, before a person sees it.

The agent drafts; these rules decide whether the draft is even shown as a candidate.
A proposal that fails a *block* check is marked rejected (by the checks, with the
reason) and stays visible in the run, so nothing disappears silently. *Warn* checks
leave it pending but flag it for the person approving.

Block:
- target:     the printing is one this run was asked to price (no invented cards).
- duplicate:  one proposal per printing.
- format:     a positive, finite USD amount in whole cents, under `max_usd`.
- evidence:   cites at least one quote, every cited quote exists and is about this card.
- same_printing: at least one cited quote is in USD for this exact printing. A EUR
              Cardmarket trend or the holo's price is context, not a basis: converting
              or borrowing would be inventing a price.
- matches_evidence: the price lies within the cited USD quotes' range (± tolerance),
              so the number comes from the evidence, not from the model.
- rarity_outlier (at `outlier_block`×): far outside what the set's other priced cards
              of that rarity cost.

Warn: rarity_outlier (at `outlier_warn`×), stale evidence, low confidence.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from datetime import date, datetime

from pokepipe.cards.models import REVERSE, Card
from pokepipe.cards.prices import PriceBook
from pokepipe.pricefind.models import Check, Proposal, Quote, Target


@dataclass(frozen=True)
class CheckRules:
    max_usd: float = 5000.0
    evidence_tolerance: float = 0.15  # ± around the cited quotes' min..max
    outlier_warn: float = 5.0  # × the same-rarity median (either way)
    outlier_block: float = 20.0
    min_comparables: int = 3  # fewer priced cards of the rarity: no outlier verdict
    stale_days: int = 30


# --- pure helpers ----------------------------------------------------------------------


def comparables(book: PriceBook, cards: dict[str, Card], rarity: str | None, reverse: bool,
                exclude: str | None = None) -> list[tuple[Card, str, float]]:
    """Priced printings in the set with the same rarity, reverse holos compared only
    with reverse holos (a Common's reverse is worth more than the Common, less than a
    Rare's holo). `exclude` = a card id to leave out (the one being priced)."""
    out = []
    for price in book.items():
        card = cards.get(price.card_id)
        if card is None or card.id == exclude or card.rarity != rarity:
            continue
        if (price.variant == REVERSE) != reverse:
            continue
        out.append((card, price.variant, price.usd))
    return sorted(out, key=lambda x: -x[2])


def parse_day(text: str | None) -> date | None:
    """pokemontcg.io writes '2026/11/01', hand-entered quotes ISO dates or timestamps."""
    if not text:
        return None
    head = text.strip()[:10].replace("/", "-")
    try:
        return datetime.strptime(head, "%Y-%m-%d").date()
    except ValueError:
        return None


# --- the checks ----------------------------------------------------------------------------


def check_proposal(
    p: Proposal,
    targets: dict[str, Target],
    quotes: dict[str, Quote],
    book: PriceBook,
    cards: dict[str, Card],
    seen: set[str],
    today: date,
    rules: CheckRules = CheckRules(),
) -> list[Check]:
    """Every check for one proposal. `seen` = printings already proposed earlier in
    the run (the caller adds this one afterwards)."""
    out: list[Check] = []
    target = targets.get(p.key)
    out.append(Check(name="target", ok=target is not None,
                     detail="" if target else f"{p.key} is not a printing this run asked "
                                              "to price"))
    out.append(Check(name="duplicate", ok=p.key not in seen,
                     detail="" if p.key not in seen else f"{p.key} was already proposed"))

    in_cents = math.isfinite(p.usd) and abs(round(p.usd, 2) - p.usd) < 1e-9
    fmt_ok = in_cents and 0 < p.usd <= rules.max_usd
    out.append(Check(name="format", ok=fmt_ok, detail="" if fmt_ok else (
        f"${p.usd} is not a positive USD amount in whole cents up to ${rules.max_usd:,.0f}")))

    cited = [quotes[q] for q in p.evidence if q in quotes]
    unknown = [q for q in p.evidence if q not in quotes]
    other_card = [q.id for q in cited if q.card_id != p.card_id]
    if not p.evidence:
        detail = "no evidence cited: a price needs a source"
    elif unknown:
        detail = f"cites {', '.join(unknown)}, which no tool returned"
    elif other_card:
        detail = f"{', '.join(other_card)} are prices of other cards"
    else:
        detail = ""
    out.append(Check(name="evidence", ok=not detail, detail=detail))

    exact = [q for q in cited if q.card_id == p.card_id and q.variant == p.variant
             and q.currency == "USD"]
    out.append(Check(name="same_printing", ok=bool(exact), detail="" if exact else (
        f"no cited USD quote for {p.key} "
        f"(cited: {', '.join(f'{q.id} {q.variant} {q.currency}' for q in cited) or 'none'})")))

    if exact:
        lo, hi = min(q.amount for q in exact), max(q.amount for q in exact)
        tol = rules.evidence_tolerance
        ok = lo * (1 - tol) - 1e-9 <= p.usd <= hi * (1 + tol) + 1e-9
        out.append(Check(name="matches_evidence", ok=ok, detail="" if ok else (
            f"${p.usd:.2f} is outside the cited quotes (${lo:.2f}–${hi:.2f}, "
            f"±{tol:.0%})")))

    rarity = target.rarity if target else None
    out.append(_outlier(p, rarity, book, cards, rules))

    days = [d for d in (parse_day(q.as_of) for q in exact) if d]
    if exact:
        newest = max(days) if days else None
        fresh = newest is not None and (today - newest).days <= rules.stale_days
        out.append(Check(name="fresh", ok=fresh, severity="warn", detail="" if fresh else (
            "the cited quotes carry no date" if newest is None
            else f"newest cited quote is from {newest}, over {rules.stale_days} days old")))
    out.append(Check(name="confidence", ok=p.confidence != "low", severity="warn",
                     detail="" if p.confidence != "low" else "the agent is not confident"))
    return out


def _outlier(p: Proposal, rarity: str | None, book: PriceBook, cards: dict[str, Card],
             rules: CheckRules) -> Check:
    comps = [usd for _, _, usd in comparables(book, cards, rarity, p.variant == REVERSE,
                                               exclude=p.card_id)]
    if len(comps) < rules.min_comparables or p.usd <= 0:
        return Check(name="rarity_outlier", ok=True, severity="warn",
                     detail=f"not judged: {len(comps)} priced {rarity or '?'} cards to compare")
    median = statistics.median(comps)
    ratio = max(p.usd / median, median / p.usd)
    where = f"${p.usd:.2f} vs a {rarity} median of ${median:.2f} ({len(comps)} cards)"
    if ratio >= rules.outlier_block:
        return Check(name="rarity_outlier", ok=False, detail=f"{ratio:.0f}× off: {where}")
    if ratio >= rules.outlier_warn:
        return Check(name="rarity_outlier", ok=False, severity="warn",
                     detail=f"{ratio:.0f}× off: {where}")
    return Check(name="rarity_outlier", ok=True, severity="warn", detail=where)


def apply_checks(
    proposals: list[Proposal],
    targets: list[Target],
    quotes: list[Quote],
    book: PriceBook,
    cards: dict[str, Card],
    today: date,
    rules: CheckRules = CheckRules(),
) -> None:
    """Check every proposal no person has decided yet, in place. A blocking failure
    rejects the proposal *by the checks*, with the reasons in `note`."""
    by_key = {t.key: t for t in targets}
    by_id = {q.id: q for q in quotes}
    seen: set[str] = set()
    for p in proposals:
        if p.decided_by == "person":
            seen.add(p.key)
            continue
        p.checks = check_proposal(p, by_key, by_id, book, cards, seen, today, rules)
        seen.add(p.key)
        if p.failures:
            p.status, p.decided_by = "rejected", "checks"
            p.note = "; ".join(f"{c.name}: {c.detail}" for c in p.failures)
        else:
            p.status, p.decided_by, p.note = "pending", None, ""
