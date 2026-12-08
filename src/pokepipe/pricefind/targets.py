"""Which printings need a price: pure selection over the checklist and the price book.

By default only *hits* are targeted (the rare slot and better, not reverse holos):
they are the cards whose price tag appears on screen and that move a video's value.
Commons and reverse holos are worth cents and multiply the number of lookups, so
they need `include_all`. Targets are ordered rarest first, so a run cut short by the
target limit still covers the cards that matter.
"""

from __future__ import annotations

from pokepipe.cards.models import Card
from pokepipe.cards.prices import PriceBook
from pokepipe.cards.rarity import rank
from pokepipe.collection.models import VideoReport
from pokepipe.collection.values import is_hit
from pokepipe.pricefind.models import Target


def _order(t: Target, cards: dict[str, Card]) -> tuple:
    card = cards.get(t.card_id)
    return (-rank(t.rarity), card.sort_key() if card else (9, t.number, 0, ""), t.variant)


def video_targets(report: VideoReport, book: PriceBook, cards: dict[str, Card],
                  include_all: bool = False) -> list[Target]:
    """Unpriced printings among a video's kept pulls (each printing once, with the
    pull ids it covers)."""
    from pokepipe.narration.script import pull_ids  # the p<pack>-<n> ids used everywhere

    found: dict[tuple[str, str], Target] = {}
    for pid, p in pull_ids(report).items():
        if book.get(p.card_id, p.variant) is not None:
            continue
        if not include_all and not is_hit(p.rarity, p.variant):
            continue
        t = found.setdefault((p.card_id, p.variant), Target(
            card_id=p.card_id, name=p.name, number=p.number, rarity=p.rarity,
            variant=p.variant))
        t.pulls.append(pid)
    return sorted(found.values(), key=lambda t: _order(t, cards))


def set_targets(cards: dict[str, Card], book: PriceBook,
                include_all: bool = False) -> list[Target]:
    """Unpriced printings across a whole set (every printing the checklist knows)."""
    out = []
    for card in cards.values():
        for variant in card.variant_list():
            if book.get(card.id, variant) is not None:
                continue
            if not include_all and not is_hit(card.rarity, variant):
                continue
            out.append(Target(card_id=card.id, name=card.name, number=card.number,
                              rarity=card.rarity, variant=variant))
    return sorted(out, key=lambda t: _order(t, cards))
