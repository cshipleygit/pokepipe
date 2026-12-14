"""Load what a live session needs from the stages that already exist."""

from __future__ import annotations

from pathlib import Path

from pokepipe.cards.prices import PriceBook
from pokepipe.collection.service import CollectionStore, load_master
from pokepipe.live.tracker import SetContext


def set_context(sets_root: Path, set_id: str, collection_root: Path, collection: str,
                prices_dir: Path) -> SetContext:
    """Set checklist, card numbers already owned in `collection`, and prices.

    Read-only: the stream never writes the collection. A stream's cards reach it the
    usual way, after a review (`collection apply`), so a card the stream got wrong is
    never counted."""
    master = load_master(sets_root, set_id)
    counts = CollectionStore(collection_root).load(collection, set_id).counts()
    owned = frozenset(s.split("/", 1)[0] for s, n in counts.items() if n > 0)
    book = PriceBook.load(sets_root, set_id, prices_dir)

    def price_of(card) -> float | None:
        price = book.get(card.id, card.base_variant)
        return price.usd if price else None

    return SetContext(
        set_name=master.card_set.name,
        cards=master.by_id,
        owned_card_ids=owned,
        base_card_ids=frozenset(c.id for c in master.cards if master.is_base(c)),
        price_of=price_of,
    )

