"""The price agent's tools: deterministic lookups, no model inside.

`lookup_prices` asks every source about a batch of target cards and numbers each quote
(q1, q2, ...). Proposals must cite those ids, which is how the checks tie a proposed
price back to an observed one. `rarity_prices` shows what the set's priced cards of a
rarity cost, the same numbers the outlier check uses.

Each card is looked up once per run: a repeated request returns the same quotes with
the same ids, so the agent can't spend network calls in a loop.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from pokepipe.cards.models import Card
from pokepipe.cards.prices import PriceBook
from pokepipe.pricefind.checks import comparables
from pokepipe.pricefind.models import Quote, Target
from pokepipe.pricefind.sources import PriceSource, SourceError

MAX_CARDS_PER_LOOKUP = 10


class ToolError(ValueError):
    """Bad tool input. Reported back to the agent as an error result, not raised."""


def _for_model(q: Quote) -> dict:
    out = {"id": q.id, "source": q.source, "variant": q.variant, "amount": q.amount,
           "currency": q.currency, "kind": q.kind, "as_of": q.as_of}
    if q.note:
        out["note"] = q.note
    return out


@dataclass
class PriceTools:
    cards: dict[str, Card]
    targets: list[Target]
    book: PriceBook
    sources: list[PriceSource]
    quotes: list[Quote] = field(default_factory=list)
    _done: dict[str, dict] = field(default_factory=dict)

    def _target_cards(self) -> set[str]:
        return {t.card_id for t in self.targets}

    def lookup_prices(self, card_ids: list[str]) -> dict:
        if not card_ids:
            raise ToolError("give at least one card_id")
        if len(card_ids) > MAX_CARDS_PER_LOOKUP:
            raise ToolError(f"at most {MAX_CARDS_PER_LOOKUP} cards per call")
        wanted = self._target_cards()
        bad = [c for c in card_ids if c not in wanted]
        if bad:
            raise ToolError(f"not target cards: {', '.join(bad)}")
        return {"cards": [self._lookup(cid) for cid in dict.fromkeys(card_ids)]}

    def _lookup(self, card_id: str) -> dict:
        if card_id in self._done:
            return self._done[card_id]
        card = self.cards[card_id]
        found: list[Quote] = []
        unavailable = []
        for source in self.sources:
            try:
                found.extend(source.quotes(card))
            except SourceError as exc:
                unavailable.append({"source": source.name, "error": str(exc)})
        numbered = []
        for q in found:
            q = q.model_copy(update={"id": f"q{len(self.quotes) + 1}"})
            self.quotes.append(q)
            numbered.append(q)
        result = {
            "card_id": card.id, "name": card.name, "number": card.number,
            "rarity": card.rarity,
            "needs_price": [t.variant for t in self.targets if t.card_id == card_id],
            "quotes": [_for_model(q) for q in numbered],
            "unavailable": unavailable,
        }
        self._done[card_id] = result
        return result

    def rarity_prices(self, rarity: str, reverse: bool) -> dict:
        comps = comparables(self.book, self.cards, rarity, reverse)
        if not comps:
            return {"rarity": rarity, "reverse": reverse, "count": 0}
        usd = [x[2] for x in comps]
        return {
            "rarity": rarity, "reverse": reverse, "count": len(usd),
            "median": round(statistics.median(usd), 2), "min": min(usd), "max": max(usd),
            "most_valuable": [{"card": c.name, "number": c.number, "variant": v, "usd": u}
                              for c, v, u in comps[:5]],
        }
