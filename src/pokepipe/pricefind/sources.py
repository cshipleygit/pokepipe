"""Where price evidence comes from: every source sits behind one small protocol.

A source turns a card into quotes (observed prices). It never proposes a price and
never calls a model: the agent weighs the quotes, and the checks verify the agent.

Two sources ship today:

- `PokemonTCGSource`: pokemontcg.io's live card record, through the project's one
  API client. It carries TCGplayer prices (USD, per printing: market, mid, low) and
  Cardmarket prices (EUR, base printing vs reverse holo only). The set cache is
  fetched once, so a set that had no prices then may have some now.
- `QuotesFileSource`: `data/prices/quotes/<set_id>.csv`, prices a person copied by hand
  (recent eBay solds, a TCGplayer listing, a shop's price), each with its source, date
  and link. For a brand-new set this is often the only evidence there is.

Another source (a paid price API, a marketplace API) is one more class with a
`name` and a `quotes(card)` method; nothing else changes.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Protocol

from pokepipe.cards.models import REVERSE, VARIANT_KEYS, Card
from pokepipe.pricefind.models import Quote


class SourceError(RuntimeError):
    """The source couldn't answer (network, missing file). Reported to the agent as
    'unavailable' for that card, so one flaky source doesn't end the run."""


class PriceSource(Protocol):
    name: str

    def quotes(self, card: Card) -> list[Quote]: ...


# --- pokemontcg.io -----------------------------------------------------------------------

TCGPLAYER_KINDS = ("market", "mid", "low")  # high and directLow say little about value
CARDMARKET_KINDS = {  # Cardmarket field → (kind, reverse holo?)
    "trendPrice": ("trend", False),
    "avg7": ("avg7", False),
    "avg30": ("avg30", False),
    "reverseHoloTrend": ("trend", True),
    "reverseHoloAvg7": ("avg7", True),
    "reverseHoloAvg30": ("avg30", True),
}


class CardPayloads(Protocol):
    """The part of `PokemonTCGClient` this source needs (faked in tests)."""

    def get_card_payload(self, card_id: str) -> dict: ...


def quotes_from_payload(card: Card, payload: dict) -> list[Quote]:
    """Pure: an API card record → quotes. Only numbers present in the record are used."""
    out: list[Quote] = []
    tcg = payload.get("tcgplayer") or {}
    for price_key, block in (tcg.get("prices") or {}).items():
        variant = VARIANT_KEYS.get(price_key)
        if variant is None or not isinstance(block, dict):
            continue
        for kind in TCGPLAYER_KINDS:
            amount = block.get(kind)
            if isinstance(amount, int | float) and amount > 0:
                out.append(Quote(source="tcgplayer via pokemontcg.io", card_id=card.id,
                                 variant=variant, amount=float(amount), currency="USD",
                                 kind=kind, as_of=tcg.get("updatedAt"), url=tcg.get("url")))
    cm = payload.get("cardmarket") or {}
    for field, (kind, reverse) in CARDMARKET_KINDS.items():
        amount = (cm.get("prices") or {}).get(field)
        if isinstance(amount, int | float) and amount > 0:
            out.append(Quote(
                source="cardmarket via pokemontcg.io", card_id=card.id,
                variant=REVERSE if reverse else card.base_variant, amount=float(amount),
                currency="EUR", kind=kind, as_of=cm.get("updatedAt"), url=cm.get("url"),
                note="Cardmarket only splits reverse holo from the rest; EU market"))
    return out


class PokemonTCGSource:
    name = "pokemontcg.io"

    def __init__(self, client: CardPayloads) -> None:
        self.client = client

    def quotes(self, card: Card) -> list[Quote]:
        try:
            payload = self.client.get_card_payload(card.id)
        except Exception as exc:  # noqa: BLE001 — any client failure = source unavailable
            raise SourceError(f"pokemontcg.io lookup failed: {exc}") from exc
        return quotes_from_payload(card, payload)


# --- hand-collected quotes ---------------------------------------------------------------

QUOTE_FIELDS = ["card_id", "variant", "amount", "currency", "kind", "source", "as_of", "url",
                "note"]


class QuotesFileSource:
    """`<dir>/<set_id>.csv` with QUOTE_FIELDS columns (currency defaults to USD)."""

    name = "quotes file"

    def __init__(self, quotes_dir: Path, set_id: str) -> None:
        self.path = quotes_dir / f"{set_id}.csv"
        self._rows: list[dict] | None = None

    def _load(self) -> list[dict]:
        if self._rows is None:
            if not self.path.exists():
                self._rows = []
            else:
                with self.path.open(newline="", encoding="utf-8") as f:
                    self._rows = list(csv.DictReader(f))
        return self._rows

    def quotes(self, card: Card) -> list[Quote]:
        out = []
        for n, row in enumerate(self._load(), start=2):  # line 1 is the header
            if (row.get("card_id") or "").strip() != card.id:
                continue
            try:
                amount = float((row.get("amount") or "").strip().lstrip("$"))
            except ValueError as exc:
                raise SourceError(f"{self.path.name} line {n}: amount "
                                  f"{row.get('amount')!r} is not a number") from exc
            out.append(Quote(
                source=(row.get("source") or "").strip() or "hand-collected",
                card_id=card.id, variant=(row.get("variant") or "").strip(),
                amount=amount, currency=(row.get("currency") or "USD").strip().upper(),
                kind=(row.get("kind") or "listing").strip(),
                as_of=(row.get("as_of") or "").strip() or None,
                url=(row.get("url") or "").strip() or None,
                note=(row.get("note") or "").strip()))
        return out
