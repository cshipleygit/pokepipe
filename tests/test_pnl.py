"""Profit/loss: recorded product costs, value minus cost per video and per series."""

from __future__ import annotations

import json
import os
from datetime import date

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from pokepipe.collection.models import Collection, Contribution
from pokepipe.collection.pnl import Ledger, series_members, series_pnl, video_pnl
from pokepipe.collection.purchases import (
    Purchase,
    PurchaseError,
    PurchaseIn,
    PurchaseStore,
)
from pokepipe.collection.service import CollectionStore
from pokepipe.collection.values import PricedPull, VideoValues


def values(slug: str, total: float, priced: int = 2, unpriced: int = 0) -> VideoValues:
    pulls = [PricedPull(pull_id=f"p1-{i}", pack=1, card_id=f"me6-{i}", name="X",
                        rarity="Common", variant="normal", usd=total / priced)
             for i in range(priced)]
    pulls += [PricedPull(pull_id=f"p2-{i}", pack=2, card_id=f"me6-9{i}", name="Y",
                         rarity="Common", variant="normal") for i in range(unpriced)]
    return VideoValues(video_slug=slug, set_id="me6", total_usd=total, priced=priced,
                       unpriced=unpriced, per_pack_usd={1: total}, pulls=pulls)


def bought(product: str, cost: float, qty: int = 1, **kw) -> Purchase:
    return Purchase(id=product[:3].lower(), product=product, unit_cost=cost, quantity=qty, **kw)


# --- purchases -----------------------------------------------------------------------


def test_purchase_totals_and_currency_rules():
    packs = PurchaseIn(product=" Loose packs ", unit_cost=4.99, quantity=3, currency="usd",
                       usd_rate=1.2)
    assert packs.product == "Loose packs" and packs.currency == "USD"
    assert packs.usd_rate is None  # a USD cost needs no rate
    assert (packs.total, packs.usd) == (14.97, 14.97)

    etb = PurchaseIn(product="ETB", unit_cost=50, currency="EUR")
    assert etb.total == 50 and etb.usd is None  # never a guessed exchange rate
    assert PurchaseIn(product="ETB", unit_cost=50, currency="EUR", usd_rate=1.08).usd == 54.0

    for bad in ({"unit_cost": -1}, {"quantity": 0}, {"currency": "euros"}, {"product": " "}):
        with pytest.raises(ValidationError):
            PurchaseIn(**{"product": "ETB", "unit_cost": 1, **bad})


def test_store_adds_lists_and_removes_per_video(tmp_path):
    store = PurchaseStore(tmp_path / "purchases")
    a = store.add("vid", PurchaseIn(product="ETB", unit_cost=49.99, store="Target",
                                    bought_on=date(2026, 11, 10)))
    b = store.add("vid", PurchaseIn(product="Booster bundle", unit_cost=26.94))
    assert a.id != b.id
    assert [p.product for p in PurchaseStore(tmp_path / "purchases").load("vid").purchases] \
        == ["ETB", "Booster bundle"]
    assert store.load("other").purchases == []

    assert store.remove("vid", a.id).product == "ETB"
    with pytest.raises(PurchaseError):
        store.remove("vid", a.id)
    store.remove("vid", b.id)
    assert not store.path("vid").exists()  # nothing recorded, no file
    with pytest.raises(PurchaseError):
        store.path("../../etc/passwd")


# --- per video -----------------------------------------------------------------------


def test_video_pnl_value_minus_cost():
    v = video_pnl("vid", values("vid", 80.0), [bought("ETB", 49.99), bought("Packs", 5, 2)])
    assert (v.value_usd, v.cost_usd, v.net_usd, v.roi_pct) == (80.0, 59.99, 20.01, 33.4)
    assert v.status == "complete" and v.problems == [] and not v.value_is_lower_bound

    loss = video_pnl("vid", values("vid", 30.0), [bought("ETB", 49.99)])
    assert loss.net_usd == -19.99 and loss.roi_pct == -40.0


def test_missing_inputs_are_reported_never_counted_as_zero():
    no_cost = video_pnl("vid", values("vid", 80.0), [])
    assert no_cost.cost_usd is None and no_cost.net_usd is None
    assert no_cost.status == "missing" and no_cost.problems == ["no cost recorded"]

    no_value = video_pnl("vid", None, [bought("ETB", 49.99)])
    assert no_value.value_usd is None and no_value.net_usd is None
    assert "collection value vid" in no_value.problems[0]

    eur = video_pnl("vid", values("vid", 80.0),
                    [bought("ETB", 49.99), bought("Bundle", 25, currency="EUR")])
    assert eur.cost_usd is None and eur.net_usd is None and eur.unconverted == ["bun"]
    assert eur.problems == ["1 cost in EUR without a USD rate"]

    converted = video_pnl("vid", values("vid", 80.0),
                          [bought("Bundle", 25, currency="EUR", usd_rate=1.1)])
    assert converted.cost_usd == 27.5 and converted.net_usd == 52.5


def test_unpriced_pulls_make_the_value_a_lower_bound():
    v = video_pnl("vid", values("vid", 60.0, priced=8, unpriced=3), [bought("ETB", 49.99)])
    assert v.net_usd == 10.01 and v.value_is_lower_bound and v.status == "partial"
    assert v.problems == ["3 pulls without a price: the value is a lower bound"]

    stale = video_pnl("vid", values("vid", 60.0), [bought("ETB", 49.99)], values_stale=True)
    assert stale.status == "partial" and "re-run" in stale.problems[0]


# --- per series ----------------------------------------------------------------------


def test_series_totals_only_count_videos_with_a_known_net():
    a = video_pnl("a", values("a", 80.0), [bought("ETB", 50)])
    b = video_pnl("b", values("b", 20.0, unpriced=2), [bought("Bundle", 30)])
    c = video_pnl("c", values("c", 500.0), [])  # a big hit, but no cost: left out
    s = series_pnl("main", "me6", [a, b, c])
    assert s.counted == ["a", "b"]
    assert (s.cost_usd, s.value_usd, s.net_usd, s.roi_pct) == (80.0, 100.0, 20.0, 25.0)
    assert s.unpriced == 2 and s.value_is_lower_bound and s.status == "partial"
    assert s.problems == ["c left out: no cost recorded",
                          "2 counted pulls without a price: the value is a lower bound"]

    nothing = series_pnl("main", "me6", [c])
    assert nothing.net_usd is None and nothing.status == "missing"
    assert series_pnl("main", "me6", [a]).status == "complete"


def test_series_members_are_the_applied_videos_in_order():
    coll = Collection(name="main", set_id="me6", contributions={
        "second": Contribution(source="second", applied_at="2026-11-12T10:00:00+00:00"),
        "manual": Contribution(source="manual", applied_at="2026-11-01T10:00:00+00:00"),
        "first": Contribution(source="first", applied_at="2026-11-10T10:00:00+00:00"),
    })
    assert series_members(coll) == ["first", "second"]


@pytest.fixture
def ledger(tmp_path):
    videos = tmp_path / "videos"
    for slug, total in (("a", 80.0), ("b", 20.0)):
        (videos / slug).mkdir(parents=True)
        (videos / slug / "values.json").write_text(values(slug, total).model_dump_json())
    (videos / "c").mkdir()  # applied but never valued
    collections = CollectionStore(tmp_path / "collection")
    for name, slugs in (("main", ["a", "b", "c"]), ("test", ["a"])):
        collections.save(Collection(name=name, set_id="me6", contributions={
            s: Contribution(source=s, applied_at=f"2026-11-1{i}") for i, s in enumerate(slugs)}))
    return Ledger(videos, PurchaseStore(tmp_path / "purchases"), collections, "main")


def test_ledger_reads_values_purchases_and_series_from_disk(ledger):
    ledger.purchases.add("a", PurchaseIn(product="ETB", unit_cost=50))
    ledger.purchases.add("c", PurchaseIn(product="ETB", unit_cost=50))
    assert ledger.video("a").net_usd == 30.0
    assert ledger.has_video("a") and not ledger.has_video("zzz")
    assert not ledger.has_video("../videos")

    [s] = ledger.all_series()
    assert (s.set_id, s.counted, s.net_usd) == ("me6", ["a"], 30.0)
    assert [p.split(":")[0] for p in s.problems] == ["b left out", "c left out"]
    assert "not valued yet" in s.problems[1]

    trial = Ledger(ledger.videos_dir, ledger.purchases, ledger.collections, "test")
    assert [v.video_slug for v in trial.series("me6").videos] == ["a"]


def test_values_older_than_the_collection_report_are_flagged(ledger):
    vdir = ledger.videos_dir / "a"
    (vdir / "collection.json").write_text("{}")
    os.utime(vdir / "values.json", (1_000_000, 1_000_000))
    ledger.purchases.add("a", PurchaseIn(product="ETB", unit_cost=50))
    assert ledger.video("a").status == "partial"


# --- CLI -----------------------------------------------------------------------------


@pytest.fixture
def cli(ledger, monkeypatch):
    from pokepipe import config
    from pokepipe.cli import app

    monkeypatch.setenv("DATA_DIR", str(ledger.videos_dir.parent))
    config.get_settings.cache_clear()
    yield lambda *args: CliRunner().invoke(app, ["collection", *args])
    config.get_settings.cache_clear()


def test_cli_records_lists_and_reports(cli, ledger):
    res = cli("cost", "add", "a", "Elite Trainer Box", "49.99", "--store", "Target",
              "--date", "2026-11-10")
    assert res.exit_code == 0, res.output
    res = cli("cost", "add", "a", "Booster bundle", "25", "--currency", "EUR")
    assert res.exit_code == 0 and "no USD rate" in res.output
    assert len(ledger.purchases.load("a").purchases) == 2

    listed = cli("cost", "list", "a")
    assert "Elite Trainer Box" in listed.output and "Target" in listed.output

    report = cli("pnl", "a")
    assert report.exit_code == 0 and "without a USD rate" in report.output

    eur = next(p for p in ledger.purchases.load("a").purchases if p.currency == "EUR")
    assert cli("cost", "remove", "a", eur.id).exit_code == 0
    assert "+$30.01" in cli("pnl", "a").output

    series = cli("pnl", "--series", "me6")
    assert series.exit_code == 0 and "total (1 of 3)" in series.output
    assert "b left out" in series.output

    assert cli("cost", "add", "nope", "ETB", "10").exit_code == 1
    assert cli("cost", "add", "a", "ETB", "5", "--qty", "0").exit_code == 1
    assert cli("cost", "remove", "a", "zzzzzz").exit_code == 1
    assert json.loads(ledger.purchases.path("a").read_text())["video_slug"] == "a"
