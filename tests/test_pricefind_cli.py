"""`pokepipe prices ...`: find → approve → resume through the CLI, offline."""

from __future__ import annotations

from typer.testing import CliRunner

from pokepipe.cards.cache import SetCache
from pokepipe.cards.models import CardSet
from pokepipe.cards.prices import read_sheet
from pokepipe.pricefind.store import PriceStore
from tests.test_pricefind import FakeClient, make_cards, script


def test_cli_find_approve_resume(tmp_path, monkeypatch):
    from pokepipe.config import Settings
    from pokepipe.pricefind import cli

    env = tmp_path
    SetCache(env / "sets", "s").save(CardSet(id="s", name="Test Set"),
                                     list(make_cards().values()))
    settings = Settings(data_dir=env, price_live_lookup=False)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr("pokepipe.narration.script.anthropic_client",
                        lambda *a: FakeClient(script()))
    quotes = env / "prices" / "quotes"
    quotes.mkdir(parents=True)
    (quotes / "s.csv").write_text(
        "card_id,variant,amount,currency,kind,source,as_of\n"
        "s-1,holo,4.10,USD,sold,ebay,2026-12-06\n"
        "s-2,holo,60,USD,sold,ebay,2026-12-06\n", encoding="utf-8")
    runner = CliRunner()

    out = runner.invoke(cli.app, ["find", "--set", "s"])
    assert out.exit_code == 0, out.output
    run_id = PriceStore(env / "prices").runs()[0].run_id
    assert "waiting for you" in out.output

    out = runner.invoke(cli.app, ["resume", run_id])
    assert out.exit_code == 1 and "still pending" in out.output
    assert runner.invoke(cli.app, ["approve", run_id, "2"]).exit_code == 1  # check-rejected
    assert runner.invoke(cli.app, ["approve", run_id, "--all"]).exit_code == 0
    out = runner.invoke(cli.app, ["pending"])
    assert run_id in out.output
    out = runner.invoke(cli.app, ["resume", run_id])
    assert out.exit_code == 0 and "1 rows written" in out.output
    assert read_sheet(env / "prices" / "s.csv")[0].card_id == "s-1"
