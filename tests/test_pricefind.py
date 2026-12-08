"""Price finder: sources, targets, tools, checks, the agent loop (fake Claude), the
approval rules, and the checkpointed graph that only writes the sheet after approval."""

from __future__ import annotations

import csv
import json
from datetime import date
from types import SimpleNamespace

import pytest
import requests
import responses

from pokepipe.cards.api import PokemonTCGClient
from pokepipe.cards.cache import SetCache
from pokepipe.cards.models import Card, CardSet
from pokepipe.cards.prices import Price, PriceBook, read_sheet, upsert_sheet, write_sheet
from pokepipe.collection.models import Progress, PullResult, VideoReport
from pokepipe.pricefind.agent import PriceAgentSettings, build_price_agent, kickoff
from pokepipe.pricefind.checks import CheckRules, apply_checks, check_proposal
from pokepipe.pricefind.graph import PriceFinder, open_checkpointer
from pokepipe.pricefind.models import Proposal, Quote
from pokepipe.pricefind.service import create_run, load_context
from pokepipe.pricefind.sources import (
    PokemonTCGSource,
    QuotesFileSource,
    SourceError,
    quotes_from_payload,
)
from pokepipe.pricefind.store import PriceError, PriceStore
from pokepipe.pricefind.targets import set_targets, video_targets
from pokepipe.pricefind.tools import PriceTools, ToolError

TODAY = date(2026, 12, 8)
DR, SIR, C = "Double Rare", "Special Illustration Rare", "Common"


def make_cards() -> dict[str, Card]:
    cards = [
        Card(id="s-1", name="Pikachu ex", number="1", set_id="s", rarity=DR),
        Card(id="s-2", name="Mew", number="2", set_id="s", rarity=SIR),
        *(Card(id=f"s-{n}", name=f"Priced {n}", number=str(n), set_id="s", rarity=DR,
               prices={"holo": float(n - 1)}, prices_updated="2026/12/01")
          for n in range(3, 7)),  # Double Rares at $2-$5: the outlier comparables
        Card(id="s-7", name="Pidgey", number="7", set_id="s", rarity=C),
    ]
    return {c.id: c for c in cards}


def book(cards=None) -> PriceBook:
    cards = cards or make_cards()
    return PriceBook({(c.id, v): Price(card_id=c.id, variant=v, usd=u, source="api")
                      for c in cards.values() for v, u in c.prices.items()})


def q(id_, card_id="s-1", variant="holo", amount=4.0, currency="USD", kind="market",
      as_of="2026/12/01") -> Quote:
    return Quote(id=id_, source="test", card_id=card_id, variant=variant, amount=amount,
                 currency=currency, kind=kind, as_of=as_of)


class FakeSource:
    name = "fake"

    def __init__(self, quotes: dict[str, list[Quote]], fail: bool = False) -> None:
        self.data, self.fail, self.calls = quotes, fail, []

    def quotes(self, card):
        self.calls.append(card.id)
        if self.fail:
            raise SourceError("offline")
        return [x.model_copy() for x in self.data.get(card.id, [])]


# --- sources ---------------------------------------------------------------------------


PAYLOAD = {
    "tcgplayer": {"url": "https://tcg/1", "updatedAt": "2026/12/01", "prices": {
        "holofoil": {"low": 3.0, "mid": 4.5, "high": 9.0, "market": 4.12},
        "reverseHolofoil": {"low": None, "market": 1.5}}},
    "cardmarket": {"url": "https://cm/1", "updatedAt": "2026/12/02",
                   "prices": {"trendPrice": 3.9, "reverseHoloTrend": 1.2, "avg7": None}},
}


def test_payload_quotes_keep_printing_and_currency():
    card = make_cards()["s-1"]
    quotes = quotes_from_payload(card, PAYLOAD)
    usd = {(x.variant, x.kind): x.amount for x in quotes if x.currency == "USD"}
    assert usd == {("holo", "market"): 4.12, ("holo", "mid"): 4.5, ("holo", "low"): 3.0,
                   ("reverse", "market"): 1.5}  # high is ignored, None skipped
    eur = [(x.variant, x.amount) for x in quotes if x.currency == "EUR"]
    assert eur == [("holo", 3.9), ("reverse", 1.2)]


@responses.activate
def test_pokemontcg_source_reads_the_live_card_and_reports_failures():
    base = "https://api.test/v2"
    client = PokemonTCGClient(base, session=requests.Session())
    responses.get(f"{base}/cards/s-1", json={"data": PAYLOAD})
    responses.get(f"{base}/cards/s-2", status=500)
    source = PokemonTCGSource(client)
    cards = make_cards()
    assert len(source.quotes(cards["s-1"])) == 6
    with pytest.raises(SourceError, match="HTTP 500"):
        source.quotes(cards["s-2"])


def test_quotes_file_source(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("card_id,variant,amount,currency,kind,source,as_of,url,note\n"
                    "s-2,holo,$61.00,,sold,ebay,2026-12-05,https://e/1,\n"
                    "s-1,holo,4,usd,listing,shop,,,\n", encoding="utf-8")
    source = QuotesFileSource(tmp_path, "s")
    (mew,) = source.quotes(make_cards()["s-2"])
    assert (mew.amount, mew.currency, mew.kind, mew.source) == (61.0, "USD", "sold", "ebay")
    assert QuotesFileSource(tmp_path, "nope").quotes(make_cards()["s-2"]) == []
    path.write_text("card_id,variant,amount\ns-2,holo,lots\n", encoding="utf-8")
    with pytest.raises(SourceError, match="line 2"):
        QuotesFileSource(tmp_path, "s").quotes(make_cards()["s-2"])


# --- targets ---------------------------------------------------------------------------


def test_set_targets_are_unpriced_hits_rarest_first():
    cards = make_cards()
    assert [t.key for t in set_targets(cards, book(cards))] == ["s-2/holo", "s-1/holo"]
    everything = [t.key for t in set_targets(cards, book(cards), include_all=True)]
    assert everything[-2:] == ["s-7/normal", "s-7/reverse"]


def _pull(card: Card, variant: str, pack: int, t: float) -> PullResult:
    return PullResult(card_id=card.id, name=card.name, number=card.number,
                      rarity=card.rarity, variant=variant, pack=pack, time=t, new=True,
                      new_card=True, copy_number=1)


def test_video_targets_group_pulls_by_printing():
    cards = make_cards()
    prog = Progress(master_owned=0, master_total=1, full_owned=0, full_total=1,
                    base_owned=0, base_total=1)
    report = VideoReport(
        video_slug="v", collection="main", set_id="s", set_name="Test", before=prog,
        after=prog, packs=[], pulls=[
            _pull(cards["s-1"], "holo", 1, 5), _pull(cards["s-3"], "holo", 1, 6),
            _pull(cards["s-7"], "normal", 2, 7), _pull(cards["s-1"], "holo", 2, 9)])
    (t,) = video_targets(report, book(cards), cards)
    assert t.key == "s-1/holo" and t.pulls == ["p1-1", "p2-2"]
    assert len(video_targets(report, book(cards), cards, include_all=True)) == 2


# --- tools ---------------------------------------------------------------------------


def tools(source=None) -> PriceTools:
    cards = make_cards()
    return PriceTools(cards, set_targets(cards, book(cards)), book(cards),
                      [source or FakeSource({"s-1": [q("", amount=4.1)],
                                             "s-2": [q("", "s-2", amount=60.0)]})])


def test_lookup_numbers_quotes_once_and_refuses_other_cards():
    source = FakeSource({"s-1": [q(""), q("", kind="mid")], "s-2": [q("", "s-2")]})
    t = tools(source)
    first = t.lookup_prices(["s-1", "s-2"])
    assert [x["id"] for x in first["cards"][0]["quotes"]] == ["q1", "q2"]
    assert first["cards"][0]["needs_price"] == ["holo"]
    again = t.lookup_prices(["s-1"])
    assert again["cards"][0]["quotes"][0]["id"] == "q1" and source.calls == ["s-1", "s-2"]
    assert len(t.quotes) == 3
    with pytest.raises(ToolError, match="not target cards"):
        t.lookup_prices(["s-3"])


def test_unavailable_source_is_reported_not_raised():
    out = tools(FakeSource({}, fail=True)).lookup_prices(["s-1"])
    assert out["cards"][0]["unavailable"] == [{"source": "fake", "error": "offline"}]


def test_rarity_prices():
    out = tools().rarity_prices(DR, reverse=False)
    assert (out["count"], out["median"], out["max"]) == (4, 3.5, 5.0)
    assert tools().rarity_prices(DR, reverse=True)["count"] == 0


# --- checks ---------------------------------------------------------------------------


def run_check(p: Proposal, quotes: list[Quote], rules=CheckRules()):
    cards = make_cards()
    targets = {t.key: t for t in set_targets(cards, book(cards))}
    checks = check_proposal(p, targets, {x.id: x for x in quotes}, book(cards), cards,
                            set(), TODAY, rules)
    return {c.name: c for c in checks}


def prop(**kw) -> Proposal:
    base = dict(id=1, card_id="s-1", variant="holo", usd=4.12, confidence="high",
                reason="market", evidence=["q1"])
    return Proposal(**{**base, **kw})


def test_a_well_sourced_proposal_passes():
    checks = run_check(prop(), [q("q1", amount=4.12)])
    assert not [c for c in checks.values() if not c.ok]


@pytest.mark.parametrize("proposal,quotes,failing", [
    (prop(evidence=[]), [], "evidence"),
    (prop(evidence=["q9"]), [q("q1")], "evidence"),
    (prop(evidence=["q1"]), [q("q1", card_id="s-3")], "evidence"),  # another card's price
    (prop(), [q("q1", currency="EUR")], "same_printing"),  # never convert
    (prop(), [q("q1", variant="reverse")], "same_printing"),  # never borrow a printing
    (prop(usd=9.0), [q("q1", amount=4.12)], "matches_evidence"),  # not from the evidence
    (prop(usd=4.123), [q("q1", amount=4.12)], "format"),
    (prop(usd=-1.0), [q("q1", amount=4.12)], "format"),
    (prop(card_id="s-3"), [q("q1", card_id="s-3")], "target"),  # already priced
    (prop(usd=90.0), [q("q1", amount=90.0)], "rarity_outlier"),  # 26× the DR median
])
def test_blocking_checks(proposal, quotes, failing):
    checks = run_check(proposal, quotes)
    assert checks[failing].blocks, checks[failing]


def test_warnings_leave_the_proposal_pending():
    checks = run_check(prop(usd=20.0, confidence="low"), [q("q1", amount=20.0,
                                                          as_of="2026/09/01")])
    assert {n for n, c in checks.items() if not c.ok} == {"rarity_outlier", "fresh",
                                                          "confidence"}
    assert not any(c.blocks for c in checks.values())


def test_check_rejections_stay_visible_with_the_reason():
    cards = make_cards()
    ps = [prop(), prop(id=2), prop(id=3, card_id="s-2", usd=60.0, evidence=["q2"])]
    quotes = [q("q1", amount=4.12), q("q2", "s-2", amount=55.0, currency="EUR")]
    apply_checks(ps, set_targets(cards, book(cards)), quotes, book(cards), cards, TODAY)
    assert [(p.status, p.decided_by) for p in ps] == [
        ("pending", None), ("rejected", "checks"), ("rejected", "checks")]
    assert "already proposed" in ps[1].note and "same_printing" in ps[2].note


# --- agent loop with a scripted model -----------------------------------------------


def tool_use(id_: str, name: str, args: dict):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=args)


def reply(*blocks, stop="tool_use"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop,
                           usage=SimpleNamespace(input_tokens=2000, output_tokens=300,
                                                 cache_creation_input_tokens=0,
                                                 cache_read_input_tokens=0))


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        if not self.replies:
            raise RuntimeError("the fake model has no more replies")
        return self.replies.pop(0)


GOOD = {"card_id": "s-1", "variant": "holo", "usd": 4.1, "confidence": "high",
        "reason": "TCGplayer market", "evidence": ["q1"]}
BAD = {"card_id": "s-2", "variant": "holo", "usd": 75.0, "confidence": "medium",
       "reason": "rounded up", "evidence": ["q2"]}


def script() -> list:
    return [
        reply(tool_use("a", "lookup_prices", {"card_ids": ["s-1", "s-2"]}),
              tool_use("b", "rarity_prices", {"rarity": DR, "reverse": False})),
        reply(tool_use("c", "submit_proposals", {
            "proposals": [GOOD, BAD], "skipped": [], "notes": "two cards"})),
    ]


def test_agent_gathers_then_submits():
    client = FakeClient(script())
    t = tools()
    graph = build_price_agent(client, t, PriceAgentSettings())
    state = graph.invoke({"messages": [kickoff("Test", t.targets, "2026-12-08")]},
                         {"recursion_limit": 50})
    assert state["done"] and state["turns"] == 2 and len(state["proposals"]) == 2
    results = client.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]
    looked = json.loads(results[0]["content"])["cards"]
    assert looked[0]["quotes"][0]["id"] == "q1"
    assert client.requests[0]["fallbacks"] == "default"
    assert state["usd"] == pytest.approx(2 * (2000 * 4 + 300 * 20) / 1e6)


def test_turn_limit_and_cost_cap_are_enforced_in_the_graph():
    loop = [reply(tool_use(str(i), "rarity_prices", {"rarity": DR, "reverse": False}))
            for i in range(3)]
    client = FakeClient(loop)
    graph = build_price_agent(client, tools(), PriceAgentSettings(max_turns=3))
    state = graph.invoke({"messages": [kickoff("T", [], "d")]}, {"recursion_limit": 50})
    assert state["turns"] == 3 and not state.get("done")
    assert client.requests[-1]["messages"][-1]["content"][-1]["text"].startswith("Turn limit")

    capped = build_price_agent(FakeClient([]), tools(), PriceAgentSettings(max_usd=0.01))
    state = capped.invoke({"messages": [kickoff("T", [], "d")]}, {"recursion_limit": 50})
    assert state["done"] and "cap" in state["error"]


def test_refusal_ends_cleanly():
    graph = build_price_agent(FakeClient([reply(stop="refusal")]), tools(),
                              PriceAgentSettings())
    state = graph.invoke({"messages": [kickoff("T", [], "d")]}, {"recursion_limit": 50})
    assert state["done"] and "refusal" in state["error"]


# --- the approval graph ------------------------------------------------------------------


@pytest.fixture
def env(tmp_path):
    cards = make_cards()
    SetCache(tmp_path / "sets", "s").save(
        CardSet(id="s", name="Test Set", series="Mega Evolution"), list(cards.values()))
    return tmp_path


def finder(env, client, source=None, checkpointer=None) -> PriceFinder:
    source = source or FakeSource({"s-1": [q("", amount=4.1)],
                                   "s-2": [q("", "s-2", amount=60.0)]})
    return PriceFinder(
        store=PriceStore(env / "prices"),
        context=lambda set_id: load_context(env / "sets", env / "prices", set_id),
        client=lambda: client, sources=lambda set_id: [source],
        checkpointer=checkpointer or open_checkpointer(env / "ck.sqlite"),
        sheets_dir=env / "prices", today=lambda: TODAY)


def start(env, f: PriceFinder):
    ctx = load_context(env / "sets", env / "prices", "s")
    run = create_run(f.store, "s", set_targets(ctx.cards, ctx.book), limit=30)
    return f.advance(run.run_id)


def test_nothing_is_written_until_every_proposal_is_decided(env):
    f = finder(env, FakeClient(script()))
    run = start(env, f)
    assert run.stage == "awaiting_approval" and f.waiting(run.run_id)
    assert [(p.key, p.status) for p in run.proposals] == [
        ("s-1/holo", "pending"), ("s-2/holo", "rejected")]  # $75 isn't in the evidence
    assert "matches_evidence" in run.proposals[1].note
    sheet = env / "prices" / "s.csv"

    run = f.advance(run.run_id)  # still pending: stays paused, nothing re-runs
    assert run.stage == "awaiting_approval" and not sheet.exists()

    with pytest.raises(PriceError, match="rejected by the checks"):
        f.store.approve(run.run_id, [2])
    f.store.approve(run.run_id, [1])
    f.store.edit(run.run_id, 2, 58.5, note="checked tcgplayer myself")
    run = f.advance(run.run_id)
    assert run.stage == "done" and run.rows_written == 2

    rows = {r.card_id: r for r in read_sheet(sheet)}
    assert rows["s-1"].usd == 4.1 and rows["s-1"].as_of == "2026-12-01"
    assert "test market" in rows["s-1"].source and run.run_id in rows["s-1"].source
    assert rows["s-2"].usd == 58.5 and rows["s-2"].source.startswith("set by hand")
    assert PriceBook.load(env / "sets", "s", env / "prices").get("s-2", "holo").usd == 58.5

    events = [(e.event, e.printing) for e in f.store.audit(run.run_id)]
    for expected in [("proposed", "s-1/holo"), ("checked", "s-2/holo"),
                     ("approved", "s-1/holo"), ("edited", "s-2/holo"),
                     ("written", "s-1/holo"), ("written", "s-2/holo")]:
        assert expected in events
    with pytest.raises(PriceError, match="done"):
        f.store.reject(run.run_id, [1])


def test_rejected_proposals_write_nothing(env):
    f = finder(env, FakeClient(script()))
    run = start(env, f)
    f.store.reject(run.run_id, [1], reason="looks high")
    run = f.advance(run.run_id)
    assert run.stage == "done" and run.rows_written == 0
    assert not (env / "prices" / "s.csv").exists()


def test_a_crashed_model_step_resumes_from_the_checkpoint(env):
    client = FakeClient([])  # the first call raises, like an API outage
    f = finder(env, client)
    run = start(env, f)
    assert run.stage == "failed" and "no more replies" in run.error
    assert [e.event for e in f.store.audit(run.run_id)][-1] == "failed"

    client.replies = script()
    # A new process: same checkpoint file, fresh graph.
    run = finder(env, client).advance(run.run_id)
    assert run.stage == "awaiting_approval" and len(run.proposals) == 2


def test_targets_the_agent_ignored_are_listed(env):
    only_one = [reply(tool_use("a", "lookup_prices", {"card_ids": ["s-1"]})),
                reply(tool_use("b", "submit_proposals",
                               {"proposals": [GOOD], "skipped": [], "notes": ""}))]
    run = start(env, finder(env, FakeClient(only_one)))
    assert [(s.card_id, s.why) for s in run.skipped] == [("s-2", "not addressed by the agent")]


def test_upsert_sheet_replaces_only_the_same_printing(tmp_path):
    path = tmp_path / "s.csv"
    write_sheet(path, [Price(card_id="a", variant="holo", usd=1, source="x"),
                       Price(card_id="b", variant="holo", usd=2, source="x")])
    replaced = upsert_sheet(path, [Price(card_id="a", variant="holo", usd=3, source="y"),
                                   Price(card_id="a", variant="reverse", usd=4, source="y")])
    assert [r.usd for r in replaced] == [1]
    assert [(r.card_id, r.variant, r.usd) for r in read_sheet(path)] == [
        ("b", "holo", 2), ("a", "holo", 3), ("a", "reverse", 4)]
    with path.open(newline="", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == ["card_id", "variant", "usd", "source", "as_of"]
