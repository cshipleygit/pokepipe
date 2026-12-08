"""The price agent: a LangGraph tool loop over the price tools.

    START → agent ──tool_use──► tools ──► agent ... ──submit_proposals──► END

Same shape as the recovery agent (`recover/agent.py`): `agent` makes one Claude call,
`tools` runs every tool the model asked for and returns all results in one message.
The loop ends when the model calls `submit_proposals`, ends its turn without one,
refuses, or hits the turn limit, which is an edge in the graph rather than a request
in the prompt. The cost cap is checked before every call.

The model reads quotes and decides which number represents each printing. It never
writes the sheet: its proposals go through `checks.py` and then to a person.
"""

from __future__ import annotations

import json
import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from pokepipe.pricefind.models import Skip, Target, ToolCall
from pokepipe.pricefind.tools import MAX_CARDS_PER_LOOKUP, PriceTools, ToolError

FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM = """\
You find prices for Pokémon cards that have none in the user's price sheet, and
propose rows for it. A person approves every row before it is written.

The sheet holds one USD price per printing (card_id + variant: normal, holo, reverse,
...). A reverse holo is not the holo; never price one printing from another.

Gather evidence with lookup_prices (batch the cards, up to 10 per call). Each quote
has an id (q1, q2, ...). Choose the number that best represents what the printing
sells for today:
- TCGplayer "market" for the exact printing is the reference.
- Without a market price, recent sold prices, then mid/low listings, with lower
  confidence. Several sold prices: propose their median.
- Cardmarket quotes are EUR: use them to corroborate or doubt a USD quote, never as
  the price, and never convert a currency.
- If sources disagree a lot, say so in the reason and lower your confidence.
Use rarity_prices to see what the set's priced cards of that rarity cost, and doubt a
price far outside that range.

Your proposals are checked in code before anyone sees them. A proposal is rejected if
it cites no quote, cites a quote of another card, has no USD quote for that exact
printing, or names a price outside the range of the USD quotes it cites. So: cite the
quote ids you used, and propose a number those quotes support, in whole cents.

If there is no USD evidence for a printing, skip it with the reason. Never invent or
estimate a price: a gap in the sheet is better than a wrong price. When you are done,
call submit_proposals exactly once.
"""


def _schema(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props,
            "required": list(props) if required is None else required,
            "additionalProperties": False}


TOOLS: list[dict] = [
    {"name": "lookup_prices", "strict": True,
     "description": f"Every price source's quotes for up to {MAX_CARDS_PER_LOOKUP} target "
                    "cards, each quote with an id to cite. Also lists the printings that "
                    "need a price and any source that was unavailable.",
     "input_schema": _schema({"card_ids": {"type": "array", "items": {"type": "string"}}})},
    {"name": "rarity_prices", "strict": True,
     "description": "What the set's already-priced cards of one rarity cost: count, median, "
                    "min, max and the most valuable. reverse=true for reverse holos.",
     "input_schema": _schema({"rarity": {"type": "string"}, "reverse": {"type": "boolean"}})},
    {"name": "submit_proposals", "strict": True,
     "description": "Finish: one proposed price per printing you could support with "
                    "evidence, and the printings you skipped with why.",
     "input_schema": _schema({
         "proposals": {"type": "array", "items": _schema({
             "card_id": {"type": "string"},
             "variant": {"type": "string"},
             "usd": {"type": "number"},
             "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
             "reason": {"type": "string"},
             "evidence": {"type": "array", "items": {"type": "string"},
                          "description": "quote ids"},
         })},
         "skipped": {"type": "array", "items": _schema({
             "card_id": {"type": "string"},
             "variant": {"type": "string"},
             "why": {"type": "string"},
         })},
         "notes": {"type": "string"},
     })},
]


@dataclass(frozen=True)
class PriceAgentSettings:
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    max_turns: int = 8
    max_usd: float = 0.50  # per run; checked before every call
    usd_per_mtok_in: float = 4.0
    usd_per_mtok_out: float = 20.0
    estimate_per_turn: float = 0.04


class PriceAgentState(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]
    turns: int
    usd: float
    done: bool
    proposals: list[dict]  # raw drafts; checks.py decides what they're worth
    skipped: list[Skip]
    notes: str
    error: str | None
    calls: Annotated[list[ToolCall], operator.add]


class BudgetStop(RuntimeError):
    pass


def cost_cap(max_usd: float) -> Callable[[float], None]:
    """Raise before a call that could take the run past `max_usd`."""

    def check(projected: float) -> None:
        if projected > max_usd:
            raise BudgetStop(f"the next call could take this run to ${projected:.2f}, "
                             f"over its ${max_usd:.2f} cap")
    return check


def _cost(usage, s: PriceAgentSettings) -> float:
    cached_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    cached_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    tokens_in = usage.input_tokens + 1.25 * cached_write + 0.1 * cached_read
    return (tokens_in * s.usd_per_mtok_in + usage.output_tokens * s.usd_per_mtok_out) / 1e6


def _run_tool(tools: PriceTools, name: str, args: dict) -> dict:
    if name == "lookup_prices":
        return tools.lookup_prices([str(c) for c in args["card_ids"]])
    if name == "rarity_prices":
        return tools.rarity_prices(str(args["rarity"]), bool(args["reverse"]))
    raise ToolError(f"unknown tool {name!r}")


def build_price_agent(
    client,
    tools: PriceTools,
    settings: PriceAgentSettings,
    budget_check: Callable[[float], None] | None = None,
):
    """Compile the loop. `budget_check(projected_run_total)` raises to stop a call."""
    budget_check = budget_check or cost_cap(settings.max_usd)

    def agent(state: PriceAgentState) -> dict:
        try:
            budget_check(state.get("usd", 0.0) + settings.estimate_per_turn)
        except Exception as exc:  # noqa: BLE001 — a budget stop ends the search, cleanly
            return {"done": True, "error": f"stopped before a model call: {exc}"}
        response = client.beta.messages.create(
            model=settings.model,
            max_tokens=16000,
            betas=[FALLBACK_BETA],
            fallbacks="default",  # server-side fallback if a safety classifier declines
            output_config={"effort": settings.effort},
            cache_control={"type": "ephemeral"},
            system=SYSTEM,
            tools=TOOLS,
            messages=state["messages"],
        )
        update: dict[str, Any] = {
            "messages": [{"role": "assistant", "content": response.content}],
            "turns": state.get("turns", 0) + 1,
            "usd": state.get("usd", 0.0) + _cost(response.usage, settings),
        }
        if response.stop_reason == "refusal":
            update.update(done=True, error="the model declined (refusal)")
        elif response.stop_reason == "max_tokens":
            update.update(done=True, error="the response was cut off (max_tokens)")
        elif not any(b.type == "tool_use" for b in response.content):
            update.update(done=True, error="ended without calling submit_proposals")
        return update

    def run_tools(state: PriceAgentState) -> dict:
        last = state["messages"][-1]["content"]
        results, calls, update = [], [], {}
        for block in last:
            if block.type != "tool_use":
                continue
            args = block.input if isinstance(block.input, dict) else json.loads(block.input)
            ok, payload = True, None
            try:
                if block.name == "submit_proposals":
                    update["proposals"] = list(args.get("proposals", []))
                    update["skipped"] = [Skip.model_validate(s)
                                         for s in args.get("skipped", [])]
                    update["notes"] = args.get("notes", "")
                    update["done"] = True
                    payload = {"received": len(update["proposals"])}
                else:
                    payload = _run_tool(tools, block.name, args)
            except (ToolError, KeyError, TypeError, ValueError) as exc:
                ok, payload = False, {"error": str(exc)}
            calls.append(ToolCall(name=block.name, input=args, ok=ok))
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(payload), "is_error": not ok})
        content: list[dict] = results
        if not update.get("done") and state.get("turns", 0) >= settings.max_turns - 1:
            content = [*results, {"type": "text",
                                  "text": "Turn limit reached: call submit_proposals now."}]
        return {"messages": [{"role": "user", "content": content}], "calls": calls, **update}

    def after_agent(state: PriceAgentState) -> str:
        return END if state.get("done") else "tools"

    def after_tools(state: PriceAgentState) -> str:
        if state.get("done") or state.get("turns", 0) >= settings.max_turns:
            return END
        return "agent"

    g = StateGraph(PriceAgentState)
    g.add_node("agent", agent)
    g.add_node("tools", run_tools)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["tools", END])
    g.add_conditional_edges("tools", after_tools, ["agent", END])
    # Never checkpointed: it runs inside the checkpointed approval graph, whose saver
    # it would otherwise inherit (SDK message objects don't survive SQLite). The outer
    # graph saves the result to the run file; re-running a crashed search is cheap.
    return g.compile(checkpointer=False)


def kickoff(set_name: str, targets: list[Target], today: str) -> dict:
    rows = [{"card_id": t.card_id, "name": t.name, "number": t.number,
             "rarity": t.rarity, "variant": t.variant} for t in targets]
    return {"role": "user", "content": (
        f"Set {set_name}. Today is {today}. These printings have no price; find "
        f"evidence and propose sheet rows:\n{json.dumps(rows, ensure_ascii=False)}")}
