"""Which reader methods are exposed as MCP tools, and how they are described.

The list is SDK-free on purpose: the CLI's `mcp tools` / `mcp call`, the read-only test
and server.py all enumerate the same `ToolSpec`s, so a tool cannot reach the chat
client without also being covered by the test that checks it writes nothing.

Adding a tool is two steps: a method on `PipelineReader` that only reads files and
returns a Pydantic model, and one `ToolSpec` below. For example, the profit/loss tool
(once `collection pnl` lands) would be a `PipelineReader.pnl(slug | None)` that reads
values.json and the cost file, plus

    ToolSpec("pnl", "Profit / loss", "What each video's cards are worth against what "
             "the product cost ...", reader.pnl),
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel

from pokepipe.mcp_server.reader import PipelineReader


@dataclass(frozen=True)
class ToolSpec:
    name: str
    title: str
    description: str  # what the chat model reads when choosing a tool: say when to use it
    fn: Callable[..., BaseModel]
    read_only: bool = True  # every tool today; the test refuses any other value


SERVER_INSTRUCTIONS = """\
pokepipe turns Pokémon pack-opening videos into TikTok shorts and tracks the creator's
master-set collection. These tools only read its local data: they cannot change the
collection, run pipeline stages or post anything. Start with list_collections (sets and
progress) or pipeline_status (videos). Set arguments accept an id ('sv3pt5') or a name
('151'). 'master' counts every printing (normal, holo, reverse), 'full' every card
number, 'base' the numbers up to the printed set total. Prices are TCGplayer market
values in USD from the last valuation, not live quotes."""


def tool_specs(reader: PipelineReader) -> list[ToolSpec]:
    return [
        ToolSpec(
            "list_collections", "Collections and sets",
            "List every collection and set the user tracks with master/full/base progress, "
            "how many videos were added, and which sets are cached. Use first, to learn "
            "set ids and collection names.",
            reader.list_collections,
        ),
        ToolSpec(
            "set_progress", "Progress for one set",
            "Master-set progress for one set: owned/total by rarity (reverse holos counted "
            "separately), duplicates, and which videos or manual entries the cards came from.",
            reader.set_progress,
        ),
        ToolSpec(
            "missing_cards", "Missing cards",
            "Cards (exact printings) of a set the user doesn't own yet, in collector-number "
            "order. Filter by printing ('reverse') or rarity ('Illustration Rare', or 'hits' "
            "for Double Rare and above). Says how many matched and whether the list was cut.",
            reader.missing_cards,
        ),
        ToolSpec(
            "video_pulls", "What a video pulled",
            "Cards pulled in one video: every chase hit, what was new to the collection, "
            "per-pack progress, progress before/after, and the market value from "
            "values.json (total, per pack, per card). Needs a finished review.",
            reader.video_pulls,
        ),
        ToolSpec(
            "pipeline_status", "Pipeline status",
            "Where each video is in the pipeline (detecting, waiting for review, narrating, "
            "rendering, done, failed with the error), API spend, posts rendered and posts "
            "sent to TikTok as drafts, plus videos still waiting in the inbox. Pass a slug "
            "for one video with its history, or status='failed' to find problems.",
            reader.pipeline_status,
        ),
        ToolSpec(
            "recent_activity", "Recent activity",
            "A newest-first timeline across videos: status changes, finished reviews, videos "
            "added to a collection, cards recorded by hand and drafts sent to TikTok.",
            reader.recent_activity,
        ),
    ]
