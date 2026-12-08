"""The read-only MCP server: tool logic on a small data dir, and the SDK wiring.

The data dir is built with the real stage code (SetCache, apply_video, write_values,
JobStore) so the tools are tested against files exactly as the pipeline writes them.
SDK-level tests are skipped when the optional `mcp` extra isn't installed.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import validate_call

from pokepipe.cards.cache import SetCache
from pokepipe.cards.models import Card, CardSet
from pokepipe.cards.prices import Price, PriceBook
from pokepipe.collection import service
from pokepipe.collection.master import MasterSet
from pokepipe.collection.values import write_values
from pokepipe.detection.models import DetectionParams, PullsFile
from pokepipe.mcp_server import reader as reader_mod
from pokepipe.mcp_server.models import VideoStatus
from pokepipe.mcp_server.reader import (
    PipelineReader,
    QueryError,
    infer_status,
    next_step,
    rarity_breakdown,
    rarity_filter,
)
from pokepipe.mcp_server.registry import ToolSpec, tool_specs
from pokepipe.narration.models import CostEntry, CostLedger, Post, PostPlan
from pokepipe.review.models import AutoReviewInfo, ReviewedPull, ReviewState
from pokepipe.review.models import Status as RS
from pokepipe.review.store import ReviewStore
from pokepipe.watch.intake import JobStore
from pokepipe.watch.models import Job, Status

# Set "s" ("Sparks"): printed total 4, plus two secret rares.
CARDS = [
    Card(id="s-1", name="Pichu", number="1", set_id="s", rarity="Common",
         variants=["normal", "reverse"]),
    Card(id="s-2", name="Raichu", number="2", set_id="s", rarity="Rare",
         variants=["holo", "reverse"]),
    Card(id="s-3", name="Plusle", number="3", set_id="s", rarity="Uncommon"),
    Card(id="s-4", name="Minun", number="4", set_id="s", rarity="Double Rare",
         variants=["holo"]),
    Card(id="s-5", name="Pikachu", number="5", set_id="s", rarity="Illustration Rare",
         variants=["holo"]),
    Card(id="s-6", name="Pikachu ex", number="6", set_id="s",
         rarity="Special Illustration Rare", variants=["holo"]),
]
CARD_SET = CardSet(id="s", name="Sparks", printedTotal=4, total=6, releaseDate="2026/01/01")
MASTER_TOTAL = 2 + 2 + 2 + 1 + 1 + 1  # = 9 printings
PARAMS = DetectionParams(fps=4, frame_min_score=0, frame_min_margin=0, max_gap=1,
                         min_frames=1, min_peak=0)
C, R, P = RS.CONFIRMED, RS.REJECTED, RS.PENDING


def _video(videos: Path, slug: str, pulls, at: str, completed=True, auto=None) -> Path:
    """pulls.json + review.json, both dated `at` (a run by hand is dated by its files)."""
    vdir = videos / slug
    vdir.mkdir(parents=True)
    det = PullsFile(video="v.mp4", set_id="s", model_tag="m", duration=100, pulls=[],
                    params=PARAMS)
    (vdir / "pulls.json").write_text(det.model_dump_json(), encoding="utf-8")
    state = ReviewState(video_slug=slug, set_id="s", completed=completed, auto=auto,
                        updated_at=at, pulls=[
        ReviewedPull(id=i, card_id=c, pack=pack, time=t, status=st, reverse_holo=rev)
        for i, (c, pack, t, rev, st) in enumerate(pulls)
    ])
    (vdir / "review.json").write_text(state.model_dump_json(), encoding="utf-8")
    stamp = datetime.fromisoformat(at).timestamp()
    os.utime(vdir / "pulls.json", (stamp, stamp))
    return vdir


def _date_contributions(store: service.CollectionStore, name: str, at: str) -> None:
    coll = store.load(name, "s")
    for c in coll.contributions.values():
        c.applied_at = at
    store.save(coll)


def _job(jobs: JobStore, slug: str, moves: list[tuple[Status, str]], at: str) -> Job:
    job = Job(slug=slug, source=f"data/videos/{slug}/source.mp4", set_id="s")
    for i, (status, msg) in enumerate(moves):
        job.move(status, msg)
        job.history[-1].at = f"{at}:{i:02d}+00:00"
    if job.status == Status.FAILED:
        job.failed_at = moves[-2][0]
        job.error = moves[-1][1]
    jobs.save(job)
    return job


@pytest.fixture
def data(tmp_path) -> Path:
    """A data dir with one finished video (v1), one waiting for review (v2), one run by
    hand and reviewed but not collected (v3), one failed (v4), and a file in the inbox."""
    root = tmp_path / "data"
    sets, videos = root / "sets", root / "videos"
    SetCache(sets, "s").save(CARD_SET, CARDS)
    SetCache(sets, "sve").save(CardSet(id="sve", name="Energies"), [])  # decoy set
    store = service.CollectionStore(root / "collection")
    reviews = ReviewStore(videos, sets)
    jobs = JobStore(videos)

    auto = AutoReviewInfo(mode="exceptions", policy={}, confirmed=4, completed_by_auto=True)
    v1 = _video(videos, "v1", [
        ("s-1", 1, 1.0, False, C), ("s-1", 1, 2.0, True, C), ("s-6", 1, 3.0, False, C),
        ("s-2", 2, 10.0, False, C), ("s-3", 2, 11.0, False, R), ("s-1", 2, 12.0, False, C),
    ], "2026-11-01T10:00:02+00:00", auto=auto)
    report = service.apply_video(store, reviews, sets, "v1", "main")
    book = PriceBook({("s-1", "normal"): Price(card_id="s-1", variant="normal", usd=0.1,
                                               source="sheet")})
    write_values(v1, report, book)  # s-6 (a hit) stays unpriced
    (v1 / "posts.json").write_text(PostPlan(
        video_slug="v1", posts=[Post(index=1, packs=[1]), Post(index=2, packs=[2])],
    ).model_dump_json(), encoding="utf-8")
    for n in (1, 2):
        (v1 / "posts" / str(n)).mkdir(parents=True)
        (v1 / "posts" / str(n) / "post.mp4").write_bytes(b"mp4")
    (v1 / "posts" / "1" / "tiktok.json").write_text(json.dumps(
        {"publish_id": "x", "sent_at": "2026-11-03T12:00:00+00:00", "bytes": 3}))
    (v1 / "costs.json").write_text(CostLedger(entries=[
        CostEntry(kind="script", post=1, usd=0.04, detail=""),
        CostEntry(kind="voice", post=1, usd=0.15, detail="")]).model_dump_json())
    _job(jobs, "v1", [(Status.QUEUED, ""), (Status.DETECTING, ""),
                      (Status.AWAITING_REVIEW, "30 pulls"), (Status.COLLECTING, ""),
                      (Status.NARRATING, ""), (Status.RENDERING, ""),
                      (Status.DONE, "2 posts")], "2026-11-01T10:00")

    _video(videos, "v2", [("s-4", 1, 1.0, False, P), ("s-5", 1, 2.0, False, C)],
           "2026-11-04T09:00:02+00:00", completed=False)
    _job(jobs, "v2", [(Status.QUEUED, ""), (Status.DETECTING, ""),
                      (Status.AWAITING_REVIEW, "")], "2026-11-04T09:00")

    # no job.json: run by hand
    _video(videos, "v3", [("s-5", 1, 1.0, False, C)], "2026-11-02T01:00:00+00:00")

    _job(jobs, "v4", [(Status.QUEUED, ""), (Status.DETECTING, ""),
                      (Status.FAILED, "ffmpeg not found")], "2026-11-05T08:00")

    service.adjust_manual(store, sets, "s", "s-4", count=1, name="main")
    service.adjust_manual(store, sets, "s", "s-2", count=1, name="test")
    _date_contributions(store, "main", "2026-11-01T10:00:03+00:00")
    _date_contributions(store, "test", "2026-11-01T09:00:00+00:00")
    (root / "inbox" / "s").mkdir(parents=True)
    (root / "inbox" / "s" / "next.mp4").write_bytes(b"x" * 2_000_000)
    (root / "inbox" / "s" / "half.mp4.part").write_bytes(b"x")
    return root


@pytest.fixture
def reader(data) -> PipelineReader:
    return PipelineReader(data)


def master() -> MasterSet:
    return MasterSet(CARD_SET, CARDS)


# --- pure helpers ----------------------------------------------------------------------------


def test_rarity_breakdown_rarest_first_reverse_apart():
    rows = rarity_breakdown(master(), Counter({"s-1/reverse": 1, "s-6/holo": 2}))
    got = [(r.rarity, r.printing, r.owned, r.total) for r in rows]
    assert got[0] == ("Special Illustration Rare", "base", 1, 1)
    assert ("Common", "reverse", 1, 1) in got and ("Common", "base", 0, 1) in got
    assert sum(r.total for r in rows) == MASTER_TOTAL


def test_rarity_filter_names_hits_and_unknown():
    keep = rarity_filter("illustration rare", CARDS)  # case-insensitive
    assert [c.id for c in CARDS if keep(c)] == ["s-5"]
    hits = rarity_filter("hits", CARDS)
    assert [c.id for c in CARDS if hits(c)] == ["s-4", "s-5", "s-6"]
    assert all(rarity_filter(None, CARDS)(c) for c in CARDS)
    with pytest.raises(QueryError, match="Rarities: Common, Uncommon, Rare"):
        rarity_filter("Hyper Rare", CARDS)


def test_infer_status_from_files():
    done = ReviewState(video_slug="x", set_id="s", pulls=[], completed=True)
    assert infer_status(None, False, 0, 0) == Status.AWAITING_REVIEW
    assert infer_status(done, False, 0, 0) == Status.COLLECTING
    assert infer_status(done, True, 0, 0) == Status.NARRATING
    assert infer_status(done, True, 3, 1) == Status.RENDERING
    assert infer_status(done, True, 3, 3) == Status.DONE


def test_next_step_suggests_commands_never_runs_them():
    base = dict(slug="v", set_id="s", set_name="S", step="", watcher_job=True, api_cost_usd=0)
    failed = VideoStatus(status="failed", **base)
    assert "pokepipe watch retry v" in next_step(failed, "rendering")
    done = VideoStatus(status="done", posts_rendered=[1, 2], drafts_sent=[1], **base)
    assert "posts [2]" in next_step(done, None) and "tiktok draft v" in next_step(done, None)
    waiting = VideoStatus(status="awaiting_review", review_pending=3, **base)
    assert "3 pull(s) pending" in next_step(waiting, None)


# --- collections -----------------------------------------------------------------------------


def test_list_collections(reader):
    out = reader.list_collections()
    rows = {(r.collection, r.set_id): r for r in out.collections}
    main = rows[("main", "s")]
    assert main.set_name == "Sparks" and main.videos_applied == 1 and main.manual_copies == 1
    # v1 kept: s-1 normal ×2, s-1 reverse, s-6, s-2 holo; manual: s-4
    assert main.copies == 6
    assert (main.progress.master_owned, main.progress.master_total) == (5, MASTER_TOTAL)
    assert main.progress.summary.startswith("master 5/9")
    assert rows[("test", "s")].manual_copies == 1
    assert [s.set_id for s in out.cached_sets] == ["s"]  # the decoy Energy set is hidden
    assert [r.collection for r in reader.list_collections("test").collections] == ["test"]
    with pytest.raises(QueryError, match="Collections: main, test"):
        reader.list_collections("nope")


def test_set_progress_by_id_or_name(reader):
    by_id = reader.set_progress("s")
    by_name = reader.set_progress("sparks")
    assert by_id == by_name
    assert (by_id.progress.full_owned, by_id.progress.base_owned) == (4, 3)
    assert by_id.duplicates == 1  # second normal Pichu
    assert {s.source for s in by_id.sources} == {"v1", "manual"}
    assert sum(r.total for r in by_id.by_rarity) == MASTER_TOTAL


def test_unknown_set_and_collection_errors_list_what_exists(reader):
    with pytest.raises(QueryError, match=r"Cached sets: s \(Sparks\)"):
        reader.set_progress("sv9")
    with pytest.raises(QueryError, match="no collection 'trial'"):
        reader.set_progress("s", "trial")
    with pytest.raises(QueryError, match="bad collection name"):
        reader.set_progress("s", "../etc")


def test_main_collection_exists_before_anything_is_applied(tmp_path):
    SetCache(tmp_path / "sets", "s").save(CARD_SET, CARDS)
    out = PipelineReader(tmp_path).missing_cards("s")
    assert out.missing_total == MASTER_TOTAL and out.collection == "main"


def test_missing_cards_filters_and_limit(reader):
    out = reader.missing_cards("s")
    assert out.missing_total == MASTER_TOTAL - 5 and not out.truncated
    rev = reader.missing_cards("s", variant="reverse")
    assert [(c.card_id, c.printing) for c in rev.cards] == [("s-2", "reverse"),
                                                            ("s-3", "reverse")]
    hits = reader.missing_cards("s", rarity="hits")
    assert [c.name for c in hits.cards] == ["Pikachu"]
    assert hits.filters == "rarity=hits"
    cut = reader.missing_cards("s", limit=1)
    assert cut.truncated and len(cut.cards) == 1 and cut.matched == MASTER_TOTAL - 5
    assert len(reader.missing_cards("s", limit=10_000).cards) == 4  # clamped, not an error


# --- videos ----------------------------------------------------------------------------------


def test_video_pulls_hits_new_and_values(reader):
    out = reader.video_pulls("v1")
    assert out.pulls_total == 5 and out.set_name == "Sparks"
    assert [h.name for h in out.hits] == ["Pikachu ex"]
    assert [p.pull_id for p in out.pulls][:3] == ["p1-1", "p1-2", "p1-3"]
    assert out.new_printings == 4 and out.new_cards == 3
    pichu = out.pulls[0]
    assert pichu.usd == 0.1 and pichu.new and not pichu.hit
    # the rare slot counts for "price it before posting", like `collection value` warns
    assert out.value.total_usd == 0.2
    assert out.value.unpriced_hits == ["p1-3 Pikachu ex", "p2-1 Raichu"]
    assert [p.value_usd for p in out.packs] == [0.1, 0.1]
    assert out.packs[-1].master_after == "4/9"
    assert out.after.master_owned == 4  # the video alone; manual copies came later
    assert [p.name for p in reader.video_pulls("v1", only="hits").pulls] == ["Pikachu ex"]
    assert all(p.new for p in reader.video_pulls("v1", only="new").pulls)
    cut = reader.video_pulls("v1", limit=2)
    assert cut.truncated and len(cut.pulls) == 2 and len(cut.hits) == 1


def test_video_pulls_errors(reader):
    with pytest.raises(QueryError, match="Recent videos: v4, v2, v3, v1"):
        reader.video_pulls("nope")
    with pytest.raises(QueryError, match="no video"):
        reader.video_pulls("../../etc")
    with pytest.raises(QueryError, match="status: awaiting_review"):
        reader.video_pulls("v2")


def test_pipeline_status_overview(reader):
    out = reader.pipeline_status()
    assert out.videos_total == 4
    assert out.by_status == {"done": 1, "awaiting_review": 1, "collecting": 1, "failed": 1}
    by = {v.slug: v for v in out.videos}
    assert [v.slug for v in out.videos][:2] == ["v4", "v2"]  # newest first
    v1 = by["v1"]
    assert v1.watcher_job and v1.posts_planned == 2 and v1.posts_rendered == [1, 2]
    assert v1.drafts_sent == [1] and v1.api_cost_usd == 0.19 and v1.value_usd == 0.2
    assert v1.auto_review.startswith("exceptions: 4 confirmed")
    assert "tiktok draft v1" in v1.next_step
    assert by["v2"].review_pending == 1 and by["v2"].step == "Review"
    assert not by["v3"].watcher_job and "collection apply v3" in by["v3"].next_step
    v4 = by["v4"]
    assert v4.error == "ffmpeg not found" and v4.step == "Finding cards"
    assert v4.history == []  # history only in the single-video view
    assert [(f.name, f.set_id, f.size_mb) for f in out.inbox_waiting] == [("next.mp4", "s", 2.0)]
    assert "source" not in v1.model_dump_json()  # never points at the footage


def test_pipeline_status_filters(reader):
    failed = reader.pipeline_status(status="failed")
    assert [v.slug for v in failed.videos] == ["v4"] and failed.videos_total == 4
    one = reader.pipeline_status(slug="v1")
    assert [e.status for e in one.videos[0].history][-1] == "done"
    assert reader.pipeline_status(limit=1).truncated
    with pytest.raises(QueryError):
        reader.pipeline_status(slug="ghost")


def test_recent_activity(reader):
    out = reader.recent_activity()
    ats = [reader_mod._when(i.at) for i in out.items]
    assert ats == sorted(ats, reverse=True)
    kinds = {i.kind for i in out.items}
    assert kinds == {"job", "review", "collection", "tiktok"}
    assert out.items[0].slug == "v4" and "failed: ffmpeg not found" in out.items[0].summary
    assert any("finished by the auto-reviewer" in i.summary for i in out.items)
    only = reader.recent_activity(slug="v1")
    assert {i.slug for i in only.items} == {"v1"}
    assert reader.recent_activity(limit=3).truncated


def test_empty_data_dir_answers_without_errors(tmp_path):
    r = PipelineReader(tmp_path / "nothing")
    assert r.list_collections().collections == []
    assert r.pipeline_status().videos == []
    assert r.recent_activity().items == []


# --- read-only guarantees --------------------------------------------------------------------

# Arguments to call each tool with: good ones and ones that fail. A new tool must be
# added here, or test_every_tool_is_read_only fails, so nothing is exposed untested.
SAMPLE_CALLS: dict[str, list[dict]] = {
    "list_collections": [{}, {"collection": "test"}, {"collection": "nope"}],
    "set_progress": [{"set_id": "s"}, {"set_id": "Sparks", "collection": "test"},
                     {"set_id": "zzz"}, {"set_id": "s", "collection": "new-one"}],
    "missing_cards": [{"set_id": "s"}, {"set_id": "s", "variant": "reverse", "rarity": "hits"},
                      {"set_id": "s", "rarity": "nope"}],
    "video_pulls": [{"slug": "v1"}, {"slug": "v2"}, {"slug": "v3"}, {"slug": "missing"}],
    "pipeline_status": [{}, {"slug": "v4"}, {"slug": "v3"}, {"status": "done"}],
    "recent_activity": [{}, {"slug": "v1"}],
}


def _tree(root: Path) -> dict[str, tuple[int, str]]:
    return {str(p.relative_to(root)): (p.stat().st_mtime_ns,
                                       hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(root.rglob("*")) if p.is_file()} | {
        str(p.relative_to(root)) + "/": (0, "") for p in root.rglob("*") if p.is_dir()}


def test_every_tool_is_read_only(data):
    reader = PipelineReader(data)
    specs = tool_specs(reader)
    assert {s.name for s in specs} == set(SAMPLE_CALLS), "add sample calls for new tools"
    assert all(s.read_only for s in specs)
    before = _tree(data)
    answered: Counter[str] = Counter()
    for spec in specs:
        for kwargs in SAMPLE_CALLS[spec.name]:
            try:
                validate_call(spec.fn)(**kwargs)
                answered[spec.name] += 1
            except QueryError:
                continue  # error paths must not write either
    assert _tree(data) == before
    assert set(answered) == set(SAMPLE_CALLS)  # every tool really ran, not only failed


FORBIDDEN = {
    # file writes / deletes
    "write_text", "write_bytes", "mkdir", "unlink", "rmdir", "rmtree", "rename", "touch",
    "save", "move", "copy", "copyfile",
    # stage operations that change state or spend money
    "apply_video", "remove_video", "adjust_manual", "write_values", "send_drafts",
    "run_pipeline", "write_scripts", "voice_posts", "retry",
    # processes and network
    "subprocess", "system", "Popen", "requests", "urlopen", "anthropic",
}


def test_tool_code_calls_nothing_that_writes():
    """Belt and braces for the test above: no name in the reader or registry refers to
    a write, a pipeline operation, a process or the network."""
    pkg = Path(reader_mod.__file__).parent
    for module in ("reader.py", "registry.py", "models.py"):
        tree = ast.parse((pkg / module).read_text(encoding="utf-8"))
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {a.name.rsplit(".", 1)[-1] for n in ast.walk(tree)
                  if isinstance(n, ast.Import | ast.ImportFrom) for a in n.names}
        assert not names & FORBIDDEN, f"{module}: {sorted(names & FORBIDDEN)}"
        # open() is only allowed for reading, and the reader never needs it
        assert "open" not in names, module


def test_hidden_sets_match_detection_decoy():
    from pokepipe.cards.service import DECOY_SET

    assert {DECOY_SET} == reader_mod.HIDDEN_SETS


# --- CLI (no SDK needed) ---------------------------------------------------------------------


def test_cli_tools_and_call(data):
    from typer.testing import CliRunner

    from pokepipe.mcp_server.cli import app

    runner = CliRunner()
    res = runner.invoke(app, ["tools", "--data-dir", str(data)])
    assert res.exit_code == 0 and "missing_cards" in res.stdout
    res = runner.invoke(app, ["call", "missing_cards", "set_id=s", "variant=reverse",
                              "--data-dir", str(data)])
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["matched"] == 2
    res = runner.invoke(app, ["call", "missing_cards", "set_id=s", "limit=1",
                              "--data-dir", str(data)])
    assert json.loads(res.stdout)["truncated"]  # "1" coerced to an int by the tool's schema
    res = runner.invoke(app, ["call", "missing_cards", "set_id=s", "limit=0",
                              "--data-dir", str(data)])
    assert res.exit_code == 1  # the schema's bounds apply here too
    res = runner.invoke(app, ["call", "video_pulls", "slug=ghost", "--data-dir", str(data)])
    assert res.exit_code == 1 and "no video" in res.output
    res = runner.invoke(app, ["call", "video_pulls", "ghost", "--data-dir", str(data)])
    assert res.exit_code == 1 and "key=value" in res.output

# --- SDK wiring (needs the optional `mcp` extra) ---------------------------------------------


def _client(server):
    mcp = pytest.importorskip("mcp")
    return mcp.Client(server)


def test_server_registers_every_tool_read_only(reader):
    pytest.importorskip("mcp")
    import anyio

    from pokepipe.mcp_server.server import build_server

    async def go():
        return await build_server(reader).list_tools()

    tools = {t.name: t for t in anyio.run(go)}
    assert set(tools) == set(SAMPLE_CALLS)
    for t in tools.values():
        a = t.annotations
        assert a.read_only_hint and a.destructive_hint is False and a.open_world_hint is False
        assert t.description and t.output_schema
    schema = tools["missing_cards"].input_schema
    assert schema["required"] == ["set_id"]
    assert schema["properties"]["limit"]["maximum"] == reader_mod.MISSING_MAX
    assert "reverse" in json.dumps(schema["properties"]["variant"])


def test_server_refuses_a_write_tool(reader):
    pytest.importorskip("mcp")
    from pokepipe.mcp_server.server import build_server

    write = ToolSpec("apply", "Apply", "writes", reader.list_collections, read_only=False)
    with pytest.raises(ValueError, match="not read-only"):
        build_server(reader, [write])


def test_tool_calls_over_the_protocol(reader):
    pytest.importorskip("mcp")
    import anyio

    from pokepipe.mcp_server.server import build_server

    async def go():
        async with _client(build_server(reader)) as client:
            ok = await client.call_tool("set_progress", {"set_id": "151"})
            good = await client.call_tool("video_pulls", {"slug": "v1", "only": "hits"})
            bad_arg = await client.call_tool("missing_cards", {"set_id": "s", "limit": 0})
            return ok, good, bad_arg

    unknown, good, bad_arg = anyio.run(go)
    assert unknown.is_error and "Cached sets: s (Sparks)" in unknown.content[0].text
    assert not good.is_error
    assert good.structured_content["hits"][0]["name"] == "Pikachu ex"
    assert bad_arg.is_error


def _subprocess_env() -> dict[str, str]:
    """The child must import this checkout's code, as the parent does."""
    import pokepipe

    src = str(Path(pokepipe.__file__).resolve().parents[1])
    return {**os.environ, "PYTHONPATH": os.pathsep.join(
        [src, *filter(None, [os.environ.get("PYTHONPATH")])])}


def test_server_starts_without_torch():
    """`python -m pokepipe.mcp_server` is what chat clients launch: keep it light."""
    import subprocess
    import sys

    code = ("import sys, pokepipe.mcp_server.__main__, pokepipe.mcp_server.server; "
            "sys.exit('torch' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], env=_subprocess_env()).returncode == 0


def test_stdio_end_to_end(data):
    """Launch the server the way Claude Desktop does (a child process over stdio, with
    the initialize handshake) and ask it something."""
    mcp = pytest.importorskip("mcp")
    import sys

    import anyio
    from mcp.client.stdio import StdioServerParameters

    params = StdioServerParameters(
        command=sys.executable, env=_subprocess_env(),
        args=["-m", "pokepipe.mcp_server", "serve", "--data-dir", str(data)])

    async def go():
        async with mcp.Client(params, mode="legacy") as client:
            names = [t.name for t in (await client.list_tools()).tools]
            res = await client.call_tool("missing_cards", {"set_id": "s", "rarity": "hits"})
            return names, res

    names, res = anyio.run(go)
    assert set(names) == set(SAMPLE_CALLS)
    assert not res.is_error and res.structured_content["cards"][0]["name"] == "Pikachu"
