"""Profit/loss must never reach a video.

What the creator paid, and the P/L built from it, belong in the CLI and the control room
only. These tests fail if the code that writes scripts, captions, renders posts or sends
TikTok drafts (or the watcher/graph that drives them) imports the P/L modules, mentions
purchases at all, or if a recorded cost can end up in anything built for a video.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

from pokepipe.collection.pnl import Ledger
from pokepipe.collection.purchases import PurchaseIn, PurchaseStore
from pokepipe.collection.service import CollectionStore
from pokepipe.narration.caption import write_captions
from pokepipe.narration.models import PostPlan
from pokepipe.narration.script import ScriptSettings, build_prompt
from tests.test_caption import PLAN, REPORT, VALUES

SRC = Path(__file__).resolve().parents[1] / "src" / "pokepipe"
PNL_MODULES = {"pokepipe.collection.pnl", "pokepipe.collection.purchases"}
# Everything that makes, drives or posts a video. Cost data has no business here.
# `live` draws on the stream itself: prices may show there, costs and P/L never.
VIDEO_PACKAGES = ["render", "narration", "tiktok", "watch", "graph", "detection", "review",
                  "recover", "cards", "live"]
# The only places allowed to import the P/L modules.
ALLOWED = {"collection/pnl.py", "collection/purchases.py", "collection/cli.py",
           "control/app.py", "control/cli.py", "control/dashboard.py"}
FORBIDDEN_WORDS = ("purchase", "pnl", "profit", "unit_cost")


def _imports(tree: ast.AST) -> set[str]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{a.name}" for a in node.names)
    return found


def test_only_the_cli_and_control_room_import_pnl():
    offenders = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC).as_posix()
        if rel in ALLOWED:
            continue
        if _imports(ast.parse(path.read_text(encoding="utf-8"))) & PNL_MODULES:
            offenders.append(rel)
    assert offenders == []


def test_video_code_never_mentions_purchases_or_pnl():
    """Catches a path-based read too (e.g. settings.purchases_dir), not only imports."""
    offenders = []
    for package in VIDEO_PACKAGES:
        for path in (SRC / package).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                words = []
                if isinstance(node, ast.Name):
                    words = [node.id]
                elif isinstance(node, ast.Attribute):
                    words = [node.attr]
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    words = [node.value]
                elif isinstance(node, ast.alias):
                    words = [node.name]
                for w in words:
                    if any(bad in w.lower() for bad in FORBIDDEN_WORDS):
                        offenders.append(f"{path.relative_to(SRC)}:{node.lineno}: {w[:60]!r}")
    assert offenders == []


def test_loading_the_video_code_does_not_load_pnl():
    modules = ["pokepipe.render.service", "pokepipe.narration.service",
               "pokepipe.narration.caption", "pokepipe.tiktok.service",
               "pokepipe.watch.pipeline", "pokepipe.graph.pipeline",
               "pokepipe.live.cli", "pokepipe.live.server", "pokepipe.live.service"]
    code = ("import sys\n" + "".join(f"import {m}\n" for m in modules)
            + f"print(sorted(m for m in sys.modules if m in {sorted(PNL_MODULES)!r}))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=SRC.parents[1], check=True,
                         env={**os.environ, "PYTHONPATH": str(SRC.parent)})
    assert out.stdout.strip() == "[]"


def test_a_recorded_cost_never_reaches_a_script_prompt_caption_or_video_folder(tmp_path):
    videos = tmp_path / "videos"
    vdir = videos / "v"
    vdir.mkdir(parents=True)
    (vdir / "collection.json").write_text(REPORT.model_dump_json())
    (vdir / "posts.json").write_text(PLAN.model_dump_json())
    (vdir / "values.json").write_text(VALUES.model_dump_json())

    purchases = PurchaseStore(tmp_path / "purchases")
    purchases.add("v", PurchaseIn(product="Secret Box", unit_cost=987.65, quantity=1,
                                  store="Hidden Shop", note="paid with card"))
    ledger = Ledger(videos, purchases, CollectionStore(tmp_path / "collection"))
    assert ledger.video("v").cost_usd == 987.65  # recorded, and P/L sees it

    secrets = ("987.65", "987,65", "Secret Box", "Hidden Shop", "paid with card")
    plan = PostPlan.model_validate_json((vdir / "posts.json").read_text())
    for post in plan.posts:
        system, user = build_prompt(REPORT, post, len(plan.posts), "style", ScriptSettings())
        assert not any(s in system + user for s in secrets)
    for path in write_captions(vdir):
        assert not any(s in path.read_text(encoding="utf-8") for s in secrets)

    # Everything narration, render and TikTok read lives in the video folder: no cost there.
    for path in vdir.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert not any(s in text for s in secrets), path
            if path.suffix == ".json":
                assert "purchases" not in json.loads(text)
