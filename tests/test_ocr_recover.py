"""The recovery agent's opt-in `read_corner` tool (corner OCR, faked: no video)."""

import json

import pytest

from pokepipe.cards.models import CardSet
from pokepipe.ocr.match import SetInfo
from pokepipe.ocr.parse import parse_text
from pokepipe.ocr.video import WindowRead
from pokepipe.ocr.vote import FrameRead, vote
from pokepipe.recover.agent import SYSTEM, TOOLS, system_for, tools_for
from pokepipe.recover.evidence import ToolError
from tests.test_recover import CARDS, FakeClient, evidence, reply, run_agent, tool_use

INFO = SetInfo.from_set(CardSet(id="s", name="Test", printedTotal=90, ptcgoCode="TST"),
                        list(CARDS.values()))


class FakeCorner:
    """Reads `text` in two frames for any window, and records the windows asked for."""

    def __init__(self, text="TST EN 090/090"):
        self.text = text
        self.windows = []

    def read_window(self, start, end, box=None):
        self.windows.append((start, end))
        return WindowRead(vote([FrameRead(parse_text(self.text), 0.9)] * 2), 8, 8, 1.0, 2.0)


def with_corner(corner=None):
    ev = evidence()
    ev.corner, ev.corner_set = corner or FakeCorner(), INFO
    return ev


def test_read_corner_names_the_card_its_number_belongs_to():
    ev = with_corner()
    out = ev.read_corner(1, 6.0, 7.5)
    assert out["status"] == "match" and out["card"]["card_id"] == "s-u2ir"
    assert out["number"] == {"value": "90", "frames_agreeing": 2, "share": 1.0}
    assert out["set_code"]["value"] == "TST" and out["corner_reads_left"] == 5


def test_read_corner_limits_window_and_count_and_validates():
    corner = FakeCorner()
    ev = with_corner(corner)
    ev.read_corner(1, 5.0, 30.0)
    assert corner.windows == [(5.0, 9.0)]  # at most 4 s of full-resolution OCR
    with pytest.raises(ToolError, match="after start"):
        ev.read_corner(1, 6.0, 6.0)
    with pytest.raises(ToolError, match="no pack"):
        ev.read_corner(9, 1.0, 2.0)
    ev.corner_reads_left = 0
    with pytest.raises(ToolError, match="limit"):
        ev.read_corner(1, 6.0, 7.0)
    with pytest.raises(ToolError, match="not available"):
        evidence().read_corner(1, 6.0, 7.0)


def test_a_read_from_another_set_names_no_card():
    out = with_corner(FakeCorner("ABC EN 090/090")).read_corner(1, 6.0, 7.0)
    assert out["status"] == "conflict" and out["card"] is None


def test_the_default_agent_sees_exactly_the_old_tools_and_prompt():
    ev = evidence()
    assert tools_for(ev) == TOOLS and system_for(ev) == SYSTEM
    on = with_corner()
    assert [t["name"] for t in tools_for(on)] == [t["name"] for t in TOOLS] + ["read_corner"]
    assert "read_corner" in system_for(on)


def test_the_agent_can_call_read_corner_when_it_is_on():
    client = FakeClient([
        reply(tool_use("a", "read_corner", {"pack": 1, "start": 6.0, "end": 7.5})),
        reply(tool_use("b", "submit_findings", {"suggestions": [], "notes": ""})),
    ])
    state = run_agent(client, ev=with_corner())
    assert [c.name for c in state["calls"]] == ["read_corner", "submit_findings"]
    result = json.loads(client.requests[1]["messages"][-1]["content"][0]["content"])
    assert result["card"]["card_id"] == "s-u2ir"
    assert "read_corner" in [t["name"] for t in client.requests[0]["tools"]]


def test_without_the_tool_a_read_corner_call_is_an_error_for_the_model():
    client = FakeClient([
        reply(tool_use("a", "read_corner", {"pack": 1, "start": 6.0, "end": 7.5})),
        reply(tool_use("b", "submit_findings", {"suggestions": [], "notes": ""})),
    ])
    state = run_agent(client)
    assert state["calls"][0].ok is False
    assert "read_corner" not in [t["name"] for t in client.requests[0]["tools"]]


# --- the pipeline's guard around both hooks -------------------------------------------------


def test_pipeline_ocr_hooks_never_block_a_video(tmp_path, monkeypatch):
    from pokepipe.config import Settings
    from pokepipe.watch.models import Job
    from pokepipe.watch.pipeline import PipelineOps

    logs: list[str] = []
    ops = PipelineOps(Settings(data_dir=tmp_path), log=logs.append)
    job = Job(slug="vid", source="v.mp4", set_id="s")
    monkeypatch.setattr("pokepipe.ocr.engine.ocr_available", lambda: False)
    assert ops._ocr_hook(job, "auto-review", lambda: 1 / 0) is None
    assert "pip install -e .[ocr]" in logs[-1]
    monkeypatch.setattr("pokepipe.ocr.engine.ocr_available", lambda: True)
    assert ops._ocr_hook(job, "auto-review", lambda: 1 / 0) is None
    assert "ZeroDivisionError" in logs[-1]
    assert ops._ocr_hook(job, "auto-review", lambda: "hook") == "hook"


def test_ocr_hooks_are_off_by_default():
    from pokepipe.config import Settings

    s = Settings(_env_file=None)
    assert (s.ocr_tiebreak, s.ocr_recover) == (False, False)
