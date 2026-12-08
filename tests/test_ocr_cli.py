"""`pokepipe ocr eval|sets` end to end on a temp data dir (no video, no OCR engine)."""

import pytest
from typer.testing import CliRunner

from pokepipe.cards.cache import SetCache
from pokepipe.cards.models import CardSet
from pokepipe.config import get_settings
from pokepipe.ocr.cli import app
from pokepipe.ocr.evaluate import EVAL_FILENAME, OcrEvalReport
from pokepipe.ocr.models import FILENAME
from tests.test_auto_review import SLUG, human_review, make_env, make_pack
from tests.test_ocr_evaluate import read, reads_file


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield make_env(tmp_path)
    get_settings.cache_clear()


def test_eval_scores_the_reads_and_saves_the_report(data):
    store, write, vdir = data
    write([make_pack(1, 10, tweak={1: {"runner_up": 0.845}})])
    human_review(store)
    reads = reads_file(read(1, "s-2", "s-2", "002/015"), read(0, None, "s-1"))
    (vdir / FILENAME).write_text(reads.model_dump_json(), encoding="utf-8")
    res = CliRunner().invoke(app, ["eval", SLUG])
    assert res.exit_code == 0, res.output
    assert "auto-review questions: 1 without OCR → 0 with the tie-breaker" in res.output
    rep = OcrEvalReport.model_validate_json((vdir / EVAL_FILENAME).read_text())
    assert rep.count() == {"correct": 1, "unread": 1}
    # a stricter vote: the same saved reads, re-resolved, no OCR needed
    strict = CliRunner().invoke(app, ["eval", SLUG, "--min-support", "3"])
    assert "1 without OCR → 1 with" in strict.output


def test_eval_and_sets_need_corner_reads_first(data):
    _, write, _ = data
    write([make_pack(1, 10)])
    for cmd in ("eval", "sets"):
        res = CliRunner().invoke(app, [cmd, SLUG])
        assert res.exit_code == 1 and "ocr read" in res.output


def test_sets_reports_the_likely_set_and_each_pack(data, tmp_path):
    store, write, vdir = data
    write([make_pack(1, 10)])
    cache = SetCache(tmp_path / "sets", "s")
    cache.save(CardSet(id="s", name="Test", printedTotal=15, ptcgoCode="TST"),
               cache.load_cards())
    reads = reads_file(*[read(i, f"s-{i + 1}", f"s-{i + 1}", f"TST EN 00{i + 1}/015")
                         for i in range(3)], read(3, "s-4", "s-4", "004/015"))
    (vdir / FILENAME).write_text(reads.model_dump_json(), encoding="utf-8")
    res = CliRunner().invoke(app, ["sets", SLUG])
    assert res.exit_code == 0, res.output
    assert "likely: s (detection ran with --set s: agrees)" in res.output
    assert "4 usable reads" in res.output and "TST×3" in res.output
    assert "1:s(4)" in res.output
