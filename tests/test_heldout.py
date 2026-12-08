"""Leave-one-video-out evaluation of the confidence cut-off (review/heldout.py)."""

from pokepipe.detection.models import Alternative, Pull
from pokepipe.review import heldout
from pokepipe.review.auto import AutoPolicy
from pokepipe.review.calibrate import Example, features
from pokepipe.review.replay import ReplayResult


def _pull(conf: float, lead: float = 0.1, peak: float | None = None) -> Pull:
    peak = 0.6 + 0.3 * conf if peak is None else peak
    return Pull(card_id="s-1", name="Card", number="1", start=0, end=1, peak_time=0.5,
                peak_score=peak, mean_margin=0.1 * conf, frames=int(2 + 8 * conf),
                confidence=conf, box=(0, 0, 1, 1),
                alternatives=[Alternative(card_id="s-2", score=peak - lead)])


def ex(slug: str, conf: float, right: bool = True, lead: float = 0.1) -> Example:
    p = _pull(conf, lead)
    return Example(slug, f"{slug}@{conf}", conf, features(p), right=right,
                   why="" if right else "rejected", pull=p)


def test_gate_applies_the_auto_reviewers_own_trust_rule():
    data = [ex("a", 0.9), ex("a", 0.5), ex("a", 0.8, right=False),
            ex("a", 0.9, right=False, lead=0.005)]  # a near-tie: held by the lead rule
    score = heldout.gate_score(data, AutoPolicy())
    assert score.labelled == 4 and score.wrong == 2
    assert score.wrong_through == ("a@0.8",)
    assert score.right_asked == 1


def test_cutoff_refit_sits_just_above_the_worst_wrong_pull():
    assert heldout.refit_cutoff([ex("a", 0.9), ex("a", 0.455, right=False),
                                 ex("a", 0.3, right=False)]) == 0.456
    assert heldout.refit_cutoff([ex("a", 0.9)]) is None


def _three_videos() -> dict[str, list[Example]]:
    right = [0.62, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    return {
        "a": [ex("a", c) for c in right] + [ex("a", 0.40, False), ex("a", 0.42, False)],
        "b": [ex("b", c) for c in right] + [ex("b", 0.45, False), ex("b", 0.30, False)],
        # the new footage: a wrong pull scoring higher than anything seen before
        "c": [ex("c", c) for c in right] + [ex("c", 0.70, False)],
    }


def test_held_out_video_exposes_what_the_in_sample_fit_hides():
    result = heldout.leave_one_out(_three_videos(), AutoPolicy())
    fold_c = {r.candidate: r for r in result.rows if r.slug == "c"}
    # fitted on a and b, the cut-off is 0.451, so c's 0.70 mistake gets through ...
    assert fold_c[heldout.CUTOFF].note == "conf ≥ 0.451"
    assert fold_c[heldout.CUTOFF].gate.wrong_through == ("c@0.7",)
    # ... while the fit that has seen c stops it: in-sample numbers flatter the fit
    assert fold_c[heldout.LOGISTIC_ALL].gate.wrong_through == ()
    assert not result.safe(heldout.CUTOFF)
    # the hand-weighted 0.6 lets it through too: no setting is safe by construction
    assert fold_c[heldout.HAND].gate.wrong_through == ("c@0.7",)
    assert result.totals(heldout.CUTOFF)["wrong_through"] == 1


def test_a_fold_with_too_few_mistakes_falls_back_to_the_hand_weighted_cutoff():
    result = heldout.leave_one_out(_three_videos(), AutoPolicy())
    fold_a = {r.candidate: r for r in result.rows if r.slug == "a"}
    # held out a, the fit trains on b + c: 3 wrong pulls, just enough
    assert not fold_a[heldout.LOGISTIC].fallback
    strict = heldout.leave_one_out(_three_videos(), AutoPolicy(), min_wrong=4)
    rows = {(r.slug, r.candidate): r for r in strict.rows}
    assert rows["a", heldout.LOGISTIC].fallback
    assert rows["a", heldout.LOGISTIC].note == "no fit (3 wrong)"
    assert rows["a", heldout.LOGISTIC].gate == rows["a", heldout.HAND].gate
    assert not rows["c", heldout.LOGISTIC].fallback  # a + b: 4 wrong


def test_replay_scores_each_fold_with_its_own_policy():
    seen: list[tuple[str, AutoPolicy]] = []

    def fake_replay(slug: str, policy: AutoPolicy) -> ReplayResult:
        seen.append((slug, policy))
        bad = slug == "c" and policy.min_confidence < 0.6
        return ReplayResult(slug, auto_confirmed=5, escalated=2,
                            silent_errors=["c@0.7: auto confirmed, person rejected"] * bad)

    base = AutoPolicy(slot_lead=0.2)
    result = heldout.leave_one_out(_three_videos(), base, fake_replay)
    assert len(seen) == 3 * len(heldout.CANDIDATES)
    assert all(p.slot_lead == 0.2 for _, p in seen)  # the rest of the policy is kept
    logistic = [p for s, p in seen if s == "c"][2]
    assert logistic.calibration is not None and logistic.calibration.n == 18
    assert result.totals(heldout.CUTOFF)["silent_errors"] == 1
    assert not result.safe(heldout.CUTOFF) and result.safe(heldout.HAND)
    assert result.totals(heldout.HAND) == {"wrong_through": 1, "right_asked": 0,
                                           "silent_errors": 0, "asked": 6,
                                           "auto_confirmed": 15}


def test_cli_prints_the_held_out_table_for_the_frozen_test_set():
    from typer.testing import CliRunner

    from pokepipe.review.cli import app

    out = CliRunner().invoke(app, ["fit", "--heldout", "--testset"], env={"COLUMNS": "160"})
    assert out.exit_code == 0, out.output
    assert "all held out" in out.output and "Logistic refit held out: safe" in out.output
    refused = CliRunner().invoke(app, ["fit", "--testset", "--save"])
    assert refused.exit_code != 0  # the test set never becomes your calibration
