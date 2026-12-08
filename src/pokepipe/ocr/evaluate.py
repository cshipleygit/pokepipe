"""Score corner OCR against a finished human review (`pokepipe ocr eval <slug>`).

Two questions, answered from `corner_reads.json` + `review.json` without touching the
video again:

1. **How good is the read?** For every detected pull a person decided: *correct*
   (the read names the card the person kept), *misread* (it names another card: the
   dangerous case), or *unread* (no settled number, or the read contradicts the set).
   Pulls the person rejected aren't cards, and pulls nobody decided (`decided_by ==
   "auto"`, still pending) aren't ground truth; both are counted apart. CLIP's own
   accuracy on the same pulls is reported beside it, plus where the two disagree.
2. **Would it have saved questions?** Auto-review is replayed on the fresh review
   without and with the tie-breaker built from the saved reads (`review.replay`):
   questions asked, silent errors, and for every question still asked without OCR,
   what the corner says about it (right, wrong, unread). The second count is wider
   than the tie-breaker's narrow rule, so it shows the room a looser rule would have.
"""

from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field

from pokepipe.cards.cache import SetCache
from pokepipe.ocr.match import SetInfo, resolve
from pokepipe.ocr.models import CornerReadsFile, _now
from pokepipe.ocr.tiebreak import OcrTieBreaker, TieBreakPolicy
from pokepipe.ocr.vote import VotePolicy, settled_code
from pokepipe.review.auto import AutoPolicy, auto_review
from pokepipe.review.models import ReviewState, Status
from pokepipe.review.replay import replay
from pokepipe.review.store import ReviewStore

Outcome = Literal["correct", "misread", "unread", "not_a_card", "undecided"]
EVAL_FILENAME = "ocr_eval.json"


class PullOutcome(BaseModel):
    index: int
    pack: int | None
    detected: str  # CLIP's card
    truth: str | None  # the person's card; None if rejected or undecided
    ocr: str | None  # the card the read names in this set
    status: str  # the read's status (match / unread / not_in_set / conflict)
    outcome: Outcome
    why: str = ""


class QuestionImpact(BaseModel):
    """Auto-review replayed without and with the corner tie-breaker."""

    asked_without: int
    asked_with: int
    settled_by_corner: int
    silent_errors_without: list[str] = Field(default_factory=list)
    silent_errors_with: list[str] = Field(default_factory=list)
    # every detected card still asked about without OCR, with what the corner says
    questions: list[PullOutcome] = Field(default_factory=list)

    def corner_says(self) -> Counter[str]:
        return Counter(q.outcome for q in self.questions)


class OcrEvalReport(BaseModel):
    video_slug: str
    set_id: str
    set_code: str | None
    engine: str
    settings: dict
    outcomes: list[PullOutcome]
    seconds_decode: float
    seconds_ocr: float
    code_reads: int = Field(description="reads whose settled set code is the set's code")
    questions: QuestionImpact | None = None
    questions_skipped: str | None = Field(None, description="why there's no replay")
    created_at: str = Field(default_factory=_now)

    def count(self) -> Counter[str]:
        return Counter(o.outcome for o in self.outcomes)

    @property
    def labelled(self) -> list[PullOutcome]:
        return [o for o in self.outcomes if o.truth is not None]

    @property
    def clip_correct(self) -> int:
        return sum(o.detected == o.truth for o in self.labelled)

    @property
    def ocr_fixes_clip(self) -> list[PullOutcome]:
        """CLIP chose the wrong card, the corner read the right one."""
        return [o for o in self.labelled if o.detected != o.truth and o.outcome == "correct"]

    @property
    def ocr_breaks_clip(self) -> list[PullOutcome]:
        """CLIP was right, the corner read another card."""
        return [o for o in self.labelled if o.detected == o.truth and o.outcome == "misread"]

    def unread_reasons(self) -> Counter[str]:
        return Counter(o.status for o in self.outcomes if o.outcome == "unread")


def reresolve(reads: CornerReadsFile, info: SetInfo, policy: VotePolicy) -> CornerReadsFile:
    """The same votes mapped to cards under another vote policy: tuning `min_support` /
    `min_share` needs no new OCR, because each vote keeps its support and share."""
    out = reads.model_copy(deep=True)
    for r in out.reads:
        res = resolve(r.vote, info, policy)
        r.status, r.card_id, r.why = res.status, res.card_id, res.why
    return out


def score_reads(reads: CornerReadsFile, review: ReviewState) -> list[PullOutcome]:
    human = {p.detected_index: p for p in review.pulls if p.detected_index is not None}
    out = []
    for r in reads.reads:
        h = human.get(r.index)
        truth = None
        if h is None or h.decided_by == "auto" or h.status == Status.PENDING:
            outcome: Outcome = "undecided"
        elif h.status == Status.REJECTED:
            outcome = "not_a_card"
        else:
            truth = h.card_id
            if r.status != "match":
                outcome = "unread"
            else:
                outcome = "correct" if r.card_id == truth else "misread"
        out.append(PullOutcome(index=r.index, pack=r.pack, detected=r.detected_card_id,
                               truth=truth, ocr=r.card_id, status=r.status, outcome=outcome,
                               why=r.why))
    return out


def question_impact(store: ReviewStore, slug: str, policy: AutoPolicy, reads: CornerReadsFile,
                    outcomes: list[PullOutcome],
                    tie_policy: TieBreakPolicy | None = None) -> QuestionImpact:
    """Replay auto-review without and with the tie-breaker (raises ValueError, like
    `review replay`, if the review isn't a finished human one)."""
    det = store.detection(slug)
    cards = store.cards(det.set_id)
    cache = SetCache(store.sets_root, det.set_id)
    info = SetInfo.from_set(cache.load_set(), list(cards.values()))
    without = replay(store, slug, policy)
    corner = OcrTieBreaker.from_reads(reads, info, cards, tie_policy)
    with_corner = replay(store, slug, policy, corner=corner)

    fresh = store.initial_state(slug)
    auto_review(det, fresh, cards, policy, mode="exceptions")
    by_index = {o.index: o for o in outcomes}
    asked = [p.detected_index for p in fresh.pulls
             if p.status == Status.PENDING and p.detected_index is not None]
    return QuestionImpact(
        asked_without=without.escalated, asked_with=with_corner.escalated,
        settled_by_corner=without.escalated - with_corner.escalated,
        silent_errors_without=without.silent_errors,
        silent_errors_with=with_corner.silent_errors,
        questions=[by_index[i] for i in asked if i in by_index],
    )


def evaluate(store: ReviewStore, slug: str, reads: CornerReadsFile, policy: AutoPolicy,
             vote_policy: VotePolicy | None = None,
             tie_policy: TieBreakPolicy | None = None) -> OcrEvalReport:
    review = store.load(slug)
    cache = SetCache(store.sets_root, reads.set_id)
    code = cache.load_set().ptcgo_code
    vote_policy = vote_policy or VotePolicy()
    info = SetInfo.from_set(cache.load_set(), cache.load_cards())
    reads = reresolve(reads, info, vote_policy)
    tie_policy = tie_policy or TieBreakPolicy(vote=vote_policy)
    outcomes = score_reads(reads, review)
    report = OcrEvalReport(
        video_slug=slug, set_id=reads.set_id, set_code=code, engine=reads.engine,
        settings=reads.settings, outcomes=outcomes,
        seconds_decode=round(sum(r.seconds_decode for r in reads.reads), 2),
        seconds_ocr=round(sum(r.seconds_ocr for r in reads.reads), 2),
        code_reads=sum(code is not None and settled_code(r.vote, vote_policy) == code.upper()
                       for r in reads.reads),
    )
    try:
        report.questions = question_impact(store, slug, policy, reads, outcomes, tie_policy)
    except ValueError as exc:
        report.questions_skipped = str(exc)
    return report
