"""Leave-one-video-out check of the confidence cut-off (`pokepipe review fit --heldout`).

`review fit` picks its threshold just above the highest-scoring wrong pull *it was
trained on*, so on its own training data it lets no wrong pull through by
construction. That says nothing about the next video. Holding out each labelled video
in turn — fit on the others, score the one it never saw — is the honest version of the
question "would a refit have been safe on new footage?".

Each held-out video is scored at two levels:

- **gate**: the auto-reviewer's own `trust()` rule (confidence or calibrated
  probability, plus the near-tie lead) on every pull a person labelled. *Wrong pulls let
  through* are wrong detections that clear the gate; *right pulls sent to a person* are
  correct ones that don't.
- **replay** (optional, needs the review store): the whole auto-reviewer with that
  policy, as `review replay` scores it. Pack, layout and slot rules catch some wrong
  pulls the gate lets through, so the replay's *silent errors* are what would actually
  reach the collection.

Four settings are compared:

- the hand-weighted cut-off (`AutoPolicy.min_confidence`, 0.6), which is the default;
- the same heuristic confidence with its cut-off refitted on the other videos (just
  above their highest-scoring wrong pull, the rule `review fit` uses);
- the logistic fit (`calibrate.fit`) on the other videos. If they hold too few wrong
  pulls to fit, the auto-reviewer would run without a calibration, so the fold falls
  back to the hand-weighted cut-off and says so;
- the logistic fit on every video, the held-out one included. It is in-sample, so it is
  only a reference for how much the held-out folds lose.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from pokepipe.review.auto import AutoPolicy, trust
from pokepipe.review.calibrate import MIN_WRONG, Example, examples, fit
from pokepipe.review.replay import ReplayResult, replay
from pokepipe.review.store import ReviewStore

HAND = "hand-weighted"
CUTOFF = "cut-off refit"
LOGISTIC = "logistic refit"
LOGISTIC_ALL = "logistic, all videos"
CANDIDATES = (HAND, CUTOFF, LOGISTIC, LOGISTIC_ALL)


@dataclass(frozen=True)
class GateScore:
    """What the trust gate alone does on one video's labelled pulls."""

    labelled: int
    wrong: int
    wrong_through: tuple[str, ...]  # wrong pulls that clear the gate (card names)
    right_asked: int  # right pulls that don't


def gate_score(examples: list[Example], policy: AutoPolicy) -> GateScore:
    """Apply `auto.trust` to every labelled pull. Pure: no store, no replay."""
    through, asked = [], 0
    for e in examples:
        if e.pull is None:
            raise ValueError(f"{e.slug}: {e.card} has no pull; build examples with "
                             "calibrate.examples()")
        trusted, _ = trust(e.pull, policy)
        if trusted and not e.right:
            through.append(e.card)
        elif not trusted and e.right:
            asked += 1
    return GateScore(labelled=len(examples), wrong=sum(not e.right for e in examples),
                     wrong_through=tuple(through), right_asked=asked)


def refit_cutoff(train: list[Example]) -> float | None:
    """The heuristic-confidence cut just above the highest-scoring wrong training pull
    (confidence is stored to 3 decimals, so +0.001 clears it). None with no wrong pull
    to place it against."""
    wrong = [e.confidence for e in train if not e.right]
    return round(max(wrong) + 0.001, 3) if wrong else None


@dataclass
class Candidate:
    name: str
    policy: AutoPolicy
    note: str  # the setting as used: "conf ≥ 0.600", "p ≥ 0.970", "no fit (2 wrong)"
    fallback: bool = False  # the fit was refused, so the hand-weighted cut-off is used


def candidates(train: list[Example], everything: list[Example], base: AutoPolicy,
               min_wrong: int = MIN_WRONG) -> list[Candidate]:
    """The four settings for one held-out fold. `base` is the policy everything else
    (lead, slot rules, layout) comes from; its calibration is ignored."""
    base = replace(base, calibration=None)
    hand = Candidate(HAND, base, f"conf ≥ {base.min_confidence:.3f}")
    out = [hand]
    cut = refit_cutoff(train)
    out.append(Candidate(CUTOFF, replace(base, min_confidence=cut), f"conf ≥ {cut:.3f}")
               if cut is not None else
               Candidate(CUTOFF, base, "no fit (0 wrong)", fallback=True))
    for name, data in ((LOGISTIC, train), (LOGISTIC_ALL, everything)):
        try:
            cal = fit(data, min_wrong=min_wrong)
        except ValueError:
            wrong = sum(not e.right for e in data)
            out.append(Candidate(name, base, f"no fit ({wrong} wrong)", fallback=True))
            continue
        out.append(Candidate(name, replace(base, calibration=cal),
                             f"p ≥ {cal.threshold:.3f}"))
    return out


@dataclass
class FoldRow:
    slug: str  # the held-out video
    candidate: str
    note: str
    fallback: bool
    gate: GateScore
    replay: ReplayResult | None = None

    @property
    def silent_errors(self) -> int | None:
        return None if self.replay is None else len(self.replay.silent_errors)


@dataclass
class HeldOut:
    rows: list[FoldRow] = field(default_factory=list)

    def for_candidate(self, name: str) -> list[FoldRow]:
        return [r for r in self.rows if r.candidate == name]

    def totals(self, name: str) -> dict[str, int | None]:
        """Summed over the held-out folds (each video counted once, as held out)."""
        rows = self.for_candidate(name)
        replays = [r.replay for r in rows if r.replay is not None]
        whole = len(replays) == len(rows)
        return {
            "wrong_through": sum(len(r.gate.wrong_through) for r in rows),
            "right_asked": sum(r.gate.right_asked for r in rows),
            "silent_errors": sum(len(r.silent_errors) for r in replays) if whole else None,
            "asked": sum(r.escalated for r in replays) if whole else None,
            "auto_confirmed": sum(r.auto_confirmed for r in replays) if whole else None,
        }

    def safe(self, name: str) -> bool:
        """Zero silent errors on every held-out video (the replay if there is one, else
        zero wrong pulls through the gate)."""
        t = self.totals(name)
        return (t["silent_errors"] if t["silent_errors"] is not None
                else t["wrong_through"]) == 0


def leave_one_out(
    by_slug: dict[str, list[Example]],
    base: AutoPolicy,
    replay_fn: Callable[[str, AutoPolicy], ReplayResult] | None = None,
    min_wrong: int = MIN_WRONG,
) -> HeldOut:
    """For each video: fit on the others, score it with every candidate setting.

    `replay_fn(slug, policy)` runs the whole auto-reviewer on that video (the CLI passes
    `review.replay` over the store); without it only the gate is scored, which keeps
    this function pure for the unit tests.
    """
    everything = [e for ex in by_slug.values() for e in ex]
    out = HeldOut()
    for slug, held in by_slug.items():
        train = [e for s, ex in by_slug.items() if s != slug for e in ex]
        for c in candidates(train, everything, base, min_wrong):
            out.rows.append(FoldRow(
                slug=slug, candidate=c.name, note=c.note, fallback=c.fallback,
                gate=gate_score(held, c.policy),
                replay=replay_fn(slug, c.policy) if replay_fn else None))
    return out


def labelled_by_video(store: ReviewStore) -> dict[str, list[Example]]:
    """Human-labelled detected pulls of every finished review, per video."""
    out = {}
    for slug in store.slugs():
        ex = examples(store.detection(slug), store.load(slug))
        if ex:
            out[slug] = ex
    return out


def evaluate(store: ReviewStore, base: AutoPolicy, min_wrong: int = MIN_WRONG) -> HeldOut:
    """`leave_one_out` over a review store, each fold replayed end to end."""
    return leave_one_out(labelled_by_video(store), base,
                         lambda slug, policy: replay(store, slug, policy), min_wrong)
