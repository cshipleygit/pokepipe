"""Detector recall against finished human reviews (`pokepipe review recall`).

Recall is about cards detection never produced, and `review fit` cannot see those: it
only learns from pulls that exist. A finished review is the ground truth for recall.
Every card the person kept is a card that was in the video, and the ones with no
detection behind them are the misses: added by hand, or found by the recovery agent
and kept.

Three things can be scored from it:

1. **The `pulls.json` the review was made on.** `index_recall` counts it exactly
   through `detected_index`. `diagnose` sorts each miss by what the recorded data says
   about it (merged as a repeat showing, a lookalike printing in the set, the runner-up
   of another reveal, the agent's rescan evidence).
2. **Any other `pulls.json` for the same video**, such as a re-run with other
   thresholds. Its pulls don't line up with `detected_index`, so `score` matches them to
   the person's cards by card and time (`truth_cards`). On the original file this gives
   exactly the index count, which the tests check on all five frozen reviews.
3. **Per-frame matches** (`detect run --dump-frames` → `frames.json`). `resegment`
   re-runs segmentation and re-show merging offline (no GPU, no video) at any
   `SegmentParams`, so lowering a threshold can be scored too, as can voting on card
   name rather than printing (`collapse_printings`). `sweep` and `choose_held_out` pick
   a setting on all videos but one and score it on the one left out.

From `pulls.json` alone a threshold can only be *raised* (`raise_only`): a card below
today's thresholds left no trace in it, so lowering one needs the frames. One rule
change can be tried on it, because the evidence is kept: `split_repeats` treats a
repeat showing inside a short pack as a second copy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from itertools import product
from pathlib import Path

from pokepipe.cards.index import Match
from pokepipe.cards.models import Card
from pokepipe.detection.matcher import FrameResult
from pokepipe.detection.models import Pull, PullsFile
from pokepipe.detection.packs import PackParams
from pokepipe.detection.reshows import merge_reshows
from pokepipe.detection.segment import SegmentParams
from pokepipe.detection.service import build_pulls
from pokepipe.recover.models import RecoveredFile
from pokepipe.review.models import ReviewState, Status

# A card added by hand carries the time the person gave it, which can be rough, so it
# may be found anywhere in its pack's span plus this much (seconds; the agent's scan
# window uses the same 3 s before / 6 s after).
PACK_PAD = (3.0, 6.0)
SLACK = 1.0  # seconds of tolerance when lining a detection up with a card's time


@dataclass(frozen=True)
class TruthCard:
    """A card the person kept, with the time span it should be detected in."""

    review_id: int
    card_id: str
    pack: int
    time: float
    lo: float
    hi: float
    detected: bool  # the original detection had it (detected_index is set)
    suggested: bool = False  # the recovery agent proposed it in review


def truth_cards(det: PullsFile, review: ReviewState) -> list[TruthCard]:
    """The person's kept cards. A detected card's span is its original pull; a missed
    one's is its pack's reveals (padded) plus its own time."""
    packs = {p.index: p for p in det.packs}
    out = []
    for p in review.pulls:
        if p.status != Status.CONFIRMED:
            continue
        if p.detected_index is not None:
            d = det.pulls[p.detected_index]
            lo, hi = d.start, d.end
        else:
            pack = packs.get(p.pack)
            lo, hi = p.time - 2, p.time + 2
            if pack is not None:
                lo, hi = min(lo, pack.start - PACK_PAD[0]), max(hi, pack.end + PACK_PAD[1])
        out.append(TruthCard(p.id, p.card_id, p.pack, p.time, lo, hi,
                             detected=p.detected_index is not None,
                             suggested=bool(p.suggested)))
    return out


def index_recall(review: ReviewState) -> tuple[int, int]:
    """(kept cards detection found, kept cards) for the pulls.json the review was made
    on. A detection the person corrected to another printing counts as found: the
    reveal was detected, only the printing was wrong (the README's definition)."""
    kept = [p for p in review.pulls if p.status == Status.CONFIRMED]
    return sum(p.detected_index is not None for p in kept), len(kept)


def _spans(pull: Pull) -> list[tuple[float, float]]:
    return [(pull.start, pull.end)] + [(s.start, s.end) for s in pull.showings]


def _overlap(pull: Pull, lo: float, hi: float, slack: float = SLACK) -> float:
    """How long the pull (or one of its showings) overlaps [lo, hi], with slack; -1 if
    it doesn't. A zero-length overlap within the slack still counts."""
    best = -1.0
    for s, e in _spans(pull):
        if s <= hi + slack and e >= lo - slack:
            best = max(best, min(e, hi) - max(s, lo))
    return best


@dataclass
class RecallScore:
    truth: int
    detections: int
    found: list[TruthCard] = field(default_factory=list)  # right card at the right time
    found_other: list[TruthCard] = field(default_factory=list)  # a detection, another card
    missed: list[TruthCard] = field(default_factory=list)
    extra: list[Pull] = field(default_factory=list)  # matches nothing the person kept

    @property
    def recall(self) -> float:
        return (len(self.found) + len(self.found_other)) / self.truth if self.truth else 1.0

    @property
    def precision(self) -> float:
        return len(self.found) / self.detections if self.detections else 1.0


def score(truth: list[TruthCard], pulls: list[Pull]) -> RecallScore:
    """Line detections up with the person's cards by card id and time.

    Narrow spans go first, so a detected card claims its own pull before a hand-added
    second copy can (the copy's span is its whole pack). Each pull counts once, even if
    it absorbed the copy as a repeat showing: that is the miss being measured. A
    detected card left over is then matched to any pull at its time as `found_other`
    (detection saw the reveal but picked another printing).
    """
    res = RecallScore(truth=len(truth), detections=len(pulls))
    free = set(range(len(pulls)))
    left: list[TruthCard] = []
    for t in sorted(truth, key=lambda t: (t.hi - t.lo, t.lo)):
        hits = [(i, _overlap(pulls[i], t.lo, t.hi)) for i in free
                if pulls[i].card_id == t.card_id]
        hits = [h for h in hits if h[1] >= 0]
        if hits:
            i = max(hits, key=lambda h: (h[1], -abs(pulls[h[0]].peak_time - t.time)))[0]
            free.discard(i)
            res.found.append(t)
        else:
            left.append(t)
    for t in left:
        hits = [(i, _overlap(pulls[i], t.lo, t.hi, slack=0.0)) for i in free] if t.detected \
            else []
        hits = [h for h in hits if h[1] >= 0]
        if hits:
            free.discard(max(hits, key=lambda h: h[1])[0])
            res.found_other.append(t)
        else:
            res.missed.append(t)
    res.extra = [pulls[i] for i in sorted(free)]
    return res


# --- why a card was missed (from what the recorded files say) -----------------------


@dataclass
class Miss:
    card: TruthCard
    name: str
    tags: list[str] = field(default_factory=list)  # short reasons, see `diagnose`
    agent: str = ""  # the recovery agent's evidence, verbatim, if it found the card


REPEAT = "merged as a repeat"  # detection saw it; re-show merging folded it into a pull
BRIDGED = "inside a same-card pull"  # two copies in one segment (gap bridging)
LOOKALIKE = "same-name printing"  # another printing in the set (often the same art)
RUNNER_UP = "runner-up of a reveal"  # listed as an alternative of a nearby detection
FULL_PACK = "pack looked full"  # detection counted 10, so the agent never looked
NO_TRACE = "no trace in pulls.json"


def _printings(card: Card, cards: dict[str, Card]) -> list[Card]:
    """Other cards in the set with the same name, by collector number."""
    return sorted((c for c in cards.values() if c.name == card.name and c.id != card.id),
                  key=lambda c: _number(c.number))


def _number(number: str) -> tuple[int, str]:
    digits = "".join(ch for ch in number if ch.isdigit())
    return (int(digits) if digits else 10**6, number)


def diagnose(miss: TruthCard, det: PullsFile, cards: dict[str, Card],
             recovered: RecoveredFile | None = None, near: float = 2.0) -> Miss:
    """What `pulls.json` (and `recovered.json`) record about a card detection missed.

    These are hints, not causes: `pulls.json` only holds what passed the thresholds,
    so a card with no trace can't say which threshold stopped it; its frames can.
    """
    card = cards.get(miss.card_id)
    out = Miss(miss, f"{card.name} #{card.number}" if card else miss.card_id)
    same = [p for p in det.pulls if p.card_id == miss.card_id]
    if any(s.start - near <= miss.time <= s.end + near for p in same for s in p.showings):
        out.tags.append(REPEAT)
    if any(p.start <= miss.time <= p.end for p in same):
        out.tags.append(BRIDGED)
    if card and (twins := _printings(card, cards)):
        listed = ", ".join(f"#{c.number} {c.rarity or '?'}" for c in twins)
        out.tags.append(f"{LOOKALIKE} ({listed})")
    alts = [(a.score, p.name) for p in det.pulls if p.pack == miss.pack
            for a in p.alternatives if a.card_id == miss.card_id]
    if alts:
        score_, name = max(alts)
        out.tags.append(f"{RUNNER_UP} ({name}, {score_:.3f})")
    pack = next((p for p in det.packs if p.index == miss.pack), None)
    if pack is not None and pack.cards >= pack.expected_cards:
        out.tags.append(FULL_PACK)
    if not out.tags:
        out.tags.append(NO_TRACE)
    if recovered:
        hit = next((s for s in recovered.suggestions
                    if s.pack == miss.pack and s.card_id == miss.card_id), None)
        if hit:
            out.agent = f"[{hit.confidence}] {hit.evidence}"
    return out


# --- what-ifs on pulls.json (no footage needed) ---------------------------------------


def raise_only(pulls: list[Pull], min_peak: float = 0.0, min_frames: int = 0) -> list[Pull]:
    """The pulls that would survive a higher `min_peak` / `min_frames`. Exact for
    segments that stood alone; a pull that absorbed repeat showings is kept or dropped
    whole, so it is approximate around re-shows."""
    return [p for p in pulls if p.peak_score >= min_peak and p.frames >= min_frames]


def split_repeats(det: PullsFile) -> list[Pull]:
    """The pulls if a repeat showing inside a *short* pack were a second copy, not a
    re-show (the agent's most common find). Showings outside the pack, and in packs
    that already have enough cards, stay merged."""
    packs = {p.index: p for p in det.packs}
    out = []
    for p in det.pulls:
        pack = packs.get(p.pack)
        short = pack is not None and pack.cards < pack.expected_cards
        kept = []
        for s in p.showings:
            if short and pack.start - SLACK <= s.start <= pack.end + SLACK:
                out.append(p.model_copy(update={
                    "start": s.start, "end": s.end, "peak_time": s.peak_time,
                    "peak_score": s.peak_score, "frames": s.frames, "showings": []}))
            else:
                kept.append(s)
        out.append(p.model_copy(update={"showings": kept}))
    return out


# --- re-segmenting dumped frames (lowering thresholds) --------------------------------


def load_frames(path: Path) -> list[FrameResult]:
    """`detect run --dump-frames` output: one row per sampled frame, top matches only
    (no crop box: segmentation doesn't need one)."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [FrameResult(index=i, time=r["t"], top=[Match(c, s) for c, s in r["top"]],
                        box=(0.0, 0.0, 0.0, 0.0)) for i, r in enumerate(rows)]


def collapse_printings(frames: list[FrameResult], cards: dict[str, Card]) -> list[FrameResult]:
    """Frames as if every printing of a card name were one card (the lowest number).

    A frame votes only if it leads the runner-up by `frame_min_margin` (0.03), and an
    Uncommon trainer's runner-up is often its own full-art Ultra Rare: same artwork,
    lead ~0. 14 of the 34 cards detection missed on the five reviewed videos were such
    printings (see CLAUDE.md). Voting by name lets the margin be measured against a
    *different* card; which printing it is then falls to the pack slot, as the agent
    and the auto-reviewer's slot rule already decide it. An experiment for `sweep`,
    not detection's behaviour.
    """
    canon: dict[str, str] = {}
    by_name: dict[str, list[Card]] = {}
    for c in cards.values():
        by_name.setdefault(c.name, []).append(c)
    for group in by_name.values():
        base = min(group, key=lambda c: _number(c.number)).id
        canon.update({c.id: base for c in group})
    out = []
    for f in frames:
        seen: dict[str, float] = {}
        for m in f.top:
            cid = canon.get(m.card_id, m.card_id)
            seen[cid] = max(seen.get(cid, m.score), m.score)
        top = [Match(c, s) for c, s in sorted(seen.items(), key=lambda kv: -kv[1])]
        out.append(FrameResult(f.index, f.time, top, f.box))
    return out


def resegment(frames: list[FrameResult], cards: dict[str, Card], params: SegmentParams,
              duration: float, pack_params: PackParams | None = None) -> list[Pull]:
    """Detection's own segment → pull → re-show merge steps at other thresholds."""
    pulls = build_pulls(frames, cards, (1, 1), params)
    pulls, _ = merge_reshows(pulls, duration, pack_params)
    return pulls


DEFAULT_GRID: dict[str, tuple] = {
    "frame_min_score": (0.64, 0.66, 0.68),
    "frame_min_margin": (0.0, 0.01, 0.02, 0.03),
    "min_peak": (0.68, 0.70, 0.72),
    "min_frames": (2, 3),
}


@dataclass(frozen=True)
class Setting:
    params: SegmentParams
    by_name: bool = False  # vote on card name (`collapse_printings`)

    def describe(self) -> str:
        p = self.params
        return (f"score {p.frame_min_score:.2f} margin {p.frame_min_margin:.2f} "
                f"peak {p.min_peak:.2f} frames {p.min_frames}"
                + (" by name" if self.by_name else ""))


DEFAULT_SETTING = Setting(SegmentParams())


def grid(spec: dict[str, tuple] | None = None, by_name: bool = True) -> list[Setting]:
    """Every combination of the listed values (other fields keep detection's defaults),
    each also voting by name if `by_name`. The defaults are always included."""
    spec = spec or DEFAULT_GRID
    keys = list(spec)
    params = [replace(SegmentParams(), **dict(zip(keys, vals, strict=True)))
              for vals in product(*(spec[k] for k in keys))]
    out = [Setting(p, b) for b in ((False, True) if by_name else (False,)) for p in params]
    return out if DEFAULT_SETTING in out else [DEFAULT_SETTING, *out]


@dataclass(frozen=True)
class SweepPoint:
    setting: Setting
    found: int  # kept cards detected (a detection of another printing counts, as above)
    exact: int  # of those, with the right printing
    truth: int
    extra: int  # detections matching no kept card (what review must reject)


def sweep(frames: list[FrameResult], truth: list[TruthCard], cards: dict[str, Card],
          duration: float, settings: list[Setting]) -> dict[Setting, SweepPoint]:
    """Score every setting on one video's dumped frames."""
    collapsed: list[FrameResult] | None = None
    out = {}
    for st in settings:
        if st.by_name and collapsed is None:
            collapsed = collapse_printings(frames, cards)
        s = score(truth, resegment(collapsed if st.by_name else frames, cards, st.params,
                                   duration))
        out[st] = SweepPoint(st, len(s.found) + len(s.found_other), len(s.found), s.truth,
                             len(s.extra))
    return out


def _distance(a: Setting, b: Setting = DEFAULT_SETTING) -> float:
    """How far a setting moves from detection's defaults (ties go to the smaller move)."""
    p, q = a.params, b.params
    return (abs(p.frame_min_score - q.frame_min_score) + abs(p.frame_min_margin
            - q.frame_min_margin) + abs(p.min_peak - q.min_peak)
            + 0.01 * abs(p.min_frames - q.min_frames) + 0.1 * (a.by_name != b.by_name))


@dataclass(frozen=True)
class HeldOutChoice:
    slug: str
    setting: Setting  # chosen on the other videos
    default: SweepPoint  # the held-out video at detection's defaults
    chosen: SweepPoint  # the held-out video at the chosen setting


def choose_held_out(by_slug: dict[str, dict[Setting, SweepPoint]],
                    extra_slack: int = 0) -> list[HeldOutChoice]:
    """For each video, pick the setting that finds the most cards on the *other*
    videos without more extra detections there than the defaults make (+
    `extra_slack`), then report it on the held-out one. Every video must have been
    swept with the same settings, defaults included."""
    out = []
    for slug, held in by_slug.items():
        rest = [pts for s, pts in by_slug.items() if s != slug]
        if not rest:
            out.append(HeldOutChoice(slug, DEFAULT_SETTING, held[DEFAULT_SETTING],
                                     held[DEFAULT_SETTING]))
            continue
        cap = sum(pts[DEFAULT_SETTING].extra for pts in rest) + extra_slack

        def key(st: Setting, rest=rest) -> tuple:
            return (sum(p[st].found for p in rest), -sum(p[st].extra for p in rest),
                    -_distance(st))

        allowed = [st for st in held if sum(p[st].extra for p in rest) <= cap]
        best = max(allowed, key=key)  # the defaults are always allowed
        out.append(HeldOutChoice(slug, best, held[DEFAULT_SETTING], held[best]))
    return out
