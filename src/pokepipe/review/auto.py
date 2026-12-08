"""The auto-reviewer: confirm what the evidence settles, escalate only what it doesn't.

Review used to be the one human stop for every video. This decides each pack the way a
reviewer would when the evidence is clear, and leaves the rest pending with a reason:

- A **pack is settled** if, with the recovery agent's high-confidence suggestions, it
  has exactly the expected number of cards and its rarities fit the slot layout (so
  reverse holos are known). If not, the whole pack stays pending, so the reviewer
  sees it in context: a missing or extra card shifts every slot after it.
- A **pull** is trusted if its score clears the bar (`min_confidence`, or the fitted
  calibration from `pokepipe review fit`) and it beats the best *other* card by at
  least `min_lead` (near-identical art like Enamorus U vs IR is a person's call).
- In a settled pack, trusted pulls are confirmed and only the doubtful ones wait
  for a person (`per_card`). A full pack's slots are fixed by reveal order, so a
  doubtful card's identity doesn't change the other cards' reverse holos. With
  `per_card=False`, one doubtful card holds back its whole pack (the first policy).
- A doubtful card whose close rival is a printing that can't be in its slot (a
  full-art Ultra Rare beside an Uncommon trainer in slot 6) is confirmed if it beats
  every card that *could* be there by `slot_lead` (`slot_lead()`).
- If the agent's *unsure* (medium/low) suggestions would complete the pack exactly,
  its cards are confirmed only where the answer doesn't depend on them
  (`settled_reverse`): each clear card whose reverse holo is the same whether those
  suggestions are real or not. The suggestions, and any card whose slot hinges on
  them, wait for a person.
- Opt-in (`corner`, `OCR_TIEBREAK`, off by default): a near-tie the slot can't settle
  (same-rarity twins such as split-art cards) may be settled by the collector number
  read from the card's corner (`pokepipe.ocr.tiebreak`). Unmeasured on real footage.

Every auto decision carries `decided_by="auto"` and a note; a human edit clears the
flag. `review replay` measures this against finished human reviews, and
`review fit` only learns from human decisions, so the reviewer never grades itself.

Modes (`REVIEW_MODE`):
- `always`: no auto-review (the old behaviour).
- `shadow`: decisions go to `auto_review.json` only; you review as normal, blind to
  them, and `review replay --all` scores how often it would have been right.
- `exceptions`: decisions are applied; the run pauses only if something is left. A
  video with no exceptions goes straight on to collection, script and render.
- `off`: never pause. What's left is decided the way the reviewer did on real videos
  (`_settle_rest`), and each such decision is noted UNCHECKED, for checking later.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

from pokepipe.cards.models import Card
from pokepipe.cards.rarity import is_special
from pokepipe.detection.layout import LAYOUTS, PackLayout, apply_layout
from pokepipe.detection.models import Pull, PullsFile
from pokepipe.recover.evidence import synthetic_pull
from pokepipe.review.calibrate import Calibration
from pokepipe.review.models import AutoReviewInfo, ReviewedPull, ReviewState, Status
from pokepipe.review.store import ReviewStore

if TYPE_CHECKING:
    from pokepipe.ocr.tiebreak import OcrTieBreaker

MODES = ("always", "shadow", "exceptions", "off")
SHADOW_FILE = "auto_review.json"


@dataclass(frozen=True)
class AutoPolicy:
    min_confidence: float = 0.6  # on detection's heuristic `confidence` (0-1)
    min_lead: float = 0.02  # peak score over the best different card
    accept_suggestions: bool = True  # high-confidence recovery suggestions
    require_layout: bool = True  # no slot layout → reverse holos unknown → escalate
    # Two agent cards closer than this (seconds) came from one stretch of footage, so
    # their order (and so which slot, which reverse holo) is a guess: escalate.
    suggestion_gap: float = 2.0
    # In a settled pack, ask only about the doubtful cards (False: hold the whole pack).
    per_card: bool = True
    # A doubtful card whose close rivals can't be in its slot (a lookalike printing of
    # another rarity) is confirmed if it beats every card that could be there by this
    # much. Only cards whose plain lead is below it qualify. 0: off.
    slot_lead: float = 0.10
    calibration: Calibration | None = None  # if fitted, replaces min_confidence

    def describe(self) -> dict:
        d = asdict(self)
        d["calibration"] = self.calibration.summary() if self.calibration else None
        return d


@dataclass
class AutoResult:
    state: ReviewState
    exceptions: list[str] = field(default_factory=list)
    confirmed: int = 0
    corner_settled: int = 0  # doubtful cards the corner OCR hook settled (opt-in)

    @property
    def clean(self) -> bool:
        return not self.exceptions


def lead(pull: Pull) -> float | None:
    """How far the matched card beats the best different card (decoys ignored)."""
    others = [a.score for a in pull.alternatives
              if a.card_id != pull.card_id and not a.card_id.startswith("decoy:")]
    return round(pull.peak_score - max(others), 4) if others else None


def trust(pull: Pull, policy: AutoPolicy) -> tuple[bool, str]:
    """Whether a detected pull is clear enough to confirm, and why not if it isn't."""
    if policy.calibration is not None:
        p = policy.calibration.probability(pull)
        if p < policy.calibration.threshold:
            return False, f"{pull.name}: calibrated {p:.2f} < {policy.calibration.threshold:.2f}"
    elif pull.confidence < policy.min_confidence:
        return False, f"{pull.name}: confidence {pull.confidence:.2f} < {policy.min_confidence}"
    gap = lead(pull)
    if gap is not None and gap < policy.min_lead:
        runner = next(a.card_id for a in pull.alternatives if a.card_id != pull.card_id
                      and not a.card_id.startswith("decoy:"))
        return False, f"{pull.name}: only {gap:.3f} ahead of {runner} (near-identical art?)"
    return True, ""


def _layout_reverse(members: list[ReviewedPull], cards: dict[str, Card], pack: int,
                    layout: PackLayout | None) -> dict[int, bool] | None:
    """Re-infer reverse holos for a whole pack (incl. accepted suggestions), by review
    pull id. None if there is no layout or the pack doesn't fit it."""
    if layout is None:
        return None
    ordered = sorted(members, key=lambda p: p.time)
    fakes = [synthetic_pull(cards[p.card_id], pack, p.time) for p in ordered]
    result = apply_layout(fakes, layout)
    if result.mode != "full":
        return None
    return {p.id: f.reverse_guess for p, f in zip(ordered, fakes, strict=True)}


def _placements(ordered: list[ReviewedPull], doubtful: set[int], cards: dict[str, Card],
                layout: PackLayout) -> list[tuple[int, ...]]:
    """Every order-keeping way to put `ordered` into the layout's slots (0-based slot
    per card) where each card's rarity fits; a doubtful card may go in any slot."""
    rarity = [cards[p.card_id].rarity for p in ordered]
    return [combo for combo in combinations(range(len(layout)), len(ordered))
            if all(p.id in doubtful or layout.slots[s].fits(r)
                   for p, r, s in zip(ordered, rarity, combo, strict=True))]


def _slot_options(members: list[ReviewedPull], det: PullsFile, doubtful: set[int],
                  cards: dict[str, Card], layout: PackLayout,
                  hedged: bool) -> dict[int, set[int]]:
    """The slots (0-based) each card could be in. A full pack straight from detection
    uses detection's own slots; one the agent completed uses reveal order; a pack
    waiting on unsure agent cards gets every slot any placement allows."""
    ordered = sorted(members, key=lambda p: p.time)
    if hedged:
        combos = _placements(ordered, doubtful, cards, layout)
        return {p.id: {c[i] for c in combos} for i, p in enumerate(ordered)}
    if len(ordered) != len(layout):
        return {}
    detected = [det.pulls[p.detected_index].slot if p.detected_index is not None else None
                for p in ordered]
    if all(detected):
        return {p.id: {s - 1} for p, s in zip(ordered, detected, strict=True)}
    return {p.id: {i} for i, p in enumerate(ordered)}


def slot_lead(pull: Pull, slots: set[int], cards: dict[str, Card],
              layout: PackLayout) -> float | None:
    """How far a pull beats the best *different* card that could sit in one of `slots`.

    A full-art Ultra Rare can't be in an Uncommon slot, so it is no rival to the
    Uncommon printing there. If none of the listed alternatives could be in the slot,
    the weakest one listed is used: every card that could is scored lower still.
    """
    others = [(a.card_id, a.score) for a in pull.alternatives
              if a.card_id != pull.card_id and not a.card_id.startswith("decoy:")
              and a.card_id in cards]
    if not others or not slots:
        return None
    rivals = [s for cid, s in others
              if any(layout.slots[i].fits(cards[cid].rarity) for i in slots)]
    best = max(rivals) if rivals else min(s for _, s in others)
    return round(pull.peak_score - best, 4)


def settled_reverse(core: list[ReviewedPull], unsure: list[ReviewedPull], doubtful: set[int],
                    cards: dict[str, Card], pack: int,
                    layout: PackLayout | None) -> dict[int, bool] | None:
    """Reverse holos that hold whether or not the agent's unsure cards are real.

    `core` (detected + accepted cards) plus `unsure` fill the pack exactly. If the
    unsure cards are real, that full pack must fit the layout (else None). If they
    aren't, the core cards sit in the slots some other way: every order-keeping
    placement of the core into the slots is tried, with each doubtful card allowed in
    any slot (its rarity may be wrong). A core card is settled when its reverse holo is
    the same in all of them; the full-pack fit is one of those placements, so it
    agrees too. Returns {pull id: reverse} for settled core cards plus the full-pack
    guess for each unsure card (a prefill for the reviewer), or None.
    """
    full = _layout_reverse(core + unsure, cards, pack, layout)
    if full is None or layout is None:
        return None
    ordered = sorted(core, key=lambda p: p.time)
    rarity = [cards[p.card_id].rarity for p in ordered]
    combos = _placements(ordered, doubtful, cards, layout)
    if not combos:
        return None
    out = {s.id: full[s.id] for s in unsure}
    for i, p in enumerate(ordered):
        if p.id in doubtful:
            continue
        rev = {rarity[i] in layout.slots[combo[i]].reverse_if for combo in combos}
        if len(rev) == 1:
            out[p.id] = rev.pop()
    return out


def _corner_settles(members: list[ReviewedPull], doubtful: dict[int, str], det: PullsFile,
                    policy: AutoPolicy, corner: OcrTieBreaker) -> dict[int, str]:
    """Doubtful cards the printed collector number settles (opt-in corner OCR), by
    review pull id → note. Removes them from `doubtful`; may switch a card to the
    same-rarity twin its number names.

    Only lookalike questions qualify: a card that clears the confidence bar and is in
    doubt only for its lead. A weak reveal (a re-show, a binder card) is a question of
    whether the card was pulled at all, which its number can't answer.
    """
    out: dict[int, str] = {}
    no_lead = replace(policy, min_lead=float("-inf"))
    for p in members:
        if p.id not in doubtful or p.detected_index is None:
            continue
        pull = det.pulls[p.detected_index]
        if not trust(pull, no_lead)[0]:
            continue
        try:
            verdict = corner.settle(p.detected_index, pull)
        except Exception:  # noqa: BLE001 — a failed read (decode, OCR) leaves it to a person
            verdict = None
        if verdict is None:
            continue
        p.card_id = verdict.card_id
        out[p.id] = f"{doubtful.pop(p.id)}, but {verdict.note}"
    return out


def auto_review(
    det: PullsFile, state: ReviewState, cards: dict[str, Card], policy: AutoPolicy,
    mode: str = "exceptions", corner: OcrTieBreaker | None = None,
) -> AutoResult:
    """Decide what can be decided on a fresh review. `state` is changed in place.
    `corner` (opt-in) settles same-rarity near-ties from the card's printed number."""
    if mode not in MODES or mode == "always":
        raise ValueError(f"auto-review mode must be one of {MODES[1:]}, not {mode!r}")
    expected = {pk.index: pk.expected_cards for pk in det.packs}
    layouts = {pk.index: pk.layout for pk in det.packs}
    set_layout = LAYOUTS.get(det.pack_layout or "")
    result = AutoResult(state)
    by_pack: dict[int, list[ReviewedPull]] = {}
    for p in state.pulls:
        by_pack.setdefault(p.pack, []).append(p)

    for pack, pulls in sorted(by_pack.items()):
        problems: list[str] = []  # about the pack as a whole: nothing in it is confirmed
        doubtful: dict[int, str] = {}  # review pull id → why that card needs a person
        detected = [p for p in pulls if p.detected_index is not None]
        suggested = [p for p in pulls if p.detected_index is None and p.suggested]
        for p in detected:
            ok, why = trust(det.pulls[p.detected_index], policy)
            if not ok:
                doubtful[p.id] = why
        accepted = [s for s in suggested
                    if policy.accept_suggestions and s.suggested.startswith("high")]
        unsure = [s for s in suggested if s not in accepted]
        unsure_why = {s.id: f"agent suggestion {cards[s.card_id].name} is "
                            f"{s.suggested.split(':')[0]}" for s in unsure}
        times = sorted(s.time for s in accepted)
        if any(b - a < policy.suggestion_gap for a, b in zip(times, times[1:], strict=False)):
            problems.append("the agent found cards shown together, so their order is a guess")
        members = detected + accepted
        want = expected.get(pack)
        # The agent's unsure cards would make the pack exactly complete: settle every
        # card whose reverse holo doesn't depend on whether they're real (below).
        hedged = (policy.per_card and bool(unsure) and want is not None
                  and len(members) + len(unsure) == want)
        if not hedged:
            problems.extend(unsure_why.values())
        if want is None:
            problems.append("not a pack detection grouped (a card shown on its own?)")
        elif len(members) != want and not hedged:
            problems.append(f"{len(members)} cards, expected {want}")

        # Doubtful cards that clearly beat every card that could be in their slot.
        by_slot: dict[int, str] = {}
        if (not problems and doubtful and policy.per_card and policy.slot_lead > 0
                and set_layout is not None):
            options = _slot_options(members, det, set(doubtful), cards, set_layout, hedged)
            for p in members:
                slots = options.get(p.id)
                if p.id not in doubtful or not slots:
                    continue
                dp = det.pulls[p.detected_index]
                if not any(set_layout.slots[i].fits(cards[p.card_id].rarity) for i in slots):
                    continue
                gap, plain = slot_lead(dp, slots, cards, set_layout), lead(dp)
                # Only when the slot is what settles it: a close rival was ruled out.
                # A card far ahead of everything yet still doubtful (few frames, weak
                # peak: a re-show or a binder card?) isn't a lookalike question.
                if gap is not None and plain is not None and plain < policy.slot_lead <= gap:
                    where = "/".join(str(i + 1) for i in sorted(slots))
                    by_slot[p.id] = (f"{doubtful.pop(p.id)}, but it beats every card that "
                                     f"could be in slot {where} by {gap:.2f}")

        reverse: dict[int, bool] | None = None
        open_slots: set[int] = set()  # clear cards whose slot depends on the unsure ones
        if not problems:
            if hedged:
                reverse = settled_reverse(members, unsure, set(doubtful), cards, pack,
                                          set_layout)
                if reverse is None:
                    problems.append("with the agent's cards the pack doesn't fit the "
                                    "slot layout")
                else:
                    open_slots = {p.id for p in members
                                  if p.id not in reverse and p.id not in doubtful}
            elif accepted:  # pack completed by the agent: re-infer slots for all 10
                reverse = _layout_reverse(members, cards, pack, set_layout)
                if reverse is None and policy.require_layout:
                    problems.append("with the agent's cards the pack doesn't fit the "
                                    "slot layout")
            elif layouts.get(pack) is None and policy.require_layout:
                problems.append("no slot layout, so reverse holos are unknown")

        if doubtful and not policy.per_card:
            problems.extend(doubtful.values())
            doubtful = {}
        # The corner's printed number, for lookalikes the slot couldn't rule out. Not in
        # a pack hedged on unsure agent cards: there a doubtful card's slot is open.
        by_corner: dict[int, str] = {}
        if corner is not None and doubtful and not problems and not hedged:
            by_corner = _corner_settles(members, doubtful, det, policy, corner)
            result.corner_settled += len(by_corner)
        if problems:
            problems.extend(why for why in [*doubtful.values(), *by_slot.values()]
                            if why not in problems)
            if hedged:
                problems.extend(unsure_why.values())
            result.exceptions.extend(f"pack {pack}: {why}" for why in problems)
            for p in pulls:
                p.auto_note = "; ".join(problems)
            continue

        name = {p.id: cards[p.card_id].name for p in pulls}
        waiting = {**doubtful, **(unsure_why if hedged else {}),
                   **{i: f"{name[i]}: its slot depends on the agent's unsure card"
                      for i in open_slots}}
        result.exceptions.extend(f"pack {pack}: {why}" for why in waiting.values())
        if not waiting:
            settled = "pack complete, layout fits, every card clear"
        elif hedged:
            settled = ("this card is clear, and its reverse holo is the same whether or "
                       f"not the agent's unsure card is real ({len(waiting)} card(s) in "
                       "the pack wait for you)")
        else:
            settled = (f"pack complete, layout fits, this card clear ({len(waiting)} other "
                       "card(s) in the pack wait for you)")
        for p in members + (unsure if hedged else []):
            if reverse is not None and p.id in reverse:  # pending cards get the guess too
                p.reverse_holo = reverse[p.id]
            if p.id in waiting:
                p.auto_note = f"{waiting[p.id]} (the clear cards around it are confirmed)"
                continue
            p.status = Status.CONFIRMED
            p.decided_by = "auto"
            why = by_slot.get(p.id) or by_corner.get(p.id)
            p.auto_note = f"{why}; {settled}" if why else settled
            result.confirmed += 1

    if mode == "off":
        _settle_rest(state, det, cards, set_layout, expected)
    return result


# Fewer kept cards than this in a group: not an opened pack but a card shown on its own
# (a re-show, a binder card). Same cut-off as narration's pack numbers.
LONE_GROUP = 3
# Special rarities seen in slot 9 (the reverse-or-special slot): 5 of 52 reviewed Delta
# Reign packs had one, all Illustration Rares; 151 also gave a Special Illustration Rare.
SLOT9_SPECIALS = frozenset({"Illustration Rare", "Special Illustration Rare"})
TIE = 0.05  # "neck and neck" for the off-mode rules below


def _decide(p: ReviewedPull, keep: bool, why: str) -> None:
    p.status = Status.CONFIRMED if keep else Status.REJECTED
    p.decided_by = "auto"
    p.auto_note = f"UNCHECKED, {why} ({p.auto_note})"


def _settle_rest(state: ReviewState, det: PullsFile, cards: dict[str, Card],
                 layout: PackLayout | None, expected: dict[int, int]) -> None:
    """`off` mode: no person is coming, so decide what's left the way the reviewer did
    on the five reviewed videos. Every decision here is noted UNCHECKED.

    1. A group of fewer than `LONE_GROUP` cards is no opened pack: rejected.
    2. The agent's unsure cards are kept unless they'd make the pack too long (all 10
       medium ones so far were right).
    3. A doubtful card neck and neck with another printing of the same name, of another
       rarity, that is already in the pack is that card re-shown: rejected.
    4. A special card already kept in an earlier pack, in a pack that doesn't fit the
       layout, is a hit re-shown: rejected.
    5. A doubtful Ultra Rare or Double Rare in slot 9, neck and neck with its base
       printing, is the base printing (slot 9 has only held base rarities and IRs).
    6. The rest keep detection's best guess, and a full pack that fits the layout gets
       its reverse holos re-inferred for every card decided here.
    """
    by_pack: dict[int, list[ReviewedPull]] = {}
    for p in state.pulls:
        by_pack.setdefault(p.pack, []).append(p)
    seen_specials: set[str] = set()
    for pack, pulls in sorted(by_pack.items()):
        pending = [p for p in pulls if p.status == Status.PENDING]
        live = [p for p in pulls if p.status != Status.REJECTED]
        if pending and len(live) < LONE_GROUP:
            for p in pending:
                _decide(p, False, f"{len(live)} card(s) shown on their own, not an opened pack")
            continue
        decided = {p.id for p in pending}

        unsure = [p for p in pending if p.detected_index is None]
        want = expected.get(pack)
        fits = want is None or len(live) <= want
        for s in unsure:
            _decide(s, fits, "agent suggestion kept" if fits
                    else "agent suggestion dropped: the pack would be too long")

        live = [p for p in pulls if p.status != Status.REJECTED]
        for p in (q for q in pending if q.detected_index is not None):
            twin = _reshown_printing(p, det.pulls[p.detected_index], live, cards, det)
            if twin:
                _decide(p, False, f"re-show of {twin} already in this pack")
            else:
                _decide(p, True, "kept detection's best guess")

        live = [p for p in pulls if p.status == Status.CONFIRMED]
        if layout is not None and _layout_reverse(live, cards, pack, layout) is None:
            for p in live:
                if p.id in decided and p.card_id in seen_specials:
                    _decide(p, False, f"{cards[p.card_id].name} was already pulled in an "
                                      "earlier pack, and this one doesn't fit the layout")
            live = [p for p in pulls if p.status == Status.CONFIRMED]

        ordered = sorted(live, key=lambda p: p.time)
        if layout is not None and len(ordered) == len(layout):
            _slot9_prior(ordered[8], det, cards, decided)
            reverse = _layout_reverse(ordered, cards, pack, layout)
            for p in ordered:
                if reverse is not None and p.id in decided:
                    p.reverse_holo = reverse[p.id]
        elif layout is not None and decided and layout.tail <= len(ordered) < len(layout):
            # Short pack: a reverse holo every possible placement agrees on.
            fakes = [synthetic_pull(cards[p.card_id], pack, p.time) for p in ordered]
            if apply_layout(fakes, layout).mode == "partial":
                for p, f in zip(ordered, fakes, strict=True):
                    if p.id in decided and f.reverse_guess:
                        p.reverse_holo = True
        seen_specials |= {p.card_id for p in live if is_special(cards[p.card_id].rarity)}


def _reshown_printing(p: ReviewedPull, pull: Pull, live: list[ReviewedPull],
                      cards: dict[str, Card], det: PullsFile) -> str | None:
    """The other printing this doubtful card is a re-show of, if any (rule 3)."""
    rival = next((a for a in pull.alternatives if a.card_id != pull.card_id
                  and not a.card_id.startswith("decoy:") and a.card_id in cards), None)
    if rival is None or pull.peak_score - rival.score >= TIE:
        return None
    mine, theirs = cards[p.card_id], cards[rival.card_id]
    if mine.name != theirs.name or mine.rarity == theirs.rarity:
        return None
    twins = [q for q in live if q.id != p.id and q.card_id == rival.card_id
             and q.status != Status.REJECTED]
    # Two doubtful printings can each look like the other re-shown: only the weaker goes.
    if not any(q.detected_index is None or q.status == Status.CONFIRMED
               or det.pulls[q.detected_index].confidence > pull.confidence for q in twins):
        return None
    return f"{theirs.name} #{theirs.number}"


def _slot9_prior(p: ReviewedPull, det: PullsFile, cards: dict[str, Card],
                 decided: set[int]) -> None:
    """Rule 5: a doubtful special card in slot 9 that ties with its base printing."""
    card = cards[p.card_id]
    if (p.id not in decided or p.detected_index is None or not is_special(card.rarity)
            or card.rarity in SLOT9_SPECIALS):
        return
    pull = det.pulls[p.detected_index]
    base = next((a for a in pull.alternatives if a.card_id in cards
                 and cards[a.card_id].name == card.name
                 and not is_special(cards[a.card_id].rarity)
                 and pull.peak_score - a.score < TIE), None)
    if base is not None:
        other = cards[base.card_id]
        p.card_id = base.card_id
        p.auto_note += (f"; slot 9 has only held base rarities and Illustration Rares, so "
                        f"{card.rarity} #{card.number} → {other.rarity} #{other.number}")


def info(result: AutoResult, mode: str, policy: AutoPolicy, completed: bool) -> AutoReviewInfo:
    return AutoReviewInfo(mode=mode, policy=policy.describe(), confirmed=result.confirmed,
                          exceptions=result.exceptions, completed_by_auto=completed)


def write_shadow(video_dir: Path, result: AutoResult, policy: AutoPolicy) -> Path:
    path = video_dir / SHADOW_FILE
    result.state.auto = info(result, "shadow", policy, completed=False)
    path.write_text(result.state.model_dump_json(indent=2), encoding="utf-8")
    return path


def run(store: ReviewStore, slug: str, mode: str, policy: AutoPolicy,
        corner: OcrTieBreaker | None = None) -> AutoResult | None:
    """The pipeline step: auto-review a video that has no review yet.

    Never touches a review a person has started (or one already auto-reviewed), so it
    is safe to repeat. Returns None when there was nothing to do.
    """
    if mode == "always":
        return None
    root = store.video_dir(slug)
    if (root / "review.json").exists() or (mode == "shadow" and (root / SHADOW_FILE).exists()):
        return None
    det = store.detection(slug)
    state = store.initial_state(slug)
    result = auto_review(det, state, store.cards(det.set_id), policy, mode, corner)
    if mode == "shadow":
        write_shadow(root, result, policy)
        return result
    done = not any(p.status == Status.PENDING for p in state.pulls)
    state.completed = done
    state.auto = info(result, mode, policy, completed=done)
    store.save(state)
    return result
