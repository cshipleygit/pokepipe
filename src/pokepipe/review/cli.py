"""`pokepipe review ...` — stage 3 commands."""

from __future__ import annotations

import threading
import webbrowser
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from pokepipe.config import get_settings
from pokepipe.detection.models import PullsFile
from pokepipe.review.store import ReviewStore

app = typer.Typer(help="Stage 3: confirm or fix detected pulls in a local web page.")
console = Console()


def _store() -> ReviewStore:
    s = get_settings()
    return ReviewStore(s.data_dir / "videos", s.sets_dir)


@app.command()
def serve(
    port: int = typer.Option(8765, help="Port on 127.0.0.1"),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open the page"),
):
    """Start the review page at http://127.0.0.1:PORT (local machine only)."""
    import uvicorn

    from pokepipe.review.app import create_app

    url = f"http://127.0.0.1:{port}/"
    console.print(f"Review page: [bold]{url}[/]  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    # Bound to loopback on purpose: the API can read the source video and write review
    # state, so it must not be reachable from the network.
    app_ = create_app(_store(), get_settings().default_post_seconds)
    uvicorn.run(app_, host="127.0.0.1", port=port, log_level="warning")


@app.command()
def prefill(slug: str):
    """Apply detection's reverse-holo guesses to pulls you haven't reviewed yet."""
    n = _store().prefill_reverse(slug)
    console.print(f"Updated reverse holo on {n} pending pulls")


@app.command()
def status():
    """Show review progress for every processed video."""
    store = _store()
    table = Table("video", "set", "pulls", "pending", "kept", "status", "auto")
    for slug in store.slugs():
        state = store.load(slug)
        pending = sum(p.status == "pending" for p in state.pulls)
        a = state.auto
        auto_col = "" if a is None else (
            f"{a.mode}: {a.confirmed} confirmed"
            + ("" if not a.exceptions else f", {len(a.exceptions)} exception(s)")
            + (f", {unchecked} unchecked" if (unchecked := sum(
                "UNCHECKED" in p.auto_note for p in state.pulls)) else ""))
        table.add_row(slug, state.set_id, str(len(state.pulls)), str(pending),
                      str(len(state.kept())), "finished" if state.completed else "in review",
                      auto_col)
    console.print(table)


@app.command("auto")
def auto_cmd(
    slug: str,
    mode: str = typer.Option(None, help="shadow | exceptions | off (default: REVIEW_MODE)"),
):
    """Auto-review a video that has no review yet (the watcher does this itself)."""
    from pokepipe.review import auto

    s = get_settings()
    mode = mode or s.review_mode
    corner = None
    if s.ocr_tiebreak:  # opt-in corner OCR tie-breaker (pokepipe.ocr)
        from pokepipe.ocr.engine import INSTALL_HINT, ocr_available
        from pokepipe.ocr.service import live_tiebreaker

        if not ocr_available():
            console.print(f"[red]OCR_TIEBREAK is on, but {INSTALL_HINT}[/]")
            raise typer.Exit(1)
        corner = live_tiebreaker(s.videos_dir / slug, s.sets_dir)
    res = auto.run(_store(), slug, mode, s.auto_policy(), corner)
    if res is None:
        console.print("Nothing done: mode is 'always', or a review already exists")
        return
    console.print(f"[bold]{mode}[/]: confirmed {res.confirmed} pulls, "
                  f"{len(res.exceptions)} exception(s)")
    for e in res.exceptions:
        console.print(f"  • {e}")


@app.command()
def replay(
    slug: str = typer.Argument(None, help="a video with a finished human review"),
    all_: bool = typer.Option(False, "--all", help="every finished human review"),
    min_confidence: float = typer.Option(None, help="try another confidence bar"),
    min_lead: float = typer.Option(None, help="try another near-tie lead"),
    no_calibration: bool = typer.Option(False, help="ignore review_calibration.json"),
    per_pack: bool = typer.Option(False, "--per-pack",
                                  help="hold a whole pack for one doubtful card (old policy)"),
    slot_lead: float = typer.Option(None, help="try another slot lead (0 turns it off)"),
    off: bool = typer.Option(False, "--off",
                             help="score REVIEW_MODE=off: the cards it keeps vs yours"),
    testset: bool = typer.Option(False, "--testset",
                                 help="use the reviews frozen in tests/fixtures"),
):
    """Score the auto-reviewer against finished human reviews: what it would have
    confirmed, what it would have asked you, and every silent error."""
    from dataclasses import replace

    from pokepipe.review.replay import replay as run_replay

    s = get_settings()
    policy = s.auto_policy()
    if min_confidence is not None:
        policy = replace(policy, min_confidence=min_confidence)
    if min_lead is not None:
        policy = replace(policy, min_lead=min_lead)
    if no_calibration:
        policy = replace(policy, calibration=None)
    if per_pack:
        policy = replace(policy, per_card=False)
    if slot_lead is not None:
        policy = replace(policy, slot_lead=slot_lead)
    store = _review_store(testset)
    if not all_ and not slug:
        raise typer.BadParameter("give a video slug or --all")
    slugs = store.slugs() if all_ else [slug]
    if off:
        _replay_off(store, slugs, policy)
        return
    table = Table("video", "auto-confirmed", "asked you", "asked but already right",
                  "clean packs", "silent errors")
    errors: list[str] = []
    skipped = []
    for sl in slugs:
        try:
            r = run_replay(store, sl, policy)
        except ValueError as exc:
            skipped.append(str(exc))
            continue
        table.add_row(sl, str(r.auto_confirmed), str(r.escalated), str(r.escalated_but_right),
                      f"{r.clean_packs}/{r.packs}",
                      f"[red]{len(r.silent_errors)}[/]" if r.silent_errors else "[green]0[/]")
        errors += [f"{sl}: {e}" for e in r.silent_errors]
    console.print(table)
    for e in errors:
        console.print(f"[red]silent error[/] {e}")
    for msg in skipped:
        console.print(f"[dim]skipped {msg}[/]")
    if errors:
        raise typer.Exit(1)


def _replay_off(store, slugs: list[str], policy) -> None:
    from pokepipe.review.replay import replay_off

    table = Table("video", "your cards", "same", "kept wrongly", "missed")
    details: list[str] = []
    total = [0, 0, 0, 0]
    for sl in slugs:
        try:
            r = replay_off(store, sl, policy)
        except ValueError as exc:
            console.print(f"[dim]skipped {exc}[/]")
            continue
        table.add_row(sl, str(r.cards), str(r.matched), str(len(r.extra)), str(len(r.missing)))
        for i, n in enumerate((r.cards, r.matched, len(r.extra), len(r.missing))):
            total[i] += n
        details += [f"{sl}: + {e}" for e in r.extra] + [f"{sl}: - {m}" for m in r.missing]
    table.add_row("[b]total[/]", *(f"[b]{n}[/]" for n in total))
    console.print(table)
    for d in details:
        console.print(f"  {d}")


def _review_store(testset: bool) -> ReviewStore:
    """The live store under data/, or the reviews frozen in tests/fixtures (so anyone
    with a clone can re-run the evaluation numbers quoted in the docs)."""
    if not testset:
        return _store()
    from pokepipe.config import PROJECT_ROOT
    from pokepipe.review.testset import fixture_store

    return fixture_store(PROJECT_ROOT / "tests" / "fixtures")


@app.command()
def fit(
    save: bool = typer.Option(False, "--save", help="write review_calibration.json"),
    heldout: bool = typer.Option(False, "--heldout",
                                 help="leave-one-video-out: fit on the others, score each"),
    testset: bool = typer.Option(False, "--testset",
                                 help="use the reviews frozen in tests/fixtures"),
    min_wrong: int = typer.Option(None, help="wrong pulls a fit needs (default 3)"),
    force: bool = typer.Option(False, "--force",
                               help="save even if the held-out check finds silent errors"),
):
    """Learn detection confidence from finished human reviews; show the trade-off."""
    from pokepipe.review import calibrate
    from pokepipe.review.heldout import labelled_by_video

    if save and testset:
        raise typer.BadParameter("--save writes data/review_calibration.json; fit on your "
                                 "own reviews, not --testset")
    s = get_settings()
    store = _review_store(testset)
    by_slug = labelled_by_video(store)
    min_wrong = calibrate.MIN_WRONG if min_wrong is None else min_wrong
    if heldout:
        _fit_heldout(store, len(by_slug), min_wrong)
        return
    data = [e for ex in by_slug.values() for e in ex]
    wrong = [e for e in data if not e.right]
    console.print(f"{len(data)} labelled pulls from finished reviews, {len(wrong)} wrong")
    for e in sorted(wrong, key=lambda e: -e.confidence):
        console.print(f"  [red]wrong[/] {e.slug}: {e.card} (confidence {e.confidence:.2f}) "
                      f"— {e.why}")
    table = Table("confidence ≥", "wrong pulls let through", "right pulls sent to you")
    for cut, through, asked in calibrate.threshold_table(
            data, [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]):
        table.add_row(f"{cut:.2f}", str(through), str(asked))
    console.print(table)
    try:
        cal = calibrate.fit(data, min_wrong=min_wrong)
    except ValueError as exc:
        console.print(f"[yellow]No calibrated model:[/] {exc}")
        return
    asked = sum(e.right and cal.probability(e.pull) < cal.threshold for e in data)
    console.print(f"Calibrated: threshold {cal.threshold:.3f} lets 0 known wrong pulls "
                  f"through and sends {asked} right ones to you (in-sample: see --heldout)")
    if save:
        from pokepipe.review.heldout import LOGISTIC

        result = _fit_heldout(store, len(by_slug), min_wrong, quiet=True)
        if not result.safe(LOGISTIC) and not force:
            console.print("[red]Not saved:[/] fitted without one video at a time, the "
                          "calibration let a wrong pull through on the video it didn't "
                          "see. Run with --heldout for details, --force to save anyway.")
            raise typer.Exit(1)
        untested = sorted({r.slug for r in result.for_candidate(LOGISTIC) if r.fallback})
        if untested:
            console.print(f"[yellow]Held-out check could not fit without "
                          f"{', '.join(untested)}[/] (too few wrong pulls elsewhere), so the "
                          "fit is untested on that footage.")
        cal.save(s.calibration_path)
        console.print(f"Saved → {s.calibration_path} (used by auto-review from now on)")


def _fit_heldout(store: ReviewStore, videos: int, min_wrong: int, quiet: bool = False):
    """`review fit --heldout`: each video scored by settings fitted without it."""
    from pokepipe.review.heldout import CANDIDATES, LOGISTIC, evaluate

    result = evaluate(store, get_settings().auto_policy(), min_wrong)
    if quiet:
        return result
    slugs = list(dict.fromkeys(r.slug for r in result.rows))
    console.print(f"Leave one video out: each of {videos} videos scored with settings "
                  f"fitted on the other {videos - 1} (a fit needs {min_wrong}+ wrong "
                  "pulls; with fewer the hand-weighted cut-off is used).\n"
                  "[b]gate[/]: the trust rule alone on every labelled pull: wrong pulls "
                  "let through, right pulls sent to you.\n"
                  "[b]replay[/]: the whole auto-reviewer, as `review replay` scores it.")
    table = Table("held out", "setting", "fitted", "gate wrong", "gate right→you",
                  "confirmed", "asked", "silent")
    for i, slug in enumerate(slugs):
        for r in (r for r in result.rows if r.slug == slug):
            silent = r.silent_errors or 0
            table.add_row(slug if r.candidate == CANDIDATES[0] else "", r.candidate,
                          f"[dim]{r.note}[/]" if r.fallback else r.note,
                          ", ".join(r.gate.wrong_through) or "0", str(r.gate.right_asked),
                          str(r.replay.auto_confirmed), str(r.replay.escalated),
                          f"[red]{silent}[/]" if silent else "[green]0[/]")
        if i < len(slugs) - 1:
            table.add_section()
    console.print(table)
    totals = Table("all held out", "gate wrong", "gate right→you", "confirmed", "asked",
                   "silent")
    for name in CANDIDATES:
        t = result.totals(name)
        totals.add_row(name, *(str(t[k]) for k in ("wrong_through", "right_asked",
                                                   "auto_confirmed", "asked",
                                                   "silent_errors")))
    console.print(totals)
    for r in result.rows:
        for e in r.replay.silent_errors if r.replay else []:
            console.print(f"[red]silent error[/] {r.slug} / {r.candidate}: {e}")
    falls = sorted({r.slug for r in result.rows if r.candidate == LOGISTIC and r.fallback})
    if falls:
        console.print(f"[yellow]Logistic refit not tested on {', '.join(falls)}:[/] the "
                      "other videos hold too few wrong pulls, so it would run uncalibrated.")
    verdict = "safe" if result.safe(LOGISTIC) else "[red]NOT safe[/]"
    console.print(f"Logistic refit held out: {verdict}.")
    return result


@app.command()
def recall(
    slug: str = typer.Argument(None, help="a video with a finished human review"),
    all_: bool = typer.Option(False, "--all", help="every finished human review"),
    testset: bool = typer.Option(False, "--testset",
                                 help="use the reviews frozen in tests/fixtures"),
    pulls: Path = typer.Option(None, help="score this pulls.json instead (e.g. a re-run "
                               "into another folder); one video only"),
    misses: bool = typer.Option(True, "--misses/--no-misses", help="list every miss"),
    what_if: bool = typer.Option(False, "--what-if",
                                 help="rules testable on pulls.json alone: raised "
                                 "thresholds, repeats in short packs as second copies"),
    frames_dir: Path = typer.Option(None, help="DIR/<slug>/frames.json from `detect run "
                                    "--dump-frames`: sweep thresholds, held out per video"),
    extra_slack: int = typer.Option(0, help="with --frames-dir: extra detections a "
                                    "setting may add over the defaults on the other videos"),
):
    """Detector recall against finished reviews: what was missed and what the recorded
    data says about why. With --frames-dir, which thresholds would have found more."""
    from rich.markup import escape

    from pokepipe.recover.models import load_recovered
    from pokepipe.review import recall as rc

    store = _review_store(testset)
    if not all_ and not slug:
        raise typer.BadParameter("give a video slug or --all")
    if pulls is not None and all_:
        raise typer.BadParameter("--pulls scores one video")
    if not all_ and not store.load(slug).completed:
        console.print(f"[red]{slug}: the review isn't finished, so there's no ground truth[/]")
        raise typer.Exit(1)
    slugs = [sl for sl in (store.slugs() if all_ else [slug]) if store.load(sl).completed]
    table = Table("video", "cards", "detected", "recall", "detections", "right printing",
                  "extra", "precision")
    tags: dict[str, int] = {}
    listed: list[str] = []
    total = [0, 0, 0, 0, 0]
    truths = {}
    for sl in slugs:
        det = store.detection(sl)
        truth = rc.truth_cards(det, store.load(sl))
        truths[sl] = (det, truth)
        found = det.pulls if pulls is None else PullsFile.model_validate_json(
            pulls.read_text(encoding="utf-8")).pulls
        sc = rc.score(truth, found)
        n_found = len(sc.found) + len(sc.found_other)
        for i, v in enumerate((sc.truth, n_found, sc.detections, len(sc.found),
                               len(sc.extra))):
            total[i] += v
        table.add_row(sl, str(sc.truth), str(n_found), f"{sc.recall:.1%}", str(sc.detections),
                      str(len(sc.found)), str(len(sc.extra)), f"{sc.precision:.1%}")
        cards = store.cards(det.set_id)
        rec = load_recovered(store.video_dir(sl))
        for m in sorted(sc.missed, key=lambda t: t.time):
            d = rc.diagnose(m, det, cards, rec)
            for t in d.tags:
                key = t.split(" (")[0]
                tags[key] = tags.get(key, 0) + 1
            agent = escape(d.agent[:160] + ("…" if len(d.agent) > 160 else "")) or "-"
            listed.append(f"{sl} pack {m.pack} @{m.time:.0f}s [b]{escape(d.name)}[/]: "
                          f"{escape('; '.join(d.tags))}\n      agent: {agent}")
    if len(slugs) > 1:
        t_, f_, n_, r_, e_ = total
        table.add_row("[b]total[/]", str(t_), str(f_), f"{f_ / t_:.1%}" if t_ else "-",
                      str(n_), str(r_), str(e_), f"{r_ / n_:.1%}" if n_ else "-")
    console.print(table)
    if misses:
        for line in listed:
            console.print(f"  - {line}")
    if tags:
        console.print("Misses by what the recorded data shows (a miss can have several): "
                      + ", ".join(f"{k} {v}" for k, v in sorted(tags.items(),
                                                                key=lambda kv: -kv[1])))
    if what_if:
        _recall_what_if(truths)
    if frames_dir is not None:
        _recall_frames(store, truths, frames_dir, extra_slack)


def _recall_what_if(truths: dict) -> None:
    from pokepipe.review import recall as rc

    table = Table("what if", "detected", "extra")
    rows = [("as recorded", lambda det: det.pulls)]
    rows += [(f"min_peak ≥ {mp:.2f}", lambda det, mp=mp: rc.raise_only(det.pulls, min_peak=mp))
             for mp in (0.73, 0.74, 0.75)]
    rows += [(f"min_frames ≥ {mf}", lambda det, mf=mf: rc.raise_only(det.pulls, min_frames=mf))
             for mf in (4, 5)]
    rows.append(("repeats in short packs kept as copies", rc.split_repeats))
    for label, pulls_of in rows:
        found = extra = 0
        for det, truth in truths.values():
            sc = rc.score(truth, pulls_of(det))
            found += len(sc.found) + len(sc.found_other)
            extra += len(sc.extra)
        table.add_row(label, str(found), str(extra))
    console.print(table)
    console.print("[dim]Thresholds can only be raised here: a card below today's left no "
                  "trace in pulls.json. Lowering them needs --frames-dir.[/]")


def _recall_frames(store, truths: dict, frames_dir: Path, extra_slack: int) -> None:
    from pokepipe.review import recall as rc

    settings = rc.grid()
    swept = {}
    for sl, (det, truth) in truths.items():
        path = frames_dir / sl / "frames.json"
        if not path.exists():
            console.print(f"[dim]no {path}, skipped[/]")
            continue
        console.print(f"sweeping {len(settings)} settings on {sl} …")
        swept[sl] = rc.sweep(rc.load_frames(path), truth, store.cards(det.set_id),
                             det.duration, settings)
    if not swept:
        return
    table = Table("held out", "chosen on the others", "detected: default → chosen",
                  "right printing", "extra: default → chosen")
    for c in rc.choose_held_out(swept, extra_slack):
        table.add_row(c.slug, c.setting.describe(),
                      f"{c.default.found} → {c.chosen.found} of {c.chosen.truth}",
                      f"{c.default.exact} → {c.chosen.exact}",
                      f"{c.default.extra} → {c.chosen.extra}")
    console.print(table)
    console.print("[dim]A setting is picked on the other videos only (most cards found, no "
                  "more extra detections than the defaults there) and scored on the one "
                  "held out. Before adopting one, re-run detection with it and replay "
                  "auto-review: extra detections are what it must not confirm.[/]")


@app.command("export-testset")
def export_testset(
    slug: str = typer.Argument(None, help="a video with a finished human review"),
    all_: bool = typer.Option(False, "--all", help="every finished human review"),
    dest: str = typer.Option("tests/fixtures", help="where the test set lives"),
):
    """Freeze finished human reviews (JSON only, no footage) into the repo's test set,
    so every test run replays the auto-reviewer against your real decisions."""
    from pathlib import Path

    from pokepipe.config import PROJECT_ROOT
    from pokepipe.review.auto import AutoPolicy
    from pokepipe.review.testset import export, record_heldout

    if not all_ and not slug:
        raise typer.BadParameter("give a video slug or --all")
    store = _store()
    root = Path(dest) if Path(dest).is_absolute() else PROJECT_ROOT / dest
    for sl in store.slugs() if all_ else [slug]:
        try:
            n = export(store, sl, root, AutoPolicy())
        except ValueError as exc:
            console.print(f"[dim]skipped {exc}[/]")
            continue
        console.print(f"{sl} → {root / 'reviews' / sl} (baseline: {n} silent errors)")
    held = record_heldout(root, AutoPolicy())
    worst = max((n for per in held.values() for n in per.values()), default=0)
    console.print(f"Held-out confidence check re-run on the whole test set "
                  f"(worst fold: {worst} silent errors)")
