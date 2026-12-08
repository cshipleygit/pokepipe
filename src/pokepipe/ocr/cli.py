"""`pokepipe ocr ...` — corner OCR: check the install, read a video, score it, vote sets.

Nothing here runs in the default pipeline. `read` is the slow step (full-resolution
decode + OCR per pull) and saves `corner_reads.json`; `eval` and `sets` work from that
file and are free to re-run with other settings.
"""

from __future__ import annotations

import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from pokepipe.config import get_settings

app = typer.Typer(help="Corner OCR (opt-in): read set code + collector number from cards.")
console = Console()


def _engine(cuda: bool, angle_cls: bool):
    from pokepipe.ocr.engine import INSTALL_HINT, RapidOcrEngine, ocr_available

    if not ocr_available():
        console.print(f"[red]{INSTALL_HINT}[/]")
        raise typer.Exit(1)
    return RapidOcrEngine(use_cuda=cuda, use_angle_cls=angle_cls)


def _ts(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    return f"{int(m)}:{s:04.1f}"


@app.command()
def check(
    cuda: bool = typer.Option(False, help="ask ONNX Runtime for CUDA (needs onnxruntime-gpu)"),
    angle_cls: bool = typer.Option(True, "--angle-cls/--no-angle-cls",
                                   help="run the 180-degree text classifier"),
):
    """Check the OCR engine loads and reads a rendered corner line (no footage needed;
    says nothing about accuracy on real cards)."""
    from pokepipe.ocr.parse import parse_text
    from pokepipe.ocr.service import self_test

    t0 = time.perf_counter()
    engine = _engine(cuda, angle_cls)
    console.print(f"{engine.name} loaded in {time.perf_counter() - t0:.1f}s")
    for i in range(3):  # the first call includes warm-up
        text, seconds = self_test(engine)
        r = parse_text(text)
        console.print(f"  run {i + 1}: read {text!r} in {seconds:.2f}s → code {r.set_code}, "
                      f"number {r.number}, total {r.printed_total}")


@app.command()
def read(
    slug: str,
    frames: int = typer.Option(6, help="sharpest frames OCR'd per pull"),
    fps: float = typer.Option(8.0, help="frames decoded per second around each pull"),
    window: float = typer.Option(0.6, help="seconds either side of the pull's best frame"),
    max_side: int = typer.Option(None, help="decode size (default: native resolution)"),
    region: str = typer.Option(None, help="corner region as left,right,top,bottom "
                                          "fractions of the card (default -0.08,0.62,0.8,1.08)"),
    locate: bool = typer.Option(False, help="find the card in every frame with CLIP (GPU) "
                                            "instead of using the pull's peak box"),
    cuda: bool = typer.Option(False, help="OCR on the GPU (needs onnxruntime-gpu)"),
    angle_cls: bool = typer.Option(True, "--angle-cls/--no-angle-cls",
                                   help="run the 180-degree text classifier"),
    only: str = typer.Option(None, help="comma-separated pulls.json indices (default: all); "
                                        "other pulls' saved reads are kept"),
    force: bool = typer.Option(False, help="overwrite an existing corner_reads.json"),
):
    """OCR the corner of every pull in a video → corner_reads.json."""
    from pokepipe.detection.models import PullsFile
    from pokepipe.ocr.image import CornerRegion
    from pokepipe.ocr.models import FILENAME, load_reads
    from pokepipe.ocr.reader import CornerReader, ReaderSettings
    from pokepipe.ocr.service import read_video, set_info
    from pokepipe.ocr.video import DecodeSettings, MatcherLocator, VideoCornerReader

    s = get_settings()
    root = s.videos_dir / slug
    if (root / FILENAME).exists() and not force and only is None:
        console.print(f"{FILENAME} exists; pass --force to read again")
        raise typer.Exit(1)
    det = PullsFile.model_validate_json((root / "pulls.json").read_text(encoding="utf-8"))
    video = Path(det.video)
    if not video.exists():
        console.print(f"[red]source video not found: {video}[/]")
        raise typer.Exit(1)
    info = set_info(s.sets_dir, det.set_id)
    if info.code is None:
        console.print(f"[yellow]{det.set_id} has no set code cached; reads are checked by "
                      f"printed total only (try `pokepipe cards fetch {det.set_id} "
                      "--refresh`)[/]")
    settings = ReaderSettings(frames=frames, **({"region": CornerRegion.parse(region)}
                                                if region else {}))
    reader = CornerReader(_engine(cuda, angle_cls), settings,
                          known_codes=[info.code] if info.code else ())
    locator = None
    if locate:
        from pokepipe.cards import service as cards
        from pokepipe.cards.embeddings import OpenClipEmbedder
        from pokepipe.detection.matcher import FrameMatcher

        emb = OpenClipEmbedder(s.clip_model, s.clip_pretrained, fit=s.clip_fit)
        locator = MatcherLocator(FrameMatcher(emb, cards.load_index(s.sets_dir, det.set_id,
                                                                    emb.model_tag)))
    vreader = VideoCornerReader(video, reader,
                                DecodeSettings(fps=fps, half_window=window, max_side=max_side),
                                locator)
    indices = [int(x) for x in only.split(",")] if only else None
    names = {c: f"#{n}" for n, c in info.by_number.items()}

    def show(r) -> None:
        v = r.vote
        got = (f"{v.number.value or '?'}/{v.printed_total.value or '?'} "
               f"{v.set_code.value or ''}").strip()
        mark = ("[green]=[/]" if r.card_id == r.detected_card_id else
                "[red]≠[/]" if r.card_id else "[dim]-[/]")
        console.print(f"{r.index:>4} p{r.pack or '?'} {_ts(r.time):>7} "
                      f"{r.detected_card_id:<14} read {got:<16} {r.status:<10} {mark} "
                      f"{names.get(r.card_id, '')} ({v.number.support}/{v.frames} frames, "
                      f"{r.seconds_decode + r.seconds_ocr:.1f}s)")

    t0 = time.perf_counter()
    keep = load_reads(root) if indices is not None else None
    out = read_video(root, s.sets_dir, vreader, indices, on_read=show, keep=keep)
    if keep is not None:  # report this run's reads; the file also keeps the others
        kept = sum(r.index not in set(indices) for r in out.reads)
        console.print(f"[dim]kept {kept} earlier read(s) of other pulls in {FILENAME}[/]")
        out.reads = [r for r in out.reads if r.index in set(indices)]
    total = time.perf_counter() - t0
    by = {k: sum(r.status == k for r in out.reads)
          for k in ("match", "unread", "conflict", "not_in_set")}
    agree = sum(r.card_id == r.detected_card_id for r in out.reads)
    n = max(len(out.reads), 1)
    console.print(f"{len(out.reads)} pulls in {total:.0f}s ({total / n:.1f}s per card: "
                  f"decode {sum(r.seconds_decode for r in out.reads) / n:.1f}s, "
                  f"OCR {sum(r.seconds_ocr for r in out.reads) / n:.1f}s). "
                  f"Read: {by['match']} (agree with detection: {agree}), unread "
                  f"{by['unread']}, conflict {by['conflict']}, not in set {by['not_in_set']} "
                  f"→ {root / FILENAME}")


@app.command("eval")
def eval_(
    slug: str,
    min_support: int = typer.Option(2, help="frames that must agree on the number"),
    min_share: float = typer.Option(0.6, help="weighted share of those frames' votes"),
    rival_gap: float = typer.Option(0.05, help="tie-breaker: rivals within this of the peak"),
    any_rarity: bool = typer.Option(False, help="tie-breaker may switch to another rarity"),
):
    """Score corner_reads.json against the finished review, and replay auto-review with
    the corner tie-breaker → ocr_eval.json. Free: no video, no OCR."""
    from pokepipe.ocr.evaluate import EVAL_FILENAME, evaluate
    from pokepipe.ocr.models import load_reads
    from pokepipe.ocr.tiebreak import TieBreakPolicy
    from pokepipe.ocr.vote import VotePolicy
    from pokepipe.review.store import ReviewStore

    s = get_settings()
    root = s.videos_dir / slug
    reads = load_reads(root)
    if reads is None:
        console.print(f"[red]no corner_reads.json: run `pokepipe ocr read {slug}` first[/]")
        raise typer.Exit(1)
    if not (root / "review.json").exists():
        console.print("[red]no review.json: nothing to score against[/]")
        raise typer.Exit(1)
    vote = VotePolicy(min_support=min_support, min_share=min_share)
    store = ReviewStore(s.videos_dir, s.sets_dir)
    rep = evaluate(store, slug, reads, s.auto_policy(), vote,
                   TieBreakPolicy(rival_gap=rival_gap, vote=vote,
                                  same_rarity_only=not any_rarity))
    (root / EVAL_FILENAME).write_text(rep.model_dump_json(indent=2), encoding="utf-8")

    c = rep.count()
    labelled = len(rep.labelled)
    console.print(f"[bold]{slug}[/] · set {rep.set_id} (code {rep.set_code or 'not cached'}) "
                  f"· {rep.engine} · {len(rep.outcomes)} pulls read")
    table = Table("", "cards", "share")
    for key in ("correct", "misread", "unread"):
        table.add_row(key, str(c[key]), f"{c[key] / max(labelled, 1):.0%}")
    table.add_row("[dim]CLIP (detection) correct[/]", str(rep.clip_correct),
                  f"{rep.clip_correct / max(labelled, 1):.0%}")
    console.print(table)
    console.print(f"labelled by you: {labelled}; rejected (not cards): {c['not_a_card']}; "
                  f"undecided (no human label): {c['undecided']}")
    reasons = ", ".join(f"{k} {v}" for k, v in rep.unread_reasons().items())
    console.print(f"unread because: {reasons or '-'}")
    console.print(f"set code {rep.set_code or '?'} read in {rep.code_reads} of "
                  f"{len(rep.outcomes)} pulls")
    n = max(len(rep.outcomes), 1)
    console.print(f"time: decode {rep.seconds_decode:.0f}s + OCR {rep.seconds_ocr:.0f}s "
                  f"= {(rep.seconds_decode + rep.seconds_ocr) / n:.1f}s per card")
    console.print(f"corner right where CLIP was wrong: {len(rep.ocr_fixes_clip)}; "
                  f"corner wrong where CLIP was right: {len(rep.ocr_breaks_clip)}")
    for o in (x for x in rep.outcomes if x.outcome == "misread"):
        console.print(f"  [red]misread[/] #{o.index} pack {o.pack}: you {o.truth}, "
                      f"read {o.ocr} ({o.why})")
    q = rep.questions
    if q is None:
        console.print(f"[yellow]no auto-review replay: {rep.questions_skipped}[/]")
    else:
        says = q.corner_says()
        console.print(
            f"auto-review questions: {q.asked_without} without OCR → {q.asked_with} with the "
            f"tie-breaker ({q.settled_by_corner} settled); silent errors "
            f"{len(q.silent_errors_without)} → {len(q.silent_errors_with)}")
        console.print(f"  of the {len(q.questions)} detected cards asked without OCR, the "
                      f"corner reads {says['correct']} right, {says['misread']} wrong, "
                      f"{says['unread']} unread ({says['not_a_card']} weren't cards)")
        for e in q.silent_errors_with:
            if e not in q.silent_errors_without:
                console.print(f"  [red]new silent error with OCR[/] {e}")
    console.print(f"→ {root / EVAL_FILENAME}")


@app.command()
def sets(
    slug: str,
    among: str = typer.Option(None, "--sets", help="comma-separated set ids to consider "
                                                   "(default: every cached set)"),
    min_reads: int = typer.Option(3, help="reads a set needs to be reported as likely"),
):
    """Vote for the set(s) a video opens from its corner reads (reports only; detection
    still uses --set)."""
    from pokepipe.ocr.match import detect_sets
    from pokepipe.ocr.models import load_reads
    from pokepipe.ocr.service import cached_sets

    s = get_settings()
    reads = load_reads(s.videos_dir / slug)
    if reads is None:
        console.print(f"[red]no corner_reads.json: run `pokepipe ocr read {slug}` first[/]")
        raise typer.Exit(1)
    infos = cached_sets(s.sets_dir)
    if among:
        wanted = {x.strip() for x in among.split(",")}
        infos = [i for i in infos if i.set_id in wanted]
    det = detect_sets([r.vote for r in reads.reads], infos)
    table = Table("set", "name", "code", "by code", "by number/total", "codes read beside")
    for sc in det.scores:
        table.add_row(sc.set_id, sc.name, sc.code or "?", str(sc.by_code), str(sc.by_total),
                      ", ".join(f"{k}×{v}" for k, v in sc.codes_seen.most_common(3)))
    console.print(table)
    likely = [sc.set_id for sc in det.likely(min_reads)]
    console.print(f"{det.reads} usable reads of {len(reads.reads)} pulls, {det.unmatched} "
                  f"explained by no cached set; codes read: "
                  f"{', '.join(f'{k}×{v}' for k, v in det.codes_read.most_common(5)) or '-'}")
    verdict = "agrees" if likely == [reads.set_id] else "differs"
    console.print(f"likely: {', '.join(likely) or 'undecided'} (detection ran with --set "
                  f"{reads.set_id}: {verdict})")
    packs = sorted({r.pack for r in reads.reads if r.pack is not None})
    per_pack = []
    for pack in packs:
        d = detect_sets([r.vote for r in reads.reads if r.pack == pack], infos)
        top = d.scores[0] if d.scores else None
        per_pack.append(f"{pack}:{top.set_id if top else '?'}({top.reads if top else 0})")
    console.print(f"per pack (set, reads): {' '.join(per_pack)}")
