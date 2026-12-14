"""The real `Ops`: thin adapters over each stage's service.

Every method checks for its outputs first and only does missing work, which is what
makes the runner's steps safe to repeat after a crash, a restart or a retry.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pokepipe.config import PROJECT_ROOT, Settings
from pokepipe.narration.service import Budget, VideoFiles
from pokepipe.watch.models import Job


class PipelineOps:
    def __init__(self, settings: Settings, log: Callable[[str], None] = print) -> None:
        self.s = settings
        self.log = log
        self._embedder = None  # CLIP stays loaded between videos

    # --- helpers --------------------------------------------------------------------------

    def _files(self, job: Job) -> VideoFiles:
        return VideoFiles(self.s.videos_dir / job.slug)

    def _budget(self, job: Job) -> Budget:
        return Budget(usd=self.s.budget_usd_per_video, force=job.force_budget)

    def _ocr_hook(self, job: Job, what: str, build: Callable):
        """An opt-in corner-OCR hook (OCR_TIEBREAK / OCR_RECOVER), or None. A missing
        extra or a failure to start it is logged and the stage runs without it."""
        from pokepipe.ocr.engine import INSTALL_HINT, ocr_available

        if not ocr_available():
            self.log(f"{job.slug}: corner OCR for {what} is on, but {INSTALL_HINT}")
            return None
        try:
            return build()
        except Exception as exc:  # noqa: BLE001 — an opt-in helper must never block a video
            self.log(f"{job.slug}: corner OCR for {what} unavailable "
                     f"({type(exc).__name__}: {exc})")
            return None

    def embedder(self):
        if self._embedder is None:
            from pokepipe.cards.embeddings import OpenClipEmbedder

            self._embedder = OpenClipEmbedder(
                self.s.clip_model, self.s.clip_pretrained, fit=self.s.clip_fit
            )
        return self._embedder

    def _tracker(self, job: Job):
        """Zoom tracking reuses the CLIP model already loaded for detection."""
        from pokepipe.cards import service as cards
        from pokepipe.render.track import CardTracker

        emb = self.embedder()
        return CardTracker(emb, cards.load_index(self.s.sets_dir, job.set_id, emb.model_tag))

    # --- stages ---------------------------------------------------------------------------

    def ensure_set(self, job: Job) -> None:
        from pokepipe.cards import service as cards
        from pokepipe.cards.api import PokemonTCGClient
        from pokepipe.cards.cache import SetCache

        if not SetCache(self.s.sets_dir, job.set_id).exists():
            self.log(f"fetching card data for {job.set_id}")
            client = PokemonTCGClient(self.s.pokemontcg_base_url, api_key=self.s.pokemontcg_api_key)
            result = cards.fetch_set(
                client, self.s.sets_dir, job.set_id, workers=self.s.download_workers
            )
            if result.images.failed:
                raise RuntimeError(f"{len(result.images.failed)} card images failed to download")
        emb = self.embedder()
        index_path = SetCache(self.s.sets_dir, job.set_id).index_path(emb.model_tag)
        stale = index_path.exists() and not cards.index_has_decoys(
            cards.load_index(self.s.sets_dir, job.set_id, emb.model_tag)
        )
        if not index_path.exists() or stale:
            self.log(f"building the {job.set_id} card index")
            client = PokemonTCGClient(self.s.pokemontcg_base_url,
                                      api_key=self.s.pokemontcg_api_key)
            decoys = cards.ensure_decoys(client, self.s.sets_dir, self.s.download_workers)
            cards.build_index(self.s.sets_dir, job.set_id, emb, decoys=decoys)

    def detect(self, job: Job) -> None:
        from pokepipe.cards import service as cards
        from pokepipe.detection import service as detection

        files = self._files(job)
        if not (files.root / "pulls.json").exists():
            emb = self.embedder()
            index = cards.load_index(self.s.sets_dir, job.set_id, emb.model_tag)
            result = detection.detect_pulls(
                Path(job.source), job.set_id, self.s.sets_dir, index, emb, files.root
            )
            self.log(f"{job.slug}: {len(result.pulls)} pulls in {len(result.packs)} packs")
        if self.s.series_edit:
            self.find_moments(job)

    def find_moments(self, job: Job) -> None:
        """The box opening, each pack's tear and Energy, and hits being sleeved
        (moments.json): what the series edit and its script are built from. Runs right
        after detection, while CLIP is loaded, so the review wait isn't spent on it."""
        from pokepipe.cards import service as cards
        from pokepipe.detection.models import PullsFile
        from pokepipe.detection.moments_scan import find_moments

        files = self._files(job)
        path = files.root / "moments.json"
        if path.exists():
            return
        det = PullsFile.model_validate_json((files.root / "pulls.json").read_text(
            encoding="utf-8"))
        emb = self.embedder()
        found = find_moments(Path(det.video), det, emb,
                             cards.load_index(self.s.sets_dir, job.set_id, emb.model_tag))
        path.write_text(found.model_dump_json(indent=2), encoding="utf-8")
        for note in found.notes:
            self.log(f"{job.slug}: {note}")

    def recover(self, job: Job) -> None:
        """Missed-card agent (graph engine only): suggestions for review in
        recovered.json. Skipped if switched off, already run, or the review has started
        (suggestions only seed a new review)."""
        from pokepipe.cards import service as cards
        from pokepipe.detection.models import PullsFile
        from pokepipe.narration.script import anthropic_client
        from pokepipe.recover.agent import AgentSettings
        from pokepipe.recover.scan import VideoScanner
        from pokepipe.recover.service import recover

        root = self._files(job).root
        if (not self.s.recover or (root / "recovered.json").exists()
                or (root / "review.json").exists()):
            return
        det = PullsFile.model_validate_json((root / "pulls.json").read_text(encoding="utf-8"))
        emb = self.embedder()
        scanner = VideoScanner(Path(det.video), emb,
                               cards.load_index(self.s.sets_dir, job.set_id, emb.model_tag))
        corner = None
        if self.s.ocr_recover:
            from pokepipe.ocr.service import recovery_corner

            corner = self._ocr_hook(job, "recovery", lambda: recovery_corner(
                Path(det.video), scanner.matcher, self.s.sets_dir, job.set_id))
        out = recover(
            root, self.s.sets_dir,
            anthropic_client(self.s.anthropic_api_key, self.s.anthropic_workspace_id),
            scanner,
            AgentSettings(model=self.s.recover_model, effort=self.s.recover_effort,
                          max_turns=self.s.recover_max_turns),
            self._budget(job),
            corner=corner,
        )
        self.log(f"{job.slug}: recovery suggested {len(out.suggestions)} missed card(s) "
                 f"(${out.usd:.2f}{'; ' + out.error if out.error else ''})")

    def auto_review(self, job: Job) -> None:
        """Confirm what the evidence settles (REVIEW_MODE); see review/auto.py. Then,
        for a recording handed off from a live session, the streamer's dock fixes
        (live/handoff.py)."""
        self._auto_review(job)
        from pokepipe.live.handoff import apply_live_fixes
        from pokepipe.review.store import ReviewStore

        try:
            notes = apply_live_fixes(ReviewStore(self.s.videos_dir, self.s.sets_dir),
                                     job.slug, self.s.review_mode in ("exceptions", "off"))
        except Exception as exc:  # noqa: BLE001 — never block a video on this
            notes = [f"dock fixes not applied ({type(exc).__name__}: {exc})"]
        for note in notes:
            self.log(f"{job.slug}: {note}")

    def _auto_review(self, job: Job) -> None:
        from pokepipe.review import auto
        from pokepipe.review.store import ReviewStore

        corner = None
        if self.s.ocr_tiebreak and self.s.review_mode != "always":
            from pokepipe.ocr.service import live_tiebreaker

            corner = self._ocr_hook(job, "auto-review", lambda: live_tiebreaker(
                self._files(job).root, self.s.sets_dir))
        try:
            result = auto.run(ReviewStore(self.s.videos_dir, self.s.sets_dir), job.slug,
                              self.s.review_mode, self.s.auto_policy(), corner)
        except Exception as exc:  # noqa: BLE001 — auto-review must never block a video
            self.log(f"{job.slug}: auto-review failed ({type(exc).__name__}: {exc}); "
                     "falling back to a normal review")
            return
        if result is None:
            return
        mode = self.s.review_mode
        verdict = ("nothing to review" if result.clean else
                   f"{len(result.exceptions)} thing(s) for you")
        if mode == "shadow":
            verdict = f"shadow: would have had {verdict} (review as normal)"
        elif mode == "off" and not result.clean:
            verdict = f"{len(result.exceptions)} unchecked decision(s), not pausing"
        self.log(f"{job.slug}: auto-review confirmed {result.confirmed} pulls; {verdict}"
                 + (f" (corner OCR settled {result.corner_settled})" if corner else ""))
        for e in result.exceptions:
            self.log(f"{job.slug}:   {e}")

    def review_done(self, job: Job) -> bool:
        from pokepipe.review.store import ReviewStore

        path = self._files(job).root / "review.json"
        if not path.exists():
            return False
        return ReviewStore(self.s.videos_dir, self.s.sets_dir).load(job.slug).completed

    def apply_collection(self, job: Job) -> None:
        from pokepipe.collection import service as collection
        from pokepipe.review.store import ReviewStore

        report = collection.apply_video(
            collection.CollectionStore(self.s.data_dir / "collection"),
            ReviewStore(self.s.videos_dir, self.s.sets_dir),
            self.s.sets_dir,
            job.slug,
            self.s.watch_collection,
        )
        self.log(
            f"{job.slug}: +{report.new_count} new for the "
            f"{report.set_name} master set ({report.after.master_owned}/"
            f"{report.after.master_total})"
        )
        self.value(job, report)

    def value(self, job: Job, report) -> None:
        """values.json (what the pulls are worth, for P/L) and a nudge for any hit
        without a price, before the posts that would show its price tag are made."""
        from pokepipe.cards.prices import PriceBook
        from pokepipe.collection.values import unpriced_hits, write_values

        book = PriceBook.load(self.s.sets_dir, report.set_id, self.s.prices_dir)
        values = write_values(self._files(job).root, report, book)
        self.log(f"{job.slug}: pulls worth ${values.total_usd:,.2f} "
                 f"({values.priced} priced, {values.unpriced} not)")
        for x in unpriced_hits(values):
            self.log(f"{job.slug}: no price for hit {x.name} ({x.variant}); add it to "
                     f"{self.s.prices_dir / (report.set_id + '.csv')} for its price tag")

    def narrate(self, job: Job) -> None:
        from pokepipe.narration import service as narration
        from pokepipe.narration.script import ScriptSettings, anthropic_client
        from pokepipe.narration.voice import ElevenLabsClient, VoiceCache, VoiceSettings

        files = self._files(job)
        if not files.plan.exists():  # not chosen in review: use the suggested grouping
            narration.plan_posts(files, job.slug, None, self.s.default_post_seconds)
        from pokepipe.review.store import ReviewStore
        from pokepipe.watch.redo import stamp

        stamp(files, files.load_plan(),
              ReviewStore(self.s.videos_dir, self.s.sets_dir).load(job.slug))
        if not self.s.narration:  # edit-only posts: no script, no voice, no API spend
            self.log(f"{job.slug}: narration off — skipping scripts and voice")
            return
        plan = files.load_plan()

        need_script = [
            p.index for p in plan.posts if not (files.post_dir(p.index) / "script.json").exists()
        ]
        if need_script:
            style = (
                self.s.style_guide.read_text(encoding="utf-8")
                if self.s.style_guide.exists()
                else ""
            )
            narration.write_scripts(
                files,
                anthropic_client(self.s.anthropic_api_key, self.s.anthropic_workspace_id),
                style,
                ScriptSettings(model=self.s.script_model, effort=self.s.script_effort),
                self._budget(job),
                need_script,
                critic=narration.critic_settings(self.s, job.set_id),
            )

        need_voice = [
            p.index for p in plan.posts if not (files.post_dir(p.index) / "voice.json").exists()
        ]
        if need_voice:
            if not self.s.elevenlabs_voice_id:
                raise RuntimeError("ELEVENLABS_VOICE_ID is not set")
            narration.voice_posts(
                files,
                ElevenLabsClient(self.s.elevenlabs_api_key or ""),
                VoiceCache(self.s.data_dir / "tts_cache"),
                VoiceSettings(
                    voice_id=self.s.elevenlabs_voice_id,
                    model_id=self.s.elevenlabs_model_id,
                    usd_per_1k_chars=self.s.elevenlabs_usd_per_1k_chars,
                ),
                self._budget(job),
                need_voice,
            )
        self.log(f"{job.slug}: narration ready (${files.load_ledger().total:.2f} so far)")

    def render(self, job: Job) -> None:
        from pokepipe.render.service import render_post

        files = self._files(job)
        intro = PROJECT_ROOT / "config" / "intro.mp4"
        for post in files.load_plan().posts:
            if (files.post_dir(post.index) / "post.mp4").exists():
                continue
            result = render_post(files, post.index, intro=intro if intro.exists() else None,
                                 narration=self.s.narration, track=self.s.render_track,
                                 tracker=self._tracker(job) if self.s.render_track else None)
            self.log(f"{job.slug}: post {post.index} → {result.path} ({result.edit.duration:.0f}s)")
        from pokepipe.narration.caption import write_captions

        try:
            for path in write_captions(files.root, self.s.caption_extra_path):
                self.log(f"{job.slug}: caption → {path}")
        except Exception as exc:  # noqa: BLE001 — a caption must never fail a render
            self.log(f"{job.slug}: captions skipped ({type(exc).__name__}: {exc})")
        if self.s.tiktok_auto_draft:
            from pokepipe.tiktok.client import TikTokClient, TokenStore
            from pokepipe.tiktok.service import send_drafts

            try:
                client = TikTokClient(self.s.tiktok_client_key, self.s.tiktok_client_secret,
                                      TokenStore(self.s.tiktok_token_path))
                send_drafts(files.root, client, log=lambda m: self.log(f"{job.slug}: {m}"))
            except Exception as exc:  # noqa: BLE001 — the posts are rendered either way
                self.log(f"{job.slug}: TikTok drafts not sent ({type(exc).__name__}: {exc}); "
                         f"retry with `pokepipe tiktok draft {job.slug}`")
