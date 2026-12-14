# CLAUDE.md — Pokémon Pack-Opening → TikTok Pipeline

A local Python pipeline that turns raw Pokémon card-opening videos into edited
vertical TikTok shorts. It is also a **portfolio project for AI Engineer roles**:
code must be modular, typed, tested and documented. Optimise for readability by a
reviewer as much as for function.

## Constraints

- **Machine:** Windows 11, NVIDIA RTX 3060 (12 GB VRAM), driver supports CUDA 13.x.
- **Runtime:** Python 3.12 in `.venv/`, PyTorch CUDA wheels (cu128 index), ffmpeg 9 on PATH.
- **Budget:** under ~$1 of API spend per video (LLM narration + ElevenLabs TTS).
  Vision/matching runs locally on the GPU — never send video frames to a paid API.
- **Local-first:** all caches, collection state and outputs live under `data/` (gitignored).

## Stages (each its own subpackage in `src/pokepipe/`)

| # | Package | Status | Purpose |
|---|---------|--------|---------|
| 1 | `cards/` | **built** | Fetch any set's checklist + images from pokemontcg.io, cache locally, build CLIP image embeddings, GPU nearest-neighbour index. |
| 2 | `detection/` | **built** | Sample frames, detect card-reveal moments, crop the card, match against the stage-1 index → pulls with confidence + timestamps. |
| 2b | `recover/` | **built** | Claude agent (LangGraph tool loop) that looks for cards detection missed in short packs, using local GPU rescans and the pack layout → suggestions in review. |
| 3 | `review/` | **built** | Auto-reviewer (`auto.py`, `REVIEW_MODE`) + small local web page to confirm/fix what it couldn't settle. The only human-in-the-loop pause, now only for exceptions. |
| 4 | `collection/` | **built** | Local master-set progress per set, updated from confirmed pulls of each video. |
| 5 | `narration/` | **built** | LLM script from the user's style guidelines + ElevenLabs TTS voiceover. |
| 6 | `render/` | **built** | ffmpeg: one vertical post per pack group, narration-driven speed ramps, zoom on hits, optional reusable intro, word captions, master-set progress overlay. |
| 7 | `watch/` | **built** | Watch folder: drop a video in → run stages 2→6, pausing only at review. |
| 7 | `graph/` | **built** | The same pipeline as a LangGraph state graph: SQLite checkpoints, review as `interrupt()` (`--engine graph`). |
| 8 | `control/` | **first cut** | Control room: phone-friendly page to upload videos (resumable chunks → inbox) and follow every job. TikTok analytics come later. |
| 9 | `live/` | **first cut** | Livestreams: detection on the live feed, OBS overlays (pull alert, pack tracker, progress, milestones, chase board, recap, chat answers, rare-slot game, polls, AI co-host voice) for any platform, a dock with one-tap fixes, TikTok + Twitch chat, OBS recording/clips and a handoff to the normal pipeline. Not yet run on the GPU or a real stream. |

Work proceeds **one stage at a time**; stop and show the user after each stage
before starting the next.

## Data flow

```
video.mp4 ─► detection ──pulls.json──► review (human) ──review.json──► collection
                ▲                                                       │
     cards index (stage 1)                                    collection.json
                                                                        ▼
                         narration: posts.json → posts/<n>/script.json, voice.mp3/.json
                                                                        │
                                                                        ▼
                                              render ─► posts/<n>/post.mp4 (1080×1920)
```

All per-video files live in `data/videos/<slug>/`.

Stages communicate through **JSON files on disk** validated by Pydantic models,
so any stage can be re-run in isolation and inspected by hand.

## Repo layout

```
src/pokepipe/
  config.py          # Settings (env vars / .env), data paths
  cli.py             # Typer root CLI: `pokepipe <stage> <command>`
  cards/             # Stage 1
    models.py        #   Card / CardSet Pydantic models
    api.py           #   pokemontcg.io v2 client (pagination, retries, optional API key)
    cache.py         #   On-disk set cache (JSON + images)
    images.py        #   Concurrent image downloader (idempotent)
    embeddings.py    #   Embedder protocol + OpenCLIP implementation
    index.py         #   CardIndex: save/load .npz, GPU cosine top-k search
    service.py       #   High-level ops used by CLI and later stages
    cli.py           #   `pokepipe cards ...`
  detection/ review/ collection/ narration/ render/ watch/   # later stages
  mcp_server/        # read-only MCP server: collection + pipeline status for chat clients
tests/               # pytest; network mocked with `responses`; GPU tests marked `gpu`
data/                # gitignored runtime data
```

### Stage 1 on-disk cache

```
data/sets/<set_id>/
  set.json                      # CardSet metadata
  cards.json                    # list[Card], sorted by collector number
  images/<card_id>.png          # large (hi-res) card scans
  index/<model_tag>.npz         # embeddings (float16, L2-normalised) + card_ids
  index/<model_tag>.json        # index manifest (model, dims, created_at, n_vectors)
```

The index supports **multiple vectors per card** (`card_ids` may repeat) so stage 2
can add augmented views (crops, glare, perspective) without changing the format;
search aggregates by max score per card.

### Stage 2 design and calibration

- `frames.py` decodes via an ffmpeg rawvideo pipe at 4 fps, longest side 960 px.
- **Whole-card embeddings (`clip_fit="full"`, the default).** Reference scans are
  squashed to CLIP's square input rather than OpenCLIP's stock centre-crop, and
  `matcher.py` crops frames with card-aspect boxes squashed the same way. The stock
  centre-crop dropped the name bar and attack text, which caused look-alike misses
  (Squirtle vs Pikachu) and weak scores on trainers. Synthetic benchmark: top-1 87.9% →
  92.8%, top-5 93.7% → 99.5%. Indexes are tagged `__full` so both modes can coexist.
- `matcher.py` scores a grid of card-aspect crops per frame in one batched
  `torchvision.ops.roi_align` call, so frames stay on the GPU.
- `segment.py` turns per-frame votes into reveals (pure functions, unit-tested).
  Defaults were calibrated on a third-party 10.6 min 1080p60 opening of 12 packs of 151
  (`--dump-frames` writes the per-frame data used). Genuine reveals peak at 0.80–0.89
  cosine. Sealed product, hands, card backs and code cards stay below about 0.71.
  Hence: frame vote ≥ 0.68 with ≥ 0.03 lead over the runner-up, segment peak ≥ 0.72,
  ≥ 3 frames, 1 s gap bridging.
- **Basic-Energy decoys.** Every pack has an ordinary basic Energy that isn't a pull,
  but real pulls can be Energy too (151's gold #207 Hyper Rare, Delta Reign's special
  Energy Ultra Rares). So every index also embeds the `sve` basic Energies as
  `decoy:`-prefixed vectors (`cards/service.py`). A reveal whose best match is a decoy
  is dropped, and decoys never appear as review suggestions. On the 151 video this
  gave the identical 120 pulls as before, with each pack's Energy now matching a decoy
  instead of #207. Mega Evolution-era basic Energy art is unverified until the first
  real footage: watch for 11-card packs in review.
- **Rarities** live in one place (`cards/rarity.py`). Any unknown rarity containing
  "Rare" that isn't a base rarity counts as special, because every era invents new
  chase rarities (Mega Evolution added "Mega Hyper Rare").
- `packs.py` groups pulls into packs on gaps > 8 s, the unit we split posts by. Each
  pack gets a clip window: up to 15 s lead-in for the tear, 2 s tail, never overlapping.
  A pack whose count ≠ `cards_per_pack` (default 10) is flagged for review.
- **Ground-truth result (12 packs = 120 cards): 120/120 found, 12 packs × 10, in 89 s on
  the RTX 3060.** The first version (centre-crop) found 114. All 114 were correct, and
  the 6 misses were 2 trainers, Snorlax, Squirtle ×2 and Caterpie.
- Output: `data/videos/<slug>/pulls.json` (`detection/models.py:PullsFile`: packs +
  pulls) plus `thumbs/pNN_NNN_<card_id>.jpg` full-res crops for the review UI.

Known limitations, to handle in later stages:
- One video is not a benchmark. Validate on the user's own footage (different
  lighting, framing and camera) before trusting the thresholds, and keep a labelled
  pack list per test video so recall stays measurable.
- Detection confidence is lowest on full-art hits (Charizard ex SIR: 0.62) because foil
  texture differs from the scan. Review should show hits first.
- **Reverse holos** match the same card id as the regular print, so detection cannot
  tell them apart. That matters for master-set tracking (stage 4); the review UI should
  let the user mark a pull as reverse holo.
- The same card shown twice (e.g. re-shown at the end) appears as two pulls. Review
  decides whether it is a duplicate copy.
- `confidence` is a hand-weighted heuristic. Fit it on confirmed labels from review.
- Calibration footage may be third-party: use it for development only, and never
  commit or publish renders made from footage the user doesn't own.

### Phone footage (first real creator video: Delta Reign ETB, 9 packs = 90 cards)

Vertical iPhone, 4K60 HEVC 10-bit HDR (HLG), 16.4 min, 6.6 GB. Three fixes:
- **Rotation:** phones store vertical video as landscape frames plus a display-matrix
  flag. `probe` reports the displayed size and sampling rotates explicitly; before, the
  picture was squashed into 16:9.
- **Decode speed:** NVDEC decode, fps first, `scale_cuda` to 8-bit, rotate last: 0.9x →
  6.6x real time (whole video about 4 min including CLIP). Falls back to the CPU.
- **Vertical crop grid:** card height ≈ 0.6–0.7 of the frame width, so box sizes are
  relative to the short side, with portrait-specific sizes and positions.

**Repeat showings** (`detection/reshows.py`). The creator deliberately re-shows cards:
hits held up again, a preview before a pack, an end recap.
- A repeat is merged into the card's pull as `Pull.showings`, so it counts once in
  review and the collection.
- Render uses up to `max_showings` (2) as showcase shots: hits play at 1× with a zoom,
  others sped up. A showing inside the pack plays in place; one from elsewhere is
  spliced in after its pack.
- Script facts carry `shown_again`. Pack grouping treats showings as activity, so
  merging doesn't split a pack.
- `pokepipe detect regroup <slug>` re-applies this without re-scanning.
- Result: 104 detections in 14 groups → 88 pulls in 10 packs (9 real + a card shown
  before the first pack), with 16 showings kept. Packs 2–8 are all 10/10.

**Recall against ground truth (90):** 86 found. The 4 misses, all explained:
- Enamorus Uncommon vs Enamorus IR: near-identical art, lead 0.007 < 0.03.
- Nidoran♀: borderline, clear on a rescan of that window.
- A second Tornadus: a reverse-holo copy in slot 8, wrongly merged as a repeat. A
  reverse slot can hold a copy of a card already in the pack.

Delta Reign also has split-art twins (Legendary Trench #98/#99) that look like one card
read twice.

All three causes are now handled by the recovery agent (`recover/`, see "LangGraph
engine, recovery agent, script critic" below), which found all 3 cards the reviewer
had to add by hand.

### Pack layouts → automatic reverse holos (`detection/layout.py`)

Unshuffled packs reveal cards in print order. Verified on all 12 packs of the test
video: slots 1–4 Common, 5–7 Uncommon, 8–9 reverse-holo slots (C/U/R; slot 9 also gave
an IR and an SIR), 10 the rare slot (R, or a UR). Basic Energy and the code card come
outside these 10 and are not pulls. CLIP can't see reverse holo (same card id, same
art), so a C/U/R in slot 8 or 9 is marked `reverse_guess`. Result: 22 reverse holos
inferred, which moved the test master set from 93 to 100/360.

- Conservative by design: only a pack whose rarities fit the layout gets guesses. A
  short pack aligns from the end (the rare is last, the reverse slots just before it).
  A shuffled or over-long pack gets no guesses and a `layout_note` shown in review.
- The layout (`MODERN`) is chosen by series (`layout_for`): Scarlet & Violet (verified
  on 151) and Mega Evolution (verified on the readable packs of a Delta Reign ETB).
  Slot 9 and the rare slot accept any special rarity via `cards/rarity.py`. Other eras
  get no inference until verified.
- Short packs: every order-preserving placement of the detected cards into the 10
  slots is tried, and a slot or reverse guess is kept only if *all* fitting placements
  agree. Ambiguity goes to review instead of a wrong guess.
- Review starts with the guess filled in ("reverse holo · auto"); the reviewer can flip
  it. `pokepipe detect layout <slug>` re-runs inference without re-scanning, and
  `pokepipe review prefill <slug>` applies guesses to a review already in progress
  (pending pulls only).
- A community guide says packs have 5 commons. On this footage it's 4; its 5th
  "common" is the basic Energy, which here comes after the rare. The same guide says
  IRs only appear in god packs, but Tangela IR appeared in slot 9 of a normal pack.

### Set code + collector number (OCR) — measured, not adopted yet

The bottom-left of every card shows regulation mark, set code + language (`MEW EN`),
`number/printed total` (`001/165`) and a rarity symbol. Experiment on the test video
(rapidocr, CPU, about 6 frames per reveal, majority vote; script not in repo):

| | CLIP (current) | corner OCR |
|---|---|---|
| correct card | 120/120 | 97/120 (8 misreads, 15 unread) |
| time | 89 s (GPU) | 456 s (CPU) |
| set code "MEW" read | n/a | 41/120 reveals |

At 1080p the text is about 20 px tall and often motion-blurred or under the opener's
thumb, so OCR is slower and less accurate than CLIP as the primary identifier. Planned
uses instead:
1. **Automatic set detection.** Vote on set code + printed total across a video's reads
   (41 good reads here). That removes `--set` and supports videos mixing sets.
2. **Tie-breaker** when CLIP's top two are close or the art is shared, e.g. the same
   art reprinted in another set or a promo. Only OCR the sharpest few frames of those
   reveals, on GPU, to keep the cost down.

**Built 2026-12-08 as an opt-in building block (`src/pokepipe/ocr/`), not yet measured
on real footage.** Everything is off by default; the auto-review baselines are unchanged.
Install with `pip install -e .[ocr]` (`rapidocr_onnxruntime`, models inside the wheel).
- **Read path** (`reader.py`, `video.py`): decode a short window (±0.6 s at 8 fps) around
  the pull's best frame at *native* resolution (detection's 960 px leaves the text
  ~10 px tall), crop a generous bottom-left region of detection's card box (`image.py`,
  `CornerRegion`, default x −0.08…0.62, y 0.80…1.08 of the card: a guess to tune), keep
  only the crops, rank them by variance of the Laplacian, OCR the sharpest 6.
  `--locate` boxes each frame with detection's CLIP matcher instead of the peak box.
- **Parse** (`parse.py`, pure): forgiving about OCR shape (O/Q/D→0, I/l→1, S→5, B→8, Z→2
  in numbers; 0→O, 1→I, 5→S, 8→B in codes; `|`, `\`, `l`/`I` between digits, full-width
  `／` as the slash; spaces lost: `GMEWEN025/165`, `EN025/165`; a stray letter in an
  expected code `MEWE`→`MEW`), strict about content (a number needs a real digit; a code
  needs capitals and a language beside it unless it's an expected code). Formats:
  `001/165`, `207/165`, `TG12/TG30`, `GG01/GG70`, `SV001/SV122`, `SWSH123`, code +
  digits with no total. The space and stray-letter rules came from RapidOCR's output on
  rendered corners in tests, not from real cards.
- **Vote** (`vote.py`): number, total, code and language voted separately, weighted by
  the engine's score; a field counts only with ≥ 2 frames and ≥ 0.6 of the weight
  (`VotePolicy`, guesses; `ocr eval --min-support/--min-share` re-tunes from saved votes).
- **Map** (`match.py`): within a set the number names one card; a read set code or
  printed total that disagrees with the set is a `conflict` (reprint, promo or misread),
  never forced onto the same number here. Set codes come from `CardSet.ptcgo_code`
  (pokemontcg.io's `ptcgoCode`, new field): caches written before it have none until
  `cards fetch <set> --refresh` (or add `"ptcgo_code": "XXX"` to `set.json` by hand);
  without it only the printed total cross-checks, and `ocr sets` shows the code read.
- **Tie-breaker** (`tiebreak.py`, hook in `review/auto.py`, `OCR_TIEBREAK=true`): asked
  only about a card that clears the confidence bar but not `min_lead`, in a pack with
  no other problem and not hedged on unsure agent cards. It confirms detection's card
  if the number names it, or switches to a near-tie rival (within 0.05) of the *same
  rarity*, so reverse holos stay valid; anything else stays with a person. The live
  hook reads only the pulls it is asked about. `replay(..., corner=)` scores it.
- **Recovery tool** (`OCR_RECOVER=true` or `recover run --ocr`): `read_corner(pack,
  start, end)` (≤ 4 s, 6 reads per video), locating the card per frame with the
  scanner's CLIP matcher. Without it the agent's tools and prompt are byte-identical.
- **Set vote** (`ocr sets <slug>`): reads support a set by code (strong) or number +
  printed total (weaker), overall and per pack. It reports beside `--set`; it can't
  replace `--set` yet, because the reads use detection's boxes, which need a set index.
- **Measuring on the PC** (no numbers exist yet): `ocr check` (install, rendered line
  only), then per reviewed video `ocr read <slug>` (slow: writes `corner_reads.json`
  after every pull) and `ocr eval <slug>` (free: correct / misread / unread vs your
  review, CLIP beside it, time per card, auto-review questions without → with the
  tie-breaker, and what the corner says about every remaining question →
  `ocr_eval.json`). Tune with `ocr read --only 3,17 --force` and its options. GPU OCR
  (`--cuda`) needs `onnxruntime-gpu` in place of `onnxruntime`; untested.

### Stage 3 design

- `pokepipe review serve` runs FastAPI and uvicorn on **127.0.0.1 only**. The API can
  stream the source video and write review state, so it must never listen on the
  network. The UI is `review/static/` (vanilla HTML/JS/CSS, no build step) and is
  served with `Cache-Control: no-cache`.
- `pulls.json` is never modified. Human decisions live in `review.json`
  (`review/models.py:ReviewState`): each pull is pending / confirmed / rejected, may
  be corrected to another card (the detected card is kept), or flagged reverse holo.
  Reviewers can add cards detection missed. Detected pulls can only be rejected, not
  deleted, so `pulls.json` + `review.json` together form labelled data for
  recalibrating detection.
- All edit rules live in `review/store.py` (atomic writes, thread lock, card ids
  validated against the set, any edit reopens a finished review). `app.py` is a thin
  layer over it. A review is **complete** only when nothing is pending. Stages 4+ and
  the watch folder read `review.json` and wait for `completed: true`.
- UI (same dark, acid-lime, Unbounded look as the control room and the repo logo):
  - Top bar: the video, a Pack / Card / Video switch (Pack is the default), and how many
    cards still need a person.
  - Sidebar: the "Needs you" queue of pending cards, then each pack as a row of 10 card
    slots (pending ones pulse; a hit shows foil; a missing card is dashed).
  - **Pack** view: the pack's cards as tiles, plus Play pack clip / Add missed card /
    Keep the rest. Clicking a tile opens it in the Card view.
  - **Card** view: the video next to the card being decided, with the video crop beside
    the reference scan and the detector's top guesses as answers (keys 1-3 pick one,
    keep it and jump to the next card that needs a person).
  - **Video** view: the whole video with a tick per card on the timeline (pending cards
    lime, hits foil) and pack clips as bands and chapters. Clicking a tick plays from
    just before that card.
  - Keys: p/d/v switch view, j/k move, c/x/r/e act, 1-3 pick, space plays from the card.

### Stage 4 design

- **Master set is data-driven.** pokemontcg.io only exposes which printings exist
  through TCGplayer price keys (`normal`, `holofoil`, `reverseHolofoil`, ...).
  `Card.variants` stores them, mapped to `normal` / `holo` / `reverse` / 1st-edition.
  If a card has no price data, a rarity rule fills in: C/U → normal + reverse, Rare →
  holo + reverse, rarer → holo. 151 = 360 slots (207 card numbers, 165 in the base set).
- Progress is reported at three levels: master (every printing), full (every card
  number including secret rares) and base (numbers ≤ the printed total).
- `data/collection/<name>/<set_id>.json`. Ownership is a sum of **contributions**
  (one per applied video, plus `manual`), never a bare counter. Re-applying a video
  replaces its contribution, and `collection remove` undoes it exactly. Named
  collections keep trial runs (`--name test`) out of the real one (`main`).
- `collection apply <slug>` requires a finished review. It writes
  `data/videos/<slug>/collection.json` (`VideoReport`) with, per pull, the printing,
  `new` (first copy of that printing), `new_card` and `copy_number`, plus progress
  before and after the video and **after each pack** (the overlay number for that
  pack's post).
- Test video, all 120 detections confirmed and the 22 layout-inferred reverse holos
  kept: +100 new, master 100/360 (93/207 card numbers).

Known limitations:
- Brand-new sets have no TCGplayer price data yet (Delta Reign, 3 days old: 0 of 141
  cards), so printings come from the rarity rule and master-set totals are
  approximate until the API catches up. Re-run `cards fetch <set> --refresh` later.
- "Before" progress counts every other applied video, not only earlier ones. Apply
  videos in the order they were opened.

### Stage 5 design

- **Posts.** The user decides which packs go into each TikTok post
  (`narrate plan <slug> --posts "1-3, 9, 10+12"`). With no spec, a pack containing a
  Double Rare or better gets its own post and the others are grouped in threes.
  Saved to `posts.json`.
- **Scripts:** Claude `claude-opus-5-5` via `client.beta.messages.parse(...,
  output_format=ScriptDraft)`, effort `medium`, server-side `fallbacks="default"` (beta
  `server-side-fallback-2026-07-01`), refusals and truncation handled.
  - The model sees only computed facts (pulls with `p<pack>-<n>` ids, new/duplicate
    flags, master-set progress before and after the post) plus `config/style.md`.
  - Every beat must be anchored to `intro`, `outro` or one of those pull ids, so it
    can't invent a card, and stage 6 can time each line to its reveal. Unknown anchors
    are repaired with a warning.
  - Length target: 12 s per pack (clamped 15–60 s) at 2.5 words/s.
- **Voice:** ElevenLabs `POST /v1/text-to-speech/{voice}/with-timestamps` (header
  `xi-api-key`), one request per post with the beats joined. The character alignment
  is mapped back to per-beat and per-word timings (`voice.json`) for syncing and
  captions in stage 6. Audio is cached in `data/tts_cache/` by hash of
  text+voice+model+format, so re-runs are free.
- **Budget:** every paid call is logged to `costs.json`. The check runs *before* each
  call and refuses to push the video over `BUDGET_USD_PER_VIDEO` (default $1) unless
  `--force` is passed. Claude cost comes from actual usage at $4/$20 per MTok. Voice
  cost is an estimate from `ELEVENLABS_USD_PER_1K_CHARS`; set it from your plan.
- Keys live in `.env` (gitignored): `ANTHROPIC_API_KEY`, `ELEVENLABS_API_KEY`,
  `ELEVENLABS_VOICE_ID`. Tests mock both APIs, so no key is needed for `pytest`.

### Stage 6 design (render/)

Renders vertical 1080×1920 posts with ffmpeg (NVENC when available). `timeline.py` is
pure edit logic, `captions.py` writes the ASS captions, `ffmpeg.py` runs the passes, and
narration timings drive the pacing. The channel's editing style is deliberately not
documented in this public repo: it lives in a gitignored `CLAUDE.local.md`, and the
channel's look in `data/brand/`.

Public mechanics worth knowing:

- **Captions to paste** (`narration/caption.py`): after rendering, the watcher writes
  `posts/<n>/caption.txt`: the script's hook caption; "Pulled:" with the post's best
  cards (Double Rare+ or $5+, priced from values.json, most valuable first, max 3);
  master-set progress after the post's last pack (+N new); "Part i of n"; the
  script's hashtags (or defaults + set tag). Private additions (channel hashtags,
  footer) in gitignored `data/brand/caption.json`. No API calls; always rewritten.
- **TikTok drafts** (`tiktok/`): Content Posting API *inbox upload* (scope
  `video.upload`), so posts land in the account's TikTok inbox and a person adds the
  caption and posts (no audit needed for that; Direct Post would need app review + the
  audit, and unaudited direct posts are private-only). Works from a developer app in
  **Sandbox** mode with the channel's account as a target user. Login Kit for desktop:
  PKCE with a *hex* SHA-256 challenge, redirect to `http://127.0.0.1:3455/callback/`
  (must be registered exactly); access token 24 h, refresh 365 days, auto-refreshed.
  FILE_UPLOAD: whole file up to 64 MB, else 10 MB chunks (remainder in the last).
  `posts/<n>/tiktok.json` records each send so a post is never sent twice (TikTok caps
  pending shares at 5 per 24 h). `TIKTOK_AUTO_DRAFT=true` makes the watcher send after
  rendering; failures are logged, never fatal. Drafts carry no caption.
- **Private themes:** the channel's real look is NOT in this repo. If
  `data/brand/theme.py` exists (gitignored), `render/theme.py` runs it in its own
  namespace at import, replacing colours, `FONT`/`FONT_FILE`, `draw_rocket`, the bar's
  look (`BAR_TRACK_ALPHA`, `BAR_RIM*`, `COUNTER_OFFSET`) and the optional
  `badge_icon`/`price_icon` drawings (built with `captions.shape`/`circle`). Font files
  in `data/brand/fonts/` are copied into the render folder and passed to libass
  (`subtitles=...:fontsdir=fonts`); `theme.text_width` measures prices with
  `FONT_FILE` to centre an icon + price. `POKEPIPE_NO_BRAND=1` disables it; the test
  suite sets it (tests/conftest.py), so tests always check the public default.
  **Never copy brand names, colours, artwork or notes into tracked files**; the brand's
  own notes and tests live in `data/brand/` (see `data/brand/NOTES.md`).
- **Prices** (`cards/prices.py`): a `PriceBook` per set = pokemontcg.io's TCGplayer market
  price per printing (stored on `Card.prices` by `cards fetch`) overridden by
  `data/prices/<set>.csv` (card_id, variant, usd, source, as_of). Lookups are exact
  printing only; unpriced stays unpriced. Delta Reign had no API prices yet (0/141), so
  its hits were entered from tcgplayer.com market prices (2026-11-12). `pokepipe prices
  find` now proposes such rows for approval (see "Price finder" below).
- **P/L input:** `pokepipe collection value <slug>` → `values.json` (each pull's price,
  source and date; totals per pack and video; unpriced count). The cost side and the
  P/L itself are below ("Profit / loss").

### Stage 7 design (watch/)

- `pokepipe watch run` = watcher loop + the review page (thread, 127.0.0.1) in one
  command. Drop videos in `<inbox>/<set_id>/` (default `data/inbox`). A video dropped in
  the inbox root uses `WATCH_DEFAULT_SET`.
- `intake.py`: a file is taken only after its size and mtime are unchanged for
  `WATCH_SETTLE_SECONDS` *and* it opens for writing (Windows locks files still being
  copied). Partial downloads are ignored. It is **moved** to
  `data/videos/<slug>/source.<ext>` so its path never changes, with a unique slug.
- `runner.py`: a state machine over an `Ops` protocol (queued → detecting →
  awaiting_review → collecting → narrating → rendering → done / failed).
  - `job.json` is the only watcher state; real outputs stay in each stage's files.
  - Every op skips work whose outputs exist, so restarts and retries are safe.
  - A failure records the stage and error; `watch retry <slug> [--force-budget]`
    resumes from that stage.
  - Single-threaded on purpose: detection and render both want the GPU.
- **One human stop.** The review page's Finish step also chooses which packs go into
  each post (`posts.json`), pre-filled with a suggestion. If none is saved, the
  suggestion is used.
- **Series edit and values in the watcher** (`watch/pipeline.py`): the detecting step
  also runs `find_moments` (reusing the loaded CLIP; skipped if `moments.json` exists or
  `SERIES_EDIT=false`), so the review wait isn't spent on it. The collecting step writes
  `values.json` and logs every hit without a price, so it can be added to
  `data/prices/<set>.csv` before the posts that would show its price tag.
- End to end on a 3-minute, 3-pack clip: taken in 8 s after dropping, detection 27 s
  (30 pulls), then after review: collection, script + voice ($0.19), render. Result:
  a 46.7 s post, 10/10 lines in sync, no freeze, about 1 min of machine time after
  review.
- Editing a finished review re-opens it. Each post stores `review_key.txt` (kept pulls
  in its packs and earlier ones, + its packs); after re-finishing the review,
  `watch redo <slug> [--engine graph]` deletes only posts whose key changed and sends
  the job back to collecting (graph: `update_state(as_node="review")`).
- Windows toast (`watch/notify.py`, `NOTIFY=true`) when a review is waiting, posts are
  ready, or a video failed.
- `pokepipe preflight [--set ID] [--videos N]`: GPU, ffmpeg/NVENC, Anthropic key,
  ElevenLabs voice + characters left (≈3,000 per video), set cached/indexed/layout
  verified, disk space (≈8 GB per 4K video), review mode.

### Control room (`control/`)

- `pokepipe watch run` also serves it on 127.0.0.1:8800; `--lan` binds 0.0.0.0 so phones
  on the same Wi-Fi can open `http://<pc-ip>:8800/` (Windows Firewall asks once: allow
  on private networks). `pokepipe ui serve [--lan]` runs it alone (no watcher status).
- **Security:** loopback is trusted; anything else signs in with an 8-character access
  code (`pokepipe ui code [--new]`, stored with hashed session tokens in
  `data/control/access.json`, 5 wrong tries → 5 min lockout) and gets a 1-year cookie.
  Every write needs an `X-Pokepipe: 1` header (CSRF guard for the loopback trust). It
  never serves source footage or edits reviews; the review page stays loopback-only.
- **Uploads** (`uploads.py`): 8 MB chunks PUT at explicit offsets into
  `data/uploads/<id>.part`; a dropped connection or re-picked file resumes. Finishing
  ffprobes the file (warns if the phone compressed it below 1080p), then moves it to
  `<inbox>/<set>/<name>` via a `.part` rename so intake never sees half a file. The
  page holds a screen wake lock while sending. Checked with a 155 MB clip in the browser.
- **Status** (`dashboard.py`): pure reads of job.json, pulls/review/costs JSON and
  rendered posts; failed jobs get a Retry button; posts play from the page.
- iPhone note: Safari's Photos picker may hand over a compressed copy. Sending from
  the Files app, or with LocalSend into `data/inbox/<set>/`, keeps the original.

### Stage 9 design (live/) — first cut, 2026-12-14, not yet run on the GPU

Goal: use the pipeline *during* a livestream. The creator streams on TikTok LIVE but
wants other platforms too, so nothing on screen depends on the platform.

- **Platform-neutral by construction.** Overlays are web pages that OBS draws *into
  the video* (browser sources), so the same overlay reaches TikTok, Twitch, YouTube or a
  multistream. `layout=vertical` (1080×1920; widgets in the band between TikTok's header
  and the card) or `horizontal` (1920×1080). OBS's dual-canvas plugins can carry both.
  Only chat differs per platform: `chat.py` has a `ChatAdapter` protocol
  (`messages()`, `reply()`, `can_reply`) and pure commands (`!progress`, `!pulls`,
  `!missing [hits]`, `!card <name>`, `!commands`; 10 s cooldown, 140 chars). Answers are
  also drawn on stream (`ChatAnswerEvent`). As of 2026-12, TikTok has no official API to
  read LIVE chat; only unofficial or paid third-party readers exist, and they can't
  post. Adapters: `console`, and `tiktok` (`chat_tiktok.py`).
  - `--chat tiktok,console` (or `LIVE_CHAT`) runs several at once, one thread and
    cooldown each.
  - **TikTok** (chosen 2026-12-14: unofficial for now) uses the `TikTokLive` library,
    an optional extra `[tiktok-live]` (modified AGPL-3.0, so never bundled). It's
    read-only, needs `LIVE_TIKTOK_USER`, and signs through Euler Stream's server (free
    tier; `TIKTOK_SIGN_API_KEY` raises limits).
  - Its own asyncio loop runs in a worker thread, feeding a queue. It retries every
    30 s while you're not live yet (logged once) and stops on an unknown user. Only
    `TikTokLiveConnection` touches the library.
  - TikTokLive 7 names users `nickname` / `display_id`; older releases used
    `nick_name` / `unique_id`. A test using real library objects runs whenever the
    extra is installed.
  - **Twitch** (`chat_twitch.py`, `twitch_api.py`, extra `[twitch]` = `websockets`),
    built 2026-12-14 against Twitch's documented API, **not yet run against Twitch**
    (its docs host isn't reachable from the build sandbox; the first
    `live twitch-login` and stream are the check). It follows Twitch's recommended
    path, not IRC:
    - Sign-in: device code flow for a **Public** app (`TWITCH_CLIENT_ID`, no secret on
      the PC). Scopes `user:read:chat` + `user:write:chat`. Token in
      `data/twitch/token.json`, validated on start. Refresh tokens are single-use, so
      refreshes go through one lock (replies and the session run on different threads)
      and are skipped if another thread already refreshed.
    - Reading: an EventSub WebSocket. On `session_welcome`, subscribe to
      `channel.chat.message` (condition broadcaster + reader). Silence longer than the
      keepalive + 5 s means start a new session. `session_reconnect` moves without
      resubscribing. `revocation` stops. Network errors back off 5 s → 2 min. Chat
      message ids are de-duplicated.
    - Replies: Send Chat Message, threaded on the asking message, ≤ 500 chars; AutoMod
      or rate-limit drops are logged, not raised.
    - Default channel is the signed-in account's; `--twitch-channel` for another.
    - `classify()` is pure. Tests: HTTP with `responses`, sockets scripted, and one
      scratch run against a real local `websockets` server (welcome, chat, reconnect).
- **Frames:** `source.py` replays a file at real speed (`--replay`, how it's developed)
  or captures anything ffmpeg opens (`--format dshow --input "video=OBS Virtual Camera"`,
  a capture card, `srt://…`). 4 fps, longest side 960, frame time = index / fps like
  offline. `pokepipe live devices` lists DirectShow devices.
- **Incremental segmenter** (`segmenter.py`): `segment()`'s rules one frame at a time.
  It reports `qualified` once a segment has ≥ 3 frames and a peak ≥ 0.72, which is
  certain to survive, about 0.75 s after the card appears. Then `grew`, then `closed`
  once `max_gap` has passed. Tested against `segment()` on 40 random feeds: identical
  segments.
- **Tracker** (`tracker.py`, pure): segments → `RevealEvent`/`PackEvent`/`ProgressEvent`.
  It reuses the offline rules:
  - a segment becomes a Pull via `detection.service.pull_from_segment`;
  - a card is named on stream only if `review.auto.trust` passes (the setting's
    `AutoPolicy`), and an untrusted card shows as "?" and goes to the dock;
  - decoys are ignored;
  - packs split on 8 s gaps, and silence closes one after 8 + 2 s of grace (the
    qualification delay);
  - a group is a pack once it holds 3 different cards (the satellite rule);
  - the same card again in its group is a re-show, while in another pack it's a second
    copy.

  Progress is **card numbers** (any printing): master-set progress needs reverse holos,
  which only the review settles. The stream never writes the collection; its cards
  reach it via review + `collection apply` as usual.
- **Check on `box-live`** (synthetic frames rebuilt from its `pulls.json`, so this checks
  grouping, not scores): the same 24 packs with identical card counts as offline, its
  1-card preview correctly not a pack, and 30 re-shows (offline: 30 showings).
- **Bus/server:** `EventBus` numbers events, appends `events.jsonl`, folds a
  `LiveSnapshot` and fans out to SSE. Overlays fetch `/api/state`, then
  `/events?since=seq`, so a reloaded browser source doesn't replay alerts.
  127.0.0.1 only. `/cards/<id>.png` serves only ids in the set's checklist.
- **Dock fixes** (2026-12-14): the dock's buttons send `POST /api/reveals/<id>/fix`
  (`X-Pokepipe: 1` header as in the control room; 409 once the session ended):
  - **Right** on an unsure card names it on stream;
  - **Other card…** swaps it for another card of the set (the detected id is kept);
  - **Not a card** frees its slot and its count; **Undo** reverses that.

  The server only queues a `Fix`. The engine thread applies it between batches
  (`tracker.correct`), so the tracker is never shared between threads. Counts derive
  from each reveal's flags, and slots and re-show labels are recomputed for the group,
  so un-counting is exact. Fixes are saved to `fixes.json` with each card's time span
  for the handoff. Checked in Chromium: confirm, change and reject, each
  round-tripping through API → engine → SSE.
- **Chat polls** (`polls.py`, 2026-12-14): started and closed from the dock
  (`POST /api/poll`, `/api/poll/close`; 2–5 distinct options), on whenever a chat is
  connected. `!vote <n|name prefix>` is quiet (no cooldown); one vote per viewer per
  platform, and a later vote replaces it; an ambiguous prefix isn't a vote.
  `widgets=poll` shows the live tally, then the winner (or a tie) for 15 s. Checked in
  Chromium from the dock.
- **AI co-host** (`cohost.py`, `live run --cohost`, off by default, 2026-12-14): when
  a hit is first named on stream, Claude writes one spoken line from computed facts
  only (card, rarity, market price if known, NEW, progress, pack/rare slot, the last
  3 lines to avoid repeats) in `config/style.md`'s voice.
  - The call: `claude-opus-5-5` at effort `low`, server-side fallbacks, a cached
    system prompt, refusal handled; about $0.006 a line. Checked with a fake client
    and an HTTP stand-in for the request body and beta header.
  - ElevenLabs speaks the line through the narration client and `tts_cache`.
    `widgets=voice` plays it with a subtitle; add that source **once**.
  - A worker thread keeps detection unblocked. Lines over 30 s stale are skipped.
  - `LIVE_COHOST_MAX_USD` ($1/stream) is checked before each call, then the co-host
    stops. Lines and costs go to `cohost.json`. No ElevenLabs key means subtitles only.
- **OBS + handoff** (`obs.py`, `handoff.py`, 2026-12-14):
  - `obs.py` is an obs-websocket v5 client (sync, behind a lock, no event
    subscriptions). Protocol and auth were checked against obsproject's
    `protocol.md` and the simpleobsws client library, plus a scratch run with the
    real `websockets` client.
  - `live run --obs` reads `GetRecordStatus.outputDuration` when detection starts:
    that's the recording's time at stream time 0. `--obs-record` starts and stops
    the recording with the session. `--obs-clips` saves the replay buffer 6 s after
    each hit is first named (`clips` in `obs.json`).
  - `live handoff <session>` files the recording (OBS's or `--recording`; copied
    via a dot-name in the inbox unless `--move`) as a watcher job through
    `Inbox.take`, with `live_fixes.json` beside it.
  - **It re-detects instead of re-timing the live detections:** the two clocks
    differ by the capture's start-up delay (about 1 s, unknown), and zooms need
    better. Full detection is the source of truth (about 10 min per hour of stream).
  - The watcher's `auto_review` step then applies the fixes (`apply_live_fixes`;
    `live apply-fixes <slug>` by hand). Each fix matches a pull of the same
    detected card whose showing overlaps its span ±3 s on the recording's clock.
    Without an offset, a fix matches only a card detected exactly once. Unmatched
    fixes are listed, never guessed.
  - A review that was complete (or that the fixes settle under
    `exceptions`/`off`) is completed again, since any edit re-opens it.
- **Call the rare slot** (`games.py`, 2026-12-14; on with any chat, `--no-game` to turn
  it off): a round per pack.
  - Chat guesses with `!guess rare|dr|ur|ir|sir|hr|mhr|ace|hit`, which is quiet: no
    cooldown and no on-stream answer, because the `widgets=game` tally shows it.
  - Guesses lock at slot 9. The round settles when slot 10 is named on stream (an
    exact rarity scores 1–10 by rarity; `hit` scores 1 for Double Rare and up). It's
    void if the pack ends short or the rare slot stays unnamed. `!score` shows the
    leaderboard.
  - Points only, free to play: never a wager.
  - The game hears packs and reveals through `bus.listen` (listeners run after the
    bus lock is released, so they can publish) and takes chat from the chat
    threads, so it has its own lock.
- **Overlay extras** (2026-12-14):
  - milestones (every 25 card numbers, base set, every hit, full set) as a banner in
    the alert queue;
  - `widgets=chase`: the rarest missing cards, priciest first, crossed off when
    pulled;
  - `widgets=recap`: packs / cards / hits / new / market value (a lower bound) and
    the top hits, for an ending scene.
- **Session output** `data/live/<session>/`: `events.jsonl`, `session.json`,
  `frames.json` (the `--dump-frames` format), `pulls.json` (the same frames through
  offline detection's rules; for a replay it names the file and can be reviewed like
  any video).
- Prices may show (same market prices as post price tags); costs/P/L never.
  `test_pnl_guard.py` now scans `live/`.
- **Rehearsal and checks:**
  - `live demo <slug>|--pulls FILE` (`demo.py`) rebuilds per-frame matches from a
    `pulls.json`. On box-live they segment back into all 258 detections and showings.
    It plays them through everything above with no GPU or stream, for laying out OBS.
  - `preflight --live [--chat ...] [--obs] [--cohost]` (`live/preflight.py`) checks:
    GPU, OBS Virtual Camera visible to ffmpeg, set + index, overlay port, each chat's
    extra / keys / sign-in and scopes, OBS WebSocket status, and the co-host's keys.
- **Review fixes (2026-12-14):**
  - bus listeners are isolated, so a raising listener can't stop the detection
    thread;
  - a game round never re-attaches to a pack a dock fix re-sent;
  - milestones are shown once per stream.
- **Not done; every item needs the PC or a real stream:**
  - timing on the RTX 3060 (`--replay box-live --speed 0`, then 1×);
  - the first real stream through OBS (virtual camera capture, recording offset,
    clips);
  - first runs against Twitch (sign-in, EventSub), TikTok LIVE, Claude and
    ElevenLabs;
  - overlay positions checked against TikTok's own UI on a phone.

  Later: YouTube chat, the dock on a phone (it's loopback-only today), and re-timing
  live detections onto the recording instead of re-detecting.

### MCP server (`mcp_server/`)

- `pokepipe mcp serve` exposes the collection and the pipeline to a chat client (Claude
  Desktop) over **stdio**; `--http` serves streamable HTTP on 127.0.0.1 only (port
  8811, the SDK's DNS-rebinding guard limited to loopback Host/Origin). Chat-client
  configs launch `python -m pokepipe.mcp_server serve`, which doesn't import the other
  stages' CLIs, so torch never loads and startup is well under a second.
- **Read-only by construction.** Every tool is a `PipelineReader` method (`reader.py`)
  that reads the JSON each stage already writes; nothing calls a store's `save`, a
  stage operation, a process or the network, and nothing returns source-footage paths
  or settings. Tools are annotated `readOnlyHint` / not destructive / closed-world.
  Tests run every registered tool (good and bad arguments) on a populated data dir and
  diff the tree, scan the package's AST for write/process/network names, and
  `build_server` refuses a `ToolSpec` with `read_only=False`.
- Tools: `list_collections`, `set_progress`, `missing_cards` (printing / rarity /
  `hits` filters), `video_pulls` (hits, new, per-pack progress, values.json),
  `pipeline_status` (job status or, for videos run by hand, a status inferred from
  their files; failures, review, posts rendered, drafts sent, next step as a command
  the user would run), `recent_activity`. Outputs are Pydantic models (published as
  output schemas); lists are bounded (`limit` with a max in the input schema) and say
  `truncated`. Unknown sets, slugs or collections raise `QueryError` with what exists.
  A set argument accepts the id or the name ("151").
- Layering: `models.py` (outputs) ← `reader.py` (tools + pure helpers) ← `registry.py`
  (names, descriptions, server instructions; SDK-free) ← `server.py` (the only module
  importing `mcp`, optional extra `[mcp]`, pinned to the 2.x `MCPServer` API) and
  `cli.py`. A new tool = one reader method + one `ToolSpec` + a `SAMPLE_CALLS` entry
  in the read-only test (the test fails without it). The P/L tool slots in the same way.
- `pokepipe mcp tools` / `mcp call <tool> key=value ...` run the same tools without the SDK
  or a chat client, with the schema's limits applied (`validate_call`).

### Profit / loss (`collection/purchases.py`, `collection/pnl.py`)

**Private: CLI and control room only, never in a video** (no script, caption, render,
TikTok draft or post). `tests/test_pnl_guard.py` enforces it: only `collection/cli.py`
and `control/` may import the P/L modules; render, narration, tiktok, watch, graph and
the other stages may not even mention purchases/P/L; loading the video code must not
load them; and a recorded cost must not appear in a script prompt, caption or any file
in `data/videos/<slug>/`.

- **Costs** (`purchases.py`): `data/purchases/<slug>.json`, deliberately *outside* the
  video folder that narration/render/TikTok read. One `Purchase` per product line: product
  (free text: ETB, booster bundle, loose pack…), quantity, unit cost (tax included),
  currency, `usd_rate`, store, date, note, short `id` for removal. Not to be confused with
  `costs.json` in the video folder, which is API spend.
- **Currencies:** never a guessed rate. A non-USD cost counts only once its `usd_rate`
  (USD per unit, as charged) is recorded; until then the video's cost and net are unknown.
- **Value** = `values.json`'s `total_usd`: each pull's *exact printing* at the price
  sheet's price if present, else TCGplayer **market** (pokemontcg.io) — the same number as
  the price tags; market value, not what a shop would pay. Unpriced pulls add nothing, so
  any unpriced pull makes value and net a **lower bound** (shown as `≥` / `+`).
  values.json older than collection.json is flagged ("re-run collection value").
- **Missing ≠ zero.** No values.json, no cost recorded, or an unconverted cost → net is
  `None`, status `missing`, and `problems` says why. Known net with caveats → `partial`.
- **Series = one master-set run = one set in one named collection**
  (`data/collection/<name>/<set>.json`), members = its applied videos (contributions
  minus `manual`), in apply order. Chosen because that is the content series the channel
  runs ("follow the master-set series" CTA, progress bar per set), the membership already
  exists on disk, and `--name test` trial runs stay out. Not the card *series*
  (Scarlet & Violet) nor the "series edit" (a render style). Totals add up only videos
  whose net is known; the rest are listed as "left out: <reason>".
- **Control room:** each video card shows cost / pulled / net, its products (Remove) and
  "+ Add what you paid", a bottom-sheet form (a `<dialog>` outside the list, so the 3 s
  refresh never wipes it); a Profit / loss panel totals each series of
  `WATCH_COLLECTION`. Writes: `POST /api/videos/<slug>/purchases` (body = `PurchaseIn`,
  422 on bad input), `DELETE /api/videos/<slug>/purchases/<id>`, behind the same sign-in
  and `X-Pokepipe` header as everything else; slug must be an existing video folder.

### LangGraph engine, recovery agent, script critic

Claude is always called through the official `anthropic` SDK (fallbacks, budget checks
as elsewhere); LangGraph does the orchestration. `langchain-anthropic` is deliberately
not used.

**Graph engine** (`graph/pipeline.py`, `pokepipe watch run --engine graph`):
- `ensure_set → detect → recover → review → collect → narrate → render`, wrapping the
  same idempotent `PipelineOps` methods as `watch/runner.py`.
- `SqliteSaver` at `data/graph/checkpoints.sqlite`, `thread_id` = video slug. A crash or
  failed stage resumes at that node with `invoke(None)`.
- The review node loops on `interrupt()` until `review.json` is complete; the watcher
  resumes with `Command(resume=True)`. A review re-opened meanwhile pauses again.
- `job.json` is kept as a status view (`watch status` / `watch retry` work for both
  engines). Videos started by the old runner start the graph from the top, and every
  stage skips its finished work.

**Recovery agent** (`recover/`, `pokepipe recover run|eval <slug>`):
- Runs only when a pack is short. Tools (`evidence.py`, no model): `short_packs`,
  `pack_overview` (slots, leads, in-pack repeats, gaps, possibly-missing slots),
  `scan_window` (GPU rescan, loose thresholds 0.62 / no lead / 0.66 peak; interleaved
  near-tie segments are merged into one stretch), `check_fit` (several cards at once,
  via `layout.placements`), `find_cards`. Scans are capped at 8 per video.
- `agent.py`: `agent ⇄ tools` LangGraph loop, strict tool schemas, `submit_findings`
  to finish, turn limit (14) enforced by an edge, budget check before each call. Any
  agent failure is written to `recovered.json` and the video carries on to review.
- Suggestions seed a *new* review as pending pulls (`ReviewedPull.suggested`), shown
  with an "agent: missed card?" badge. They never enter an already-started review.
- `recover eval` scores against every missed card a person confirmed: added by hand,
  or an agent suggestion the reviewer kept (reported separately, a weaker label);
  rejected or corrected suggestions count as wrong, untouched auto decisions are
  ignored. **Re-scored 2026-12-07 on all 5 reviewed videos (520 cards): 28 of 34 missed
  cards found, 28/28 suggestions correct, $1.13 in total. Detection + agent find 514/520
  (98.8%).** Per video: img-6054 3/3, img-6081 4/4, img-6065 nothing missed,
  img-6084 10/13, box-live 11/14 ($0.53, 11 turns; run after its review, so it's
  held-out). The 6 misses: 2 near-ties the agent named as unresolved in its notes
  (Tauros and Magmortar reverses), split-art twin Trench #99 read as #98 throughout, a
  second Darkrai held with the first (same card id, so a rescan sees one card), and 2
  packs that weren't short at detection time because a false detection (a re-shown hit,
  a misread) filled the 10th slot, so the agent never looked at them.
  **Delta Reign: 3/3 (Enamorus U in pack 9; Nidoran♀ and a second Tornadus as
  reverse holos in pack 10, shown together in one stretch), 0 wrong, 5 turns, $0.13.**
  This video was also used to design the tools: validate on new footage.
- **First real end-to-end graph run (2026-11-13, `img-6054-graph`, test collection):**
  same 88 detections and moments as the original; the agent again suggested the 3
  missed cards ($0.13) but put the two cards held up together in pack 10 in the wrong
  order (Nidoran♀ before Tornadus; the footage leads with Tornadus from 930.1 s), fixed
  by hand in review. `scan_window` now reports each candidate's `first_top`,
  `last_top` and `best_at`, and the agent is told to time suggestions by `first_top`.
  Two bugs found and fixed: nested loops (writer, agent) inherited the pipeline's
  checkpointer and crashed on resume (now `compile(checkpointer=False)`), and an
  ElevenLabs quota error was reported as a bad API key. Output: two 90 s posts, 0
  freezes, every line on its card, scripts passing every critic check (the original
  post 1 has one timing overrun); $0.83 for the video vs $2.72 spent on the original.

**Script critic** (`narration/critic.py`, `narration/writer.py`):
- Deterministic checks: contract (anchors, reveal order, ≤20-word lines, ≤8-word
  caption, no money), spoilers, facts (pack numbers via `pack_numbers`, card names from
  outside the post, rarity words no revealed card has, "new"/"duplicate" claims: a
  duplicate claim is only wrong if the card is new in *every* printing), timing (words
  per region vs `airtime`, 15% slack, regions cut like render's).
- Optional style judge (`claude-opus-5-5`, effort low, structured `StyleVerdict`):
  only *major* breaks of a written rule trigger a rewrite.
- `write → critique → rewrite` loop, up to `SCRIPT_REWRITES` (2) rewrites with every
  problem and the previous draft fed back; the attempt with the fewest problems is
  kept; budget checked before each rewrite; `posts/<n>/critique.json` records all
  attempts. Without critic settings `generate_script` keeps the old behaviour
  (spoilers only, one rewrite).
- `narrate critique <slug> --all` runs the checks over scripts on disk for free. On
  Delta Reign's 8 existing drafts: 7 broke a rule (timing 6, spoiler 3, fact 3).
- Settings: `SCRIPT_CRITIC`, `SCRIPT_REWRITES`, `SCRIPT_STYLE_JUDGE`,
  `SCRIPT_JUDGE_EFFORT`.
- **Live (2026-11-13), Delta Reign's 2 posts, run twice = 4 scripts:** first drafts
  had a problem in 3 of 4 (two overran the last stretch of footage by 5 and 10 words,
  which would freeze the final shot; one pack-number flag that couldn't be re-checked,
  see below). Kept scripts: 0 of 4 with a problem, each after at most one rewrite.
  The style judge raised only minor notes (no rewrites). Cost $0.09–0.18 per post,
  $0.60 for all four. `critique.json` now stores each attempt's lines so flags can
  be audited; the pack-number check now lets a line refer back to another pack
  ("same Vespiquen as pack one") and only flags a wrong label for the card's own pack.

### Auto-review (`review/auto.py`, `replay.py`, `calibrate.py`)

Goal: no manual review. Built 2026-11-14, before any new footage. **Replayed
2026-12-07 on all 5 reviewed videos (54 pack groups, 518 pulls, test set below), 0
silent errors either way:**

| Policy | Auto-confirmed | Asked you | …already right |
|---|---|---|---|
| per pack (one doubtful card holds its pack) | 190 | 328 | 318 |
| per card, packs with an unsure agent card still held | 361 | 157 | 148 |
| per card + settle around unsure agent cards | 418 | 100 | 91 |
| **+ slot rules out lookalike printings** (default) | **431** | **87** | 78 |

Of the 37 untrusted pulls, only 4 were wrong (3 re-shows rejected, Custom Vest UR → U),
so holding the 9 clear cards beside each one cost ~170 needless questions. Lowering
`AUTO_MIN_CONFIDENCE` is not the lever: at 0.45 the first silent error appears (Custom
Vest). The agent's 10 medium suggestions were all kept, but 10 is too few to trust them,
so the clear cards around them are settled instead (below): 98 questions → 18.
The slot check then settled 13 lookalikes (trainer U vs full-art UR ×7, Enamorus U vs
IR ×3, Pawmot, Purrloin, Cyclizar), all kept by the reviewer.
Left (87): 38 in packs with a wrong count and no suggestion (the agent's job: it found
no card), 21 single doubtful cards (split-art Legendary twins and other same-rarity
near-ties, rare-slot DR vs UR, weak reveals), 10 cards whose slot hinges on an unsure
agent card, 10 in a pack that doesn't fit the layout, 8 unsure agent cards.

- Runs after recover (`auto_review` node in the graph; inside the detecting step of
  the old runner). Never touches an existing `review.json`.
- A **pack** is settled iff, with the agent's *high* suggestions, it has exactly
  `expected_cards` and a slot layout (re-inferred over all 10 if the agent filled it).
  Otherwise the whole pack stays pending with `auto_note` saying why (a missing or
  extra card shifts every slot after it, so no reverse holo in it is safe).
- In a settled pack, trusted pulls are confirmed and only untrusted ones stay pending
  (`AutoPolicy.per_card`, `AUTO_PER_CARD=true`). A full pack's slots come from reveal
  order, so a doubtful card's identity can't move the others' reverse holos.
  `review replay --per-pack` scores the old whole-pack policy for comparison.
- **Unsure agent cards** (medium/low) that would complete the pack exactly
  (`settled_reverse`, also under `per_card`): if they're real, the full pack must fit
  the layout; if they aren't, the other cards sit in the slots some other way, so
  every order-keeping placement of them is tried (doubtful cards allowed in any slot).
  A clear card is confirmed only if its reverse holo is the same in all of them. The
  unsure cards and any card whose slot hinges on them wait. The test
  `test_a_wrong_medium_suggestion_cannot_flip_a_confirmed_reverse_holo` covers the
  case the real data never hit (every medium suggestion so far was right): trusting
  a wrong one would have pushed a rare-slot holo into the reverse slot. Unsure cards
  that leave the pack short or long still hold it whole.
- A **pull** is trusted iff `confidence ≥ AUTO_MIN_CONFIDENCE` (0.6; or the fitted
  calibration's threshold if `data/review_calibration.json` exists) and it leads the
  best *different* non-decoy card by `AUTO_MIN_LEAD` (0.02; Enamorus U vs IR was 0.007).
- **Slot rules out lookalikes** (`slot_lead()`, `AUTO_SLOT_LEAD` 0.10, 0 = off;
  `review replay --slot-lead X` to try others): in a settled pack each card's possible
  slots are known (detection's slots; reveal order if the agent completed it; every
  placement if it waits on unsure agent cards). A doubtful card is confirmed when its
  plain lead is under 0.10 but it beats every card that could be in one of its slots by
  ≥ 0.10: the close rival was a printing of another rarity (Tate & Liza's U in slot 6
  vs its full-art UR). If no listed alternative fits, the weakest listed one bounds the
  lead. Cards already ≥ 0.10 ahead of everything but still untrusted (few frames, weak
  peak: re-shows, binder cards) are *not* settled this way: the slot answers "which
  printing", not "is this a real reveal". Measured: the two wrong untrusted cards in
  settled packs led their slot rivals by 0.033 (Custom Vest, U and UR both fit slot 9)
  and 0.036; every card ≥ 0.10 was right. Same-rarity twins (Legendary Trench #98/#99)
  can't be helped by the slot; the collector number (OCR, see above) is what would.
- `ReviewedPull.decided_by = "auto"` marks untouched auto decisions; every store edit
  clears it. `ReviewState.auto` records mode, policy, exceptions.
- Modes: `always` (off), `shadow` (default: predictions to `auto_review.json`, human
  reviews blind — not pre-filled, so the human labels stay unbiased), `exceptions`
  (applied; completed automatically if nothing is left, then narrate uses the
  suggested post plan), `off` (never pauses; decides the rest by the rules below,
  every such decision noted "UNCHECKED").
- **Fully automatic review (`off`, `_settle_rest`)**: decides what `exceptions` would
  ask, the way the reviewer did on the 5 videos. (1) A group of < 3 cards is no
  opened pack: rejected (a re-show, a binder card). (2) Unsure agent cards are kept
  unless the pack would be too long (all 10 medium ones were right). (3) A doubtful
  card neck and neck (< 0.05) with another-rarity printing of the same name already in
  the pack is that card re-shown: rejected, only the weaker of two doubtful ones
  (Wishiwashi ex UR beside its DR). (4) A special card already kept in an earlier
  pack, in a pack that doesn't fit the layout, is a hit re-shown: rejected (Raikou ex).
  (5) A doubtful UR/DR in slot 9 tied with its base printing becomes the base printing
  (slot 9 held a special in 5 of 52 packs, all IRs: Custom Vest). (6) The rest keep
  detection's guess; reverse holos are re-inferred for everything decided here (full
  pack: the layout; short pack: what every placement agrees on). **`review replay --all
  --off` (2026-12-07): 513/520 cards the same as the person, 0 questions** (was
  489/520 with the old drop-the-agent's-cards rule). The 7 left: the 6 cards nobody
  detected (the agent's misses: Trench #99, Darkrai, Adventure Lantern, Tauros,
  Hakamo-o, Magmortar) and one reverse holo in a pack short of one of them. Rules
  3–5 rest on one or two cases each; `off_baseline.json` (below) guards them.
  Held-out check (2026-12-07) on the third-party 151 calibration video (12 packs,
  detection verified 120/120, never reviewed in the UI): `exceptions` and `off` both
  confirm all 120 with no questions, and `off` changes nothing. Every card there clears
  the confidence bar, so the new rules never fired: it shows they don't misfire on
  another set and camera, not that they're right. Its `pulls.json` names the layout
  `scarlet-violet` (the pre-rename name), which `LAYOUTS` now also accepts.
- `review replay` re-runs auto-review on a fresh state and diffs it with a finished
  human review. **Silent errors** = auto-confirmed but the person rejected / changed
  card / flipped reverse / moved pack, or added a card to a pack auto called complete
  (every card confirmed; a pack with a pending card was in front of the person).
  Refuses reviews containing untouched auto decisions (not ground truth).
- `review fit`: logistic regression (numpy, Newton, L2) on peak score, mean margin,
  log frames, lead; human decisions only; threshold = just above the highest-scoring
  known wrong pull. Needs ≥3 wrong labels. Also prints a cut-off table for the
  heuristic confidence. `--heldout` scores it one video held out at a time, and
  `--save` refuses a fit that fails that check (see "Generalisation gap" below).
- Two accepted agent cards closer than `suggestion_gap` (2 s) came from one stretch,
  so their order is a guess (the Nidoran♀/Tornadus swap): the pack is escalated.
- **Test set:** `review export-testset <slug>|--all` freezes finished human reviews
  (pulls/review/recovered JSON + set cards.json, no footage, local paths stripped)
  into `tests/fixtures/`; `tests/test_review_testset.py` replays the default policy on
  each and fails if silent errors exceed `reviews/baseline.json` (a ratchet: lower it
  as the rules improve). Holds 5 videos, all at baseline 0: img-6054, img-6065,
  img-6081, img-6084, box-live. `img-6054-graph` is a re-run of img-6054's footage,
  so it is left out. `reviews/off_baseline.json` is the same ratchet for `off` mode
  (cards kept wrongly + missed per video: box-live 5, img-6084 3, others 0). box-live
  was re-exported 2026-12-07 to add its `recovered.json` (the agent ran after its
  first export).
- Not handled yet: duplicate-vs-reshow judgement beyond detection's merge, post-plan choice
  (uses `posts.suggest`), missing prices (logged only). No vision check on ambiguous
  crops yet — candidate next step for the exceptions that remain.

### Generalisation gap: held-out calibration and recall (`review/heldout.py`, `review/recall.py`)

Measured 2026-12-08 on the five frozen reviews (`tests/fixtures/reviews/`). Every
number below comes from the command named next to it, run with `--testset`, which
reads the fixtures instead of `data/` so it reproduces on any clone.

**1. Confidence cut-off, one video held out at a time** (`review fit --heldout
--testset`). `review fit` puts its threshold just above the worst wrong pull it trained
on, so in-sample it is safe by construction. Here each video is scored by settings
fitted on the other four: the gate is `auto.trust()` alone on the labelled pulls, the
replay is the whole auto-reviewer. Summed over the five held-out videos:

| Setting (fitted without the video it scores) | Gate: wrong let through | Gate: right sent to you | Replay: confirmed / asked | Silent errors |
|---|---|---|---|---|
| hand-weighted `confidence ≥ 0.6` (default) | 1 (Raikou ex) | 33 | 431 / 87 | 0 |
| cut-off refit on the heuristic (0.468 without box-live, 0.630 otherwise) | 1 | 27 | 433 / 85 | 0 |
| logistic refit (p ≥ 0.963–0.971; box-live fold: no fit) | 1 | 31 | 433 / 85 | 0 |
| logistic on all five (in-sample reference, p ≥ 0.970) | 0 | 35 | 433 / 85 | 0 |
| logistic refit with `--min-wrong 2` (box-live fold fits on 2 wrong) | 2 | 22 | 437 / 81 | **1** |

- **No refit is adopted; the default stays 0.6.** The best held-out gain is 2 questions
  of 87, and the fit is untested exactly where it matters: box-live holds 3 of the 5
  wrong pulls, so without it the other four have 2, too few to fit (`MIN_WRONG` 3), and
  that fold falls back to 0.6. Forced to fit on 2 (`--min-wrong 2`, p ≥ 0.886) it lets
  box-live's Custom Vest UR through (person: the U), a silent error. So `MIN_WRONG` is
  load-bearing, and `review fit --save` now refuses a calibration whose held-out check
  has a silent error (`--force` overrides; it also warns about untested folds).
- The cut-off refit swings with the fold (0.468 vs 0.630). Fitted on all five by the
  same rule it is 0.630, which asks *more* (`review replay --all --testset
  --min-confidence 0.63`: 428 / 90, 0 silent). A cut at 0.468 gives 440 / 78 with 0
  silent (`--min-confidence 0.468`), but only because it sits 0.013 above Custom Vest
  (0.455), the one point it was fitted to avoid; treat it as unproven until a new video
  is reviewed blind.
- The gate's one wrong pull (Raikou ex 0.629, a re-shown hit) never becomes a silent
  error: the pack-layout rules hold it. The confidence cut is not the lever for
  auto-review any more; pack rules and the agent are.
- **Ratchet:** `reviews/heldout_baseline.json` freezes the held-out silent errors per
  setting and video (all 0). A test in `test_review_testset.py` fails if a change to
  `fit()` or `MIN_WRONG` would have let a wrong pull through on footage it never saw. `review export-testset` re-records it
  over the whole test set (every fold changes when a video is added).

**2. Detector recall, from the reviews** (`review recall --all --testset --what-if`).
A finished review is ground truth for recall: every kept card with no detection behind
it is a miss. 486 / 520 found (93.5%), 485 / 490 detections the right printing, per
video 94.2% (box-live), 96.7% (img-6054), 100% (img-6065), 86.7% (img-6081), 89.2%
(img-6084). On another `pulls.json` (a re-run) cards are matched by card and time; on
the original that reproduces the index count exactly (tested on all five). The 34
misses, read from the tags it prints plus the agent's evidence in `recovered.json`
(agent figures are its rescan's best scores at 8 fps, not detection's frame margins):

| What the data shows | Misses | Cards | Threshold fix? |
|---|---|---|---|
| Same-artwork printing near-tie (U trainer vs its UR/SIR, Enamorus U vs IR) | 14 | Custom Vest ×3, Zinnia's Trust ×5, Aarune ×2, Enamorus ×2, Emcee's Hype, Tate & Liza | No: the frame vote needs a 0.03 lead over the runner-up, which is the same art. Voting by name is the candidate rule. |
| Second copy in the pack merged as a repeat showing | 6 | Azurill, Druddigon, Tornadus, Pawmot, Nidorina, Spinarak | No: a re-show rule. Keeping repeats in short packs as copies: 486 → 492 found, 4 → 7 extra. |
| Weak or ambiguous reveal | 6 | Cacnea (0.727, lead 0.058), Cacturne (0.738, a copy), Vespiquen (0.718, a copy), Cyclizar (0.691, 0.029), Tauros (lead 0.012), Magmortar (~0.69–0.72) | Maybe: the only group thresholds can reach. Needs the frames. |
| Split-art twin (Legendary #94/95, #96/97, #98/99) | 4 | Trench #99 ×2, Summit #97, Pyroduct #95 | No: collector-number OCR. |
| Pack looked full (a false detection made 10) | 2 | Adventure Lantern (Raikou ex), Hakamo-o (Wishiwashi ex) | No: precision; the agent never looked. |
| Two copies inside one segment | 1 | Darkrai (1353–1370 s) | Unknown (gap bridging). |
| Two cards held together | 1 | Nidoran♀ | No. |

- Raising thresholds only loses cards (`--what-if`): `min_peak ≥ 0.73` 482 found / 3
  extra (drops 1 wrong, 4 right), 0.75 474 / 2; `min_frames ≥ 4` 477 / 3.
- The 6 cards still missed *after* the agent (the 98.8% figure) are Trench #99 (twin),
  Darkrai (bridged), Adventure Lantern and Hakamo-o (pack looked full), Tauros and
  Magmortar (weak). Thresholds could at most reach the last two.
- **What the fixtures cannot say:** `pulls.json` holds only segments that passed the
  thresholds, so for a card with no trace it can't say which threshold stopped it
  (frame score 0.68, frame margin 0.03, peak 0.72, 3 frames, 1 s bridging), or how
  many false detections a lower setting adds. That needs the per-frame matches,
  which only a GPU re-run on the footage produces.

**3. The PC run (held-out threshold sweep).** Frames are threshold-independent (top-5
matches per frame), so one default re-run per video is enough; `review recall
--frames-dir` re-segments them offline over 144 settings (frame score 0.64–0.68,
margin 0–0.03, peak 0.68–0.72, 2–3 frames, each also voting by name), picks a setting
on four videos (most cards found, no more extra detections than the defaults there,
`--extra-slack N` to relax) and scores it on the fifth.

```powershell
$videos = "box-live","img-6054","img-6065","img-6081","img-6084"
# 1. re-run detection into a scratch folder, never into data\videos: the review
#    links pulls.json by index, so overwriting it breaks the review
foreach ($s in $videos) {
  $video = (Get-Content data\videos\$s\pulls.json -Raw | ConvertFrom-Json).video
  pokepipe detect run $video --set me6 --out data\reruns\$s --dump-frames
}
# 2. does today's detection reproduce the reviewed one? compare with `review recall --all`
pokepipe review recall --all --no-misses
foreach ($s in $videos) { pokepipe review recall $s --pulls data\reruns\$s\pulls.json --no-misses }
# 3. the sweep, one video held out at a time
pokepipe review recall --all --no-misses --frames-dir data\reruns
```

Adopt a setting only if (a) the folds mostly choose the same one, (b) held out it finds
more cards on img-6081 / img-6084 / box-live without extra detections on any video, and
(c) the newest video stays the held-out one when you confirm it. Leave
`img-6054-graph` (the same footage as img-6054) out of any held-out run, or its twin
leaks into training: `--testset` and the five `data\reruns` folders already do. Then expose it as
detection defaults (`detect run` only has `--min-peak` today), and review the next
video blind (`REVIEW_MODE=shadow`) as the real held-out test before trusting it.
Extra detections feed auto-review, so a looser setting also needs `review replay`
on re-detected pulls; the reviews are keyed to the old `pulls.json` by index, so that
needs them re-mapped by card and time first (`recall.score` does the matching, not
wired into replay yet).

### Price finder (`pricefind/`, `pokepipe prices ...`)

New sets have no TCGplayer prices on pokemontcg.io for weeks, so their prices come from
the price sheet (`data/prices/<set>.csv`). The price finder proposes rows for it and
waits for a person: the second agent on the LangGraph engine, built like the recovery
agent. **Built 2026-12-08 offline (mocked sources, scripted model); not yet run against
the live API or Claude.**

- **Graph** (`graph.py`): `propose → check → approval ⏸ → write`. SQLite checkpoints in
  `data/graph/prices.sqlite`, thread `prices:<run_id>`; graph state is only the run id.
  The model is confined to `propose`. `approval` loops on `interrupt()` while any
  proposal is pending (like the pipeline's review node); `write` is the only place the
  sheet is written, and only approved rows. A crash in `propose` (API, network) marks
  the run failed and `prices resume` retries that node.
- **Targets** (`targets.py`): unpriced printings of a video's kept pulls
  (`prices find <slug>`, needs `collection.json`) or of a whole set (`--set`). Hits only
  by default (`collection.values.is_hit`), `--all` for the rest; rarest first, at most
  `PRICE_MAX_TARGETS` (30) per run.
- **Sources** (`sources.py`, `PriceSource` protocol, all mocked in tests):
  pokemontcg.io's live card record through `PokemonTCGClient.get_card_payload`
  (TCGplayer market/mid/low in USD per printing; Cardmarket trend/avg in EUR, split only
  reverse vs the rest), and `data/prices/quotes/<set>.csv` (card_id, variant, amount,
  currency, kind, source, as_of, url, note) for prices a person collected by hand (eBay
  solds, a listing). `--offline` / `PRICE_LIVE_LOOKUP=false` uses the quotes file only.
- **Tools** (`tools.py`, no model): `lookup_prices` (≤10 target cards per call, each
  card fetched once per run) numbers every quote `q1, q2, ...`; `rarity_prices` gives the
  set's priced cards of a rarity (median, range, top 5). `submit_proposals` ends the loop
  with `{card_id, variant, usd, confidence, reason, evidence: [quote ids]}` and skips.
- **Limits:** `PRICE_MAX_TURNS` (8) as a graph edge, `PRICE_MAX_USD` ($0.50) per run
  checked before every call; model `PRICE_MODEL` (`claude-opus-5-5`), effort medium,
  server-side fallbacks, same call shape as `recover/agent.py`.
- **Checks** (`checks.py`, before a person sees anything). Block: the printing is a
  target; one proposal per printing; positive USD in whole cents ≤ $5,000; cites quotes
  that exist and are about this card; at least one cited quote in **USD for this exact
  printing** (a EUR trend or the holo's price never becomes the reverse's price; no
  currency conversion); the price lies within the cited USD quotes (±15%); not ≥20× off
  the set's same-rarity median (reverse holos compared with reverse holos, ≥3 priced
  cards needed). Warn: ≥5× off that median, newest cited quote > 30 days old, low
  confidence. A blocked proposal is marked `rejected (checks)` with the reason, never
  dropped; targets the agent didn't address are listed as skipped.
- **Decisions** (`store.py`): `approve` (at the agent's price; refused for a
  check-rejected proposal), `edit --usd` (the person's own price, allowed even on a
  rejected one), `reject`. Then `prices resume` writes the sheet via `upsert_sheet`
  (replaces only the same printing). Row source: e.g. `tcgplayer via pokemontcg.io
  market (price-finder <run>, approved)`, as_of = the quote's date; an edited row says
  `set by hand (...)` with the decision date.
- **Files:** `data/prices/runs/<run_id>.json` (`PriceRun`: targets, every quote, tool
  calls, proposals with checks and decisions, turns, cost) and `data/prices/audit.jsonl`,
  append-only: started, proposed, checked, approved / edited / rejected, written (with
  any row it replaced), failed.
- Not done: no approval page (the CLI is the interface); the watcher doesn't start a run
  after collecting (it still logs unpriced hits); the cost goes to the run file, not
  the video's `costs.json`. The loop duplicates `recover/agent.py`'s ~60 lines and
  could become one shared helper.

## Commands

```bash
.venv\Scripts\activate
pokepipe cards sets --search "151"        # find a set id
pokepipe cards fetch sv3pt5               # checklist + images → data/sets/sv3pt5
pokepipe cards embed sv3pt5               # build GPU embeddings index
pokepipe cards match sv3pt5 photo.jpg     # sanity-check: top-5 matches for an image
pokepipe detect run video.mp4 --set sv3pt5 # → data/videos/<slug>/pulls.json + thumbs/
pokepipe detect layout <slug>             # re-run pack-slot / reverse-holo inference
pokepipe detect regroup <slug>            # merge repeat showings + regroup + layout
pokepipe detect moments <slug>            # box / tear / cards-out / Energy → series edit
pokepipe recover run <slug>               # agent: missed cards in short packs → recovered.json
pokepipe recover eval <slug>              # score it against hand-added pulls in review
pokepipe review serve                     # review page at http://127.0.0.1:8765
pokepipe review prefill <slug>            # copy reverse guesses onto pending pulls
pokepipe review status                    # progress per video (+ auto-review summary)
pokepipe review auto <slug> [--mode M]    # auto-review a video with no review yet
pokepipe review replay <slug>|--all       # score auto-review vs finished human reviews
pokepipe review replay --all --off        # score fully automatic review: cards vs yours
pokepipe review fit [--save]              # calibrate confidence on human reviews
pokepipe review fit --heldout [--testset] # leave-one-video-out: is a refit safe on new footage?
pokepipe review recall --all [--what-if]  # detector recall vs finished reviews, each miss explained
pokepipe review recall --all --frames-dir data/reruns   # held-out threshold sweep on dumped frames
pokepipe review export-testset --all      # freeze finished reviews into tests/fixtures
pip install -e .[ocr]                     # corner OCR extra (opt-in, CPU by default)
pokepipe ocr check                        # OCR engine loads + reads a rendered line
pokepipe ocr read <slug>                  # corner OCR of every pull → corner_reads.json
pokepipe ocr eval <slug>                  # vs your review + auto-review replay → ocr_eval.json
pokepipe ocr sets <slug>                  # which set(s) the corner reads point to
pokepipe watch redo <slug>                # after fixing a finished review: redo changed posts
pokepipe narrate captions <slug>          # (re)write posts/<n>/caption.txt for TikTok
pokepipe tiktok login                     # once: sign in (token in data/tiktok/, gitignored)
pokepipe tiktok draft <slug> [-p N]       # send rendered posts to the TikTok inbox as drafts
pokepipe tiktok status <slug>             # TikTok's status for each sent draft
pokepipe preflight --set <id> --videos 3  # before a recording day
pokepipe collection apply <slug>          # add a finished review → collection.json
pokepipe collection status sv3pt5         # master-set progress by rarity
pokepipe collection missing sv3pt5 --variant reverse
pokepipe collection add sv3pt5 sv3pt5-25 --variant reverse   # cards owned already
pokepipe collection value <slug>          # price every pull → values.json (P/L input)
pokepipe collection cost add <slug> "Elite Trainer Box" 49.99 [--qty 2] [--currency EUR --usd-rate 1.08] [--store X] [--date 2026-11-10]
pokepipe collection cost list <slug>      # what was recorded (ids for remove)
pokepipe collection cost remove <slug> <id>
pokepipe collection pnl <slug>            # value pulled − cost for one video (private)
pokepipe collection pnl [--series sv3pt5] [--name main]   # per series (set), with totals
pokepipe prices find <slug> | --set <id>  # agent proposes price-sheet rows, checks, waits
pokepipe prices pending                   # price runs waiting for your approval
pokepipe prices show <run>                # proposals, evidence, check results
pokepipe prices approve <run> 1 3 | --all # approve at the proposed price
pokepipe prices edit <run> 2 --usd 12.50  # approve at your own price
pokepipe prices reject <run> 4            # write nothing for it
pokepipe prices resume <run>              # write approved rows to data/prices/<set>.csv
pokepipe narrate plan <slug> --posts "1-3, 9, 10-12"  # packs per post (omit = suggest)
pokepipe narrate script <slug> [-p 2]     # Claude writes each post's voiceover (+ critic)
pokepipe narrate critique <slug> [--all]  # free: check scripts on disk against the critic
pokepipe narrate voices                   # list ElevenLabs voices → ELEVENLABS_VOICE_ID
pokepipe narrate voice <slug> [-p 2]      # synthesise (cached, budget-checked)
pokepipe narrate cost <slug>              # spend so far vs the per-video budget
pokepipe render post <slug> [-p 1]        # → posts/<n>/post.mp4 (1080x1920)
pokepipe watch run                        # inbox watcher + review page, end to end
pokepipe watch run --engine graph         # same, as a checkpointed LangGraph graph
pokepipe watch run --lan                  # + control room reachable from phones (code)
pokepipe ui code                          # the access code phones sign in with
pokepipe watch status                     # where every video is
pokepipe watch retry <slug>               # resume a failed video at its failed stage
pokepipe live run --set me6 --format dshow --input "video=OBS Virtual Camera"  # overlays at 127.0.0.1:8820
pokepipe live run --set me6 --replay video.mp4 [--speed 0] [--chat console]  # same, from a file
pokepipe live run --set me6 --input ... --chat tiktok --tiktok-user @you  # + TikTok chat
pip install -e .[tiktok-live]             # TikTok LIVE chat reader (unofficial, optional)
pip install -e .[twitch]                  # Twitch chat (official API, EventSub WebSocket)
pokepipe live twitch-login                # once: sign in with a code at twitch.tv/activate
pokepipe live twitch-status               # who live chat is signed in as, and its scopes
pokepipe live run --set me6 --input ... --chat tiktok,twitch   # both chats at once
pokepipe live run --set me6 --input ... --obs --obs-record --obs-clips   # + OBS recording, hit clips
pokepipe live run --set me6 --input ... --cohost   # + AI co-host line per hit (≤ LIVE_COHOST_MAX_USD)
pokepipe live handoff <session>           # after the stream: recording → watcher, dock fixes → review
pokepipe live apply-fixes <slug>          # dock fixes → review, for a video run by hand
pokepipe live demo <slug> [--speed 4]     # rehearse: a reviewed video through the overlays, no GPU
pokepipe preflight --live --set me6 --chat tiktok,twitch --obs --cohost   # before going live
pokepipe live devices                     # capture devices ffmpeg sees (Windows)
pokepipe live summary <session>           # what a finished session named on stream
pokepipe mcp serve                        # read-only MCP server (stdio) for Claude Desktop
pokepipe mcp serve --http                 # same over streamable HTTP, 127.0.0.1:8811/mcp
pokepipe mcp call missing_cards set_id=sv3pt5 rarity=hits  # one tool, no chat client
pytest                                    # unit tests (no network, no GPU)
pytest -m gpu                             # GPU/model tests
ruff check src tests
```

## Conventions

- Type hints everywhere; Pydantic v2 for anything serialised to disk.
- Pure logic separated from I/O so it is unit-testable; network calls go through
  one client class; the embedding model sits behind the `Embedder` protocol so
  tests use a deterministic fake.
- No network or GPU in default `pytest`. Mark real-model tests `@pytest.mark.gpu`.
- Secrets (`POKEMONTCG_API_KEY`, `ANTHROPIC_API_KEY`, `ELEVENLABS_API_KEY`) come
  from env / `.env`, never committed.
- pokemontcg.io is free but flaky (intermittent 502s) — always retry with backoff.
  An API key is optional and only raises rate limits.
- Prefer small, well-named modules over clever code; docstrings explain *why*.

## Open decisions (revisit at the relevant stage)

- Stage 2: CLIP zero-shot on raw scans vs. adding augmented reference views vs.
  a light fine-tune — measure on real footage first.
- Stage 5: narration uses `claude-opus-5-5` (≈ $0.04 per post). Revisit only if
  cost matters, by measuring script quality against a cheaper model.
- Stage 9: platforms. Twitch was chosen second (official free chat, a bot can post;
  dual-format vertical + horizontal in one stream since 2026-06 via Enhanced
  Broadcasting + Aitum Vertical; a large Pokémon TCG category). YouTube would be third:
  vertical lives reach the Shorts feed, but chat needs OAuth and costs quota.
- Creator profiles: per-creator style guide, voice, intro and collection, kept out
  of the public repo (profile *system* in code, profile *contents* gitignored).
