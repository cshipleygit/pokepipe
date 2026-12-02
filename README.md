<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/brand/logo-light.png">
    <img alt="pokepipe" src="docs/brand/logo-light.png" width="420">
  </picture>
</h1>

[![CI](https://github.com/cshipleygit/pokepipe/actions/workflows/ci.yml/badge.svg)](https://github.com/cshipleygit/pokepipe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

**Turn a raw Pokémon TCG pack-opening video into narrated, edited vertical shorts,
locally, for under $1 per video.**

Used for a real channel: 4 videos, 280 cards, and 7 posts sent to TikTok drafts and
published.

pokepipe watches the footage, recognises every card on a local GPU, sends a Claude agent
to look for any card detection missed, lets you confirm the results in a small review
page, tracks your master-set progress and what your pulls are worth, writes and voices a
script that a critic checks against the facts and the footage before it's kept,
and renders 1080×1920 posts: a cold open (a pack tear, the post's best hit blurred, a
stats card), then the box opening and each pack's tear as quick cuts with their real
sound, packs that run card to card, zooms that follow the card, price tags and sound
effects on the hits. It takes phone footage and taller TikTok LIVE recordings, Elite
Trainer Boxes, sleeved packs and booster boxes, and series that run across several
recordings. Finished posts are sent straight to your TikTok drafts.

<p align="center">
  <img src="docs/demo-v2.gif" alt="A pulled Illustration Rare: the card is recognised, zoomed and labelled, with the master-set bar counting up" width="300">
</p>
<p align="center"><sub>Three seconds of a rendered post, in the default theme: the pull is recognised,
zoomed and labelled, and the master-set bar updates.</sub></p>

## Highlights

- **Measured against human labels.** On four creator videos (280 cards, every one
  confirmed by a person) the local detector reaches **92.9% recall at 99.2% precision**;
  with the recovery agent, **98.9%**. See [Results](#results).
- **An agent only where it earns its keep.** CLIP finds most cards. A Claude agent
  (LangGraph tool loop) works only on packs that came up short, with local GPU tools, and
  sends no video frames to the model. **17 suggestions, 17 correct**, at about $0.13–$0.33
  a video. See [Agent for the gaps](#engineering-notes).
- **Evaluation built into the repo.** Finished human reviews are frozen as test
  fixtures and CI replays the auto-reviewer against them, failing if its silent errors
  rise above a baseline of zero. `recover eval`, `review replay` and `narrate critique`
  score each AI component. See [Measuring the AI parts](#measuring-the-ai-parts).
- **A critic that checks the LLM against the footage.** Scripts are checked for timing,
  spoilers and wrong facts, then rewritten. 7 of 8 earlier drafts broke a rule; all 4
  scripts kept in a live run passed.
- **Hard cost guardrails.** Every paid call is logged and checked against a **$1 per
  video** cap before it runs. Vision and matching stay on the local GPU.
- **Two orchestration engines over one set of idempotent stages:** a small state machine,
  and a LangGraph graph with SQLite checkpoints and review as an `interrupt()`.
- **In real use.** Posts go straight into the channel's TikTok drafts. **7 posts from 4
  videos** have been sent that way and published. See [TikTok drafts](#tiktok-drafts).
- **Honest about what failed.** Recall is lower on the newest footage, OCR lost to CLIP,
  and a CI deadlock took 13 pushes to find. See [What didn't work](#what-didnt-work).

## How it works

```mermaid
flowchart LR
    V[opening.mp4] --> D["2 · Detect<br/>CLIP on GPU"]
    C["1 · Card data<br/>pokemontcg.io + embeddings"] --> D
    D -->|pulls.json| A["2b · Recover<br/>Claude agent, local tools"]
    A -->|recovered.json| R["3 · Review<br/>local web page"]
    R -->|review.json| K["4 · Collection<br/>master-set progress"]
    K -->|collection.json| N["5 · Script + voice<br/>Claude + ElevenLabs"]
    N -->|script + voice.json| E["6 · Render<br/>ffmpeg, NVENC"]
    E --> P[post.mp4 ×N]
    P -->|"Content Posting API<br/>(inbox upload)"| T["8 · TikTok drafts<br/>caption.txt + draft in the app"]
    U["Phone upload<br/>control room"] -.-> W["7 · Watch folder<br/>runs stages 2 to 6"]
    W -.-> D
```

| Stage | What it does |
|---|---|
| **1 · Card data** | Fetches any set's checklist and hi-res scans, and builds a CLIP embedding index on the GPU. |
| **2 · Detect** | Samples frames, scores a grid of card-shaped crops per frame in one batched GPU pass, groups confident votes into reveals and reveals into packs, and infers reverse holos from pack slot order. Then finds the moments worth editing around: the box opening, each pack's tear (by sound), where its cards start (the basic Energy) and hits being sleeved, whether held up again later or sleeved straight after the reveal. |
| **2b · Recover** | A Claude agent (LangGraph tool loop) works through every pack that came up short. It rescans the gaps on the GPU and uses the pack's slot order to settle near-ties, then suggests the missing cards for review. Only scores and names reach the model, never frames. |
| **3 · Review** | An auto-reviewer confirms every pack the evidence settles (complete, fits the slot layout, every card clear of its runner-up) and leaves only exceptions, each with a reason. A local page (FastAPI, vanilla JS) handles those: keep, reject or correct each pull, with the video jumping to every card. `review replay` scores the auto-reviewer against finished human reviews and `review fit` calibrates detection confidence on them. |
| **4 · Collection** | Master-set tracking (every printing), marking which pulls are new and the progress after each pack, plus what each pull is worth (TCGplayer market price per printing) as the input for profit/loss. |
| **5 · Script + voice** | You choose which packs form each post; a video that continues an earlier recording's series can carry on its part numbers ("Part N of M"). Claude writes a script from computed facts only, with viewer prompts and a first line of 8 words or fewer that teases the cold open's blurred card without naming it (on a booster box, the hook is about the box). Every post stands alone: pack numbers start again at 1, and the outro points to the next part. A critic checks every draft for timing against the footage, spoilers, wrong facts and style, and sends failing drafts back for a rewrite. ElevenLabs voices it with per-word timings. |
| **6 · Render** | Vertical cuts paced by the narration. Each post opens cold: the tear of the pack the best card comes from, that card framed close and heavily blurred (with its price as a question when it's worth $5 or more), then an animated stats card counting up packs opened so far and master-set progress, each with its own synthesised sound. Then quick clips of the box and every tear with their own sound, packs card to card with fumbles cut, zooms that track the card, sleeving clips and an end recap. The post that opens a booster box skips the tear and blurred hit and shows off the box instead: longer box shots, sped up, with the stats card over them. Footage taller than 9:16 (a TikTok LIVE recording) is cropped to full width and follows the card up and down. Word-by-word captions, price tags, synthesised sound effects and a progress bar, with each spoken line on its card; a long rarity label splits over two lines and its price tag moves down. |
| **7 · Watch folder** | Drop a video in and it runs end to end, pausing only for your review. Resumable, with failures recorded and retryable. Two engines: a small state machine (default), or a LangGraph state graph with SQLite checkpoints and review as an `interrupt()` (`--engine graph`). |
| **8 · TikTok drafts + control room** | `tiktok draft` sends each rendered post to the account's TikTok inbox through the Content Posting API (Login Kit with PKCE, file upload in chunks, tokens refreshed automatically, one send per post). A caption to paste is written beside each post. A phone-friendly control room accepts resumable video uploads and shows every job. In use: 7 posts from 4 videos, sent and published. |

## Results

The headline numbers are the four-video results below. The two tables after them are
the earlier calibration runs.

### Across four reviewed creator videos (280 cards)

Every card was confirmed by a person in the review page, so these are measured against
human labels, not the pipeline's own output. Two of the videos (a 30-card clip and a
12-pack booster box) came after the thresholds were set.

| | |
|---|---|
| Detector alone: precision | **99.2%** (260 of 262 detections right, 2 rejected) |
| Detector alone: recall | **92.9%** (260 of 280; 20 missed) |
| Detector + recovery agent: recall | **98.9%** (277 of 280) |
| Agent suggestions | 17 correct, **0 wrong**, $0.13–$0.33 per video |
| Auto-review silent errors | **0** (it confirms only what the evidence settles) |

| Video | Cards | Detector recall | After agent |
|---|---|---|---|
| Elite Trainer Box, 9 packs | 90 | 97% | 100% |
| Short clip, 3 packs | 30 | 87% | 100% |
| Booster box, 12 packs | 120 | 89% | 97.5% |
| Short clip, 4 packs | 40 | 100% | 100% |

Recall was lower on the newest footage than on the video the thresholds were tuned on,
which is the generalisation gap to expect from one camera and one room. The agent missed
3 cards on the booster box, one of them a second copy of a card already in its pack.
Auto-review is deliberately cautious: it confirmed about a third of cards on its own and
sent the rest to a person, nearly all of which (187 of 189) it had already got right.

*Four videos are still not a benchmark. Thresholds were calibrated on the first footage,
and other cameras, rooms and lighting may need recalibrating (see
[Limitations](#limitations)).*

### Calibration run: a third-party opening of *151*

One 10.6-minute 1080p60 opening of 12 packs (120 cards), used to set the thresholds:

| | |
|---|---|
| Cards found | **120 / 120** (12 packs × 10), 0 false positives |
| Detection time | **89 s** on an RTX 3060 |
| Reverse holos inferred from pack order | 22, verified against the pack layout |
| 45-second post | rendered in **39 s**, all 9 voice lines within 0.1 s of their card |
| API cost | about **$0.20 per 45 s post** (script ≈ $0.04, voice ≈ $0.16) |

### First run on a creator's footage

A 16-minute vertical 4K HDR iPhone opening of a *Delta Reign* Elite Trainer Box
(9 packs, 90 cards), as first measured (86 of 90 found; a later re-run counts 87, the 97%
above):

| | |
|---|---|
| Cards found | **86 / 90**; the 4 misses are understood (near-identical art, a borderline frame, a reverse-holo copy merged as a repeat) |
| Missed cards recovered by the agent | **3 / 3** of those the reviewer had to add by hand, **0** wrong suggestions; 5 turns, **$0.13** |
| Decode | 0.9× → **6.6× real time** with NVDEC; whole video about 4 min including CLIP |
| Moments found automatically | 9/9 pack tears and Energy starts, 4/4 box shots, 3/3 sleeved hits |
| Output | two 90 s posts; in-pack jump cuts 27 → 3 and 39 → 1, every voice line on its card |

## Engineering notes

The decisions that mattered, most of them backed by a measurement:

- **Match the whole card, not CLIP's centre crop.** OpenCLIP's default preprocessing
  crops cards to their middle square, dropping the name bar and attack text. Squashing
  the whole card (references and frame crops alike) took a synthetic benchmark from
  87.9% to 92.8% top-1, and real-video recall from 114 to 120 cards.
- **Batched GPU cropping.** Each frame becomes up to 30 candidate crops via a single
  `torchvision.ops.roi_align` call, so frames never leave the GPU. Exact cosine search
  over a few hundred cards needs no ANN library.
- **Thresholds from data.** Per-frame scores were dumped and plotted. Genuine reveals
  peak at 0.80–0.89 cosine, while sealed product, hands and code cards stay below 0.71.
  The segmenter's thresholds sit in that gap.
- **Domain knowledge beats pixels for reverse holos.** CLIP can't see a reverse-holo
  pattern (same card, same art), but unshuffled packs follow a fixed slot order. A
  conservative layout matcher marks slots 8–9 and refuses to guess on shuffled packs.
- **OCR evaluated, not adopted (yet).** Reading the set code and number from the
  card's corner got 97/120 right and ran 5× slower than CLIP. It's planned as a set
  detector and tie-breaker rather than the main identifier.
- **Grounded LLM output.** The script model (`claude-opus-5-5`, structured output via
  Pydantic) sees only computed facts. Every line must anchor to a real pull id, so it
  can't invent cards, and stage 6 can time each line to its reveal.
- **Narration-driven pacing.** The edit is cut into regions at each card a line is
  about. Quiet regions speed up, talky ones slow down (never below 1×), and the
  scriptwriter is told each card's screen time in advance. That took a test post from
  58 s with a 7 s freeze to 45.2 s with every line on its card.
- **Cost guardrails.** Every paid call is logged, a pre-call budget check refuses to
  exceed $1 per video, and TTS audio is cached by content hash so re-renders are free.
- **Human-in-the-loop as data.** Detection output is never edited. Review decisions are
  stored separately, so the pair forms labelled data for recalibration.
- **Sound finds the tears.** Zero-shot CLIP prompts ("tearing a booster pack") fired on
  almost every frame, because the opener's display of boxes sits behind every shot.
  High-passed audio didn't: tearing foil is -25 to -40 dB in an otherwise quiet room.
  The last crinkle before each pack's basic Energy is its tear and then the cards coming
  out, and that Energy (already in the index as a decoy) is where its cards start.
- **Cut on recognition, not margins.** Padding each card's shot by a few tenths of a
  second was exactly when the next card's edge peeked out. Shots now start and end where
  each card is recognised; the slide between two cards plays through in about 0.12 s,
  and only real fumbles are cut.
- **Zooms that track the card.** Detection boxes are grid cells, too rough to frame a
  card. During each zoom the known card is re-found 5×/s by a coarse-to-fine box search
  against its own embedding (preferring the largest near-best box, since CLIP rates the
  artwork alone about as high as the whole card), then smoothed and widened wherever the
  card would be clipped.
- **A cold open before the product.** Sealed-box shots give someone scrolling past no
  reason to stay, so every post opens on what they came for and hides it: the tear of
  the pack the best card comes from (the most valuable hit, else the rarest), that card
  blurred so heavily it can't be recognised, then a stats card. The script writer is
  told what's on screen, so the first line teases the card without naming it, and the
  reveal stays where it happens in the pack. `COLD_OPEN=false` turns it off.
- **Crop tall footage, don't stretch it.** The 9:16 crop used to take the full height
  and only move sideways, which suits phone and landscape footage. A TikTok LIVE
  recording is taller than 9:16 (720x1440), so the whole frame was stretched to
  1080x1920 and cards came out about 12% too wide. The crop is now the largest 9:16
  rectangle that fits: full width on tall footage, following the card up and down.
- **Every post stands alone.** A booster box can run over several posts and more than
  one recording, and a pack count for the whole box means nothing to someone watching
  one part. Pack numbers start again in each post, the script is never told how many
  packs the video holds, and the outro points to the next part without promising it has
  "the rest of the packs". A series can carry its part numbers across recordings.
- **Agent for the gaps, not the whole job.** CLIP finds most cards. A Claude agent
  only looks at packs that came up short, using local tools: a pack overview, a GPU
  rescan of a window with loose thresholds, and a check of whether a candidate fits the
  pack's slot order. On *Delta Reign* that settled an Uncommon-vs-Illustration-Rare
  near-tie (lead 0.009) and found a reverse-holo copy that had been merged as a repeat.
  The turn limit is an edge in the graph, the budget is checked before every call, and
  every suggestion still goes through human review.
- **Writer ⇄ critic for scripts.** Free deterministic checks (timing against each
  card's screen time, spoilers, pack numbers, cards not in the post, wrong rarities,
  "new" vs "duplicate" claims) plus an optional style-guide judge. A failing draft goes
  back with every problem listed, up to two rewrites, and the best attempt is kept. Run
  over the scripts already on disk (`narrate critique`), the checks found 7 of 8 earlier
  drafts broke at least one rule. Live on *Delta Reign* (2 posts, run twice): 3 of 4
  first drafts had a problem, mostly overrunning the final shot's footage; all 4 kept
  scripts passed, after at most one rewrite, at $0.09–0.18 per post.
- **LangGraph where it earns its place.** The watch pipeline can run as a state graph:
  a SQLite checkpointer (one thread per video) resumes a crash or failed stage at the
  node that didn't finish, and review is a real `interrupt()` resumed with
  `Command(resume=True)`. Both engines share the same idempotent stage functions and
  `job.json` status view.
- **Nothing to license.** Sound effects are synthesised with numpy, and every on-screen
  graphic is drawn in code.

## Quick start

Requires Python 3.12, [ffmpeg](https://ffmpeg.org/) on `PATH` (with libass), and an
NVIDIA GPU for detection. Tested on Windows 11 with an RTX 3060.

```bash
git clone https://github.com/cshipleygit/pokepipe && cd pokepipe
python -m venv .venv
.venv\Scripts\activate                      # macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
copy .env.example .env                      # then add your API keys
```

Keys: `ANTHROPIC_API_KEY` (script), `ELEVENLABS_API_KEY` + `ELEVENLABS_VOICE_ID`
(voice). Detection, review and collection tracking need no keys.

## Usage

**The easy way: a watch folder.** Start it once and leave it running:

```bash
pokepipe watch run          # watcher + review page at http://127.0.0.1:8765
```

Drop a video into `data/inbox/<set_id>/` (e.g. `data/inbox/sv3pt5/`). It's taken in
once it finishes copying, and card data is fetched if the set is new. Detection and
moment-finding then run and the job waits for you. On the review page, confirm the
cards and, on **Finish**, choose which packs go into each post. Collection, valuation,
scripts, voice and render then run on their own; any hit without a price is logged so
you can add it to `data/prices/<set_id>.csv` (see below). `pokepipe watch status` shows where every video is;
`pokepipe watch retry <slug>` resumes a failed one.

**Auto-review.** `REVIEW_MODE` decides how much of review is yours. The default,
`shadow`, changes nothing you see: you review as normal while the auto-reviewer's
decisions are recorded in `auto_review.json`. `pokepipe review replay --all` then
shows, per finished review, what it would have confirmed, what it would have asked
you, and every **silent error** (something it confirmed that you changed). Once
replay stays at zero silent errors over several videos, switch to `exceptions` (the
run only pauses for what's left; a clean video goes straight to render) and later
`off`. `pokepipe review fit --save` learns a confidence cut-off from your reviews.

`pokepipe review export-testset --all` freezes finished reviews (JSON only) into
`tests/fixtures/`, so every test run replays auto-review against real decisions.

Each rendered post gets a `caption.txt` beside it, ready to paste into TikTok: the
hook, the best pulls with prices, master-set progress, "Part 1 of 3" and hashtags.
Add your own hashtags or a footer in `data/brand/caption.json` (not committed).

**What was opened.** The opening shots assume an Elite Trainer Box. For anything else,
`pokepipe detect product <slug> sleeved` (sleeved booster packs) or
`pokepipe detect product <slug> booster_box` (a 36-pack display box) says so, with an
optional `--note` read to the script writer as is, and `--hero`, `--seal`, `--open`
and `--packs` (seconds, `START-END`) to set the box shots by hand. The post that opens
a booster box skips the tear and blurred hit: its box shots are held longer and sped
up, with the stats card over them, and the script's hook is about the box. Re-run
`narrate script` and `render post` afterwards.

**A series across recordings.** A box opened over two recordings can stay one series.
Set `parts_total` in the second video's `posts.json` (written by `narrate plan`) and
`part` on each of its posts: the stats card, the script's facts, the outro and
`caption.txt` then say "Part N of M", and the writer is told the post picks up where
the last part left off.

### TikTok drafts

`pokepipe tiktok login` (once) and `pokepipe tiktok draft <slug>` send finished posts
straight to your TikTok inbox as drafts: open the notification in the app, paste the
caption, post. Needs a TikTok developer app (Sandbox mode is enough) with Login Kit and
the Content Posting API; set `TIKTOK_AUTO_DRAFT=true` to send drafts after every render.

This is in real use: **7 posts from 4 videos** have gone from a rendered file to the
channel's own TikTok drafts this way and been published. The drafts land in the real
account, not a test environment. It works from a Sandbox developer app with that account
registered as a target user, so it needs no TikTok app review, and you still add the
caption and press post yourself. Each post records its send in `tiktok.json`, so one is
never sent twice.

### Control room and recording-day tools

`pokepipe watch run --lan` also serves a phone-friendly control room, so a video can be
uploaded from a phone and every job followed from the couch. Uploads are resumable
8 MB chunks, so a dropped connection carries on where it stopped. The review page stays
on loopback only. Anything off the machine signs in with an access code (hashed session
tokens, lockout after repeated wrong tries), and every write needs a CSRF header.

Before a recording day, `pokepipe preflight --set <id> --videos 3` checks the GPU,
ffmpeg, API keys, ElevenLabs characters left, card data and disk space. While
`watch run` is going you get a Windows notification when a review is waiting or posts
are ready. Fixed a card after the posts rendered? Finish the review again, then
`pokepipe watch redo <slug>` re-makes only the posts that changed.

`pokepipe watch run --engine graph` runs the same pipeline as a LangGraph graph
(checkpoints in `data/graph/`), with the missed-card agent before review.

**Or stage by stage:**

```bash
# 1. Card data for the set you opened (once per set)
pokepipe cards sets --search "151"
pokepipe cards fetch sv3pt5 && pokepipe cards embed sv3pt5

# 2. Detect pulls, then the box / tear / Energy / sleeving moments for the series edit
pokepipe detect run opening.mp4 --set sv3pt5
pokepipe detect moments <video-slug>
pokepipe detect product <video-slug> booster_box   # optional: etb (default) | sleeved | booster_box
pokepipe recover run <video-slug>          # optional: agent looks for missed cards

# 3. Review in the browser (http://127.0.0.1:8765)
pokepipe review serve

# 4. Update your collection, and price the pulls (→ values.json, for P/L)
pokepipe collection apply <video-slug>
pokepipe collection status sv3pt5
pokepipe collection value <video-slug>

# 5. Plan posts, write and voice the scripts
pokepipe narrate plan <video-slug> --posts "1-3, 9, 10-12" --seconds 45
pokepipe narrate script <video-slug>        # writer ⇄ critic; posts/<n>/critique.json
pokepipe narrate voice <video-slug>

# 6. Render
pokepipe render post <video-slug>          # → data/videos/<slug>/posts/<n>/post.mp4
```

Every stage reads and writes JSON under `data/`, so any step can be re-run or
inspected on its own. Run `pokepipe <stage> --help` for all options.

### Measuring the AI parts

Each AI component has a command that scores it against decisions a person made, so
claims in this README can be re-run:

| Command | What it scores |
|---|---|
| `pokepipe recover eval <slug>` | The missed-card agent: recall and precision against every missed card a person confirmed, plus its turns and cost. |
| `pokepipe review replay --all` | The auto-reviewer against finished human reviews: what it would have confirmed, what it would have asked, and every **silent error**. |
| `pokepipe review fit` | Fits a confidence cut-off on human labels and shows how many wrong pulls each threshold would let through. |
| `pokepipe narrate critique <slug> --all` | Runs the script checks over every script on disk, with no API calls. |

The replay also runs in the test suite, and so in CI. `tests/fixtures/reviews/` holds a
finished review (JSON only, no footage; the Delta Reign box so far) and `baseline.json`
records the allowed number of silent errors, currently zero. A change that makes
auto-review confirm a wrong card fails the build. `SCRIPT_CRITIC=false` turns the critic
off.

**Prices.** Market prices come from pokemontcg.io (TCGplayer) once it has them; a
brand-new set can take a few weeks. Until then, or to use your own numbers, list them in
`data/prices/<set_id>.csv` with columns `card_id,variant,usd,source,as_of` (variant is
`normal`, `holo` or `reverse`). The sheet wins over the API.

**Make it yours:** edit [`config/style.md`](config/style.md) (the narration style
guide), choose a voice with `pokepipe narrate voices`, and optionally drop a branded
intro at `config/intro.mp4`. `render post --no-narration` renders the edit alone, with
the source audio and no API spend.

**Render settings** (in `.env`): `COLD_OPEN=false` drops the cold open (and the
booster-box opener's stats card). `SOURCE_AUDIO=false` mutes the recording's own sound
in every shot (for example a LIVE where the opener talks to chat the whole time), and
each tear gets the synthesised rip instead.

## Project layout

```
src/pokepipe/
  cards/        stage 1  API client, cache, CLIP embedder, GPU index, price book
  detection/    stage 2  frame sampler, GPU matcher, segmenter, packs, slot layouts,
                         moments (box, tears, Energy starts, sleeving: sound + vision)
  recover/      stage 2b missed-card agent: evidence tools, LangGraph tool loop, eval
  review/       stage 3  FastAPI app, edit rules, static UI
  collection/   stage 4  master-set model, per-video contributions, values (P/L input)
  narration/    stage 5  post planning, Claude scripts, writer ⇄ critic loop, ElevenLabs,
                         budget
  render/       stage 6  edit timeline, pacing, cold open, card tracking, zoom paths,
                         captions, default theme, sound effects, ffmpeg
  watch/        stage 7  inbox intake, resumable job state machine, watcher loop
  graph/        stage 7  the same pipeline as a checkpointed LangGraph state graph
  control/      stage 8  phone-friendly control room: resumable uploads, job status
  tiktok/       stage 8  Login Kit (PKCE) + Content Posting API draft uploads
  preflight.py           recording-day checks: GPU, ffmpeg, keys, quota, disk
tests/          pytest; APIs mocked, no GPU needed except tests marked `gpu`
config/         style guide (and optional intro clip)
```

Design notes for each stage, with calibration data, are in [CLAUDE.md](CLAUDE.md).

## Testing

```bash
pytest            # ~280 tests: no network, no GPU (a few render tiny clips with ffmpeg)
pytest -m gpu     # real CLIP model on CUDA
ruff check src tests
```

CI runs the CPU suite and lint on every push.

## What didn't work

- **Recall did not carry over to new footage.** 97% on the video the thresholds were
  tuned on, 89% on the newest. More labelled videos, not more tuning, is the fix.
- **OCR as the main identifier.** Reading the set code and number from the card's corner
  got 97 of 120 right and ran 5× slower than CLIP, so it is kept as a future tie-breaker.
- **Zero-shot CLIP for sound-like events.** Prompts such as "tearing a booster pack"
  fired on almost every frame. High-passed audio worked where vision did not.
- **Centre-cropped embeddings.** OpenCLIP's default dropped the name bar and attack text.
  Matching the whole card lifted recall from 114 to 120 cards on the calibration video.
- **Guessing reverse holos on shuffled packs.** The layout matcher refuses to guess when
  the order doesn't fit, and review handles those packs.
- **A CI deadlock that took 13 pushes to find.** ffmpeg 8.0 on the runner hung on any
  sped-up clip whose audio ran through the same command as the video. A probe on the
  runner isolated it. The fix splits each clip into picture, sound and a stream-copy
  mux, bounds every audio pad, closes stdin and times each run out, and `pytest-timeout`
  makes any future hang fail by name.

## Limitations

- **Calibrated on a few videos.** Detection thresholds and the moment rules (sound
  levels, sleeve timing) come from the first openings, so check `pulls.json` and
  `moments.json` on new footage. Talking, music or a noisy room would break the
  sound-based tear detection.
- **Pack layouts:** slot order is defined for Scarlet & Violet (verified on *151*) and
  Mega Evolution (verified on *Delta Reign*). Shuffled packs get no reverse-holo
  guesses (review handles them).
- **New sets** may lack API price data for a few weeks: printings then come from a
  rarity rule (master-set totals approximate) and prices from your price sheet.
- **Detection needs an NVIDIA GPU.** It can run on CPU, but slowly.

## Roadmap

**Shipped recently:** auto-review with a replay harness and a CI ratchet, the recovery
agent and its eval, the writer ⇄ critic loop, the LangGraph engine with checkpointed
review, the phone control room, TikTok drafts, the cold open, TikTok LIVE footage,
booster-box openers and series that span recordings.

**Next, in order:**

1. **Close the generalisation gap.** Detector recall fell from 97% on the footage it was
   tuned on to 89% on the newest. Refit the confidence cut-off on all four labelled
   videos, keep a held-out video for every change, and freeze the other three reviews
   into the test fixtures (only one is there today).
2. **Raise auto-review coverage without silent errors.** It confirms about a third of
   cards on its own and nearly everything it asks about was already right. Add a vision
   check on ambiguous crops and corner-OCR as a tie-breaker, then move the default from
   `shadow` to `exceptions` once replay stays at zero across more videos.
3. **Teach the agent the cases it missed.** Telling a reverse-holo copy from a repeat
   showing (one of the three booster-box misses was exactly that), and a corner-OCR tool
   for near-identical art.
4. **Set auto-detection** from the card's corner text, so a video no longer needs `--set`
   and one video can mix sets.
5. **Profit/loss:** record what each product cost and report value pulled minus cost per
   video and across a series (`values.json` is the input).
6. **More agents on the same graph:** a price finder that proposes rows for the price
   sheet and waits for approval, and an MCP server exposing collection status to chat
   clients.
7. **TikTok analytics in the control room**, and creator profiles (style guide, voice,
   intro and collection per creator).

## Disclaimer

pokepipe is an unofficial fan project. It is not affiliated with, endorsed by or
sponsored by Nintendo, The Pokémon Company, Creatures or GAME FREAK. Pokémon and card
names are trademarks of their respective owners. Card data and images come from the
[Pokémon TCG API](https://pokemontcg.io) and are cached locally, never redistributed by
this repository. Only render footage you own or have rights to.

## License

[MIT](LICENSE) © 2026 Chance Shipley
