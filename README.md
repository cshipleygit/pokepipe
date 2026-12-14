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

Used for a real channel: 5 videos, 520 cards, and 13 posts sent to TikTok drafts.

pokepipe watches the footage, recognises every card on a local GPU, sends a Claude agent
to look for any card detection missed, lets you confirm the results in a small review
page, tracks your master-set progress and what your pulls are worth, writes and voices a
script that a critic checks against the facts and the footage before it's kept,
and renders 1080×1920 posts: the box opening and each pack's tear as quick cuts with
their real sound, packs that run card to card, zooms that follow the card, price tags
and sound effects on the hits. Finished posts are sent straight to your TikTok drafts.

<p align="center">
  <img src="docs/demo-v2.gif" alt="A pulled Illustration Rare: the card is recognised, zoomed and labelled, with the master-set bar counting up" width="300">
</p>
<p align="center"><sub>Three seconds of a rendered post, in the default theme: the pull is recognised,
zoomed and labelled, and the master-set bar updates.</sub></p>

## Highlights

- **Measured against human labels.** On five creator videos (520 cards, every one
  confirmed by a person) the local detector reaches **93.5% recall at 99.0% precision**;
  with the recovery agent, **98.8%**. See [Results](#results).
- **An agent only where it earns its keep.** CLIP finds most cards. A Claude agent
  (LangGraph tool loop) works only on packs that came up short, with local GPU tools, and
  sends no video frames to the model. **28 suggestions, 28 correct**, at about $0.13–$0.53
  a video. See [Agent for the gaps](#engineering-notes).
- **Evaluation built into the repo.** Finished human reviews are frozen as test
  fixtures and CI replays the auto-reviewer against them, failing if its silent errors
  rise above a baseline of zero, if the fully automatic mode gets more cards wrong
  than it does today, or if a confidence refit would have let a wrong pull through on
  a video it was not fitted on. `recover eval`, `review replay` and `narrate critique`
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
| **2 · Detect** | Samples frames, scores a grid of card-shaped crops per frame in one batched GPU pass, groups confident votes into reveals and reveals into packs, and infers reverse holos from pack slot order. Then finds the moments worth editing around: the box opening, each pack's tear (by sound), where its cards start (the basic Energy) and hits being sleeved. |
| **2b · Recover** | A Claude agent (LangGraph tool loop) works through every pack that came up short. It rescans the gaps on the GPU and uses the pack's slot order to settle near-ties, then suggests the missing cards for review. Only scores and names reach the model, never frames. |
| **3 · Review** | An auto-reviewer confirms every card the evidence settles (its pack is complete and fits the slot layout, and the card is clear of its runner-up) and leaves only exceptions, each with a reason. A local page (FastAPI, vanilla JS) handles those: keep, reject or correct each pull, with the video jumping to every card. `review replay` scores the auto-reviewer against finished human reviews and `review fit` calibrates detection confidence on them. |
| **4 · Collection** | Master-set tracking (every printing), marking which pulls are new and the progress after each pack, plus what each pull is worth (TCGplayer market price per printing) as the input for profit/loss. |
| **5 · Script + voice** | You choose which packs form each post. Claude writes a script from computed facts only, with a hook and viewer prompts. A critic checks every draft for timing against the footage, spoilers, wrong facts and style, and sends failing drafts back for a rewrite. ElevenLabs voices it with per-word timings. |
| **6 · Render** | Vertical cuts paced by the narration: quick clips of the box and every tear with their own sound, packs card to card with fumbles cut, zooms that track the card, sleeving clips and an end recap. Word-by-word captions, price tags, synthesised sound effects and a progress bar, with each spoken line on its card. |
| **7 · Watch folder** | Drop a video in and it runs end to end, pausing only for your review. Resumable, with failures recorded and retryable. Two engines: a small state machine (default), or a LangGraph state graph with SQLite checkpoints and review as an `interrupt()` (`--engine graph`). |
| **8 · TikTok drafts + control room** | `tiktok draft` sends each rendered post to the account's TikTok inbox through the Content Posting API (Login Kit with PKCE, file upload in chunks, tokens refreshed automatically, one send per post). A caption to paste is written beside each post. A phone-friendly control room accepts resumable video uploads and shows every job. In use: 7 posts from 4 videos, sent and published. |

## Architecture

The stages run as a [LangGraph](https://langchain-ai.github.io/langgraph/) state graph
(`pokepipe watch run --engine graph`), with two smaller graphs inside it: the
missed-card agent and the script writer ⇄ critic loop. Claude is called through the
official `anthropic` SDK; LangGraph only orchestrates. Stages pass Pydantic-validated
JSON files under `data/videos/<slug>/`, so any node can be re-run or inspected by hand.

<p align="center"><img src="docs/architecture/pipeline.svg" width="860"
  alt="Pipeline graph: ensure_set, detect, recover, auto_review, review, collect, narrate, render, checkpointed to SQLite after every node"></p>

- **Resumable.** A SQLite checkpointer stores each finished node (one thread per video).
  Every stage skips work whose outputs already exist, so re-running a node after a crash
  is safe. A failure is recorded in `job.json` and resumed with `watch retry`.
- **One human stop.** `review` is a real `interrupt()`, resumed with
  `Command(resume=True)` once `review.json` is complete. A review re-opened later pauses
  the graph again.
- **Two engines, same stages.** The default watcher is a small state machine over the
  same idempotent stage functions, so either engine can pick up a video.

<p align="center"><img src="docs/architecture/review.svg" width="860"
  alt="Auto-review gates, the four REVIEW_MODE settings, and how finished reviews become labelled data"></p>

- Detection output is never edited. Decisions live in `review.json`, so every finished
  review is labelled data: `review replay` measures the auto-reviewer against it,
  `review fit` calibrates the trust threshold, and `export-testset` turns it into a
  pytest check that fails if silent errors go up.

<p align="center"><img src="docs/architecture/agent.svg" width="860"
  alt="Recovery agent: an agent node and a tools node in a loop, exiting to recovered.json and then review"></p>

- **Limits are enforced by the graph, not the prompt.** The turn limit is a conditional
  edge, and the scan and turn allowances grow with the number of short packs.
- **Contained.** Strict tool schemas, suggestions validated against the set, and any
  failure written to `recovered.json` while the video carries on. Suggestions are never
  applied automatically; `recover eval` scores them against what the reviewer kept.

<p align="center"><img src="docs/architecture/critic.svg" width="860"
  alt="Script writer and critic loop: write, critique, rewrite up to twice, keep the best attempt, then voice"></p>

- The model sees only computed facts, and every line must anchor to a real pull id, so
  it can't invent a card and the renderer can time each line to its reveal.
- The checks other than the style judge are free: `narrate critique --all` runs them
  over every script on disk with no API calls.

The diagrams are drawn by [`docs/architecture/make_diagrams.py`](docs/architecture/make_diagrams.py).

## Results

The headline numbers are the five-video results below. The two tables after them are
the earlier calibration runs.

### Across five reviewed creator videos (520 cards)

Every card was confirmed by a person in the review page, so these are measured against
human labels, not the pipeline's own output. Three of the videos (a 30-card clip, a
12-pack booster box and a 24-pack livestream recording) came after the thresholds were set.

| | |
|---|---|
| Detector alone: precision | **99.0%** (485 of 490 detections right: 4 rejected, 1 corrected to another card) |
| Detector alone: recall | **93.5%** (486 of 520; 34 missed) |
| Detector + recovery agent: recall | **98.8%** (514 of 520) |
| Agent suggestions | 28 correct, **0 wrong**, $0.13–$0.53 per video |
| Auto-review | **0** silent errors; confirms **431 of 518** pulls on its own and asks about 87 |
| Fully automatic review (`REVIEW_MODE=off`) | **513 / 520** cards the same as the person's, with no questions |
| Confidence cut-off, one video held out at a time | refit on the other four: **0** silent errors, 85 questions vs 87 for the hand-set cut; not adopted (below) |
| API cost | about **$0.35 per 60 s post** (script + voice; $0.23–0.40 per minute across clean runs) |

| Video | Cards | Detector recall | After agent |
|---|---|---|---|
| Elite Trainer Box, 9 packs | 90 | 97% | 100% |
| Short clip, 4 packs | 40 | 100% | 100% |
| Short clip, 3 packs | 30 | 87% | 100% |
| Booster box, 12 packs | 120 | 89% | 97.5% |
| Livestream, 24 packs (720p) | 240 | 94% | 98.8% |

Recall was lower on the newer footage than on the video the thresholds were tuned on,
which is the generalisation gap to expect from one camera and one room. The reviews say
what kind of gap it is (`pokepipe review recall --all --testset`): of the 34 cards
detection missed, 14 were a printing that shares its artwork with another card in the
set (an Uncommon trainer and its full-art Ultra Rare score a few hundredths apart,
Custom Vest 0.002, so frames rarely clear the 0.03 lead a vote needs), 6 were a second
copy of a card in the same pack folded in as a repeat showing, 4 were split-art twins
and 2 sat in packs a false detection had filled to ten. Only 6 were weak reveals, the
only kind a lower threshold could plausibly catch, and raising `min_peak` or
`min_frames` only loses cards. Which thresholds would help can't be read from the
reviews, because a card below them left no trace in `pulls.json`: `review recall
--frames-dir` sweeps them on per-frame dumps from a GPU re-run, choosing on four videos
and scoring the fifth.

The agent was run on the livestream only after its review was finished, so that video
is a held-out test: it found 11 of 14 missed cards ($0.53). Its 6 misses across all five are understood:
near-ties it flagged for a person instead of guessing, a split-art twin read as its other
half, a second copy of a card already in the pack (same card id, so a rescan sees one
card), and two packs that didn't look short because a false detection filled the tenth
slot, so the agent never looked at them.
Auto-review started out safe but far too cautious: it confirmed 190 of 518 pulls and asked
about 328, nearly all of which (318) it already had right. Four changes, each replayed
against the five reviews with zero silent errors, took it to 431 confirmed and 87 asked:
asking only about a doubtful card instead of its whole pack; confirming the cards around
an unsure agent find whose reverse holo comes out the same whether that find is real or
not; letting the pack slot rule out a lookalike printing of another rarity (an
Uncommon trainer can't be its full-art Ultra Rare in slot 6); and a fully automatic mode
that decides the rest the way the reviewer did. That mode matches the person on 513 of
520 cards; the 7 it gets wrong trace back to the 6 cards nothing detected.

Auto-review's confidence cut-off was also checked one video held out at a time
(`pokepipe review fit --heldout --testset`): each video scored by a cut fitted on the
other four. A logistic refit made 0 silent errors and asked 85 questions instead of 87,
but the livestream holds 3 of the 5 wrong pulls, and without it there are too few to
fit; forced to fit on the 2 left, it let a wrong Custom Vest printing through on the
livestream. Two questions don't justify that, so the hand-set cut stays, and a CI
ratchet now fails any refit that would have let a wrong pull through on a video it
never saw.

*Five videos are still not a benchmark. Thresholds were calibrated on the first footage,
and other cameras, rooms and lighting may need recalibrating (see
[Limitations](#limitations)). The auto-review rules were also worked out on these five,
so the next video is their real test. On the 151 calibration video below, which they
weren't built on, both modes confirmed all 120 cards and changed none, but every card
there was clear enough that the new rules never had to fire.*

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

The decisions that mattered, each backed by a measurement:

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
`off`, which never pauses: it decides the rest the way your reviews did and marks
those decisions UNCHECKED. `pokepipe review replay --all --off` scores it: the cards
it would keep against yours. `pokepipe review fit --save` learns a confidence cut-off
from your reviews.

`pokepipe review export-testset --all` freezes finished reviews (JSON only) into
`tests/fixtures/`, so every test run replays auto-review against real decisions.

Each rendered post gets a `caption.txt` beside it, ready to paste into TikTok: the
hook, the best pulls with prices, master-set progress, "Part 1 of 3" and hashtags.
Add your own hashtags or a footer in `data/brand/caption.json` (not committed).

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

**Profit / loss** lives there too, and only there and in the CLI, never in a video:
record what each video's products cost (ETB, bundle, loose packs; quantity, price,
currency, store, date) from the phone or with `pokepipe collection cost add`, and see
value pulled minus cost per video and per set (`pokepipe collection pnl`). Missing
prices, costs or exchange rates are reported, never counted as zero, and a test fails
if cost data could reach a script, caption, render or TikTok draft.

Before a recording day, `pokepipe preflight --set <id> --videos 3` checks the GPU,
ffmpeg, API keys, ElevenLabs characters left, card data and disk space. While
`watch run` is going you get a Windows notification when a review is waiting or posts
are ready. Fixed a card after the posts rendered? Finish the review again, then
`pokepipe watch redo <slug>` re-makes only the posts that changed.

`pokepipe watch run --engine graph` runs the same pipeline as a LangGraph graph
(checkpoints in `data/graph/`), with the missed-card agent before review.

### Livestreams (first cut)

`pokepipe live run --set <id> --format dshow --input "video=OBS Virtual Camera"` runs
detection on the stream as it happens and serves overlays at `http://127.0.0.1:8820/`:
a pull alert (card, rarity, market price, NEW for the collection), a pack tracker that
fills its 10 slots, set progress, and chat answers. They are OBS browser sources, so
OBS draws them into the video and they look the same on TikTok, Twitch, YouTube or
several at once; `layout=vertical|horizontal` fits either canvas. A card is named on
stream only when auto-review's own trust rule passes; anything unsure goes to a dock
for the streamer and is settled in the review afterwards. Chat commands (`!progress`,
`!pulls`, `!missing hits`, `!card <name>`) are platform-neutral, with one adapter per
platform, and their answers are drawn on stream. TikTok LIVE chat is read with the
unofficial TikTokLive library (`pip install -e .[tiktok-live]`, `--chat tiktok
--tiktok-user @you`): TikTok has no official LIVE chat API, and a bot can't post there.
Twitch uses the official API (`pip install -e .[twitch]`, `pokepipe live twitch-login`
once, then `--chat twitch`): chat arrives over EventSub and answers are also posted in
chat as threaded replies. `--chat tiktok,twitch` answers both during a multistream.
`--replay video.mp4` plays a recorded video through the same
path at real speed, which is how it is tested without going live.

Also on stream, each optional:
- **Milestones, chase board and recap:** milestones every 25 cards; a chase board
  of the rarest missing cards, crossed off as they're pulled; a recap for the
  ending scene.
- **Chat games:** "call the rare slot" (`!guess sir`, points only, free to play)
  and polls started from the dock (`!vote 2`).
- **AI co-host (`--cohost`):** Claude writes a one-line reaction to each hit and
  ElevenLabs speaks it, capped per stream.

The streamer's dock fixes a card in one tap (right / other card / not a card).
`--obs` tells OBS to record, and saves a replay-buffer clip of each hit.
`pokepipe live handoff <session>` then files the recording for the normal pipeline,
and the dock's fixes become review decisions. Before the first stream, `pokepipe live demo <slug>` plays a
reviewed video's detections through all of it with no GPU or camera (for laying out
OBS), and `pokepipe preflight --live` checks the setup.

**Or stage by stage:**

```bash
# 1. Card data for the set you opened (once per set)
pokepipe cards sets --search "151"
pokepipe cards fetch sv3pt5 && pokepipe cards embed sv3pt5

# 2. Detect pulls, then the box / tear / Energy / sleeving moments for the series edit
pokepipe detect run opening.mp4 --set sv3pt5
pokepipe detect moments <video-slug>
pokepipe recover run <video-slug>          # optional: agent looks for missed cards

# 3. Review in the browser (http://127.0.0.1:8765)
pokepipe review serve

# 4. Update your collection, and price the pulls (→ values.json, for P/L)
pokepipe collection apply <video-slug>
pokepipe collection status sv3pt5
pokepipe collection value <video-slug>
pokepipe collection cost add <video-slug> "Elite Trainer Box" 49.99   # private
pokepipe collection pnl --series sv3pt5     # value pulled minus cost, per video + total

# 5. Plan posts, write and voice the scripts
pokepipe narrate plan <video-slug> --posts "1-3, 9, 10-12" --seconds 45
pokepipe narrate script <video-slug>        # writer ⇄ critic; posts/<n>/critique.json
pokepipe narrate voice <video-slug>

# 6. Render
pokepipe render post <video-slug>          # → data/videos/<slug>/posts/<n>/post.mp4
```

Every stage reads and writes JSON under `data/`, so any step can be re-run or
inspected on its own. Run `pokepipe <stage> --help` for all options.

### Ask Claude about your collection (MCP)

`pokepipe mcp serve` is a read-only [MCP](https://modelcontextprotocol.io) server, so a
chat client such as Claude Desktop can answer questions from your local data: set
progress, missing cards, what a video pulled and what it was worth, where each video
is in the pipeline, recent activity. It only reads `data/`: it can't change the
collection, start a stage, spend API budget or post anything.

```bash
pip install -e ".[mcp]"
pokepipe mcp tools                          # what the chat client will see
pokepipe mcp call set_progress set_id=151   # try one without a chat client
```

Then add it to Claude Desktop (Settings → Developer → Edit Config, which opens
`%APPDATA%\Claude\claude_desktop_config.json`), pointing at your venv's Python, and
restart Claude Desktop:

```json
{
  "mcpServers": {
    "pokepipe": {
      "command": "C:\\Users\\you\\pokepipe\\.venv\\Scripts\\python.exe",
      "args": ["-m", "pokepipe.mcp_server", "serve"]
    }
  }
}
```

The data directory comes from your `.env` as usual (add `"--data-dir", "D:\\data"` to
`args` to override). Then ask, for example:

- *How far am I in the 151 master set? Which Illustration Rares am I still missing?*
- *What did my last video pull, and what were the hits worth?*
- *Did anything fail in the pipeline? Which rendered posts haven't gone to TikTok yet?*

`pokepipe mcp serve --http` serves the same tools over streamable HTTP at
`http://127.0.0.1:8811/mcp` (loopback only) for clients that connect to a URL.

### Measuring the AI parts

Each AI component has a command that scores it against decisions a person made, so
claims in this README can be re-run:

| Command | What it scores |
|---|---|
| `pokepipe recover eval <slug>` | The missed-card agent: recall and precision against every missed card a person confirmed, plus its turns and cost. |
| `pokepipe review replay --all` | The auto-reviewer against finished human reviews: what it would have confirmed, what it would have asked, and every **silent error**. `--per-pack` and `--slot-lead X` replay older or alternative rules for comparison. |
| `pokepipe review replay --all --off` | Fully automatic review: the cards it would keep (pack, card, reverse holo) against the person's, listing every difference. |
| `pokepipe review fit` | Fits a confidence cut-off on human labels and shows how many wrong pulls each threshold would let through. `--heldout` fits on all videos but one and scores the one left out, for every video. |
| `pokepipe review recall --all` | Detector recall and precision against the person's cards, each miss tagged with what the files record about it. `--frames-dir` sweeps detection thresholds on per-frame dumps, held out per video. |
| `pokepipe narrate critique <slug> --all` | Runs the script checks over every script on disk, with no API calls. |

The replay also runs in the test suite, and so in CI. `tests/fixtures/reviews/` holds
five finished reviews (JSON only, no footage: an Elite Trainer Box, a short clip, a
12-pack booster box and the last 24 packs of a box opened on a TikTok LIVE) and
`baseline.json` records the allowed number of silent errors per video, currently zero
for all five. A change that makes auto-review confirm a wrong card fails the build.
`off_baseline.json` does the same for fully automatic review: the cards it may get
wrong per video, today only those that trace back to cards nothing detected (3 in the
booster box, 5 in the livestream, 0 elsewhere). `heldout_baseline.json` holds the
silent errors of each confidence setting fitted without the video it is replayed on
(all zero). Replayed on all five (54 pack groups,
518 pulls), auto-review confirms 431 pulls on its own with no silent errors and asks
about 87. `SCRIPT_CRITIC=false` turns the critic off.

**Prices.** Market prices come from pokemontcg.io (TCGplayer) once it has them; a
brand-new set can take a few weeks. Until then, or to use your own numbers, list them in
`data/prices/<set_id>.csv` with columns `card_id,variant,usd,source,as_of` (variant is
`normal`, `holo` or `reverse`). The sheet wins over the API.

**Make it yours:** edit [`config/style.md`](config/style.md) (the narration style
guide), choose a voice with `pokepipe narrate voices`, and optionally drop a branded
intro at `config/intro.mp4`. `render post --no-narration` renders the edit alone, with
the source audio and no API spend.

## Project layout

```
src/pokepipe/
  cards/        stage 1  API client, cache, CLIP embedder, GPU index, price book
  detection/    stage 2  frame sampler, GPU matcher, segmenter, packs, slot layouts,
                         moments (box, tears, Energy starts, sleeving: sound + vision)
  recover/      stage 2b missed-card agent: evidence tools, LangGraph tool loop, eval
  review/       stage 3  FastAPI app, edit rules, static UI
  collection/   stage 4  master-set model, per-video contributions, values, costs, P/L
  narration/    stage 5  post planning, Claude scripts, writer ⇄ critic loop, ElevenLabs,
                         budget
  render/       stage 6  edit timeline, pacing, card tracking, zoom paths, captions,
                         default theme, sound effects, ffmpeg
  watch/        stage 7  inbox intake, resumable job state machine, watcher loop
  graph/        stage 7  the same pipeline as a checkpointed LangGraph state graph
  control/      stage 8  phone-friendly control room: resumable uploads, job status
  tiktok/       stage 8  Login Kit (PKCE) + Content Posting API draft uploads
  live/         stage 9  livestreams: incremental segmenter, pack tracker, OBS overlays,
                         platform-neutral chat commands
  mcp_server/            read-only MCP server: collection + pipeline status for chat apps
  preflight.py           recording-day checks: GPU, ffmpeg, keys, quota, disk
tests/          pytest; APIs mocked, no GPU needed except tests marked `gpu`
config/         style guide (and optional intro clip)
```

Design notes for each stage, with calibration data, are in [CLAUDE.md](CLAUDE.md).

## Testing

```bash
pytest            # ~500 tests: no network, no GPU (a few render tiny clips with ffmpeg)
pytest -m gpu     # real CLIP model on CUDA
ruff check src tests
```

CI runs the CPU suite and lint on every push.

## What didn't work

- **Recall did not carry over to new footage.** 97% on the video the thresholds were
  tuned on, 89% on the newest. Most of the misses aren't a threshold problem: 14 of
  34 are lookalike printings and 6 are second copies merged as re-shows. The likely
  fixes are a vote by card name and a re-show rule, each to be checked one video held
  out at a time.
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

**Shipped recently:** profit/loss per video and per series, in the CLI and the control
room only (a test keeps costs out of every video); a price-finder agent that proposes
price-sheet rows, checks them in code and writes nothing until a person approves; a
read-only MCP server so a chat client can ask about the collection and the pipeline; a
leave-one-video-out check of the confidence cut-off and a recall breakdown of every
missed card; and corner OCR of the set code and collector number, built but off by
default until it is measured on real footage. Before that: auto-review that asks about
single cards and uses the pack slot (190 → 431 of 518 confirmed on its own, zero silent
errors), a fully automatic review mode (513 / 520), the recovery agent, the writer ⇄
critic loop, the LangGraph engine, the phone control room and TikTok drafts.

**Next, in order:**

1. **Measure corner OCR on the five reviewed videos** (`pokepipe ocr read` / `ocr eval` /
   `ocr sets`): accuracy and time per card, and how many of auto-review's remaining
   questions the tie-breaker settles. Turn on `OCR_TIEBREAK` / `OCR_RECOVER` only if it
   holds up with zero silent errors.
2. **Re-run detection with per-frame data and sweep it held out** (`review recall
   --frames-dir`). The held-out check showed a cut-off refit gains 2 questions of 87, so
   the default stays; 27 of the 34 missed cards are same-art printings, second copies
   merged as repeats, split-art twins or packs that looked full, which no threshold
   fixes. Next: vote by card
   name, a second-copy rule for short packs, and OCR for the twins.
3. **Prove auto-review on new footage.** Review the next video blind (`shadow`) as a
   held-out test before the default moves to `exceptions` or `off`.
4. **Teach the agent the cases it missed:** a reverse-holo copy vs a repeat showing.
5. **Set auto-detection** from the corner-text vote, replacing `--set` once measured.
6. **Run the price finder and the MCP server for real:** the price finder against the
   live API and Claude, the MCP server in Claude Desktop. Tune the price checks on real
   proposals.
7. **TikTok analytics in the control room**, and creator profiles (style guide, voice,
   intro and collection per creator).
8. **Livestreams on real footage:** time `live run --replay` on the GPU, then a real
   stream through OBS; then chat adapters per platform and a one-tap fix in the dock.

## Disclaimer

pokepipe is an unofficial fan project. It is not affiliated with, endorsed by or
sponsored by Nintendo, The Pokémon Company, Creatures or GAME FREAK. Pokémon and card
names are trademarks of their respective owners. Card data and images come from the
[Pokémon TCG API](https://pokemontcg.io) and are cached locally, never redistributed by
this repository. Only render footage you own or have rights to.

## License

[MIT](LICENSE) © 2026 Chance Shipley
