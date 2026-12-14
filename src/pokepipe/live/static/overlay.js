import { apply, connect, currentPack, el, money } from "/static/live.js";

const params = new URLSearchParams(location.search);
const widgets = new Set((params.get("widgets") || "alert,pack,progress,chat").split(","));
const alertsMode = params.get("alerts") || "notable";
document.body.classList.add(params.get("layout") === "horizontal" ? "horizontal" : "vertical");
for (const name of widgets) document.getElementById(name)?.removeAttribute("hidden");

let state = null;
const alerted = new Set(); // reveal ids already celebrated
const queue = [];
let showing = false;
let chatTimer = null;

function worthAlert(r) {
  if (!r.trusted || r.repeat) return false;
  if (alertsMode === "all") return true;
  if (alertsMode === "hits") return r.hit;
  return r.hit || r.new_card;
}

// --- progress ------------------------------------------------------------------------
function drawProgress() {
  const p = state.progress;
  if (!p) return;
  document.getElementById("set-name").textContent = p.set_name;
  document.getElementById("progress-count").textContent = `${p.owned}/${p.total}`;
  document.getElementById("bar-fill").style.width = `${(100 * p.owned) / Math.max(p.total, 1)}%`;
  document.getElementById("progress-new").textContent =
    p.new_this_stream ? `+${p.new_this_stream} new this stream` : "";
}

// --- pack tracker --------------------------------------------------------------------
function drawPack() {
  const pack = currentPack(state);
  const box = document.getElementById("pack");
  if (!pack) { box.classList.add("idle"); return; }
  box.classList.remove("idle");
  box.classList.toggle("closed", pack.phase === "closed");
  document.getElementById("pack-title").textContent = `Pack ${pack.index}`;
  const slots = document.getElementById("slots");
  slots.replaceChildren();
  const total = Math.max(pack.expected, pack.reveals.length);
  for (let i = 1; i <= total; i++) {
    const r = pack.reveals.find((x) => x.position === i);
    const slot = el("div", "slot");
    // Modern packs (Scarlet & Violet, Mega Evolution; detection/layout.py): the last
    // card is the rare slot. Only labelled when the pack has the usual 10 cards.
    if (pack.expected === 10 && i === 10) slot.classList.add("rare-slot");
    if (r) {
      slot.classList.add("filled");
      if (r.trusted) {
        const img = el("img");
        img.src = r.image;
        img.alt = r.name;
        slot.append(img);
        if (r.hit) slot.classList.add("hit");
        if (r.new_card) slot.append(el("span", "dot"));
      } else {
        slot.classList.add("unsure");
        slot.append(el("span", "q", "?"));
      }
    } else {
      slot.append(el("span", "n", String(i)));
    }
    slots.append(slot);
  }
  const filled = pack.reveals.length;
  document.getElementById("pack-hint").textContent =
    pack.phase === "closed" ? `${filled} cards` :
    pack.expected === 10 && filled === 9 ? "rare slot next" : "";
}

// --- alerts (cards and milestones share one queue, so they never overlap) -------------
function enqueue(r) {
  if (!widgets.has("alert") || alerted.has(r.id)) return;
  alerted.add(r.id);
  queue.push(r);
  if (!showing) next();
}

function enqueueMilestone(m) {
  if (!widgets.has("alert")) return;
  queue.push({ milestone: m });
  if (!showing) next();
}

function showMilestone(m) {
  const zone = document.getElementById("alert");
  const card = el("div", `alert-card milestone ${m.kind}`);
  const text = el("div", "alert-text");
  text.append(el("div", "badges"), el("div", "milestone-title", m.title),
              el("div", "alert-meta", m.detail));
  text.firstChild.append(el("span", "badge new-badge", "MILESTONE"));
  card.append(text);
  zone.replaceChildren(card);
  const hold = m.kind === "count" ? 5000 : 9000;
  setTimeout(() => card.classList.add("leaving"), hold);
  setTimeout(() => { card.remove(); next(); }, hold + 450);
}

function next() {
  const r = queue.shift();
  if (!r) { showing = false; document.body.classList.remove("alerting"); return; }
  showing = true;
  document.body.classList.add("alerting");
  if (r.milestone) { showMilestone(r.milestone); return; }
  const zone = document.getElementById("alert");
  const card = el("div", `alert-card${r.hit ? " hit" : ""}`);
  const img = el("img", "alert-img");
  img.src = r.image;
  img.alt = "";
  const text = el("div", "alert-text");
  const badges = el("div", "badges");
  if (r.hit) badges.append(el("span", "badge hit-badge", "HIT"));
  if (r.new_card) badges.append(el("span", "badge new-badge", "NEW"));
  text.append(badges, el("div", "alert-name", r.name),
              el("div", "alert-meta", [r.rarity, `#${r.number}`].filter(Boolean).join(" · ")));
  if (r.price_usd != null) text.append(el("div", "alert-price", money(r.price_usd)));
  card.append(img, text);
  zone.replaceChildren(card);
  const hold = r.hit ? 6500 : 3500;
  setTimeout(() => card.classList.add("leaving"), hold);
  setTimeout(() => { card.remove(); next(); }, hold + 450);
}

// --- chat answers --------------------------------------------------------------------
function showAnswer(a) {
  if (!widgets.has("chat")) return;
  const box = document.getElementById("chat");
  const line = el("div", "answer");
  line.append(el("span", "who", `@${a.user} !${a.command}`), el("span", "what", a.text));
  box.replaceChildren(line);
  clearTimeout(chatTimer);
  chatTimer = setTimeout(() => line.classList.add("leaving"), 9000);
}

// --- chase board ---------------------------------------------------------------------
function drawChase(pulled) {
  const c = state.chase;
  if (!c) return;
  document.getElementById("chase-left").textContent =
    c.hits_total ? `${c.hits_left}/${c.hits_total} hits left` : "";
  const box = document.getElementById("chase-cards");
  const render = () => box.replaceChildren(...c.cards.map((card) => {
    const row = el("div", "chase-card");
    row.dataset.id = card.card_id;
    const img = el("img"); img.src = card.image; img.alt = "";
    const text = el("div", "chase-text");
    text.append(el("div", "chase-name", card.name),
                el("div", "chase-meta", [card.rarity, money(card.price_usd)].filter(Boolean).join(" · ")));
    row.append(img, text);
    return row;
  }));
  // The board on screen still has the pulled card: cross it off, then show the new one.
  const old = pulled && [...box.children].find((n) => n.dataset.id === pulled);
  if (old) {
    old.classList.add("got");
    old.append(el("span", "got-stamp", "PULLED"));
    setTimeout(render, 2600);
  } else {
    render();
  }
}

// --- call the rare slot ---------------------------------------------------------------
const RESULT_MS = 8000;
let gameHoldUntil = 0;
let gameTimer = null;

function drawGame(g) {
  if (!g || !widgets.has("game")) return;
  const wait = gameHoldUntil - Date.now();
  if (wait > 0 && (g.phase === "open" || g.phase === "locked")) {
    clearTimeout(gameTimer);
    gameTimer = setTimeout(() => drawGame(state.game), wait); // after the result
    return;
  }
  const title = document.getElementById("game-title");
  const meta = document.getElementById("game-meta");
  const body = document.getElementById("game-body");
  const box = document.getElementById("game");
  box.className = `widget game ${g.phase}`;
  if (g.phase === "settled" || g.phase === "void") {
    gameHoldUntil = Date.now() + RESULT_MS;
    if (g.phase === "settled") {
      title.textContent = `It's ${/^[AEIOU]/.test(g.answer || "") ? "an" : "a"} ${g.answer}!`;
      meta.textContent = g.card || "";
      const winners = g.winners.slice(0, 5).map((w) => `+${w.points} ${w.user}`).join("  ");
      body.replaceChildren(el("div", "game-winners",
        g.winners.length ? winners + (g.winners.length > 5 ? `  +${g.winners.length - 5} more` : "")
                         : "Nobody called it!"));
    } else {
      title.textContent = "No call this pack";
      meta.textContent = "";
      body.replaceChildren(el("div", "game-note", g.note));
    }
    return;
  }
  title.textContent = g.phase === "locked" ? "Guesses locked" : "Call the rare slot!";
  meta.textContent = `${g.pack ? `Pack ${g.pack}` : "Next pack"} · ${g.guesses} guesses`;
  const total = Math.max(1, g.guesses);
  const bars = Object.entries(g.tally).slice(0, 4).map(([label, n]) => {
    const bar = el("div", "tally");
    const fill = el("div", "tally-fill");
    fill.style.width = `${(100 * n) / total}%`;
    bar.append(fill, el("span", "tally-label", label), el("span", "tally-n", String(n)));
    return bar;
  });
  body.replaceChildren(...bars, el("div", "game-help",
    g.phase === "locked" ? "Rare slot next…" : "!guess rare · dr · ur · ir · sir · hr · hit"));
}

// --- AI co-host (widgets=voice): one line at a time, with a subtitle ------------------
const lines = [];
let speaking = false;

function sayNext() {
  const line = lines.shift();
  if (!line) { speaking = false; return; }
  speaking = true;
  const box = document.getElementById("voice");
  const sub = el("div", "voice-line", line.text);
  box.replaceChildren(sub);
  const done = () => {
    sub.classList.add("leaving");
    setTimeout(() => { sub.remove(); sayNext(); }, 450);
  };
  if (line.audio) {
    const audio = new Audio(line.audio);
    audio.onended = () => setTimeout(done, 600);
    audio.onerror = () => setTimeout(done, 4000);
    audio.play().catch(() => setTimeout(done, 4000)); // blocked autoplay: subtitle only
  } else {
    setTimeout(done, 4500);
  }
}

function enqueueLine(e) {
  if (!widgets.has("voice")) return;
  lines.push(e);
  if (!speaking) sayNext();
}

// --- chat poll (widgets=poll) ---------------------------------------------------------
let pollTimer = null;

function drawPoll(p) {
  if (!widgets.has("poll")) return;
  const box = document.getElementById("poll");
  clearTimeout(pollTimer);
  if (!p) { box.classList.add("idle"); return; }
  box.classList.remove("idle");
  box.classList.toggle("closed", p.phase === "closed");
  const total = Math.max(1, p.total);
  const rows = p.options.map((o, i) => {
    const bar = el("div", `tally${p.phase === "closed" && o.label === p.winner ? " won" : ""}`);
    const fill = el("div", "tally-fill");
    fill.style.width = `${(100 * o.votes) / total}%`;
    bar.append(fill, el("span", "tally-label", `${i + 1}. ${o.label}`), el("span", "tally-n", String(o.votes)));
    return bar;
  });
  const foot = p.phase === "open"
    ? `Vote in chat: !vote 1${p.options.length > 1 ? `-${p.options.length}` : ""}`
    : p.winner === "tie" ? "It's a tie!" : p.winner ? `Chat picked: ${p.winner}` : "No votes";
  box.replaceChildren(el("div", "poll-q", p.question), ...rows, el("div", "game-help", foot));
  if (p.phase === "closed") pollTimer = setTimeout(() => box.classList.add("idle"), 15000);
}

// --- recap ---------------------------------------------------------------------------
function drawRecap() {
  if (!widgets.has("recap")) return;
  const counted = Object.values(state.reveals).filter((r) => r.trusted && !r.repeat);
  const hits = counted.filter((r) => r.hit).sort((a, b) => (b.price_usd || 0) - (a.price_usd || 0));
  const value = counted.reduce((sum, r) => sum + (r.price_usd || 0), 0);
  const priced = counted.filter((r) => r.price_usd != null).length;
  const stats = [
    [Object.keys(state.packs).length, "packs"],
    [counted.length, "cards"],
    [hits.length, "hits"],
    [counted.filter((r) => r.new_card).length, "new"],
  ];
  if (priced) stats.push([money(value) + (priced < counted.length ? "+" : ""), "market value"]);
  document.getElementById("recap-stats").replaceChildren(...stats.map(([n, label]) => {
    const cell = el("div", label === "market value" ? "stat wide" : "stat");
    cell.append(el("div", "stat-n", String(n)), el("div", "stat-label", label));
    return cell;
  }));
  document.getElementById("recap-hits").replaceChildren(...hits.slice(0, 5).map((r) => {
    const card = el("div", "recap-hit");
    const img = el("img"); img.src = r.image; img.alt = "";
    card.append(img, el("div", "recap-hit-name", r.name));
    return card;
  }));
}

// --- wiring --------------------------------------------------------------------------
function reset(snap) {
  state = snap;
  // Already on screen before this page loaded: don't celebrate them again.
  for (const r of Object.values(state.reveals)) if (r.trusted) alerted.add(r.id);
  drawProgress();
  drawPack();
  drawChase(null);
  drawRecap();
  if (state.game && state.game.phase !== "settled" && state.game.phase !== "void") drawGame(state.game);
  if (state.poll && state.poll.phase === "open") drawPoll(state.poll); else drawPoll(null);
}

function onEvent(e) {
  apply(state, e);
  if (e.type === "progress") drawProgress();
  if (e.type === "pack") drawPack();
  if (e.type === "reveal") {
    drawPack();
    if (worthAlert(e)) enqueue(e);
  }
  if (e.type === "milestone") enqueueMilestone(e);
  if (e.type === "chase") drawChase(e.pulled);
  if (e.type === "game") drawGame(e);
  if (e.type === "cohost") enqueueLine(e);
  if (e.type === "poll") drawPoll(e);
  if (e.type === "chat_answer") showAnswer(e);
  if (["reveal", "pack"].includes(e.type)) drawRecap();
}

connect(reset, onEvent);
