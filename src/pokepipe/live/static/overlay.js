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

// --- alerts --------------------------------------------------------------------------
function enqueue(r) {
  if (!widgets.has("alert") || alerted.has(r.id)) return;
  alerted.add(r.id);
  queue.push(r);
  if (!showing) next();
}

function next() {
  const r = queue.shift();
  if (!r) { showing = false; document.body.classList.remove("alerting"); return; }
  showing = true;
  document.body.classList.add("alerting");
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

// --- wiring --------------------------------------------------------------------------
function reset(snap) {
  state = snap;
  // Already on screen before this page loaded: don't celebrate them again.
  for (const r of Object.values(state.reveals)) if (r.trusted) alerted.add(r.id);
  drawProgress();
  drawPack();
}

function onEvent(e) {
  apply(state, e);
  if (e.type === "progress") drawProgress();
  if (e.type === "pack") drawPack();
  if (e.type === "reveal") {
    drawPack();
    if (worthAlert(e)) enqueue(e);
  }
  if (e.type === "chat_answer") showAnswer(e);
}

connect(reset, onEvent);
