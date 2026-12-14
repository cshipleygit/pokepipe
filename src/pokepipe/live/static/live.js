// Shared by the overlay and the dock: keep a copy of the live snapshot up to date.
// Fetch /api/state, then follow /events from its seq. On any error, start over after a
// moment: that also copes with the server restarting (sequence numbers start again).

export function connect(onReset, onEvent) {
  let source = null;
  let lastSeq = 0;

  async function start() {
    try {
      const snap = await (await fetch("/api/state", { cache: "no-store" })).json();
      lastSeq = snap.seq;
      onReset(snap);
      source = new EventSource(`/events?since=${lastSeq}`);
      source.onmessage = (msg) => {
        const env = JSON.parse(msg.data);
        if (env.seq <= lastSeq) return;
        lastSeq = env.seq;
        onEvent(env.event);
      };
      source.onerror = () => retry();
    } catch {
      retry();
    }
  }

  function retry() {
    if (source) source.close();
    source = null;
    setTimeout(start, 2000);
  }

  start();
}

// Fold an event into a snapshot-shaped state, as bus.LiveSnapshot.apply does.
export function apply(state, e) {
  if (e.type === "reveal") state.reveals[e.id] = e;
  else if (e.type === "pack") state.packs[e.index] = e;
  else if (e.type === "progress") state.progress = e;
  else if (e.type === "status") state.status = e;
  else if (e.type === "chat_answer") state.answers = [...state.answers, e].slice(-5);
  else if (e.type === "chase") state.chase = e;
  else if (e.type === "milestone") state.milestones = [...(state.milestones || []), e];
  else if (e.type === "game") state.game = e;
  else if (e.type === "poll") state.poll = e;
}

export function currentPack(state) {
  const indexes = Object.keys(state.packs).map(Number);
  if (!indexes.length) return null;
  const index = Math.max(...indexes);
  const cards = Object.values(state.reveals)
    .filter((r) => r.pack === index && !r.repeat && r.position)
    .sort((a, b) => a.position - b.position);
  return { ...state.packs[index], reveals: cards };
}

export function money(usd) {
  if (usd == null) return "";
  return usd >= 100 ? `$${Math.round(usd)}` : `$${usd.toFixed(2)}`;
}

export function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}
