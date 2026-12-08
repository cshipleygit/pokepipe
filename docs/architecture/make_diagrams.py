"""Draws the README's architecture diagrams as hand-laid-out SVGs.

Same look as the review page and control room (near-black, acid lime). Coordinates are
explicit rather than auto-laid-out, so the diagrams stay readable at GitHub's width.

    python docs/architecture/make_diagrams.py      # rewrites the .svg files beside it
"""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
OUT.mkdir(parents=True, exist_ok=True)

SANS = "'Segoe UI',-apple-system,BlinkMacSystemFont,'Helvetica Neue',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,'Cascadia Mono',Consolas,Menlo,monospace"
BG, PANEL, PANEL2, LINE = "#0b0b0f", "#15151b", "#1e1e26", "#2a2a35"
INK, MUTED, LIME, AMBER, BLUE, PINK, RED = (
    "#f4f4f6", "#9a9aa8", "#d4ff3a", "#ffb547", "#8fd3ff", "#ff8fd0", "#ff6b6b")
KIND = {"gpu": (BLUE, "GPU"), "claude": (LIME, "CLAUDE"), "human": (AMBER, "PERSON"),
        "cpu": (MUTED, "CPU"), "api": (PINK, "API")}


class Svg:
    def __init__(self, w: int, h: int, title: str, sub: list) -> None:
        self.w, self.h, self.p = w, h, []
        self.p.append(f'<rect width="{w}" height="{h}" rx="22" fill="{BG}"/>')
        self.p.append(f'<rect x="0.75" y="0.75" width="{w-1.5}" height="{h-1.5}" rx="21.5" '
                      f'fill="none" stroke="{LINE}" stroke-width="1.5"/>')
        self.text(40, 56, title, 26, weight=800, ls="-0.02em")
        self.text(40, 84, sub, 14, fill=MUTED)

    # --- primitives ------------------------------------------------------------------
    def text(self, x, y, content, size=14, fill=INK, weight=400, mono=False,
             anchor="start", ls=None, rotate=None, opacity=None):
        """content: str, or a list of str / (str, 'mono'|'bold'|colour) segments."""
        fam = MONO if mono else SANS
        extra = f' letter-spacing="{ls}"' if ls else ""
        if rotate is not None:
            extra += f' transform="rotate({rotate} {x} {y})"'
        if opacity is not None:
            extra += f' opacity="{opacity}"'
        if isinstance(content, str):
            body = escape(content)
        else:
            spans = []
            for seg in content:
                if isinstance(seg, str):
                    spans.append(escape(seg))
                    continue
                s, style = seg
                if style == "mono":
                    spans.append(f'<tspan font-family="{MONO}" font-size="{size*0.93:.1f}" '
                                 f'fill="{INK}">{escape(s)}</tspan>')
                elif style == "muted":
                    spans.append(f'<tspan fill="{MUTED}">{escape(s)}</tspan>')
                elif style == "bold":
                    spans.append(f'<tspan font-weight="700" fill="{INK}">{escape(s)}</tspan>')
                else:
                    spans.append(f'<tspan font-family="{MONO}" font-size="{size*0.93:.1f}" '
                                 f'fill="{style}">{escape(s)}</tspan>')
            body = "".join(spans)
        self.p.append(f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" '
                      f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{extra}>'
                      f'{body}</text>')

    def rect(self, x, y, w, h, fill=PANEL, stroke=LINE, rx=14, sw=1.5, dash=None, op=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        o = f' fill-opacity="{op}"' if op is not None else ""
        self.p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"'
                      f'{o} stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def pill(self, x, y, label, colour, right=False):
        w = 16 + len(label) * 7.2
        if right:
            x -= w
        self.p.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="20" rx="10" '
                      f'fill="{colour}" fill-opacity="0.13" stroke="{colour}" '
                      f'stroke-opacity="0.55"/>')
        self.text(round(x + w / 2, 1), y + 14, label, 10.5, fill=colour, weight=700,
                  mono=True, anchor="middle", ls="0.08em")
        return w

    def path(self, pts, colour=MUTED, arrow=True, dash=None, sw=1.6, r=12):
        """Orthogonal polyline with rounded corners and an optional arrowhead."""
        d = f"M{pts[0][0]},{pts[0][1]}"
        for i in range(1, len(pts) - 1):
            (x0, y0), (x1, y1), (x2, y2) = pts[i - 1], pts[i], pts[i + 1]
            def toward(ax, ay, bx, by, dist):
                length = max(abs(bx - ax), abs(by - ay))
                k = min(dist, length / 2) / length
                return ax + (bx - ax) * k, ay + (by - ay) * k
            a = toward(x1, y1, x0, y0, r)
            b = toward(x1, y1, x2, y2, r)
            d += f" L{a[0]:.1f},{a[1]:.1f} Q{x1},{y1} {b[0]:.1f},{b[1]:.1f}"
        d += f" L{pts[-1][0]},{pts[-1][1]}"
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#m{colour[1:]})"' if arrow else ""
        self.p.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{sw}" '
                      f'stroke-linecap="round" stroke-linejoin="round"{ds}{mk}/>')

    def dot(self, x, y, colour=LIME, r=5):
        self.p.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{BG}" stroke="{colour}" '
                      f'stroke-width="2"/>')

    # --- composites --------------------------------------------------------------------
    def node(self, x, y, w, h, name, desc=(), kind=None, mono=True, fill=PANEL, stroke=LINE,
             name_fill=INK):
        self.rect(x, y, w, h, fill=fill, stroke=stroke)
        if kind:
            colour, label = KIND[kind]
            self.p.append(f'<rect x="{x+1}" y="{y+12}" width="4" height="{h-24}" rx="2" '
                          f'fill="{colour}"/>')
            self.pill(x + w - 14, y + 12, label, colour, right=True)
        top = y + 29 if desc else y + h / 2 + 6
        self.text(x + 20, top, name, 16, fill=name_fill, weight=700, mono=mono)
        for i, line in enumerate(desc):
            self.text(x + 20, top + 21 + i * 19, line, 13, fill=MUTED)

    def panel(self, x, y, w, h, title, colour=MUTED):
        self.rect(x, y, w, h, fill=PANEL, stroke=LINE)
        self.p.append(f'<rect x="{x+18}" y="{y-1}" width="44" height="3" rx="1.5" '
                      f'fill="{colour}"/>')
        self.text(x + 18, y + 32, title, 12, fill=colour, weight=700, ls="0.1em")

    def lines(self, x, y, rows, size=14, lh=22, fill=INK):
        for i, row in enumerate(rows):
            self.text(x, y + i * lh, row, size, fill=fill)

    def save(self, name):
        markers = "".join(
            f'<marker id="m{c[1:]}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="9" '
            f'markerHeight="9" markerUnits="userSpaceOnUse" orient="auto-start-reverse">'
            f'<path d="M0,0.8 L9.5,5 L0,9.2 z" fill="{c}"/></marker>'
            for c in (MUTED, LIME, AMBER, BLUE, PINK, INK))
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
               f'viewBox="0 0 {self.w} {self.h}" role="img"><defs>{markers}</defs>'
               + "\n".join(self.p) + "</svg>\n")
        (OUT / name).write_text(svg, encoding="utf-8")


def legend(s: Svg, right: int, y: int) -> None:
    x = right
    for key in ("cpu", "human", "claude", "gpu"):
        colour, label = KIND[key]
        x -= s.pill(x, y, label, colour, right=True) + 8


# ======================================================================================
# 1. Pipeline graph
# ======================================================================================
def pipeline() -> None:
    s = Svg(960, 1012, "Pipeline graph",
            ["LangGraph ", ("StateGraph", "mono"), " · one checkpointed thread per video · ",
             ("watch run --engine graph", "mono")])
    legend(s, 920, 40)

    NX, NW, NH, Y0, P = 104, 320, 60, 126, 88
    rows = [
        ("ensure_set", "fetch the set checklist, build CLIP index", "gpu"),
        ("detect", "match frames on the GPU, find moments", "gpu"),
        ("recover", "agent looks for cards detection missed", "claude"),
        ("auto_review", "confirm packs the evidence settles", "cpu"),
        ("review", "interrupt() until review.json is done", "human"),
        ("collect", "master-set progress and prices", "cpu"),
        ("narrate", "writer ⇄ critic script, then voice", "claude"),
        ("render", "ffmpeg edit, NVENC encode", "gpu"),
    ]
    files = ["cards.json · index.npz", "pulls.json · moments.json", "recovered.json",
             "review.json", "review.json · completed", "collection.json · values.json",
             "script.json · voice.mp3"]
    cy = [Y0 + i * P + NH / 2 for i in range(len(rows))]

    # checkpoint rail
    RAIL = 66
    cyl_top = Y0 + len(rows) * P + 14
    s.path([(RAIL, cy[0]), (RAIL, cyl_top + 2)], LIME, arrow=True, sw=2)
    s.text(48, (cy[0] + cyl_top) / 2, "checkpoint after every node", 12, fill=LIME,
           weight=600, anchor="middle", rotate=-90, ls="0.06em")

    for i, (name, desc, kind) in enumerate(rows):
        y = Y0 + i * P
        human = kind == "human"
        s.path([(RAIL, cy[i]), (NX - 2, cy[i])], LIME, arrow=False, sw=1.2)
        s.dot(RAIL, cy[i])
        s.node(NX, y, NW, NH, name, [desc], kind,
               fill="#1f1a10" if human else PANEL, stroke=AMBER if human else LINE)
        if i < len(rows) - 1:
            ax = NX + 44
            s.path([(ax, y + NH), (ax, y + P - 2)], MUTED)
            s.text(ax + 14, y + NH + 18, files[i], 12, fill=MUTED, mono=True)

    # right column
    RX, RW = 476, 444
    # input
    iy = Y0
    s.rect(RX + 30, iy, 300, NH, fill=PANEL2, stroke=LINE)
    s.text(RX + 50, iy + 26, "opening.mp4", 15, weight=700, mono=True)
    s.text(RX + 50, iy + 46, "dropped in data/inbox/<set>/", 12, fill=MUTED, mono=True)
    s.path([(RX + 30, cy[0]), (NX + NW + 2, cy[0])], INK)

    def connect(i, colour=MUTED):
        s.path([(NX + NW, cy[i]), (RX, cy[i])], colour, arrow=False, dash="2 5", sw=1.5)

    # local first (detect, recover)
    py = Y0 + P - 6
    s.panel(RX, py, RW, 2 * P - 16, "LOCAL FIRST", BLUE)
    s.lines(RX + 18, py + 60, [
        "Frames are matched on the GPU, in batches.",
        "The agent runs only when a pack is short. Its",
        "tools send the model scores, timestamps and",
        "card names, never frames."], size=14)
    connect(1, BLUE)
    connect(2, BLUE)

    # human stop (auto_review, review)
    py = Y0 + 3 * P - 6
    s.panel(RX, py, RW, 2 * P - 16, "THE ONE HUMAN STOP", AMBER)
    s.lines(RX + 18, py + 60, [
        [("auto_review", "mono"), " confirms what the evidence settles."],
        [("review", "mono"), " pauses with ", ("interrupt()", "mono"), " only if a pack"],
        ["is left. The review page writes ", ("review.json", "mono"), ";"],
        ["the graph resumes with ", ("Command(resume=True)", "mono"), "."]], size=14)
    connect(3, AMBER)
    connect(4, AMBER)

    # budget (narrate)
    py = Y0 + 5 * P - 6
    s.panel(RX, py, RW, 2 * P - 16, "BUDGET GUARD", LIME)
    s.lines(RX + 18, py + 60, [
        "Every Claude and ElevenLabs call is checked",
        "against the per-video budget ($1) before it is",
        ["made, then logged to ", ("costs.json", "mono"), ". Voice audio is"],
        "cached by content hash: re-renders are free."], size=14)
    connect(6, LIME)

    # output
    oy = Y0 + 7 * P
    grad = ('<linearGradient id="holo" x1="0" y1="0" x2="1" y2="1">'
            '<stop offset="0" stop-color="#ff8fd0"/><stop offset=".33" stop-color="#8fd3ff"/>'
            '<stop offset=".66" stop-color="#b6ffa8"/><stop offset="1" stop-color="#fff38f"/>'
            '</linearGradient>')
    s.p.append(grad)
    s.p.append(f'<rect x="{RX+30}" y="{oy}" width="300" height="{NH}" rx="14" fill="{PANEL2}" '
               f'stroke="url(#holo)" stroke-width="2"/>')
    s.text(RX + 50, oy + 26, "posts/<n>/post.mp4", 15, weight=700, mono=True)
    s.text(RX + 50, oy + 46, "1080×1920 · one per pack group", 12, fill=MUTED)
    s.path([(NX + NW, cy[7]), (RX + 28, cy[7])], INK)

    # checkpointer + resume rules
    cx0, cw = 40, 384
    ry = 10
    top = cyl_top + ry
    s.p.append(f'<path d="M{cx0},{top} a{cw/2},{ry} 0 0,0 {cw},0 v74 a{cw/2},{ry} 0 0,1 -{cw},0 z" '
               f'fill="{PANEL}" stroke="{LIME}" stroke-opacity="0.7" stroke-width="1.5"/>')
    s.p.append(f'<ellipse cx="{cx0+cw/2}" cy="{top}" rx="{cw/2}" ry="{ry}" fill="{PANEL2}" '
               f'stroke="{LIME}" stroke-opacity="0.7" stroke-width="1.5"/>')
    s.text(cx0 + cw / 2, top + 38, "SqliteSaver checkpoints", 15, weight=700, anchor="middle")
    s.text(cx0 + cw / 2, top + 60, "data/graph/checkpoints.sqlite · thread = slug", 12,
           fill=MUTED, mono=True, anchor="middle")

    py = cyl_top - 4
    s.panel(RX, py, RW, 150, "ON EVERY RUN", INK)
    rules = [("no checkpoint", ["invoke(state) from the start"]),
             ("paused at review", ["resume once review.json is complete"]),
             ("stopped mid-way", ["invoke(None) re-runs that node"]),
             ("stage failed", ["job.json records it → ", ("watch retry", LIME)])]
    for i, (k, v) in enumerate(rules):
        yy = py + 62 + i * 23
        s.text(RX + 18, yy, k, 13, fill=LIME, mono=True)
        s.text(RX + 168, yy, v, 13.5, fill=INK)
    s.path([(cx0 + cw + 2, top + 37), (RX - 2, top + 37)], LIME, arrow=False, dash="2 5")
    s.save("pipeline.svg")


# ======================================================================================
# 2. Review checkpoint
# ======================================================================================
def review() -> None:
    s = Svg(960, 830, "Human review checkpoint",
            [("review/auto.py", "mono"), " · ", ("REVIEW_MODE", "mono"),
             " decides how often a person is needed"])

    def section(y, n, label):
        s.text(40, y, n, 12, fill=LIME, weight=800, mono=True)
        s.text(62, y, label, 12, fill=MUTED, weight=700, ls="0.1em")

    section(132, "1", "EVERY PACK IS CHECKED")
    gy, gh = 150, 80
    s.node(40, gy, 112, gh, "each pack", ["after recover"], mono=False, fill=PANEL2)
    gates = [("count matches", ["with the agent's finds", "(unsure ones wait)"]),
             ("fits slot layout", ["so reverse holos", "are known"]),
             ("each pull trusted", ["score ≥ threshold, lead", "≥ 0.02 over next card"])]
    gx = [178, 388, 598]
    GW = 186
    for x, (name, desc) in zip(gx, gates, strict=True):
        s.node(x, gy, GW, gh, name, desc, mono=False)
    s.node(810, gy, 110, gh, "confirmed", ["decided_by", "= auto"], mono=False,
           fill="#171d08", stroke=LIME, name_fill=LIME)
    mid = gy + gh / 2
    for a, b in [(152, 178), (178 + GW, 388), (388 + GW, 598), (598 + GW, 810)]:
        s.path([(a, mid), (b - 2, mid)], LIME)
    for a, b in [(178 + GW, 388), (388 + GW, 598), (598 + GW, 810)]:
        s.text((a + b) / 2, mid - 9, "yes", 11, fill=LIME, weight=700, anchor="middle")
    py = 272
    for x in gx:
        s.path([(x + GW / 2, gy + gh), (x + GW / 2, py - 2)], AMBER)
        s.text(x + GW / 2 + 10, gy + gh + 24, "no", 11, fill=AMBER, weight=700)
    # gates 1-2 hold the whole pack (a missing card shifts every slot); gate 3 is per card
    s.rect(178, py, 388 + GW - 178, 44, fill="#1f1a10", stroke=AMBER)
    s.text((178 + 388 + GW) / 2, py + 27,
           ["whole pack stays pending (", ("auto_note", "mono"), " says why)"],
           14, anchor="middle")
    s.rect(598, py, GW, 44, fill="#1f1a10", stroke=AMBER)
    s.text(598 + GW / 2, py + 27, "only that card waits", 14, anchor="middle")

    section(366, "2", "REVIEW_MODE DECIDES WHO LOOKS")
    cy0, ch, cw = 384, 176, 212
    modes = [("always", None, ["No auto-review.", "A person reviews", "every pack."],
              "every video", AMBER),
             ("shadow", "default", ["Decisions logged to", [("auto_review.json", "mono"), ";"],
                                    "a person reviews blind,", "so labels stay unbiased."],
              "every video", AMBER),
             ("exceptions", None, ["Decisions applied.", "Pauses only for pending",
                                   "cards; clean videos run", "straight to render."],
              "only for exceptions", LIME),
             ("off", None, ["Never pauses. Leftovers", "keep detection's guess,",
                            "marked UNCHECKED."], "never", MUTED)]
    for i, (name, tag, body, pauses, colour) in enumerate(modes):
        x = 40 + i * (cw + 10)
        s.rect(x, cy0, cw, ch, fill=PANEL, stroke=LINE)
        s.text(x + 18, cy0 + 32, name, 17, weight=700, mono=True)
        if tag:
            s.pill(x + cw - 14, cy0 + 16, tag.upper(), LIME, right=True)
        s.lines(x + 18, cy0 + 60, body, size=13.5, lh=20, fill=MUTED)
        s.p.append(f'<line x1="{x+18}" y1="{cy0+ch-44}" x2="{x+cw-18}" y2="{cy0+ch-44}" '
                   f'stroke="{LINE}" stroke-width="1.5"/>')
        s.text(x + 18, cy0 + ch - 18, "pauses:", 12, fill=MUTED)
        s.text(x + 70, cy0 + ch - 18, pauses, 13, fill=colour, weight=700)

    section(604, "3", "FINISHED REVIEWS BECOME LABELLED DATA")
    ry, rh = 624, 140
    cx0, cw2, er = 40, 250, 10
    s.p.append(f'<path d="M{cx0},{ry+er} a{cw2/2},{er} 0 0,0 {cw2},0 v{rh-2*er} '
               f'a{cw2/2},{er} 0 0,1 -{cw2},0 z" fill="{PANEL}" stroke="{LINE}" '
               f'stroke-width="1.5"/>')
    s.p.append(f'<ellipse cx="{cx0+cw2/2}" cy="{ry+er}" rx="{cw2/2}" ry="{er}" fill="{PANEL2}" '
               f'stroke="{LINE}" stroke-width="1.5"/>')
    s.text(cx0 + cw2 / 2, ry + 62, "pulls.json + review.json", 13.5, weight=700, mono=True,
           anchor="middle")
    s.text(cx0 + cw2 / 2, ry + 84, "detector output + human decisions", 12.5, fill=MUTED,
           anchor="middle")
    s.text(cx0 + cw2 / 2, ry + 102, "(detected pulls are never edited)", 12.5, fill=MUTED,
           anchor="middle")
    tools = [("review replay", "silent errors vs. the person"),
             ("review fit", "learns the trust threshold"),
             ("export-testset", "pytest ratchet on silent errors")]
    bx, bw, bh = 350, 420, 40
    bys = [ry + 4 + i * 48 for i in range(3)]
    bus = 320
    s.path([(cx0 + cw2, ry + rh / 2), (bus, ry + rh / 2)], MUTED, arrow=False)
    s.path([(bus, bys[0] + bh / 2), (bus, bys[2] + bh / 2)], MUTED, arrow=False, r=0)
    for y, (name, desc) in zip(bys, tools, strict=True):
        s.path([(bus, y + bh / 2), (bx - 2, y + bh / 2)], MUTED)
        s.rect(bx, y, bw, bh, fill=PANEL, stroke=LIME if name == "review fit" else LINE, rx=12)
        s.text(bx + 16, y + 25, name, 13.5, weight=700, mono=True,
               fill=LIME if name == "review fit" else INK)
        s.text(bx + 150, y + 25, desc, 13.5, fill=MUTED)
    # feedback: fit → gate 3
    fy = bys[1] + bh / 2
    s.path([(bx + bw, fy), (940, fy), (940, 112), (598 + GW / 2, 112), (598 + GW / 2, gy - 2)],
           LIME, dash="5 6", sw=1.6, r=16)
    s.text(932, 330, "fitted threshold", 12, fill=LIME, weight=700, anchor="middle",
           rotate=-90, ls="0.06em")
    s.text(40, ry + rh + 34, ["The reviewer never grades itself: ", ("replay", "mono"),
                              " refuses reviews with untouched auto decisions, and ",
                              ("fit", "mono"), " learns only from human ones."], 13, fill=MUTED)
    s.save("review.svg")


# ======================================================================================
# 3. Recovery agent
# ======================================================================================
def agent() -> None:
    s = Svg(960, 740, "Recovery agent",
            [("recover/agent.py", "mono"), " · a two-node LangGraph tool loop inside the ",
             ("recover", "mono"), " node"])
    X, W = 190, 300
    s.node(X, 116, W, 44, "a pack came up short", [], mono=False, fill=PANEL2)
    s.path([(X + W / 2, 160), (X + W / 2, 192)], INK)
    ay, ty, h = 194, 352, 80
    s.node(X, ay, W, h, "agent", ["budget check, then one Claude call",
                                  "history prompt-cached between turns"], "claude")
    s.node(X, ty, W, h, "tools", ["runs every tool the model asked for",
                                  "on the cached detections"], "gpu")
    s.path([(X + 100, ay + h), (X + 100, ty - 2)], LIME, sw=1.8)
    s.text(X + 88, ay + h + 44, "tool_use", 12.5, fill=LIME, mono=True, anchor="end")
    s.path([(X + 200, ty), (X + 200, ay + h + 2)], BLUE, sw=1.8)
    s.text(X + 212, ay + h + 44, "results", 12.5, fill=BLUE, mono=True)

    oy = 512
    s.path([(X + W / 2, ty + h), (X + W / 2, oy - 2)], INK)
    s.text(X + W / 2 + 12, ty + h + 30, [("submit_findings", LIME), " or turn limit"], 12.5,
           fill=MUTED)
    s.node(X, oy, W, 64, "recovered.json", ["suggestions, tool log, cost or error"])
    # agent's own exit
    s.path([(X, ay + h / 2), (X - 40, ay + h / 2), (X - 40, oy + 32), (X - 2, oy + 32)], MUTED)
    s.text(X - 52, 330, "refusal, cut off", 12, fill=MUTED, anchor="end")
    s.text(X - 52, 348, "or no tool call", 12, fill=MUTED, anchor="end")
    ry = 620
    s.path([(X + W / 2, oy + 64), (X + W / 2, ry - 2)], AMBER)
    s.node(X, ry, W, 80, "review", ["seeded with pending", "'agent: missed card?' pulls"],
           "human", fill="#1f1a10", stroke=AMBER)

    PX, PW = 540, 380
    py = ay
    s.panel(PX, py, PW, 332, "LOCAL TOOLS · NO FRAMES SENT", BLUE)
    tools = [("short_packs", "packs with fewer cards than expected"),
             ("pack_overview", "slots, leads, repeats, gaps"),
             ("scan_window", "GPU rescan of a window, looser thresholds"),
             ("check_fit", "do these cards fit the slot order?"),
             ("find_cards", "search the set by name"),
             ("submit_findings", "finish: suggestions + confidence")]
    for i, (name, desc) in enumerate(tools):
        yy = py + 64 + i * 45
        s.text(PX + 18, yy, name, 14, fill=LIME if name == "submit_findings" else INK,
               mono=True, weight=700)
        s.text(PX + 18, yy + 19, desc, 13, fill=MUTED)
    s.path([(X + W, ty + h / 2), (PX - 2, ty + h / 2)], BLUE, arrow=False, dash="2 5")

    gy = 552
    s.panel(PX, gy, PW, 148, "GUARDS", AMBER)
    s.lines(PX + 18, gy + 60, ["The turn limit is an edge, not a prompt line.",
                               "Scans and turns scale with short packs.",
                               "Budget checked before every model call.",
                               "Any failure is recorded; the video goes on."], size=13.5, lh=21)
    s.save("agent.svg")


# ======================================================================================
# 4. Writer ⇄ critic
# ======================================================================================
def critic() -> None:
    s = Svg(960, 800, "Script writer ⇄ critic",
            [("narration/writer.py", "mono"),
             " · write → critique → rewrite, then keep the best attempt"])
    X, W = 210, 300
    s.node(X, 116, W, 64, "computed facts only", ["pull ids, new/duplicate, airtime"],
           mono=False, fill=PANEL2)
    wy, cy, h = 214, 344, 80
    s.path([(X + W / 2, 180), (X + W / 2, wy - 2)], INK)
    s.node(X, wy, W, h, "write", ["structured output (ScriptDraft)",
                                  "every line anchored to a pull id"], "claude")
    s.path([(X + W / 2, wy + h), (X + W / 2, cy - 2)], INK)
    s.node(X, cy, W, h, "critique", ["free deterministic checks",
                                     "+ optional LLM style judge"], "cpu")
    # rewrite loop
    s.path([(X, cy + h / 2), (X - 46, cy + h / 2), (X - 46, wy + h / 2), (X - 2, wy + h / 2)],
           AMBER, sw=1.8)
    for i, t in enumerate(["rewrite with", "every problem", "and the last", "draft (≤ 2,",
                           "budget checked)"]):
        s.text(X - 58, 270 + i * 17, t, 12.5, fill=AMBER, anchor="end")

    ky = 484
    s.path([(X + W / 2, cy + h), (X + W / 2, ky - 2)], INK)
    s.text(X + W / 2 + 12, cy + h + 22, "passed, or out of", 12.5, fill=MUTED)
    s.text(X + W / 2 + 12, cy + h + 39, "rewrites or budget", 12.5, fill=MUTED)
    s.node(X, ky, W, 64, "keep the best attempt", ["fewest problems, latest on a tie"],
           mono=False)
    oy = 582
    s.path([(X + W / 2, ky + 64), (X + W / 2, oy - 2)], INK)
    s.node(X, oy, W, 64, "script.json", ["critique.json keeps every attempt"])
    vy = 680
    s.path([(X + W / 2, oy + 64), (X + W / 2, vy - 2)], INK)
    s.node(X, vy, W, 80, "ElevenLabs", ["one request per post, per-word", "timings → voice.json"],
           "api", mono=False)

    PX, PW = 570, 350
    py = wy
    s.panel(PX, py, PW, 400, "CHECKS", MUTED)
    checks = [
        ("Contract", ["anchored to intro, outro or a real",
                      "pull id, reveal order, ≤ 20 words"]),
        ("Spoilers", ["no hit or special rarity named", "before it appears"]),
        ("Facts", ["pack numbers, rarities, outside", "cards, new vs duplicate claims"]),
        ("Timing", ["words per stretch vs that card's", "seconds on screen (15% slack)"]),
        ("Style judge · LLM, optional", ["only major breaks of the style",
                                         "guide trigger a rewrite"]),
    ]
    for i, (name, desc) in enumerate(checks):
        yy = py + 64 + i * 66
        s.text(PX + 18, yy, name, 14.5, weight=700,
               fill=LIME if name.startswith("Style") else INK)
        s.lines(PX + 18, yy + 20, desc, size=13, lh=18, fill=MUTED)
    s.path([(X + W, cy + h / 2), (PX - 2, cy + h / 2)], MUTED, arrow=False, dash="2 5")
    s.save("critic.svg")


pipeline()
review()
agent()
critic()

print(f"wrote 4 diagrams to {OUT}")
