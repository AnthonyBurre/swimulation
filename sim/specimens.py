"""Specimen cards: one SVG per evolved species, for the README or anywhere else.

    uv run python -m sim.specimens runs/*.npz --per-run 1 --out-dir docs/specimens

For each saved run, the living population is grouped into species by genome
similarity (swimmers whose wiring is close to a common "type specimen"), and
the most numerous get a card each, named <run>-<rank>.svg. A card shows:

    - the brain laid open on the top half: sensor grids at the top, hidden
      neurons in the middle, motors at the bottom; strongest connections only
      (sepia excites, indigo inhibits)
    - the body standing on its tail on the bottom half, with a leader from its
      brain up to the diagram, and notes on mass, energy store and the
      shape of its eye (field of view and sight range)
    - the run, the species' share of the population and its median generation

Every card is drawn at the same scale (--unit), and cards made together share
one size, so they can be set side by side with their baselines level. A ticket-style
border runs round the edge.
Plain SVG with no external resources, so it renders on GitHub.
"""

import argparse
import colorsys
import html
from pathlib import Path

import numpy as np

from .ecology import Ecosystem
from .genome import MATRICES

PAPER, INK, FADED, RULE = "#efe3c4", "#3f2c1b", "#7f6547", "#c9b48a"
EXCITE, INHIBIT = "#8e3b1c", "#33507a"
WASH = {"closeness": "#4f7a86", "size": "#9a7a3a", "body": "#5f6670",
        "food": "#6f8f55", "swimmer": "#a5582c", "obstacle": "#77587f"}
SCRIPT = "'Snell Roundhand','Apple Chancery','Segoe Script','URW Chancery L',Georgia,serif"
HAND = "'Apple Chancery','Segoe Print','URW Chancery L',Georgia,serif"
SERIF = "Georgia,'Times New Roman',serif"
MAX_EDGES = 90


# ---------------------------------------------------------------- species
def genome_vectors(eco, idx):
    g = eco.genomes
    return np.concatenate([(g.W[k][idx] * g.M[k][idx]).reshape(idx.size, -1) for k in MATRICES], axis=1)


def species(eco, max_species=6):
    """Greedy clustering: repeatedly take the genome with the most close relatives as a type
    specimen and assign those relatives to its species. 'Close' is the 20th percentile of all
    pairwise genome distances in this population."""
    alive = np.flatnonzero(eco.world.alive)
    X = genome_vectors(eco, alive).astype(np.float64)
    sq = (X ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))
    tri = D[np.triu_indices(len(alive), 1)]
    thr = np.percentile(tri, 20) if tri.size else 0.0
    left = np.ones(len(alive), bool)
    out = []
    while left.any() and len(out) < max_species:
        near = (D <= thr) & left[None, :] & left[:, None]
        centre = int(near.sum(1).argmax())
        members = np.flatnonzero(near[centre])
        medoid = members[D[np.ix_(members, members)].sum(1).argmin()]
        out.append((alive[medoid], alive[members]))
        left[members] = False
    return out, len(alive)


# ---------------------------------------------------------------- specimen data
def describe(eco, slot, members, pop, run, rank):
    g, w, cfg, L = eco.genomes, eco.world, eco.cfg, eco.senses
    M = {k: g.M[k][slot] for k in MATRICES}
    Wt = {k: g.W[k][slot] * M[k] for k in MATRICES}
    chans = list(L.channels)
    K = L.K
    out_w = np.abs(Wt["ih"]).sum(1) + np.abs(Wt["io"]).sum(1)
    att = np.array([out_w[c * K:(c + 1) * K].sum() for c in range(len(chans))] + [out_w[len(chans) * K:].sum()])
    att = att / (att.sum() or 1)
    plastic = cfg.brain.plasticity != "none"
    neurons = int(eco.n_neurons[slot])
    mass = float(w.mass[slot])
    return dict(
        run=run, rank=rank, habitat="sea with carnivores" if cfg.predation.enabled else "sea without carnivores", M=M, W=Wt, chans=chans, K=K, rh=cfg.senses.rays_h, rv=cfg.senses.rays_v,
        proprio=list(L.layout()["proprio"]), out_w=out_w, attention=dict(zip(chans + ["body"], att)),
        hidden=np.flatnonzero(g.neuron[slot]), neurons=neurons, conns=int(eco.n_conns[slot]),
        direct=int(M["io"].sum()), mass=mass, cap=float(w.cap[slot]),
        eta=float(eco.brains.eta[slot]) if plastic else None,
        share=members.size / pop, count=members.size, pop=pop,
        gen=int(np.median(eco.generation[members])), rgb=tuple(w.color[slot]),
        agent_radius=cfg.world.agent_radius, **L.eye_info(slot))


# ---------------------------------------------------------------- drawing helpers
def esc(s):
    return html.escape(str(s), quote=True)


def text(x, y, s, size=12, fill=INK, anchor="start", family=SERIF, style="normal", extra="", halo=False):
    if halo:
        extra += f' stroke="{PAPER}" stroke-width="3.5" stroke-opacity="0.9" paint-order="stroke"'
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-style="{style}" {extra}>{esc(s)}</text>')


def wash(rgb):
    """Lineage colour, faded like watercolour on old paper."""
    h, s, v = colorsys.rgb_to_hsv(*rgb)
    r, g, b = colorsys.hsv_to_rgb(h, s * 0.38, 0.58 + 0.2 * v)
    return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))


def defs():
    return f"""<defs>
  <filter id="paper" x="0" y="0" width="100%" height="100%">
    <feTurbulence type="fractalNoise" baseFrequency="0.85" numOctaves="3" seed="11"/>
    <feColorMatrix values="0 0 0 0 0.30  0 0 0 0 0.21  0 0 0 0 0.10  0 0 0 0.10 0"/>
  </filter>
  <filter id="foxing" x="0" y="0" width="100%" height="100%">
    <feTurbulence type="fractalNoise" baseFrequency="0.006" numOctaves="4" seed="4"/>
    <feColorMatrix values="0 0 0 0 0.45  0 0 0 0 0.30  0 0 0 0 0.12  0 0 0 0.55 -0.22"/>
  </filter>
  <filter id="ink" x="-5%" y="-5%" width="110%" height="110%">
    <feTurbulence type="fractalNoise" baseFrequency="0.04" numOctaves="2" seed="2"/>
    <feDisplacementMap in="SourceGraphic" scale="1.6"/>
  </filter>
  <filter id="watercolour" x="-10%" y="-10%" width="120%" height="120%">
    <feTurbulence type="fractalNoise" baseFrequency="0.05" numOctaves="3" seed="9"/>
    <feDisplacementMap in="SourceGraphic" scale="4"/>
  </filter>
  <radialGradient id="vignette" cx="50%" cy="45%" r="75%">
    <stop offset="60%" stop-color="{INK}" stop-opacity="0"/>
    <stop offset="100%" stop-color="{INK}" stop-opacity="0.22"/>
  </radialGradient>
  <pattern id="scales" width="7" height="6" patternUnits="userSpaceOnUse">
    <path d="M0,6 a3.5,3.5 0 0,1 7,0" fill="none" stroke="{INK}" stroke-opacity="0.28" stroke-width="0.6"/>
  </pattern>
</defs>"""


def fish_upright(cx, base, r, fill, tag):
    """The viewer's fish (ellipsoid body, tail fin, dorsal fin) drawn nose-up, tail tip on `base`.
    Returns svg and anchor points for labels."""
    cy = base - 2.65 * r
    bx = 1.7 * r
    # horizontal fish facing +x, then rotated -90 degrees about its centre
    tail = f"M{-bx + 0.15 * r:.1f},0 L{-bx - 0.95 * r:.1f},{-0.75 * r:.1f} Q{-bx - 0.6 * r:.1f},0 " \
           f"{-bx - 0.95 * r:.1f},{0.75 * r:.1f} Z"
    dorsal = f"M{-0.75 * r:.1f},{-0.62 * r:.1f} Q{-0.35 * r:.1f},{-1.35 * r:.1f} {0.4 * r:.1f},{-0.66 * r:.1f}"
    pectoral = f"M{0.35 * r:.1f},{0.25 * r:.1f} q{-0.5 * r:.1f},{0.35 * r:.1f} {-0.75 * r:.1f},{0.2 * r:.1f}"
    gill = f"M{0.55 * r:.1f},{-0.55 * r:.1f} q{0.2 * r:.1f},{0.55 * r:.1f} 0,{1.1 * r:.1f}"
    stroke = f'stroke="{INK}" stroke-width="1.1" stroke-linejoin="round"'
    s = [f'<g transform="translate({cx:.1f},{cy:.1f}) rotate(-90)">',
         f'<g filter="url(#watercolour)" opacity="0.85">'
         f'<path d="{tail}" fill="{fill}"/><path d="{dorsal} Z" fill="{fill}"/>'
         f'<ellipse rx="{bx:.1f}" ry="{0.75 * r:.1f}" fill="{fill}"/></g>',
         f'<ellipse rx="{bx:.1f}" ry="{0.75 * r:.1f}" fill="url(#scales)"/>',
         f'<g filter="url(#ink)" fill="none" {stroke}>'
         f'<path d="{tail}"/><path d="{dorsal}"/>'
         f'<ellipse rx="{bx:.1f}" ry="{0.75 * r:.1f}"/>'
         f'<path d="{gill}" stroke-width="0.8"/><path d="{pectoral}" stroke-width="0.8"/>'
         f'<path d="M{-bx - 0.3 * r:.1f},{-0.45 * r:.1f} l{0.25 * r:.1f},{0.45 * r:.1f} l{-0.25 * r:.1f},{0.45 * r:.1f}" '
         f'stroke-width="0.5"/></g>',
         f'<circle cx="{1.05 * r:.1f}" cy="{-0.15 * r:.1f}" r="{max(1.6, 0.11 * r):.1f}" fill="{INK}"/>',
         '</g>']
    # anchors, rotated: (dx, dy) -> (dy, -dx)
    rot = lambda dx, dy: (cx + dy, cy - dx)
    anchors = dict(brain=rot(0.8 * r, -0.35 * r), eye=rot(1.05 * r, -0.15 * r), belly=rot(-0.1 * r, 0.55 * r),
                   flank=rot(-0.9 * r, -0.45 * r), top=cy - bx, left=cx - 1.35 * r, right=cx + 0.75 * r)
    return "\n".join(s), anchors


def note(x0, y0, x1, y1, lines, side, size=14.5):
    """Handwritten-style annotation with a leader line from the feature at (x0, y0) to (x1, y1).
    side="left": the text sits left of x1 (right-aligned); "right": it starts right of x1."""
    anchor = "end" if side == "left" else "start"
    tx = x1 - 4 if side == "left" else x1 + 4
    out = [f'<path d="M{x0:.1f},{y0:.1f} Q{(x0 + x1) / 2:.1f},{y0:.1f} {x1:.1f},{y1:.1f}" fill="none" '
           f'stroke="{INK}" stroke-width="0.6" filter="url(#ink)"/>',
           f'<circle cx="{x0:.1f}" cy="{y0:.1f}" r="1.4" fill="{INK}"/>']
    for i, ln in enumerate(lines):
        out.append(text(tx, y1 + 4 + i * (size + 1.5), ln, size if i == 0 else size - 2,
                        INK if i == 0 else FADED, anchor, HAND, "italic"))
    return "\n".join(out)


# ---------------------------------------------------------------- the dissected brain
def brain(sp, x0, y0, w):
    """Vertical wiring diagram: retinas at the top, hidden row, motors at the bottom."""
    chans, K, rh, rv = sp["chans"], sp["K"], sp["rh"], sp["rv"]
    Wt, M, out_w = sp["W"], sp["M"], sp["out_w"]
    s = []
    cs = 6
    gw = rh * cs
    gap = (w - len(chans) * gw) / max(len(chans) - 1, 1) if len(chans) > 1 else 0
    gap = min(gap, 14)
    total = len(chans) * gw + (len(chans) - 1) * gap
    gx0 = x0 + (w - total) / 2
    pos = {}
    grids = []
    for c, ch in enumerate(chans):
        gx = gx0 + c * (gw + gap)
        grids.append((ch, gx))
        for k in range(K):
            row, col = k // rh, k % rh
            pos[c * K + k] = (gx + col * cs + cs / 2, y0 + (rv - 1 - row) * cs + cs / 2)
    py = y0 + rv * cs + 16
    n_p = len(sp["proprio"])
    for p in range(n_p):
        pos[len(chans) * K + p] = (x0 + w / 2 + (p - (n_p - 1) / 2) * 16, py)
    hy, my = y0 + 100, y0 + 165
    hid = sp["hidden"]
    if hid.size:
        xs = np.array([pos[i][0] for i in range(len(out_w))])
        wsum = np.abs(Wt["ih"][:, hid]).sum(0) + 1e-9
        order = hid[np.argsort((np.abs(Wt["ih"][:, hid]) * xs[:, None]).sum(0) / wsum)]
        step = min(13, (w - 20) / max(hid.size, 1))
        hpos = {int(j): (x0 + w / 2 + (p - (hid.size - 1) / 2) * step, hy) for p, j in enumerate(order)}
    else:
        hpos = {}
    mpos = {o: (x0 + w / 2 + (o - 1) * 80, my) for o in range(3)}

    edges = []
    for i, j in zip(*np.nonzero(M["ih"])):
        if j in hpos:
            edges.append((Wt["ih"][i, j], pos[i], hpos[j], False))
    for i, o in zip(*np.nonzero(M["io"])):
        edges.append((Wt["io"][i, o], pos[i], mpos[o], False))
    for j, o in zip(*np.nonzero(M["ho"])):
        if j in hpos:
            edges.append((Wt["ho"][j, o], hpos[j], mpos[o], False))
    for a, b in zip(*np.nonzero(M["hh"])):
        if a in hpos and b in hpos:
            edges.append((Wt["hh"][a, b], hpos[a], hpos[b], True))
    edges.sort(key=lambda e: -abs(e[0]))
    shown = edges[:MAX_EDGES]
    top = abs(shown[0][0]) if shown else 1
    s.append('<g filter="url(#ink)" fill="none">')
    for wv, (xa, ya), (xb, yb), rec in reversed(shown):
        f = abs(wv) / top
        col = EXCITE if wv > 0 else INHIBIT
        if rec:
            drop = 10 + abs(xb - xa) * 0.25
            d = (f"M{xa:.1f},{ya:.1f} C{xa:.1f},{ya + drop:.1f} {xb:.1f},{yb + drop:.1f} {xb:.1f},{yb:.1f}"
                 if abs(xb - xa) > 0.5 else f"M{xa - 2:.1f},{ya:.1f} a5,5 0 1,0 4,0")
        else:
            m = (ya + yb) / 2
            d = f"M{xa:.1f},{ya:.1f} C{xa:.1f},{m:.1f} {xb:.1f},{m:.1f} {xb:.1f},{yb:.1f}"
        s.append(f'<path d="{d}" stroke="{col}" stroke-opacity="{0.18 + 0.62 * f:.2f}" '
                 f'stroke-width="{0.35 + 1.4 * f:.2f}"/>')
    s.append("</g>")

    peak = out_w.max() or 1
    for c, (ch, gx) in enumerate(grids):
        s.append(f'<rect x="{gx - 0.5:.1f}" y="{y0 - 0.5:.1f}" width="{gw + 1}" height="{rv * cs + 1}" '
                 f'fill="{PAPER}" stroke="{INK}" stroke-width="0.4"/>')
        for k in range(K):
            x, y = pos[c * K + k]
            a = 0.06 + 0.9 * out_w[c * K + k] / peak
            s.append(f'<rect x="{x - cs / 2 + 0.4:.1f}" y="{y - cs / 2 + 0.4:.1f}" width="{cs - 0.8}" '
                     f'height="{cs - 0.8}" fill="{WASH.get(ch, INK)}" fill-opacity="{a:.2f}"/>')
        s.append(text(gx + gw / 2, y0 - 6, ch, 11, FADED, "middle", SERIF, "italic"))
    for p, nm in enumerate(sp["proprio"]):
        x, y = pos[len(chans) * K + p]
        a = 0.06 + 0.9 * out_w[len(chans) * K + p] / peak
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{PAPER}" stroke="{INK}" stroke-width="0.4"/>')
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="{WASH["body"]}" fill-opacity="{a:.2f}"/>')
    s.append(text(x0 + w / 2 - (n_p - 1) / 2 * 16 - 8, py + 3, "body", 11, FADED, "end", SERIF, "italic"))
    for x, y in hpos.values():
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="{PAPER}" stroke="{INK}" stroke-width="0.9"/>')
    if not hid.size:
        s.append(text(x0 + w / 2, hy + 4, "— nothing between eye and fin —", 13, FADED, "middle", HAND, "italic",
                      halo=True))
    for o, (x, y) in mpos.items():
        s.append(f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" fill="{INK}"/>')
        s.append(text(x, y + 19, ["thrust", "yaw", "pitch"][o], 13, INK, "middle", SERIF, "italic"))
    return "\n".join(s), my + 22


# ---------------------------------------------------------------- the card
PAD = 18
BRAIN_TOP = 128                 # top of the sensor grids
NOTE_TOP = 360                  # first line of the brain note, under the diagram
FISH_TOP = 412                  # the tallest fish in a batch starts here


def note_box(nt, size=14.5):
    """Rough ink box (x0, y0, x1, y1) of a note's text, for keeping notes apart."""
    _, _, x, y, lines, side = nt
    w = max(len(ln) for ln in lines) * 0.5 * size
    x0 = x - 4 - w if side == "left" else x + 4
    return x0, y - size + 4, x0 + w, y + 6 + (len(lines) - 1) * (size + 1.5)


def unclash(notes, fixed=(), pad=6):
    """Nudge notes down until no text box overlaps another note or a fixed box."""
    for _ in range(100):
        moved = False
        for a in range(len(notes)):
            A = note_box(notes[a])
            for B in [note_box(n) for n in notes[:a]] + list(fixed):
                if A[0] < B[2] + pad and B[0] < A[2] + pad and A[1] < B[3] + pad and B[1] < A[3] + pad:
                    notes[a][3] += B[3] + pad - A[1]
                    A = note_box(notes[a])
                    moved = True
        if not moved:
            break
    return notes


MARGIN = 26                     # room around the card's content for the border


def border(W, H, inset=19, r=12, gap=5.5):
    """A printed edge, like a ticket's: a strip of short ticks along each side, and inside it a
    ruled frame with cut-in corners and a dot in each notch."""
    out = [f'<g stroke="{INK}" stroke-opacity="0.75" filter="url(#ink)">']
    d = []
    for i in range(int((W - 2 * inset - 2 * r) / gap) + 1):
        x = inset + r + i * gap
        d.append(f"M{x:.1f},5v8M{x:.1f},{H - 13:.1f}v8")
    for i in range(int((H - 2 * inset - 2 * r) / gap) + 1):
        y = inset + r + i * gap
        d.append(f"M5,{y:.1f}h8M{W - 13:.1f},{y:.1f}h8")
    out.append(f'<path d="{"".join(d)}" stroke-width="1.1"/>')
    x0, y0, x1, y1 = inset, inset, W - inset, H - inset
    out.append(f'<path d="M{x0 + r},{y0} H{x1 - r} A{r},{r} 0 0 0 {x1},{y0 + r} V{y1 - r} '
               f'A{r},{r} 0 0 0 {x1 - r},{y1} H{x0 + r} A{r},{r} 0 0 0 {x0},{y1 - r} V{y0 + r} '
               f'A{r},{r} 0 0 0 {x0 + r},{y0} Z" fill="none" stroke-width="1.4"/>')
    out.append("</g>")
    out += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2" fill="{INK}"/>'
            for x, y in ((x0 + 4, y0 + 4), (x1 - 4, y0 + 4), (x0 + 4, y1 - 4), (x1 - 4, y1 - 4))]
    return "\n".join(out)


def card_size(specs, unit):
    """Width and height shared by a batch of cards, so they line up side by side at one scale."""
    r = unit * np.cbrt(max(sp["mass"] for sp in specs))
    W = max(440, 2 * (1.35 * r + 168))
    return W, FISH_TOP + 4.35 * r + 56


def card(sp, unit, W, H):
    """One species: its brain laid open on the top half, the body standing on its tail below,
    with a leader from the body's brain up to the diagram."""
    cx, base = W / 2, H - 56
    TW, TH = W + 2 * MARGIN, H + 2 * MARGIN
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{TW:.0f}" height="{TH:.0f}" '
         f'viewBox="0 0 {TW:.0f} {TH:.0f}">',
         defs(),
         f'<rect width="{TW:.0f}" height="{TH:.0f}" fill="{PAPER}"/>',
         f'<rect width="{TW:.0f}" height="{TH:.0f}" filter="url(#foxing)"/>',
         f'<rect width="{TW:.0f}" height="{TH:.0f}" filter="url(#paper)"/>',
         f'<rect width="{TW:.0f}" height="{TH:.0f}" fill="url(#vignette)"/>',
         border(TW, TH),
         f'<g transform="translate({MARGIN},{MARGIN})">']

    # who this is
    s.append(text(cx, 34, sp["habitat"].upper(), 11, FADED, "middle", SERIF, extra='letter-spacing="2.5"'))
    s.append(text(cx, 62, f"{sp['run']}, species {sp['rank']}", 21, INK, "middle", SERIF, "italic"))
    s.append(text(cx, 84, f"{sp['count']} of {sp['pop']} living · generation ~{sp['gen']}",
                  13, FADED, "middle", SERIF, "italic"))

    # the brain, and a brace beneath it for the leader to hang from
    g, bottom = brain(sp, PAD, BRAIN_TOP, W - 2 * PAD)
    s.append(g)
    lx, by = cx - 40, bottom + 12
    s.append(f'<path d="M{cx - 120:.1f},{by - 6:.1f} q0,6 6,6 H{lx - 6:.1f} q6,0 6,6 q0,-6 6,-6 '
             f'H{cx + 114:.1f} q6,0 6,-6" fill="none" stroke="{INK}" stroke-width="0.7" filter="url(#ink)"/>')

    # the body, on a baseline, with a ruler in world units
    r = unit * np.cbrt(sp["mass"])
    body, a = fish_upright(cx, base, r, wash(sp["rgb"]), "")
    s.append(body)
    rx, ppu = PAD + 8, unit / sp["agent_radius"]
    s.append(f'<g filter="url(#ink)" stroke="{INK}" stroke-width="0.8">'
             f'<line x1="{rx}" y1="{base}" x2="{rx}" y2="{FISH_TOP:.1f}"/>')
    u = 0
    while base - u * ppu >= FISH_TOP:
        y = base - u * ppu
        s.append(f'<line x1="{rx}" y1="{y:.1f}" x2="{rx + (8 if u % 5 == 0 else 4)}" y2="{y:.1f}"/>')
        u += 1
    s.append("</g>")
    s.append(f'<text transform="translate({rx - 6},{base - 2}) rotate(-90)" font-family="{SERIF}" font-size="11" '
             f'font-style="italic" fill="{FADED}">{u - 1} world units</text>')
    s.append(f'<path d="M{PAD},{base} L{W - PAD},{base}" stroke="{INK}" stroke-width="0.9" filter="url(#ink)"/>')

    # leader from the body's brain up to the diagram, with the brain's tally beside it
    fx, fy = a["brain"]
    s.append(f'<path d="M{lx:.1f},{by + 6:.1f} V{NOTE_TOP + 46} C{lx:.1f},{NOTE_TOP + 66} {fx:.1f},{fy - 24:.1f} '
             f'{fx:.1f},{fy:.1f}" fill="none" stroke="{INK}" stroke-width="0.6" filter="url(#ink)"/>')
    s.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="1.4" fill="{INK}"/>')
    nb = sp["neurons"]
    tally = [f"brain: {nb} neuron{'s' if nb != 1 else ''}" if nb else "no brain: reflexes only",
             f"{sp['conns']} nerves · {sp['direct']} eye-to-fin"]
    if sp["eta"] is not None:
        tally.append("rewires itself as it lives" if sp["eta"] > 0.005 else
                     "unlearns what fires together" if sp["eta"] < -0.005 else "scarcely learns in its life")
    for k, ln in enumerate(tally):
        s.append(text(lx + 10, NOTE_TOP + k * 17, ln, 14.5 if k == 0 else 12.5, INK if k == 0 else FADED,
                      "start", HAND, "italic"))
    tally_box = (lx + 6, NOTE_TOP - 14, lx + 10 + max(len(t) for t in tally) * 7, NOTE_TOP + 17 * len(tally))

    # notes on the body
    left, right = a["left"] - 14, a["right"] + 14
    notes = unclash([
        [*a["eye"], right, a["top"] + 4,
         [f"eye {sp['eye_deg'][0]}° × {sp['eye_deg'][1]}°", f"sees {sp['sight']:.0f} world units"], "right"],
        [*a["belly"], right, a["belly"][1] + 26, [f"fat store {sp['cap']:,.0f}"], "right"],
        [*a["flank"], left, a["flank"][1] + 30, [f"mass {sp['mass']:.2f}", "× a newcomer's"], "left"],
    ], fixed=[tally_box])
    for nt in notes:
        s.append(note(*nt))

    s.append(text(cx, H - 22, "sepia excites · indigo inhibits · darker sensors matter more", 11.5, FADED,
                  "middle", SERIF, "italic"))
    s.append("</g></svg>")
    return "\n".join(s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="saved runs (.npz)")
    p.add_argument("--out-dir", default="docs/specimens")
    p.add_argument("--per-run", type=int, default=1, help="species per run, most numerous first")
    p.add_argument("--unit", type=float, default=38.0,
                   help="drawing scale: body radius in px of a mass-1 swimmer. Keep it the same across "
                        "batches and every card is comparable")
    a = p.parse_args()
    specs = []
    for path in a.runs:
        eco = Ecosystem.load(path)
        eco._update_mass()
        if not eco.world.alive.any():
            print(f"{path}: nobody alive, skipped")
            continue
        found, pop = species(eco)
        for k, (slot, members) in enumerate(found[:a.per_run]):
            specs.append(describe(eco, slot, members, pop, Path(path).stem, k + 1))
    if not specs:
        raise SystemExit("no living swimmers in those runs")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    W, H = card_size(specs, a.unit)
    for sp in specs:
        f = out / f"{sp['run']}-{sp['rank']}.svg"
        f.write_text(card(sp, a.unit, W, H))
        print(f"{f}  {sp['count']}/{sp['pop']} living  mass {sp['mass']:.2f}  {sp['neurons']} neurons")


if __name__ == "__main__":
    main()
