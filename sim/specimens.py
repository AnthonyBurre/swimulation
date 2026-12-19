"""Specimen journal: a naturalist's notebook page of evolved species, as SVG.

    uv run python -m sim.specimens runs/long/*.npz --out docs/specimens/journal.svg

For each saved run, the living population is grouped into species by genome
similarity (swimmers whose wiring is close to a common "type specimen"). The
most numerous species are drawn side by side on one page:

    - each body standing on its tail, all to the same scale, so relative
      sizes read at a glance (ruler on the left, in world units)
    - notes with leader lines: brain, energy store, mass, what the eye is for
    - beneath it, the "dissected" brain: sensor retinas at the top, hidden
      neurons in the middle, motors at the bottom; strongest connections only
      (sepia excites, indigo inhibits)
    - the species name, its share of the population and its median generation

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
WASH = {"food": "#6f8f55", "swimmer": "#a5582c", "obstacle": "#77587f", "size": "#9a7a3a", "body": "#5f6670"}
SCRIPT = "'Snell Roundhand','Apple Chancery','Segoe Script','URW Chancery L',Georgia,serif"
HAND = "'Apple Chancery','Segoe Print','URW Chancery L',Georgia,serif"
SERIF = "Georgia,'Times New Roman',serif"
COL = 330                       # width of one specimen column
MAX_EDGES = 90
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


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


# ---------------------------------------------------------------- naming
HUES = [(0.04, "ruber"), (0.11, "aurantius"), (0.19, "aureus"), (0.45, "viridis"), (0.55, "cyaneus"),
        (0.72, "caeruleus"), (0.85, "purpureus"), (0.95, "roseus"), (1.01, "ruber")]


def binomial(neurons, mass, rgb):
    """Genus from brain size, species from lineage colour, and a size word when it stands out."""
    genus = ("Reflexichthys" if neurons == 0 else "Paucineurus" if neurons <= 4
             else "Mediocerebrus" if neurons <= 12 else "Megacerebrus")
    hue = colorsys.rgb_to_hsv(*rgb)[0]
    colour = next(n for h, n in HUES if hue < h)
    size = "minimus" if mass < 0.8 else "" if mass < 1.25 else "robustus" if mass < 1.6 else "gigas"
    return " ".join(x for x in (genus, colour, size) if x)


# ---------------------------------------------------------------- specimen data
def describe(eco, slot, members, pop, run):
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
        run=run, habitat="sea with carnivores" if cfg.predation.enabled else "sea without carnivores", M=M, W=Wt, chans=chans, K=K, rh=cfg.senses.rays_h, rv=cfg.senses.rays_v,
        proprio=list(L.layout()["proprio"]), out_w=out_w, attention=dict(zip(chans + ["body"], att)),
        hidden=np.flatnonzero(g.neuron[slot]), neurons=neurons, conns=int(eco.n_conns[slot]),
        direct=int(M["io"].sum()), mass=mass, cap=float(w.cap[slot]),
        eta=float(eco.brains.eta[slot]) if plastic else None,
        share=members.size / pop, count=members.size, pop=pop,
        gen=int(np.median(eco.generation[members])), rgb=tuple(w.color[slot]),
        name=binomial(neurons, mass, w.color[slot]), agent_radius=cfg.world.agent_radius)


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


# ---------------------------------------------------------------- the page
def note_box(nt, size=14.5):
    """Rough ink box (x0, y0, x1, y1) of a note's text, for keeping neighbours apart."""
    _, _, x, y, lines, side, _ = nt
    w = max(len(ln) for ln in lines) * 0.5 * size
    x0 = x - 4 - w if side == "left" else x + 4
    return x0, y - size + 4, x0 + w, y + 6 + (len(lines) - 1) * (size + 1.5)


def unclash(notes, pad=6):
    """Nudge notes down until no two text boxes overlap (big bodies push notes into the next column)."""
    for _ in range(100):
        moved = False
        for a in range(len(notes)):
            for b in range(a + 1, len(notes)):
                A, B = note_box(notes[a]), note_box(notes[b])
                if A[0] < B[2] + pad and B[0] < A[2] + pad and A[1] < B[3] + pad and B[1] < A[3] + pad:
                    lower = notes[b] if (notes[b][6], notes[b][3]) > (notes[a][6], notes[a][3]) else notes[a]
                    other = notes[a] if lower is notes[b] else notes[b]
                    lower[3] += note_box(other)[3] + pad - note_box(lower)[1]
                    moved = True
        if not moved:
            break
    return notes


def journal(specs, title):
    n = len(specs)
    margin, ruler = 70, 40
    Wd = margin * 2 + ruler + n * COL
    max_mass = max(sp["mass"] for sp in specs)
    unit = min(56.0, 310 / (4.35 * np.cbrt(max_mass)))          # px body radius at mass 1; tallest fits 310px
    fish_top = 165
    base = fish_top + 4.35 * unit * np.cbrt(max_mass) + 40
    brain_top = base + 175
    Hd = brain_top + 290

    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{Wd}" height="{Hd}" viewBox="0 0 {Wd} {Hd}">',
         defs(),
         f'<rect width="{Wd}" height="{Hd}" fill="{PAPER}"/>',
         f'<rect width="{Wd}" height="{Hd}" filter="url(#foxing)"/>',
         f'<rect width="{Wd}" height="{Hd}" filter="url(#paper)"/>',
         f'<rect width="{Wd}" height="{Hd}" fill="url(#vignette)"/>',
         f'<line x1="{margin - 18}" y1="0" x2="{margin - 18}" y2="{Hd}" stroke="#b5552f" stroke-opacity="0.35"/>']
    s.append(text(Wd / 2, 66, title, 44, INK, "middle", SCRIPT))
    s.append(text(Wd / 2, 98, "the commonest forms in each population, drawn to one scale, with their brains laid open",
                  16, FADED, "middle", SERIF, "italic"))
    s.append(f'<path d="M{Wd / 2 - 160},{106} q160,8 320,0" fill="none" stroke="{INK}" stroke-width="0.7" '
             f'filter="url(#ink)"/>')

    # ruler in world units
    rx = margin + 8
    px_per_unit = unit / specs[0]["agent_radius"]
    s.append(f'<g filter="url(#ink)" stroke="{INK}" stroke-width="0.8">'
             f'<line x1="{rx}" y1="{base}" x2="{rx}" y2="{fish_top}"/>')
    u = 0
    while base - u * px_per_unit >= fish_top:
        y = base - u * px_per_unit
        s.append(f'<line x1="{rx}" y1="{y:.1f}" x2="{rx + (8 if u % 5 == 0 else 4)}" y2="{y:.1f}"/>')
        u += 1
    s.append("</g>")
    s.append(text(rx - 6, base + 4, "0", 12, FADED, "end", SERIF, "italic"))
    s.append(text(rx - 6, base - 5 * px_per_unit + 4, "5", 12, FADED, "end", SERIF, "italic"))
    s.append(f'<text transform="translate({rx - 14},{(base + fish_top) / 2}) rotate(-90)" font-family="{SERIF}" '
             f'font-size="12" font-style="italic" fill="{FADED}" text-anchor="middle">world units</text>')
    s.append(f'<path d="M{margin + ruler - 10},{base} L{Wd - margin + 10},{base}" stroke="{INK}" stroke-width="0.9" '
             f'filter="url(#ink)"/>')

    notes = []
    for i, sp in enumerate(specs):
        x0 = margin + ruler + i * COL
        cx = x0 + COL / 2
        r = unit * np.cbrt(sp["mass"])
        body, a = fish_upright(cx, base, r, wash(sp["rgb"]), ROMAN[i])
        s.append(body)

        # notes on the body
        nb = sp["neurons"]
        brain_note = (["brain: 1 neuron"] if nb == 1 else [f"brain: {nb} neurons"] if nb
                      else ["no brain;", "reflexes only"])
        top_sense = max((k for k in sp["attention"] if k != "body"), key=lambda k: sp["attention"][k])
        lx, rx_ = a["left"] - 14, a["right"] + 14
        notes += [[*a["brain"], lx, a["top"] - 4, brain_note, "left", i],
                  [*a["flank"], lx, a["flank"][1] + 30, [f"mass {sp['mass']:.2f}", "of the common form"], "left", i],
                  [*a["eye"], rx_, a["top"] - 14,
                   [f"eye chiefly for {top_sense}", f"{sp['attention'][top_sense]:.0%} of its attention"], "right", i],
                  [*a["belly"], rx_, a["belly"][1] + 26, [f"fat store {sp['cap']:,.0f}"], "right", i]]

        # label under the baseline
        s.append(text(cx, base + 30, f"No. {ROMAN[i]}", 15, FADED, "middle", SERIF))
        s.append(text(cx, base + 62, sp["name"], 23 if len(sp["name"]) < 24 else 19, INK, "middle", SCRIPT))
        s.append(text(cx, base + 88, f"{sp['count']} of {sp['pop']} living · generation ~{sp['gen']}",
                      13, FADED, "middle", SERIF, "italic"))
        s.append(text(cx, base + 106, f"{sp['habitat']} · {sp['run']}", 11.5, FADED, "middle", SERIF, "italic"))

        # the dissection
        s.append(text(cx, brain_top - 34, "brain, laid open", 15, FADED, "middle", HAND, "italic"))
        g, bottom = brain(sp, x0 + 12, brain_top, COL - 24)
        s.append(g)
        lines = [f"{sp['conns']} nerves, {sp['direct']} straight from eye to fin"]
        if sp["eta"] is not None:
            lines.append("rewires itself as it lives" if sp["eta"] > 0.005 else
                         "unlearns what fires together" if sp["eta"] < -0.005 else
                         "scarcely learns in its lifetime")
        for k, ln in enumerate(lines):
            s.append(text(cx, bottom + 26 + k * 19, ln, 13.5, INK, "middle", HAND, "italic"))
        if i:
            s.append(f'<line x1="{x0}" y1="{brain_top - 30}" x2="{x0}" y2="{Hd - 40}" stroke="{RULE}" '
                     f'stroke-width="0.6" stroke-dasharray="2 4"/>')

    for nt in unclash(notes):
        s.append(note(*nt[:6]))
    s.append(text(Wd - margin, Hd - 24, "sepia excites · indigo inhibits · the darker a sensor, the more the brain "
                                        "listens to it", 13, FADED, "end", SERIF, "italic"))
    s.append("</svg>")
    return "\n".join(s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="saved runs (.npz)")
    p.add_argument("--out", default="docs/specimens/journal.svg")
    p.add_argument("--per-run", type=int, default=1, help="species per run (most numerous first)")
    p.add_argument("--max", type=int, default=6, help="most specimens on the page")
    p.add_argument("--title", default="Specimens of the Swimulation")
    a = p.parse_args()
    specs = []
    for path in a.runs:
        eco = Ecosystem.load(path)
        eco._update_mass()
        if not eco.world.alive.any():
            continue
        found, pop = species(eco)
        for slot, members in found[:a.per_run]:
            specs.append(describe(eco, slot, members, pop, Path(path).stem))
    specs = specs[:a.max]
    if not specs:
        raise SystemExit("no living swimmers in those runs")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(journal(specs, a.title))
    for i, sp in enumerate(specs):
        print(f"No. {ROMAN[i]:<4} {sp['name']:<32} {sp['count']}/{sp['pop']}  mass {sp['mass']:.2f}  ({sp['run']})")
    print(out)


if __name__ == "__main__":
    main()
