"""Specimen cards: one SVG per evolved species, for the README or anywhere else.

    uv run python -m sim.specimens runs/*.npz --per-run 1 --out-dir docs/specimens

For each saved run, the living population is grouped into species by ancestry
(sim/phylogeny.py, clades): a line drawn across the family tree a third of the
way back from now to the common ancestor of the living, or at --species-cut;
every line that crosses it, with all its living descendants, is one species.
Runs saved before the birth log fall back to grouping by alike wiring. The most
numerous species get a card each, named <run>-<rank>.svg; the card draws its
typical member, the one whose wiring is nearest all the others'. A card has three
parts, top to bottom:

    - a header: on the left a typed label describing the habitat and run (its
      length, the water, the plankton, feeding, what brains cost, learning,
      and every setting that differs from the default, starred); on the right
      the species: its rank in the run, its share of the population, its
      median generation and its diet (herbivore, omnivore or carnivore, by the
      share of its members' lifetime energy that came from prey)
    - the nervous system: senses along the top (the two retina grids as the eye
      sees them, and the five body senses, each named), hidden neurons in the
      middle, motors at the bottom; the strongest connections only, drawn from
      the bottom edge of the senses so none are covered (sepia excites, indigo
      inhibits, dotted loops are hidden-to-hidden memory), with a key right
      beneath it, and a line on how it learns in life
    - the body on its side, with handwritten notes on its eye, fat store and
      mass, and a scale bar in world units beneath

Runs saved with a birth log also get <run>-lineages.svg to go in front of their cards: as tall as
a card, wider, under the same habitat label, with two views on one time axis
(sim/phylogeny.py): the ancestry of everyone alive at the end, coloured by species with the
same ink as the cards, and the whole population at each tick stacked by line, including the
lines that died out. If deaths were recorded, the largest line that died out also gets
<run>-fossil.svg: a card for one of its members at its peak: its body and neurons, but no connections, since the birth log
keeps bodies (hidden-neuron count, fat store, eye) but not wiring.

Every card is drawn at the same scale (--unit), and cards made together share
one size, so they can be set side by side with their fish level. A ticket-style
border runs round the edge.
Plain SVG with no external resources, so it renders on GitHub.
"""

import argparse
import colorsys
import html
import json
from pathlib import Path

import numpy as np

from .config import SimConfig, from_dict, to_dict
from .ecology import LINEAGE, Ecosystem
from .genome import MATRICES
from .phylogeny import DIED, TICK, clades, family_tree
from .senses import eye_limits
from .world import MOTORS

PAPER, INK, FADED, RULE = "#efe3c4", "#3f2c1b", "#7f6547", "#c9b48a"
LABEL = "#f6eed6"               # the typed label's card stock, a shade lighter than the page
EXCITE, INHIBIT = "#8e3b1c", "#33507a"
WASH = {"closeness": "#4f7a86", "size": "#9a7a3a", "body": "#5f6670",
        "food": "#6f8f55", "swimmer": "#a5582c", "obstacle": "#77587f"}
SCRIPT = "'Snell Roundhand','Apple Chancery','Segoe Script','URW Chancery L',Georgia,serif"
HAND = "'Apple Chancery','Segoe Print','URW Chancery L',Georgia,serif"
SERIF = "Georgia,'Times New Roman',serif"
TYPE = "'American Typewriter','Courier Prime','Courier New',Courier,monospace"
MAX_EDGES = 90
# one ink per species rank, the same on every card and tree: species 1 is always brick, and so on
STONE, STONE_EDGE = "#cfc6b2", "#8c8270"      # a fossil's slab

SPECIES_INK = ["#9c4a2f", "#3f6f73", "#a07a2c", "#6d4a6e", "#5f7240", "#4a5a7a"]


# ---------------------------------------------------------------- species
def genome_vectors(eco, idx):
    g = eco.genomes
    return np.concatenate([(g.W[k][idx] * g.M[k][idx]).reshape(idx.size, -1) for k in MATRICES], axis=1)


def typical(eco, members):
    """The member whose wiring is nearest all the others' (the medoid): the one a card draws."""
    X = genome_vectors(eco, members).astype(np.float64)
    sq = (X ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))
    return int(members[D.sum(1).argmin()])


def species_by_ancestry(eco, cut=None):
    """The living split into species by the family tree (phylogeny.clades). Returns
    (cut tick, [dict(slot, members, ancestor, born)], population), largest species first."""
    lin = eco.lineage()
    alive = np.flatnonzero(eco.world.alive)
    slot = {int(eco.uid[i]): int(i) for i in alive}
    cut, groups = clades(lin, eco.uid[alive], eco.world.tick, cut)
    found = []
    for anc, uids in groups:
        members = np.array([slot[int(u)] for u in uids])
        found.append(dict(slot=typical(eco, members), members=members, ancestor=anc,
                          born=int(lin[anc, TICK])))
    return cut, found, len(alive)


def species_by_wiring(eco, max_species=6):
    """For runs saved without a birth log. Greedy clustering: repeatedly take the genome with
    the most close relatives as a type specimen and assign those relatives to its species.
    'Close' is the 20th percentile of all pairwise genome distances in this population."""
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
        out.append(dict(slot=int(alive[medoid]), members=alive[members], ancestor=None, born=None))
        left[members] = False
    return None, out, len(alive)


# ---------------------------------------------------------------- specimen data
def changed_settings(saved):
    """Keys ("group.field") of the saved run's settings that differ from today's defaults.
    Settings that no longer exist are left out: they mean nothing to the current code."""
    base = to_dict(SimConfig())
    return [f"{g}.{k}" for g, d in saved.items() if isinstance(d, dict)
            for k, v in d.items() if k in base.get(g, {}) and base[g][k] != v]


def habitat(saved, tick, run):
    """The typed label's rows: (name, value), with * on any value set away from its default,
    and the list of every changed setting by its viewer label."""
    c = from_dict(saved)
    changed = changed_settings(saved)
    star = lambda *keys: "*" if any(k.startswith(keys) for k in changed) else ""
    w, e, pr, b = c.world, c.ecology, c.predation, c.brain
    rows = [
        ("run", run),
        ("seed", f"{c.seed} · world layout {w.seed}" + star("world.seed")),
        ("length", f"{tick:,} ticks" if tick else "not recorded"),
        ("world", f"{w.size:g} × {w.size:g} × {w.depth:g} deep, {w.n_obstacles} rocks"
         + star("world.size", "world.depth", "world.n_obstacles", "world.floor_amp", "world.current")),
        ("population", f"{e.min_population}–{e.capacity}, newcomers below {e.min_population}"
         + star("ecology.capacity", "ecology.min_population")),
        ("food", f"{w.n_food} plankton, {w.food_energy:g} energy each" + star("world.n_food", "world.food_energy")),
        ("regrowth", f"{w.food_regrow:.1%}/tick, {w.food_patches} blooms"
         + star("world.food_regrow", "world.food_patches", "world.patch")),
        ("feeding", (f"open, at {pr.size_ratio:g}× prey mass" if pr.enabled else "plankton only")
         + star("predation.")),
        ("brain cost", f"{e.neuron_cost:g}/neuron/tick" + star("ecology.neuron_cost", "ecology.connection_cost")),
        ("learning", ("Oja, in lifetime" if b.plasticity != "none" else "none")
         + star("brain.plasticity", "brain.eta_max")),
    ]
    return rows, [setting(k, saved) for k in changed]


ALIAS = {"predation.enabled": "feeding"}
BOOL_WORDS = {"predation.enabled": ("open", "plankton only")}     # (on, off) in their own words


def setting(key, saved):
    """One changed setting as it would be passed to `sim.run --set`, shortened: n_food=500."""
    g, f = key.split(".")
    v = saved[g][f]
    v = BOOL_WORDS.get(key, ("on", "off"))[0 if v else 1] if isinstance(v, bool) else f"{v:g}" if isinstance(v, float) else v
    return f"{ALIAS.get(key, f)}={v}"


PREY_LOW, PREY_HIGH = 0.2, 0.8      # share of lifetime energy from prey: herbivore below, carnivore above


def diet(saved, gained, members):
    """What a species lives on, from its members' lifetime energy from plankton and from prey:
    (herbivore | omnivore | carnivore, how it is measured), or (None, None) for a run with
    predation on that was saved before diet was recorded."""
    if not saved.get("predation", {}).get("enabled", False):
        return "herbivore", "plankton only"
    if gained is None:
        return None, None
    plankton, prey = gained[members].sum(0)
    p = prey / max(plankton + prey, 1e-9)
    kind = "herbivore" if p < PREY_LOW else "carnivore" if p > PREY_HIGH else "omnivore"
    return kind, f"{p:.0%} energy from prey"


def describe(eco, found, pop, run, rank, saved, tick, n_species=None, gained=None):
    slot, members = found["slot"], found["members"]
    g, w, cfg, L = eco.genomes, eco.world, eco.cfg, eco.senses
    M = {k: g.M[k][slot] for k in MATRICES}
    Wt = {k: g.W[k][slot] * M[k] for k in MATRICES}
    chans = list(L.channels)
    out_w = np.abs(Wt["ih"]).sum(1) + np.abs(Wt["io"]).sum(1)
    plastic = cfg.brain.plasticity != "none"
    rows, changed = habitat(saved, tick, run)
    return dict(
        run=run, rank=rank, rows=rows, changed=changed, M=M, W=Wt, chans=chans, K=L.K,
        rh=cfg.senses.rays_h, rv=cfg.senses.rays_v, proprio=list(L.layout()["proprio"]), out_w=out_w,
        hidden=np.flatnonzero(g.neuron[slot]), neurons=int(eco.n_neurons[slot]), conns=int(eco.n_conns[slot]),
        mass=float(w.mass[slot]), cap=float(w.cap[slot]),
        eta=float(eco.brains.eta[slot]) if plastic else None, eta_max=cfg.brain.eta_max,
        share=members.size / pop, count=members.size, pop=pop, n_species=n_species or rank,
        gen=int(np.median(eco.generation[members])),
        diet=diet(saved, gained, members), ancestor=found["ancestor"], born=found["born"],
        agent_radius=cfg.world.agent_radius, **L.eye_info(slot))


# ---------------------------------------------------------------- drawing helpers
def esc(s):
    return html.escape(str(s), quote=True)


def text(x, y, s, size=12, fill=INK, anchor="start", family=SERIF, style="normal", extra="", halo=False):
    if halo:
        extra += f' stroke="{PAPER}" stroke-width="3.5" stroke-opacity="0.9" paint-order="stroke"'
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-style="{style}" {extra}>{esc(s)}</text>')


def est(s, size, em=0.5):
    """Rough width of a line of text, for laying things out without a font engine."""
    return len(str(s)) * size * em


def species_ink(rank):
    return SPECIES_INK[(rank - 1) % len(SPECIES_INK)]


def species_wash(rank):
    """The species ink, thinned like watercolour, for filling a body."""
    r, g, b = (int(species_ink(rank)[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h, s_, v = colorsys.rgb_to_hsv(r, g, b)
    r, g, b = colorsys.hsv_to_rgb(h, s_ * 0.55, min(1, v * 1.35))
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
  <filter id="petrify" x="-10%" y="-10%" width="120%" height="120%">
    <feColorMatrix type="saturate" values="0"/>
    <feComponentTransfer><feFuncR type="linear" slope="0.55" intercept="0.30"/>
      <feFuncG type="linear" slope="0.55" intercept="0.28"/><feFuncB type="linear" slope="0.55" intercept="0.24"/>
    </feComponentTransfer>
  </filter>
  <filter id="grain" x="0" y="0" width="100%" height="100%">
    <feTurbulence type="fractalNoise" baseFrequency="0.6" numOctaves="2" seed="5"/>
    <feColorMatrix values="0 0 0 0 0.35  0 0 0 0 0.32  0 0 0 0 0.27  0 0 0 0.35 0"/>
    <feComposite in2="SourceGraphic" operator="in"/>
  </filter>
  <pattern id="scales" width="7" height="6" patternUnits="userSpaceOnUse">
    <path d="M0,6 a3.5,3.5 0 0,1 7,0" fill="none" stroke="{INK}" stroke-opacity="0.28" stroke-width="0.6"/>
  </pattern>
</defs>"""


def fish_side(cx, cy, r, fill):
    """The viewer's fish (ellipsoid body, tail fin, dorsal fin) on its side, facing left, body
    centred on (cx, cy). Returns svg and anchor points and extents for labels."""
    bx = 1.7 * r
    tail = f"M{-bx + 0.15 * r:.1f},0 L{-bx - 0.95 * r:.1f},{-0.75 * r:.1f} Q{-bx - 0.6 * r:.1f},0 " \
           f"{-bx - 0.95 * r:.1f},{0.75 * r:.1f} Z"
    dorsal = f"M{-0.75 * r:.1f},{-0.62 * r:.1f} Q{-0.35 * r:.1f},{-1.35 * r:.1f} {0.4 * r:.1f},{-0.66 * r:.1f}"
    pectoral = f"M{0.35 * r:.1f},{0.25 * r:.1f} q{-0.5 * r:.1f},{0.35 * r:.1f} {-0.75 * r:.1f},{0.2 * r:.1f}"
    gill = f"M{0.55 * r:.1f},{-0.55 * r:.1f} q{0.2 * r:.1f},{0.55 * r:.1f} 0,{1.1 * r:.1f}"
    stroke = f'stroke="{INK}" stroke-width="1.1" stroke-linejoin="round"'
    s = [f'<g transform="translate({cx:.1f},{cy:.1f}) scale(-1,1)">',      # drawn facing +x, mirrored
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
    anchors = dict(eye=(cx - 1.05 * r, cy - 0.15 * r), belly=(cx - 0.2 * r, cy + 0.72 * r),
                   tail=(cx + bx + 0.55 * r, cy - 0.2 * r), nose=cx - bx, tip=cx + bx + 0.95 * r)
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
BODY_STEP = 24                  # spacing of the body-sense dots
GRID_GAP = 30                   # between the sense groups


def cell_size(sp, w):
    """Side of one retina cell: as big as fits, up to 10 px."""
    room = w - len(sp["chans"]) * GRID_GAP - (len(sp["proprio"]) - 1) * BODY_STEP - 40
    return float(min(10, room / (len(sp["chans"]) * sp["rh"])))


def brain(sp, x0, y0, w, hy, my):
    """Wiring diagram: senses along the top (grids' top edge at y0), hidden row at hy, motors at my.
    Every connection leaves a sense from its bottom edge, so no sense is drawn over."""
    chans, K, rh, rv = sp["chans"], sp["K"], sp["rh"], sp["rv"]
    Wt, M, out_w = sp["W"], sp["M"], sp["out_w"]
    n_p = len(sp["proprio"])
    cs = cell_size(sp, w)
    gw, gh = rh * cs, rv * cs
    total = len(chans) * (gw + GRID_GAP) + (n_p - 1) * BODY_STEP
    gx0 = x0 + (w - total) / 2
    cells, pos, grids = {}, {}, []
    for c, ch in enumerate(chans):
        gx = gx0 + c * (gw + GRID_GAP)
        grids.append((ch, gx))
        for k in range(K):
            row, col = divmod(k, rh)
            x = gx + col * cs + cs / 2
            cells[c * K + k] = (x, y0 + (rv - 1 - row) * cs + cs / 2)
            pos[c * K + k] = (x, y0 + gh + 0.5)
    bx0, by = gx0 + len(chans) * (gw + GRID_GAP), y0 + gh - 5
    for p in range(n_p):
        pos[len(chans) * K + p] = (bx0 + p * BODY_STEP, by + 4.5)

    hid = sp["hidden"]
    if hid.size:
        xs = np.array([pos[i][0] for i in range(len(out_w))])
        wsum = np.abs(Wt["ih"][:, hid]).sum(0) + 1e-9
        order = hid[np.argsort((np.abs(Wt["ih"][:, hid]) * xs[:, None]).sum(0) / wsum)]
        step = min(17, (w / 2 - 84) / max((hid.size - 1) / 2, 1))     # leave the label room on the left
        hpos = {int(j): (x0 + w / 2 + (p - (hid.size - 1) / 2) * step, hy) for p, j in enumerate(order)}
    else:
        hpos = {}
    mpos = {o: (x0 + w / 2 + (o - 1) * 120, my) for o in range(len(MOTORS))}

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
    s = ['<g filter="url(#ink)" fill="none">']
    for wv, (xa, ya), (xb, yb), rec in reversed(shown):
        f = abs(wv) / top
        col = EXCITE if wv > 0 else INHIBIT
        dash = ""
        if rec:
            dash = ' stroke-dasharray="1.6 2.2"'
            drop = min(12 + abs(xb - xa) * 0.18, (my - hy) * 0.5)
            d = (f"M{xa:.1f},{ya + 4:.1f} C{xa:.1f},{ya + drop:.1f} {xb:.1f},{yb + drop:.1f} {xb:.1f},{yb + 4:.1f}"
                 if abs(xb - xa) > 0.5 else f"M{xa - 2.5:.1f},{ya + 3.5:.1f} a5,5 0 1,0 5,0")
        else:
            m = (ya + yb) / 2
            d = f"M{xa:.1f},{ya:.1f} C{xa:.1f},{m:.1f} {xb:.1f},{m:.1f} {xb:.1f},{yb:.1f}"
        s.append(f'<path d="{d}" stroke="{col}" stroke-opacity="{0.2 + 0.6 * f:.2f}" '
                 f'stroke-width="{0.35 + 1.5 * f:.2f}"{dash}/>')
    s.append("</g>")

    # the senses, drawn over the roots of their connections
    peak = out_w.max() or 1
    for c, (ch, gx) in enumerate(grids):
        s.append(f'<rect x="{gx - 0.5:.1f}" y="{y0 - 0.5:.1f}" width="{gw + 1:.1f}" height="{gh + 1:.1f}" '
                 f'fill="{PAPER}" stroke="{INK}" stroke-width="0.6"/>')
        for k in range(K):
            x, y = cells[c * K + k]
            a = 0.06 + 0.9 * out_w[c * K + k] / peak
            s.append(f'<rect x="{x - cs / 2 + 0.5:.1f}" y="{y - cs / 2 + 0.5:.1f}" width="{cs - 1:.1f}" '
                     f'height="{cs - 1:.1f}" fill="{WASH.get(ch, INK)}" fill-opacity="{a:.2f}"/>')
        s.append(text(gx + gw / 2, y0 - 6, ch, 11.5, FADED, "middle", SERIF, "italic"))
    # a bracket over the retinas: they are one eye
    ex0, ex1 = gx0 - 2, gx0 + len(chans) * (gw + GRID_GAP) - GRID_GAP + 2
    s.append(f'<path d="M{ex0:.1f},{y0 - 18:.1f} v-4 H{ex1:.1f} v4" fill="none" stroke="{FADED}" '
             f'stroke-width="0.7"/>')
    s.append(text((ex0 + ex1) / 2, y0 - 27, "eye", 12.5, INK, "middle", SERIF, "italic", halo=True))
    for p, nm in enumerate(sp["proprio"]):
        x, y = bx0 + p * BODY_STEP, by
        a = 0.06 + 0.9 * out_w[len(chans) * K + p] / peak
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.6" fill="{PAPER}" stroke="{INK}" stroke-width="0.6"/>')
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.9" fill="{WASH["body"]}" fill-opacity="{a:.2f}"/>')
        s.append(f'<text transform="translate({x + 2:.1f},{y - 8:.1f}) rotate(-50)" font-family="{SERIF}" '
                 f'font-size="10.5" font-style="italic" fill="{FADED}">{esc(nm)}</text>')
    for x, y in hpos.values():
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{PAPER}" stroke="{INK}" stroke-width="0.9"/>')
    if hid.size:
        # the count, written beside the row, with a leader to its first neuron
        n = hid.size
        hx = min(x for x, _ in hpos.values())
        s.append(text(x0 + 4, hy - 30, f"{n} hidden", 14.5, INK, "start", HAND, "italic", halo=True))
        s.append(text(x0 + 4, hy - 14, "neuron" + ("s" if n != 1 else ""), 14.5, INK, "start", HAND, "italic",
                      halo=True))
        s.append(f'<path d="M{x0 + 56:.1f},{hy - 10:.1f} Q{x0 + 60:.1f},{hy:.1f} {hx - 7:.1f},{hy:.1f}" fill="none" '
                 f'stroke="{INK}" stroke-width="0.6"/><circle cx="{hx - 7:.1f}" cy="{hy:.1f}" r="1.3" fill="{INK}"/>')
    else:
        s.append(text(x0 + w / 2, hy + 4, "zero hidden neurons", 14.5, INK, "middle", HAND, "italic", halo=True))
    for o, (x, y) in mpos.items():
        s.append(f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" fill="{INK}"/>')
        s.append(text(x, y + 20, MOTORS[o], 13.5, INK, "middle", SERIF, "italic"))
    return "\n".join(s), dict(total=len(edges), shown=len(shown), cs=cs)


def key(cx, y, w, stats):
    """The diagram's key, in a ruled box straight under it."""
    sw = 18
    rows = [
        [("line", EXCITE, "excites"), ("line", INHIBIT, "inhibits"), ("loop", INK, "memory loop"),
         ("hidden", None, "hidden neuron"), ("motor", None, "motor")],
        [("cell", None, "darker sense: more wired in"),
         ("text", None, f"strongest {stats['shown']} of {stats['total']} connections drawn")],
        [("text", None, "grids drawn as the eye sees: left to right, top row looking up")],
    ]
    size, lh = 11, 17
    s = [f'<rect x="{cx - w / 2:.1f}" y="{y:.1f}" width="{w:.1f}" height="{len(rows) * lh + 10:.1f}" rx="3" '
         f'fill="none" stroke="{RULE}" stroke-width="0.9"/>']
    tw = est("key", 10, 0.75) + 10
    s.append(f'<rect x="{cx - tw / 2:.1f}" y="{y - 6:.1f}" width="{tw:.1f}" height="12" fill="{PAPER}"/>')
    s.append(text(cx, y + 3.5, "KEY", 9.5, FADED, "middle", SERIF, extra='letter-spacing="2.5"'))
    for r, items in enumerate(rows):
        ty = y + 8 + (r + 1) * lh - 4
        widths = [(0 if kind == "text" else sw + 5) + est(label, size, 0.47) for kind, _, label in items]
        x = cx - (sum(widths) + 18 * (len(items) - 1)) / 2
        for (kind, col, label), iw in zip(items, widths):
            my = ty - 3.5
            if kind == "line":
                s.append(f'<path d="M{x:.1f},{my + 3:.1f} q{sw / 2:.1f},-7 {sw:.1f},-6" fill="none" stroke="{col}" '
                         f'stroke-width="1.4"/>')
            elif kind == "loop":
                s.append(f'<path d="M{x + 3:.1f},{my - 1:.1f} c0,8 {sw - 6:.1f},8 {sw - 6:.1f},0" fill="none" '
                         f'stroke="{col}" stroke-width="1" stroke-dasharray="1.6 2.2"/>')
            elif kind == "hidden":
                s.append(f'<circle cx="{x + sw / 2:.1f}" cy="{my:.1f}" r="4" fill="{PAPER}" stroke="{INK}" '
                         f'stroke-width="0.9"/>')
            elif kind == "motor":
                s.append(f'<rect x="{x + sw / 2 - 4.5:.1f}" y="{my - 4.5:.1f}" width="9" height="9" fill="{INK}"/>')
            elif kind == "cell":
                for q, a in enumerate((0.12, 0.45, 0.9)):
                    s.append(f'<rect x="{x + q * 6:.1f}" y="{my - 3:.1f}" width="5.4" height="5.4" '
                             f'fill="{WASH["closeness"]}" fill-opacity="{a}"/>')
            lx = x if kind == "text" else x + sw + 5
            s.append(text(lx, ty, label, size, FADED, "start", SERIF, "italic"))
            x += iw + 18
    return "\n".join(s), len(rows) * lh + 10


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



# ---------------------------------------------------------------- the card
PAD = 18
MARGIN = 26                     # room around the card's content for the border
PANEL_W, PANEL_H = 286, 259     # the typed habitat label, top left
CHANGED_LINES = 3               # lines kept for the list of changed settings
LH = 15                         # typed line height


def wrap_list(items, width, max_lines):
    """Comma-separated items in at most max_lines lines of `width` characters; what doesn't fit
    is counted at the end ("+3 more")."""
    items = [it if len(it) <= width else it[:width - 1] + "…" for it in items]
    lines, cur = [], []
    for i, it in enumerate(items):
        if cur and len(", ".join(cur + [it])) > width:
            lines.append(cur)
            cur = []
            if len(lines) == max_lines:
                last, rest = lines[-1], len(items) - i
                while last and len(", ".join(last)) + len(f" +{rest} more") > width:
                    last.pop()
                    rest += 1
                tail = f"+{rest} more"
                lines[-1] = last + [tail] if last else [tail]
                break
        cur.append(it)
    else:
        if cur:
            lines.append(cur)
    out = [", ".join(ln) for ln in lines]
    if len(out) and out[-1].endswith("more"):
        out[-1] = out[-1].replace(", +", " +")
    return [ln + ("," if k < len(out) - 1 else "") for k, ln in enumerate(out)]


def habitat_panel(sp, x, y):
    """The habitat and run, typed on a tag and pinned top left, apart from the species."""
    w, h = PANEL_W, PANEL_H
    s = [f'<g transform="rotate(-0.6 {x + w / 2:.1f} {y + h / 2:.1f})">',
         f'<rect x="{x + 2:.1f}" y="{y + 3:.1f}" width="{w}" height="{h}" fill="{INK}" fill-opacity="0.08"/>',
         f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{LABEL}" stroke="{INK}" stroke-width="0.9" '
         f'filter="url(#ink)"/>',
         f'<rect x="{x}" y="{y}" width="{w}" height="{h}" filter="url(#paper)" opacity="0.7"/>',
         f'<circle cx="{x + 16}" cy="{y + 17}" r="7.5" fill="none" stroke="{FADED}" stroke-width="0.8"/>',
         f'<circle cx="{x + 16}" cy="{y + 17}" r="3.6" fill="{PAPER}" stroke="{INK}" stroke-width="0.7"/>',
         text(x + 32, y + 22, "HABITAT & RUN", 12, INK, "start", TYPE, extra='letter-spacing="2" font-weight="bold"'),
         f'<line x1="{x + 10}" y1="{y + 31}" x2="{x + w - 10}" y2="{y + 31}" stroke="{INK}" stroke-width="0.6" '
         f'stroke-dasharray="3 1.5"/>']
    vx, vchars = x + 90, int((w - 90 - 8) / (10.5 * 0.6))
    rows = list(sp["rows"])
    lines = wrap_list(sp["changed"], vchars, CHANGED_LINES) or ["none, all defaults"]
    rows.append(("changed", lines[0]))
    rows += [("", ln) for ln in lines[1:CHANGED_LINES]]
    for i, (k, v) in enumerate(rows):
        ty = y + 50 + i * LH
        s.append(text(x + 12, ty, k.upper(), 9, FADED, "start", TYPE, extra='letter-spacing="1"'))
        s.append(text(vx, ty, v, 10.5, INK, "start", TYPE))
    s.append(text(x + 12, y + h - 10, "* not the default setting", 9, FADED, "start", TYPE))
    s.append("</g>")
    return "\n".join(s)


def facts(rows, x, y, lh=19):
    """Label-and-value rows under a page title: small capitals, then the value in italic."""
    s = []
    for i, (k, v) in enumerate(rows):
        s.append(text(x, y + i * lh, k.upper(), 8.5, FADED, "start", SERIF, extra='letter-spacing="0.6"'))
        s.append(text(x + 106, y + i * lh, v, 12.5, INK, "start", SERIF, "italic"))
    return "\n".join(s)


def species_block(sp, x, y):
    """Who this is: the species' size and rank in its run and its age in generations."""
    title = f"Species {sp['rank']}"
    s = [text(x, y + 30, title, 30, INK, "start", SERIF, "italic")]
    kind, measured = sp["diet"]
    if kind:
        s.append(text(x + est(title, 30, 0.47) + 10, y + 30, kind, 20, species_ink(sp["rank"]), "start", SERIF,
                      "italic"))
    bw, by = 210, y + 44
    s.append(f'<rect x="{x:.1f}" y="{by:.1f}" width="{bw * sp["share"]:.1f}" height="8" '
             f'fill="{species_wash(sp["rank"])}" filter="url(#watercolour)"/>')
    s.append(f'<rect x="{x:.1f}" y="{by:.1f}" width="{bw}" height="8" fill="none" stroke="{INK}" '
             f'stroke-width="0.7"/>')
    s.append(facts([("alive", f"{sp['count']} of {sp['pop']} · {sp['share']:.0%}"),
                    ("rank", f"{sp['rank']} of {sp['n_species']} species"),
                    ("generation", f"{sp['gen']} (median)"),
                    *([("diet", measured)] if measured else []),
                    *([("ancestor", f"#{sp['ancestor']} · tick {sp['born']:,}")]
                      if sp.get("ancestor") is not None else []),
                    ("specimen", "its typical member")], x, by + 34))
    return "\n".join(s)


def heading(y, label, W):
    """A section title in small capitals, ruled out to both edges."""
    tw = est(label, 10.5, 0.92)
    cx = W / 2
    return (f'<path d="M{PAD},{y - 3.5:.1f} H{cx - tw / 2 - 12:.1f} M{cx + tw / 2 + 12:.1f},{y - 3.5:.1f} '
            f'H{W - PAD}" stroke="{INK}" stroke-opacity="0.55" stroke-width="0.7"/>'
            + text(cx, y, label, 10.5, FADED, "middle", SERIF, extra='letter-spacing="3"'))


def card_size(specs, unit):
    """Size and section positions shared by a batch of cards, so they line up side by side at one scale."""
    r = unit * np.cbrt(max(sp["mass"] for sp in specs))
    W = max(560, 2 * (2.175 * r + 180))           # the fish's half-length, and room for a note
    L = dict(W=W, r=r)
    L["sec1"] = PAD + PANEL_H + 34
    L["y0"] = L["sec1"] + 62                       # top of the sense grids
    gh = max(sp["rv"] * cell_size(sp, W - 2 * PAD) for sp in specs)
    L["hy"] = L["y0"] + gh + 82
    L["my"] = L["hy"] + 82
    L["tally"] = L["my"] + 50                       # how it learns in life
    L["key"] = L["tally"] + 26
    L["sec2"] = L["key"] + 3 * 17 + 10 + 34
    L["cy"] = L["sec2"] + 38 + 1.05 * r              # the fish's middle line
    L["bar"] = L["cy"] + 0.75 * r + 52              # its scale bar
    L["H"] = L["bar"] + 48
    return L


def sheet(W, H):
    """Opening of a page: aged paper, the ticket border, and a group for content W × H."""
    TW, TH = W + 2 * MARGIN, H + 2 * MARGIN
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{TW:.0f}" height="{TH:.0f}" '
            f'viewBox="0 0 {TW:.0f} {TH:.0f}">',
            defs(),
            f'<rect width="{TW:.0f}" height="{TH:.0f}" fill="{PAPER}"/>',
            f'<rect width="{TW:.0f}" height="{TH:.0f}" filter="url(#foxing)"/>',
            f'<rect width="{TW:.0f}" height="{TH:.0f}" filter="url(#paper)"/>',
            f'<rect width="{TW:.0f}" height="{TH:.0f}" fill="url(#vignette)"/>',
            border(TW, TH),
            f'<g transform="translate({MARGIN},{MARGIN})">']


def card(sp, unit, L):
    """One species: habitat label and species title, its nervous system with a key, and its body."""
    W, H = L["W"], L["H"]
    cx = W / 2
    s = sheet(W, H)

    # header: where it lived (typed), and who it is
    s.append(habitat_panel(sp, PAD, PAD))
    s.append(species_block(sp, PAD + PANEL_W + 18, PAD + 4))

    # nervous system, with its key straight beneath
    s.append(heading(L["sec1"], "NERVOUS SYSTEM", W))
    g, stats = brain(sp, PAD, L["y0"], W - 2 * PAD, L["hy"], L["my"])
    s.append(g)
    if sp["eta"] is not None:
        e = sp["eta"]
        kind = "Hebbian" if e > 0.005 else "anti-Hebbian" if e < -0.005 else None
        s.append(text(cx, L["tally"], f"{kind} learning in life, rate {e:+.3f} of ±{sp['eta_max']:g}" if kind
                      else "scarcely learns in its life", 13.5, FADED, "middle", HAND, "italic"))
    k, _ = key(cx, L["key"], W - 2 * PAD - 40, stats)
    s.append(k)

    s += body_section(sp, unit, L)
    s.append("</g></svg>")
    return "\n".join(s)


def slab(x0, y0, x1, y1):
    """A rough slab of stone for a fossil to lie in."""
    rng = np.random.default_rng(3)
    pts, n, j = [], 5, 7
    for i in range(n):
        pts.append((x0 + (x1 - x0) * i / n, y0 + rng.uniform(-j, j)))
    for i in range(n):
        pts.append((x1 + rng.uniform(-j, j), y0 + (y1 - y0) * i / n))
    for i in range(n):
        pts.append((x1 - (x1 - x0) * i / n, y1 + rng.uniform(-j, j)))
    for i in range(n):
        pts.append((x0 + rng.uniform(-j, j), y1 - (y1 - y0) * i / n))
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + " Z"
    return (f'<path d="{d}" fill="{STONE}" filter="url(#watercolour)"/>'
            f'<path d="{d}" fill="{STONE}" filter="url(#grain)"/>'
            f'<path d="{d}" fill="none" stroke="{STONE_EDGE}" stroke-width="0.9" filter="url(#ink)"/>')


def body_section(sp, unit, L, fossil=False):
    """The body on its side, with notes on its eye, fat store and mass and a scale bar in world
    units beneath; for a fossil, pressed into a slab of stone."""
    W, cx = L["W"], L["W"] / 2
    s = [heading(L["sec2"], "BODY" if not fossil else "BODY, AS FOSSILISED", W)]
    r, cy, bar = unit * np.cbrt(sp["mass"]), L["cy"], L["bar"]
    body, a = fish_side(cx - 0.475 * r, cy, r, species_wash(sp["rank"]) if not fossil else PAPER)
    if fossil:
        s.append(slab(a["nose"] - 6, cy - 1.3 * r, a["tip"] + 4, cy + 0.95 * r))
        body = f'<g filter="url(#petrify)" opacity="0.9">{body}</g>'
    s.append(body)
    ppu = unit / sp["agent_radius"]
    n = int(np.ceil((a["tip"] - a["nose"]) / ppu))
    x0 = a["nose"]
    s.append(f'<g stroke="{INK}" stroke-width="0.8"><line x1="{x0:.1f}" y1="{bar:.1f}" '
             f'x2="{x0 + n * ppu:.1f}" y2="{bar:.1f}"/>')
    for u in range(n + 1):
        s.append(f'<line x1="{x0 + u * ppu:.1f}" y1="{bar:.1f}" x2="{x0 + u * ppu:.1f}" y2="{bar - 6:.1f}"/>')
    s.append("</g>")
    s += [text(x0 + u * ppu, bar + 13, u, 9.5, FADED, "middle", SERIF) for u in range(n + 1)]
    s.append(text(x0 + n * ppu + 10, bar + 3.5, "world units*", 11, FADED, "start", SERIF, "italic"))
    s.append(text(W - PAD - 14, bar + 34, "* consistent depiction across cards", 10.5,
                  FADED, "end", SERIF, "italic"))

    # handwritten notes on the body
    eye = ("a narrow, far-seeing eye" if sp["eye"] < 0.9 else "a wide, near-sighted eye" if sp["eye"] > 1.1
           else "an eye of the usual shape")
    notes = unclash([
        [*a["eye"], a["nose"] - 14, cy - 0.75 * r,
         [f"eye {sp['eye_deg'][0]}° × {sp['eye_deg'][1]}°", f"sees {sp['sight']:.0f} world units", eye], "left"],
        [*a["belly"], a["eye"][0] - 0.3 * r, cy + 0.75 * r + 18,
         [f"fat store {sp['cap']:,.0f}", "energy it can hold"], "left"],
        [*a["tail"], a["tip"] + 14, cy - 0.45 * r, [f"mass {sp['mass']:.2f}", "× a newcomer's"], "right"],
    ])
    for nt in notes:
        s.append(note(*nt))
    return s


# ---------------------------------------------------------------- a fossil: the largest line that died out
NEURONS, CAP, EYE = (LINEAGE.index(k) for k in ("neurons", "cap", "eye"))


def describe_fossil(eco, row, letter, like):
    """The largest extinct line, from what the birth log keeps of its members' bodies: a member
    alive at its peak, the one nearest the median in hidden neurons, fat store and eye. `like` is
    a living species card from the same run, for the habitat and the page layout."""
    lin, cfg = eco.lineage(), eco.cfg
    m = row["members"]
    pt = row["peak_tick"]
    at_peak = m[(lin[m, TICK] <= pt) & ((lin[m, DIED] > pt) | (lin[m, DIED] < 0))]
    m = at_peak if at_peak.size else m
    traits = np.stack([lin[m, NEURONS], lin[m, CAP], lin[m, EYE] / 1000.0], 1).astype(float)
    z = (traits - np.median(traits, 0)) / (traits.std(0) + 1e-9)
    neurons, cap, eye = traits[int(np.abs(z).sum(1).argmin())]
    b = cfg.body
    standard = b.lean_mass + b.fat_mass * cfg.world.max_energy + b.neuron_mass * cfg.brain.init_hidden
    mass = max((b.lean_mass + b.fat_mass * cap + b.neuron_mass * neurons) / standard, 1e-3)
    h, v, _, sight = eco.senses.optics(np.array([eye]))
    sp = {k: like[k] for k in ("run", "rows", "changed", "agent_radius", "rv", "rh", "chans", "proprio", "K")}
    sp.update(M={k: np.zeros_like(v) for k, v in like["M"].items()},     # neurons known, wiring not
              W={k: np.zeros_like(v) for k, v in like["W"].items()},
              out_w=np.zeros_like(like["out_w"]),
              hidden=np.arange(min(int(neurons), like["M"]["hh"].shape[0])))
    sp.update(rank=0, letter=letter, mass=float(mass), cap=float(cap), neurons=int(neurons),
              eye=round(float(np.clip(eye, *eye_limits(cfg.senses))), 2),
              eye_deg=[round(float(np.rad2deg(2 * h[0]))), round(float(np.rad2deg(2 * v[0])))],
              sight=round(float(sight[0]), 1), y0=row["y0"], y1=row["y1"], peak=row["peak"],
              peak_tick=row["peak_tick"], births=row["births"],
              plankton_only=not cfg.predation.enabled)
    return sp


def fossil_card(sp, unit, L):
    """A line that died out, drawn like a fossil: its body in stone; its brain, which leaves no
    trace in the birth log, only counted."""
    W, H = L["W"], L["H"]
    cx = W / 2
    s = sheet(W, H)
    s.append(habitat_panel(sp, PAD, PAD))

    x, y = PAD + PANEL_W + 18, PAD + 4
    title = f"Line {sp['letter']}"
    s.append(text(x, y + 30, title, 30, INK, "start", SERIF, "italic"))
    s.append(text(x + est(title, 30, 0.47) + 10, y + 30, "extinct herbivore" if sp["plankton_only"] else "extinct",
                  20, STONE_EDGE, "start", SERIF, "italic"))
    s.append(f'<line x1="{x:.1f}" y1="{y + 48:.1f}" x2="{x + 210:.1f}" y2="{y + 48:.1f}" stroke="{INK}" '
             f'stroke-width="0.7"/>')
    s.append(facts([("appeared", f"tick {sp['y0']:,}"),
                    ("peak", f"{sp['peak']} alive, tick {sp['peak_tick']:,}"),
                    ("gone by", f"tick {sp['y1']:,}"),
                    ("births", f"{sp['births']:,}"),
                    ("specimen", "a member at its peak")], x, y + 78))

    # the nervous system: its neurons are known, its connections are not
    s.append(heading(L["sec1"], "NERVOUS SYSTEM, CONNECTIONS LOST", W))
    g, _ = brain(sp, PAD, L["y0"], W - 2 * PAD, L["hy"], L["my"])
    s.append(f'<g filter="url(#petrify)">{g}</g>')
    s.append(text(cx, L["tally"], "connections don't fossilise", 13.5, FADED, "middle", HAND, "italic"))
    s.append(text(cx, L["key"] + 14, "the birth log keeps each swimmer's body and neuron count, not its wiring",
                  11, FADED, "middle", SERIF, "italic"))

    s += body_section(sp, unit, L, fossil=True)
    s.append("</g></svg>")
    return "\n".join(s)


# ---------------------------------------------------------------- the lineages page
def nice_step(span, n=6):
    """A round tick interval giving about n marks over span."""
    raw = span / n
    mag = 10 ** np.floor(np.log10(raw))
    return float(next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw))


STOCK, OTHERS, LOST = "#8a7a62", "#c3b496", "#ddd2ba"       # population bands that aren't a species
EXTINCT = ["#9b968b", "#b4afa3", "#8d8980", "#a9a498"]         # lines that died out, alternating


def panel_heading(x0, x1, y, label):
    """A section title in small capitals, ruled out to the panel's own edges."""
    tw, cx = est(label, 10.5, 0.92), (x0 + x1) / 2
    return (f'<path d="M{x0:.1f},{y - 3.5:.1f} H{cx - tw / 2 - 10:.1f} M{cx + tw / 2 + 10:.1f},{y - 3.5:.1f} '
            f'H{x1:.1f}" stroke="{INK}" stroke-opacity="0.55" stroke-width="0.7"/>'
            + text(cx, y, label, 10.5, FADED, "middle", SERIF, extra='letter-spacing="3"'))


def legend_row(items, x0, x1, y, size=11.5):
    """Swatches and labels, centred between x0 and x1, wrapping onto a second line if need be."""
    out, lines, cur, w = [], [], [], 0
    for col, lab in items:
        iw = 15 + est(lab, size, 0.47)
        if cur and w + iw > x1 - x0:
            lines.append((cur, w - 14))
            cur, w = [], 0
        cur.append((col, lab, iw))
        w += iw + 14
    if cur:
        lines.append((cur, w - 14))
    for k, (line, lw) in enumerate(lines):
        x = (x0 + x1 - lw) / 2
        for col, lab, iw in line:
            out.append(f'<rect x="{x:.1f}" y="{y + k * 18 - 9:.1f}" width="10" height="10" fill="{col}" '
                       f'stroke="{FADED}" stroke-width="0.4"/>')
            out.append(text(x + 15, y + k * 18, lab, size, INK, "start", SERIF, "italic"))
            x += iw + 14
    return "\n".join(out), len(lines)


GLOSSARY = [
    ("newcomer", "a random swimmer with no parent, added at the start and whenever the "
                 "population is below its minimum"),
    ("founder", "a newcomer whose line is still alive at the end"),
    ("line", "a swimmer and all its descendants"),
    ("species", "a line crossing the dashed cut, with all its living descendants; numbered by size"),
    ("common stock", "ancestors of more than one species, and their offspring that died out"),
    ("extinct line", "a line with no one alive at the end; the largest are lettered"),
]


def glossary(items, x, y, w, size=10.5):
    """Terms in small capitals, each running straight into its meaning, in a ruled column."""
    import textwrap
    chars = int(w / (size * 0.455))
    out = [f'<line x1="{x - 14:.1f}" y1="{y:.1f}" x2="{x - 14:.1f}" y2="{y + PANEL_H - 6:.1f}" stroke="{RULE}" '
           f'stroke-width="0.8"/>',
           text(x, y + 12, "TERMS", 9.5, FADED, "start", SERIF, extra='letter-spacing="2.5"')]
    yy = y + 31
    for term, meaning in items:
        lead = int(len(term) * 1.35) + 2              # small capitals run wider than the italic
        lines = textwrap.wrap(" " * lead + meaning, chars)
        lines[0] = lines[0].lstrip()
        out.append(f'<text x="{x:.1f}" y="{yy:.1f}" font-family="{SERIF}" font-size="{size}">'
                   f'<tspan font-size="8.5" letter-spacing="0.8" fill="{INK}">{esc(term.upper())}</tspan>'
                   f'<tspan dx="6" font-style="italic" fill="{FADED}">{esc(lines[0])}</tspan></text>')
        for ln in lines[1:]:
            yy += 13
            out.append(text(x, yy, ln, size, FADED, "start", SERIF, "italic"))
        yy += 18
    return "\n".join(out)


def tree_page(t, info, L):
    """The run on one page: the habitat label, its figures, and two views on one time axis: the
    ancestry of the living (left) and the whole population by line (right). Wider than a card,
    as tall as one, so it can lead a row of them."""
    H = L["H"]
    W = max(L["W"], round(H))
    s = sheet(W, H)
    s.append(habitat_panel(info, PAD, PAD))
    roots, nodes, bands = t["roots"], t["nodes"], t["bands"]
    extinct = [r for r in bands["rows"] if r["kind"] == "extinct"] if bands else []
    letter = {id(r): "ABCDEFGHJK"[i] for i, r in enumerate(extinct)}

    # the run in figures, opposite the label
    rows = [("newcomers", f"{t['founders']:,}"),
            ("founders", f"{len(roots)}"),
            ("births", f"{t['births']:,}"),
            ("alive at end", f"{t['n_leaves']:,}")]
    if bands:
        total = sum(r["counts"] for r in bands["rows"])
        i = int(total.argmax())
        rows.append(("most alive", f"{int(total[i]):,} at tick {int(bands['ticks'][i]):,}"))
    if t["mrca"]:
        rows.append(("common ancestor", f"tick {t['mrca'][0]:,}"))
    if info.get("cut") is not None:
        rows.append(("species", f"{info['n_species']}, cut at tick {info['cut']:,}"))
    if extinct:
        big = max(extinct, key=lambda r: r["peak"])
        rows.append(("largest extinct", f"line {letter[id(big)]}: {big['peak']} alive, gone by {big['y1']:,}"))
    bx = PAD + PANEL_W + 28
    s += [text(bx, PAD + 34, info["title"], min(30, 280 / est(info["title"], 1)), INK, "start", SERIF, "italic"), facts(rows, bx, PAD + 68)]
    feeding = [("plankton only", "plankton is the only food"),
               ("open feeding", f"also any swimmer it outweighs {info['ratio']:g}\u00a0to\u00a01")]
    s.append(glossary(feeding + GLOSSARY, bx + 324, PAD + 10, W - PAD - (bx + 324)))

    # one time axis for both views, ruled like a ledger
    top, bottom = L["sec1"] + 44, H - 150
    axis = PAD + 56
    lx0 = axis + 8
    split = lx0 + 0.55 * (W - PAD - lx0 - 28)
    px0, px1, lx1 = split + 28, W - PAD, split
    now = max(info["now"], 1)
    step = nice_step(now)
    ty = lambda tick: top + (bottom - top) * tick / now
    s.append(f'<g stroke="{RULE}" stroke-width="0.6">')
    k = 0.0
    while k <= now + 1e-9:
        s.append(f'<line x1="{axis:.1f}" y1="{ty(k):.1f}" x2="{px1:.1f}" y2="{ty(k):.1f}" stroke-dasharray="1 3"/>')
        s.append(text(axis - 4, ty(k) + 3.5, f"{k:,.0f}", 9.5, FADED, "end", SERIF))
        k += step
    s.append("</g>")
    s.append(f'<text transform="translate({PAD + 4},{(top + bottom) / 2:.1f}) rotate(-90)" font-family="{SERIF}" '
             f'font-size="11" font-style="italic" fill="{FADED}" text-anchor="middle">tick</text>')
    s.append(panel_heading(lx0, lx1, L["sec1"], "ANCESTRY OF THE LIVING"))
    s.append(panel_heading(px0, px1, L["sec1"], "POPULATION BY LINE"))

    # ---- left: the living traced back, coloured by species
    n = max(t["n_leaves"], 1)
    tx = lambda x: lx0 + (x + 0.5) * (lx1 - lx0) / n
    colour = info["colours"]
    s.append('<g fill="none" stroke-linecap="round" filter="url(#ink)">')
    for i, nd in sorted(nodes.items(), key=lambda kv: kv[1]["leaves"]):
        p = nd["parent"]
        if p is None:
            continue
        pn = nodes[p]
        col = colour.get(nd["species"], INK) if nd["species"] is not None else INK
        w = 0.5 + 0.75 * np.log10(nd["leaves"])
        s.append(f'<path d="M{tx(pn["x"]):.1f},{ty(pn["y"]):.1f} H{tx(nd["x"]):.1f} V{ty(nd["y"]):.1f}" '
                 f'stroke="{col}" stroke-width="{w:.2f}" stroke-opacity="{0.85 if nd["leaves"] > 1 else 0.6}"/>')
    s.append("</g>")
    if info.get("cut") is not None:           # where the tree is cut into species
        cy = ty(info["cut"])
        s.append(f'<line x1="{lx0:.1f}" y1="{cy:.1f}" x2="{lx1:.1f}" y2="{cy:.1f}" stroke="{INK}" '
                 f'stroke-width="0.9" stroke-dasharray="5 4" stroke-opacity="0.7"/>')
        s.append(text(lx1, cy - 5, "species cut", 10.5, FADED, "end", SERIF, "italic", halo=True))
    for r in roots:
        s.append(f'<circle cx="{tx(nodes[r]["x"]):.1f}" cy="{ty(nodes[r]["y"]):.1f}" r="3.2" fill="{PAPER}" '
                 f'stroke="{INK}" stroke-width="0.9"/>')
    if roots:
        r0 = min(roots, key=lambda r: (nodes[r]["x"], nodes[r]["y"]))
        fx, fy = tx(nodes[r0]["x"]), ty(nodes[r0]["y"])
        lines = ["founder" if len(roots) == 1 else f"{len(roots)} founders"]
        if t["mrca"]:                         # the common-ancestor note takes the left: keep clear of it
            right = fx + 40 + 7.5 * len(lines[0]) < lx1
            ny = fy - 10 if right else min(fy - 10, ty(t["mrca"][0]) - 46)    # above that note, not on it
            s.append(note(fx + (4 if right else -4), fy, fx + (40 if right else -40), ny, lines,
                          "right" if right else "left"))
        else:
            side = "right" if fx < (lx0 + lx1) / 2 else "left"
            s.append(note(fx + (4 if side == "right" else -4), fy, fx + (56 if side == "right" else -56),
                          fy + 22, lines, side))
    if t["mrca"]:
        mt = t["mrca"][0]
        m = next(u for u, nd in nodes.items() if u >= 0 and nd["y"] == mt and nd["leaves"] == t["n_leaves"])
        mx, my = tx(nodes[m]["x"]), ty(mt)
        s.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="3" fill="{INK}"/>')
        s.append(note(mx - 4, my, mx - 30, my - 26, ["common ancestor"], "left", size=13))
    for r in extinct:                         # where each extinct line split off, lettered
        if r["anchor"] is None:
            continue
        ex, ey = tx(nodes[r["anchor"]]["x"]), ty(r["y0"])
        s.append(f'<path d="M{ex:.1f},{ey - 4:.1f} l4,4 l-4,4 l-4,-4 z" fill="{PAPER}" stroke="{FADED}" '
                 f'stroke-width="0.8"/>')
        s.append(text(ex + 7, ey + 4, letter[id(r)], 10.5, FADED, "start", SERIF, "italic", halo=True))
    ly = bottom + 6
    for i, nd in nodes.items():
        if i < 0:
            s.append(f'<line x1="{tx(nd["x"]):.1f}" y1="{ly:.1f}" x2="{tx(nd["x"]):.1f}" y2="{ly + 8:.1f}" '
                     f'stroke="{colour.get(nd["species"], FADED)}" '
                     f'stroke-width="{max(0.6, min(2.5, 0.8 * (lx1 - lx0) / n)):.2f}"/>')
    s.append(text(axis - 4, ly + 7, "alive", 9.5, FADED, "end", SERIF, "italic"))
    counts = {}
    for i, nd in nodes.items():
        if i < 0:
            counts[nd["species"]] = counts.get(nd["species"], 0) + 1
    items = [(colour[k], f"species {k}: {counts.get(k, 0)}") for k in sorted(colour)]
    if counts.get(0):
        items.append((FADED, f"others: {counts[0]}"))
    g, nl = legend_row(items, lx0, lx1, ly + 32)
    s.append(g)
    s.append(text((lx0 + lx1) / 2, ly + 32 + nl * 18 + 8, "a fork is a parent with several living lines below it; "
                  "◇ marks where an extinct line split off", 10.5, FADED, "middle", SERIF, "italic"))

    # ---- right: everyone alive at each tick, stacked by line
    if not bands:
        s.append(text((px0 + px1) / 2, (top + bottom) / 2, "deaths weren't recorded in this run,", 13, FADED,
                      "middle", HAND, "italic"))
        s.append(text((px0 + px1) / 2, (top + bottom) / 2 + 18, "so it can't be counted", 13, FADED, "middle",
                      HAND, "italic"))
    else:
        ts, total = bands["ticks"], sum(r["counts"] for r in bands["rows"])
        # the round step whose last tick sits closest above the peak, with 4 to 8 ticks
        xstep = min({nice_step(total.max(), k) for k in range(4, 9)},
                    key=lambda st: (np.ceil(total.max() / st) * st, -st))
        xmax = np.ceil(total.max() / xstep) * xstep
        scale = (px1 - px0) / xmax
        ticks = np.arange(0, xmax + xstep / 2, xstep)
        ys = [ty(k) for k in ts]
        base = np.zeros(len(ts))
        legend = []
        s.append(f'<g stroke="{RULE}" stroke-width="0.6" stroke-dasharray="1 3">')   # gridlines, on the paper
        s += [f'<line x1="{px0 + v * scale:.1f}" y1="{top:.1f}" x2="{px0 + v * scale:.1f}" y2="{bottom:.1f}"/>'
              for v in ticks[1:]]
        s.append("</g>")
        for r in bands["rows"]:
            c = r["counts"]
            if r["kind"] == "stock":
                fill, stroke, lab = STOCK, INK, "common stock"
            elif r["kind"] == "species":
                fill = species_wash(r["species"]) if r["species"] else OTHERS
                stroke = species_ink(r["species"]) if r["species"] else FADED
                lab = f"species {r['species']}" if r["species"] else "others"
            elif r["kind"] == "extinct":
                i = extinct.index(r)
                fill, stroke, lab = EXTINCT[i % len(EXTINCT)], FADED, None
            else:
                fill, stroke, lab = LOST, FADED, f"{r['lines']:,} newcomer lines that died out"
            if lab:
                legend.append((fill, lab))
            left_, right_ = base, base + c
            pts = ([f"{px0 + a * scale:.1f},{y:.1f}" for a, y in zip(left_, ys)]
                   + [f"{px0 + a * scale:.1f},{y:.1f}" for a, y in zip(right_[::-1], ys[::-1])])
            s.append(f'<polygon points="{" ".join(pts)}" fill="{fill}" stroke="{stroke}" stroke-width="0.5" '
                     f'stroke-opacity="0.6" stroke-linejoin="round"/>')
            if r["kind"] == "extinct":           # its letter at its widest, if there's room
                j = int(c.argmax())
                if c[j] * scale >= 12:
                    s.append(text(px0 + (left_[j] + c[j] / 2) * scale, ys[j] + 4, letter[id(r)], 11, INK,
                                  "middle", SERIF, "italic"))
            base = right_
        if extinct:
            legend.append((EXTINCT[0], f"lines that died out ({', '.join(letter[id(r)] for r in extinct)})"))
        # the same gridlines faintly over the bands, then the axis: swimmers alive
        s.append(f'<g stroke="{INK}" stroke-width="0.6" stroke-opacity="0.3" stroke-dasharray="1 3">')
        s += [f'<line x1="{px0 + v * scale:.1f}" y1="{top:.1f}" x2="{px0 + v * scale:.1f}" y2="{bottom:.1f}"/>'
              for v in ticks[1:]]
        s.append("</g>")
        s.append(f'<g stroke="{INK}" stroke-width="0.8"><line x1="{px0:.1f}" y1="{bottom:.1f}" x2="{px1:.1f}" '
                 f'y2="{bottom:.1f}"/>')
        s += [f'<line x1="{px0 + v * scale:.1f}" y1="{bottom:.1f}" x2="{px0 + v * scale:.1f}" y2="{bottom + 4:.1f}"/>'
              for v in ticks]
        s.append("</g>")
        s += [text(px0 + v * scale, bottom + 15, f"{v:,.0f}", 9.5, FADED, "middle", SERIF) for v in ticks]
        s.append(text((px0 + px1) / 2, bottom + 29, "swimmers alive", 10.5, FADED, "middle", SERIF, "italic"))
        g, nl = legend_row(legend, px0, px1, ly + 46)
        s.append(g)
        s.append(text((px0 + px1) / 2, ly + 46 + nl * 18 + 8, "a band is a line and its relatives that died out; "
                      "width is the number alive", 10.5, FADED, "middle", SERIF, "italic"))
    s.append("</g></svg>")
    return "\n".join(s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="saved runs (.npz)")
    p.add_argument("--out-dir", default="docs/specimens")
    p.add_argument("--per-run", type=int, default=1, help="species per run, most numerous first")
    p.add_argument("--species-cut", type=int, default=None,
                   help="tick to cut each run's family tree at into species (default: a third of the way "
                        "back from now to the common ancestor of the living)")
    p.add_argument("--unit", type=float, default=38.0,
                   help="drawing scale: body radius in px of a mass-1 swimmer. Keep it the same across "
                        "batches and every card is comparable")
    a = p.parse_args()
    specs, trees, fossils = [], [], []
    for path in a.runs:
        eco = Ecosystem.load(path)
        eco._update_mass()
        if not eco.world.alive.any():
            print(f"{path}: nobody alive, skipped")
            continue
        d = np.load(path)
        saved = json.loads(str(d["config"]))         # as run, before loading changed anything
        tick = int(d["tick"]) if "tick" in d.files else None
        logged = "lineage" in d.files
        cut, found, pop = species_by_ancestry(eco, a.species_cut) if logged else species_by_wiring(eco)
        run = eco.name                               # older saves: the file's name
        for k, f in enumerate(found[:a.per_run]):
            specs.append(describe(eco, f, pop, run, k + 1, saved, tick, len(found),
                                  d["gained"] if "gained" in d.files else None))
        if logged:
            shown = found[:max(a.per_run, len(SPECIES_INK))]     # coloured on the lineages page
            species_of = {int(eco.uid[m]): k + 1 for k, f in enumerate(shown) for m in f["members"]}
            t = family_tree(eco.lineage(), eco.uid[np.flatnonzero(eco.world.alive)], eco.world.tick, species_of)
            rows, changed = habitat(saved, tick, run)
            extinct = [r for r in (t["bands"] or {"rows": []})["rows"] if r["kind"] == "extinct"]
            if extinct and specs:
                i = max(range(len(extinct)), key=lambda i: extinct[i]["peak"])
                fossils.append(describe_fossil(eco, extinct[i], "ABCDEFGHJK"[i], specs[-1]))
            preds = saved.get("predation", {}).get("enabled", False)
            trees.append((run, t, dict(rows=rows, changed=changed, now=eco.world.tick,
                                       title="Open feeding" if preds else "Plankton only",
                                       ratio=from_dict(saved).predation.size_ratio, cut=cut,
                                       n_species=len(found),
                                       colours={k + 1: species_ink(k + 1) for k in range(len(shown))})))
        else:
            print(f"{path}: no birth log (saved before lineage was recorded), so no lineages page")
    if not specs:
        raise SystemExit("no living swimmers in those runs")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L = card_size(specs + fossils, a.unit)
    for sp in specs:
        f = out / f"{sp['run']}-{sp['rank']}.svg"
        f.write_text(card(sp, a.unit, L))
        print(f"{f}  {sp['count']}/{sp['pop']} living  mass {sp['mass']:.2f}  {sp['neurons']} neurons")
    for sp in fossils:
        f = out / f"{sp['run']}-fossil.svg"
        f.write_text(fossil_card(sp, a.unit, L))
        print(f"{f}  line {sp['letter']}: peak {sp['peak']} alive, mass {sp['mass']:.2f}")
    for run, t, info in trees:
        f = out / f"{run}-lineages.svg"
        f.write_text(tree_page(t, info, L))
        print(f"{f}  {t['founders']} founders, {len(t['roots'])} with living descendants")


if __name__ == "__main__":
    main()
