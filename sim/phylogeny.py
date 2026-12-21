"""Family trees from a run's birth log (Ecosystem.lineage): the ancestry of the swimmers alive at
the end, traced back to the random newcomers ("founders") it started from.

Lines with a living descendant are drawn as a tree, keeping only the points where they split: a
chain of single births is one branch. Every living swimmer is a leaf at the run's last tick, so
the tree reads from the founders at the top down to today's population along the bottom. Lines
that died out are drawn as shapes beside it, as wide at each tick as their number alive then, on
the same scale as the leaves (one swimmer, one slot).
"""

import numpy as np

from .ecology import LINEAGE

UID, PARENT, TICK, DIED = (LINEAGE.index(k) for k in ("uid", "parent", "tick", "died"))


def family_tree(lineage, alive_uids, now, species_of=None, max_dead=12):
    """Lay out the ancestry of `alive_uids` as a dendrogram.

    species_of: optional {uid: species number} for living swimmers; unlisted ones are 0.
    Returns a dict:
        nodes   {id: dict(x, y, parent, leaves, species)}: branch points (id = uid) and leaves
                (id = -1 - uid); x in leaf slots (0 .. n_leaves-1), y in ticks; species = the one
                species every leaf below shares, else None
        roots   ids of founders with living descendants
        founders, births: how many newcomers and children the run had
        mrca    (tick, generations below its founder) of the last common ancestor of all living,
                or None if they descend from more than one founder
        dead    the largest lines that died out, each dict(x, from_x, y0, y1, births, peak, peak_tick,
                profile, founder): x the centre of its slot range right of the living, from_x the
                living line it split from (None for a founder's line), y0 where it split off (or its
                founder arrived), y1 its last death, profile [(tick, number alive)], peak its most
                alive at once; profile and peak are None when deaths weren't recorded
        rest    the same for everyone else who died out, as one group (lines = how many lines),
                so that at any tick the picture's width counts the whole population
    """
    lin = np.asarray(lineage)
    parent, tick = lin[:, PARENT], lin[:, TICK]
    if not (lin[:, UID] == np.arange(len(lin))).all():
        raise ValueError("birth log is not in uid order from 0")
    alive = np.zeros(len(lin), bool)
    alive[np.asarray(alive_uids, int)] = True
    species_of = species_of or {}

    # every ancestor of the living
    on = np.zeros(len(lin), bool)
    front = np.flatnonzero(alive)
    while front.size:
        front = front[~on[front]]
        on[front] = True
        front = parent[front]
        front = np.unique(front[front >= 0])
    marked = np.flatnonzero(on)                  # ascending uid = parents before children

    n_child = np.zeros(len(lin), int)
    has_parent = parent[marked] >= 0
    np.add.at(n_child, parent[marked][has_parent], 1)
    branches = n_child + alive
    key = on & ((parent < 0) | (branches >= 2) | alive)

    # nearest key ancestor (itself if key), in uid order
    up = np.full(len(lin), -1)
    for u in marked:
        up[u] = u if key[u] else up[parent[u]]

    children = {int(u): [] for u in np.flatnonzero(key)}
    nodes = {}
    for u in np.flatnonzero(key):
        u = int(u)
        p = int(up[parent[u]]) if parent[u] >= 0 else None
        nodes[u] = dict(y=int(tick[u]), parent=p)
        if p is not None:
            children[p].append(u)
        if alive[u]:                             # the living swimmer itself, as a leaf at `now`
            leaf = -1 - u
            nodes[leaf] = dict(y=int(now), parent=u, species=species_of.get(u, 0))
            children[u].append(leaf)
            children[leaf] = []
    roots = [u for u in children if u >= 0 and nodes[u]["parent"] is None]

    # leaves below and shared species, children before parents (reverse uid order works:
    # a child's uid is always larger, and a leaf is handled with its swimmer)
    for u in sorted((u for u in children if u >= 0), reverse=True):
        for c in children[u]:
            if c < 0:
                nodes[c]["leaves"] = 1
        kids = [nodes[c] for c in children[u]]
        nodes[u]["leaves"] = sum(k["leaves"] for k in kids)
        sp = {k["species"] for k in kids}
        nodes[u]["species"] = sp.pop() if len(sp) == 1 else None

    # leaf order: depth first, bigger subtrees and named species first, so species stay together
    def order(c):
        n = nodes[c]
        return (int(n["species"] in (None, 0)), n["species"] or 0, -n["leaves"])
    x = 0
    stack = sorted(roots, key=order, reverse=True)
    while stack:
        u = stack.pop()
        if u < 0:
            nodes[u]["x"] = x
            x += 1
        else:
            stack += sorted(children[u], key=order, reverse=True)
    for u in sorted((u for u in children if u >= 0), reverse=True):
        xs = [nodes[c]["x"] for c in children[u]]
        nodes[u]["x"] = (min(xs) + max(xs)) / 2

    # everyone else, who died out: the largest lines one by one, the rest together, each as wide
    # as its number alive, packed to the right of the living
    dead, rest = extinct_lines(lin, on, key, now, max_dead)
    for d in dead:
        d["from_x"] = nodes[d["anchor"]]["x"] if d["anchor"] is not None else None
    n_slots = pack(dead + ([rest] if rest else []), start=x + max(4, 0.03 * x))

    mrca = None
    if len(roots) == 1:
        u = roots[0]
        while len(children[u]) == 1 and children[u][0] >= 0:
            u = children[u][0]
        depth, v = 0, u
        while parent[v] >= 0:
            v, depth = parent[v], depth + 1
        mrca = (int(tick[u]), depth)
    return dict(nodes=nodes, children=children, roots=roots, n_leaves=x, n_slots=n_slots,
                founders=int((parent < 0).sum()), births=int((parent >= 0).sum()), mrca=mrca,
                ancestors=int(on.sum()), dead=dead, rest=rest)


def pack(shapes, start, gap=3):
    """Place each shape (its widest point × its lifetime) in the first free column from `start`,
    biggest first; sets its centre x. Returns the slots used in all."""
    placed, right = [], start
    for d in sorted(shapes, key=lambda d: -d["width"]):
        o = start
        while True:
            clash = [p for p in placed if p[0] < o + d["width"] + gap and o < p[1] + gap
                     and p[2] < d["y1"] and d["y0"] < p[3]]
            if not clash:
                break
            o = max(p[1] for p in clash) + gap
        placed.append((o, o + d["width"], d["y0"], d["y1"]))
        d["x"] = o + d["width"] / 2
        right = max(right, o + d["width"])
    return int(np.ceil(right)) + 1


def profile(births, deaths, y0, y1, samples=160):
    """Number alive over [y0, y1] for one group: [(tick, alive)], ending at 0. None if the deaths
    weren't recorded (saves from before deaths were logged)."""
    if (deaths < 0).all() and deaths.size:
        return None
    b, d = np.sort(births), np.sort(deaths[deaths >= 0])
    ts = np.unique(np.concatenate([np.linspace(y0, y1, samples).round(), [y0, y1]]))
    alive = np.searchsorted(b, ts, "right") - np.searchsorted(d, ts, "right")
    return list(zip(ts.astype(int).tolist(), np.maximum(alive, 0).tolist()))


def extinct_lines(lin, on, key, now, max_dead):
    """The largest lines with no living descendant, counted from where each left a living line,
    and everyone else who isn't an ancestor of the living, as one group."""
    parent, tick, died = lin[:, PARENT], lin[:, TICK], lin[:, DIED]
    n = len(lin)
    size = np.ones(n, int)                       # births in each subtree, itself included
    end = np.where(died >= 0, died, np.where(on, now, tick))   # last sign of life below it
    for u in range(n - 1, -1, -1):
        p = parent[u]
        if p >= 0:
            size[p] += size[u]
            end[p] = max(end[p], end[u])
    top = ~on & ((parent < 0) | on[np.maximum(parent, 0)])     # a dead line's first member
    cand = np.flatnonzero(top)
    cand = cand[size[cand] >= max(20, 0.01 * (parent >= 0).sum())]
    cand = cand[np.argsort(-size[cand])][:max_dead]

    # which chosen line each individual belongs to, for its peak population
    line = np.full(n, -1)
    line[cand] = cand
    for u in range(n):
        if line[u] < 0 and parent[u] >= 0 and not on[u]:
            line[u] = line[parent[u]]
    # the branch each living-line ancestor sits on: its nearest key node at or below it
    below = np.full(n, -1)
    for u in range(n - 1, -1, -1):
        if on[u]:
            if key[u]:
                below[u] = u
            p = parent[u]
            if p >= 0 and on[p] and not key[p]:
                below[p] = below[u]

    def group(members, **kw):
        prof = profile(tick[members], died[members], kw["y0"], kw["y1"])
        peak, peak_tick = (None, None) if prof is None else max(((a, t) for t, a in prof))
        return dict(kw, births=int(members.size), peak=peak, peak_tick=peak_tick, profile=prof,
                    width=float(peak or 1))

    out = []
    for c in cand:
        out.append(group(np.flatnonzero(line == c), anchor=None if parent[c] < 0 else int(below[parent[c]]),
                         y0=int(tick[c]), y1=int(end[c]), founder=bool(parent[c] < 0)))
    others = np.flatnonzero(~on & (line < 0))
    rest = None
    if others.size:
        rest = group(others, anchor=None, y0=int(tick[others].min()), y1=int(end[others].max()), founder=False,
                     lines=int(top.sum()) - len(out), rest=True)
    return out, rest
