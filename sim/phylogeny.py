"""Family trees from a run's birth log (Ecosystem.lineage), in two views that share a time axis.

Ancestry: the swimmers alive at the end traced back to the random newcomers ("founders") they
descend from. Only lines with a living descendant are kept, and only the points where they
split: a chain of single births is one branch. Every living swimmer is a leaf at the run's last
tick.

Population: everyone alive at each tick, sorted into bands. A band is a line and all its
relatives that died out along the way: each surviving species (the ancestors only it descends
from, and their other offspring), the common stock shared by several species, and each of the
largest lines that died out. Every other dead swimmer belongs with the living line it branched
off; what is left are newcomers whose whole line died out, drawn together as one band. The bands stack to the whole
population, so a line that once dominated and was overtaken shows as a band that swells and
then thins to nothing.
"""

import numpy as np

from .ecology import LINEAGE

UID, PARENT, TICK, DIED = (LINEAGE.index(k) for k in ("uid", "parent", "tick", "died"))

CUT_SHARE = 1 / 3       # species cut: this share of the way back from now to the living's common ancestor


def clades(lineage, alive_uids, now, cut=None, share=CUT_SHARE):
    """Species by ancestry: draw a line across the family tree at tick `cut`; every line that
    crosses it, with all its living descendants, is one species. A living swimmer's species is
    named by its last ancestor born by the cut (itself, if it was born by then); a newcomer
    born after the cut starts a species of its own.

    cut: the tick to cut at. None: `share` of the way back from now to the most recent common
    ancestor of everyone alive (or to the oldest founder with living descendants, when they
    descend from more than one). Measured on the run's own tree because runs breed at very
    different speeds: a generation is ~300 ticks in some and ~2,500 in others.

    Returns (cut, species): species is a list of (ancestor uid, array of living uids), largest
    first, ties by older ancestor."""
    lin = np.asarray(lineage)
    parent, tick = lin[:, PARENT], lin[:, TICK]
    n = len(lin)
    alive_uids = np.asarray(alive_uids, int)
    if not alive_uids.size:
        return cut, []
    living = np.zeros(n, int)                    # living descendants of each swimmer, itself included
    living[alive_uids] = 1
    on = living.astype(bool)
    for u in range(n - 1, -1, -1):               # a child's uid is always larger than its parent's
        p = parent[u]
        if p >= 0 and living[u]:
            living[p] += living[u]
            on[p] = True
    if cut is None:
        shared = np.flatnonzero(living == alive_uids.size)
        top = tick[shared.max()] if shared.size else tick[on & (parent < 0)].min()
        cut = int(round(now - share * (now - top)))
    head = np.arange(n)                          # last ancestor born by the cut, for the ancestors of the living
    for u in np.flatnonzero(on):
        if tick[u] > cut and parent[u] >= 0:
            head[u] = head[parent[u]]
    names, counts = np.unique(head[alive_uids], return_counts=True)
    order = np.lexsort((names, -counts))
    species = [(int(names[i]), np.sort(alive_uids[head[alive_uids] == names[i]])) for i in order]
    return cut, species


def family_tree(lineage, alive_uids, now, species_of=None, max_dead=8, samples=240):
    """Both views of a run.

    species_of: optional {uid: species number} for living swimmers; unlisted ones are 0.
    Returns a dict:
        nodes   {id: dict(x, y, parent, leaves, species)}: branch points (id = uid) and leaves
                (id = -1 - uid); x in leaf slots (0 .. n_leaves-1), y in ticks; species = the one
                species every leaf below shares, else None
        roots   ids of founders with living descendants
        founders, births, ancestors: newcomers, children, and how many of all are ancestors of
                the living
        mrca    (tick, generations below its founder) of the last common ancestor of all living,
                or None if they descend from more than one founder
        bands   the population view, or None if deaths weren't recorded: dict(ticks, rows) where
                rows is a list of dict(kind, species, counts, ...) in stacking order; kind is
                "stock", "species", "extinct" (with y0, y1, peak, peak_tick, members (uids), and anchor: the tree node
                whose branch it split from, None for a newcomer's line) or "lost": newcomers whose
                whole line died out (lines = how many)
    """
    lin = np.asarray(lineage)
    parent, tick = lin[:, PARENT], lin[:, TICK]
    n = len(lin)
    if not (lin[:, UID] == np.arange(n)).all():
        raise ValueError("birth log is not in uid order from 0")
    alive = np.zeros(n, bool)
    alive[np.asarray(alive_uids, int)] = True
    species_of = species_of or {}

    # every ancestor of the living
    on = np.zeros(n, bool)
    front = np.flatnonzero(alive)
    while front.size:
        front = front[~on[front]]
        on[front] = True
        front = parent[front]
        front = np.unique(front[front >= 0])
    marked = np.flatnonzero(on)                  # ascending uid = parents before children

    n_child = np.zeros(n, int)
    has_parent = parent[marked] >= 0
    np.add.at(n_child, parent[marked][has_parent], 1)
    key = on & ((parent < 0) | (n_child + alive >= 2) | alive)

    # nearest key ancestor (itself if key), in uid order
    up = np.full(n, -1)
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
            nodes[leaf] = dict(y=int(now), parent=u, species=species_of.get(u, 0), leaves=1)
            children[u].append(leaf)
            children[leaf] = []
    roots = [u for u in children if u >= 0 and nodes[u]["parent"] is None]

    # leaves below and shared species, children before parents (a child's uid is always larger)
    for u in sorted((u for u in children if u >= 0), reverse=True):
        kids = [nodes[c] for c in children[u]]
        nodes[u]["leaves"] = sum(k["leaves"] for k in kids)
        sp = {k["species"] for k in kids}
        nodes[u]["species"] = sp.pop() if len(sp) == 1 else None

    # leaf order: depth first, bigger subtrees and named species first, so species stay together
    def order(c):
        nd = nodes[c]
        return (int(nd["species"] in (None, 0)), nd["species"] or 0, -nd["leaves"])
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

    mrca = None
    if len(roots) == 1:
        u = roots[0]
        while len(children[u]) == 1 and children[u][0] >= 0:
            u = children[u][0]
        depth, v = 0, u
        while parent[v] >= 0:
            v, depth = parent[v], depth + 1
        mrca = (int(tick[u]), depth)
    return dict(nodes=nodes, children=children, roots=roots, n_leaves=x,
                founders=int((parent < 0).sum()), births=int((parent >= 0).sum()), mrca=mrca,
                ancestors=int(on.sum()),
                bands=population(lin, on, alive, key, nodes, now, max_dead, samples))


def population(lin, on, alive, key, nodes, now, max_dead, samples):
    """Everyone alive at each tick, by band (see the module notes). None without death records."""
    parent, tick, died = lin[:, PARENT], lin[:, TICK], lin[:, DIED]
    n = len(lin)
    if ((died < 0) & ~alive).any():
        return None                              # someone's death wasn't recorded: can't count

    # the band of each ancestor of the living: its species, or the common stock
    below = np.full(n, -1)                       # nearest key node at or below, along its chain
    for u in range(n - 1, -1, -1):
        if on[u]:
            if key[u]:
                below[u] = u
            p = parent[u]
            if p >= 0 and on[p] and not key[p]:
                below[p] = below[u]

    # the largest lines that died out: the off-line subtrees with the most births
    size = np.ones(n, int)
    end = np.where(died >= 0, died, now)
    for u in range(n - 1, -1, -1):
        p = parent[u]
        if p >= 0:
            size[p] += size[u]
            end[p] = max(end[p], end[u])
    top = ~on & ((parent < 0) | on[np.maximum(parent, 0)])     # a dead line's first member
    cand = np.flatnonzero(top)
    cand = cand[size[cand] >= max(20, 0.01 * (parent >= 0).sum())]
    cand = cand[np.argsort(-size[cand])][:max_dead]
    cand = cand[np.argsort(tick[cand])]          # stacked in the order they appeared

    # every individual's band, in uid order (parents first)
    LOST = -1
    band = np.full(n, LOST)
    names = {}                                   # (kind, species or line root) -> band code
    def code(kind, sp=None):
        return names.setdefault((kind, sp), len(names))
    xcode = {int(c): code("extinct", int(c)) for c in cand}
    for u in range(n):
        if on[u]:
            sp = nodes[int(below[u])]["species"]
            band[u] = code("stock") if sp is None else code("species", sp)
        elif u in xcode:
            band[u] = xcode[u]
        elif parent[u] >= 0:
            band[u] = band[parent[u]]

    ts = np.unique(np.linspace(0, now, samples).round().astype(int))
    def counts(members):
        b, d = np.sort(tick[members]), np.sort(died[members][died[members] >= 0])
        return np.searchsorted(b, ts, "right") - np.searchsorted(d, ts, "right")

    rows = []
    for (kind, sp), c in names.items():
        members = np.flatnonzero(band == c)
        row = dict(kind=kind, species=sp, counts=counts(members))
        if kind == "extinct":
            i = int(row["counts"].argmax())
            row.update(y0=int(tick[sp]), y1=int(end[sp]), births=int(size[sp]), members=members,
                       peak=int(row["counts"][i]), peak_tick=int(ts[i]),
                       anchor=int(below[parent[sp]]) if parent[sp] >= 0 else None)
        rows.append(row)
    lost = np.flatnonzero(band == LOST)
    if lost.size:
        # newcomers whose whole line died out, less those big enough to be drawn on their own
        rows.append(dict(kind="lost", species=None, counts=counts(lost),
                         lines=int((top & (parent < 0)).sum() - (parent[cand] < 0).sum())))

    # stacking order: common stock, the species by number, others, then what died out, oldest first
    def place(r):
        if r["kind"] == "stock":
            return (0, 0)
        if r["kind"] == "species":
            return (1, r["species"]) if r["species"] else (2, 0)
        if r["kind"] == "extinct":
            return (3, r["y0"])
        return (4, 0)
    rows.sort(key=place)
    return dict(ticks=ts, rows=rows)
