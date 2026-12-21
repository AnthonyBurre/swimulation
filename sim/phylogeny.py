"""Family trees from a run's birth log (Ecosystem.lineage): the ancestry of the swimmers alive at
the end, traced back to the random newcomers ("founders") it started from.

Only lines with a living descendant are kept, and only the points where they split: a chain of
single births is one branch. Every living swimmer is a leaf at the run's last tick, so the tree
reads from the founders at the top down to today's population along the bottom.
"""

import numpy as np

from .ecology import LINEAGE

UID, PARENT, TICK, DIED = (LINEAGE.index(k) for k in ("uid", "parent", "tick", "died"))
DEAD = -10 ** 12                                 # ids of dead-line slots: DEAD, DEAD - 1, ...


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
        dead    the largest lines that died out, biggest first, each dict(x, from_x, y0, y1, births,
                peak, peak_tick, founder): x its own slot, from_x the living line it split from
                (None for a founder's line), y0 where it split off (or its founder arrived), y1 its
                last death; peak = most of it alive at once, None if deaths weren't recorded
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

    # the largest dead lines, as extra slots beside the living line each split from
    dead = extinct_lines(lin, on, key, now, max_dead)
    for i, d in enumerate(dead):
        pid = DEAD - i
        nodes[pid] = dict(y=d["y1"], parent=d["anchor"], leaves=0, species=None, dead=i)
        children[pid] = []
        if d["anchor"] is None:
            roots.insert(0, pid)                 # a founder's line: beside the tree, on the left
        else:
            children[d["anchor"]].append(pid)

    # leaf order: depth first, bigger subtrees and named species first, so species stay together
    def order(c):
        n = nodes[c]
        if "dead" in n:                          # after the living, earliest split outermost: no crossings
            return (2, -dead[n["dead"]]["y0"], 0)
        return (int(n["species"] in (None, 0)), n["species"] or 0, -n["leaves"])
    gap = max(1.0, 0.012 * len(alive_uids))      # a dead line's slot, wider than a leaf's
    x = 0
    stack = sorted(roots, key=order, reverse=True)
    while stack:
        u = stack.pop()
        if u < 0:
            if "dead" in nodes[u]:
                x += gap / 2
            nodes[u]["x"] = x
            x += gap / 2 + 0.5 if "dead" in nodes[u] else 1
        else:
            stack += sorted(children[u], key=order, reverse=True)
    for u in sorted((u for u in children if u >= 0), reverse=True):
        xs = [nodes[c]["x"] for c in children[u] if "dead" not in nodes[c]] or [nodes[c]["x"] for c in children[u]]
        nodes[u]["x"] = (min(xs) + max(xs)) / 2
    for i, d in enumerate(dead):
        d["x"] = nodes[DEAD - i]["x"]
        d["from_x"] = nodes[d["anchor"]]["x"] if d["anchor"] is not None else None

    mrca = None
    living = lambda u: [c for c in children[u] if "dead" not in nodes[c]]
    founders = [r for r in roots if r >= 0]
    if len(founders) == 1:
        u = founders[0]
        while len(living(u)) == 1 and living(u)[0] >= 0:
            u = living(u)[0]
        depth, v = 0, u
        while parent[v] >= 0:
            v, depth = parent[v], depth + 1
        mrca = (int(tick[u]), depth)
    n_alive = sum(1 for u in nodes if u < 0 and "dead" not in nodes[u])
    return dict(nodes=nodes, children=children, roots=founders, n_leaves=n_alive, n_slots=int(np.ceil(x)),
                founders=int((parent < 0).sum()), births=int((parent >= 0).sum()), mrca=mrca,
                ancestors=int(on.sum()), dead=dead)


def extinct_lines(lin, on, key, now, max_dead):
    """The largest lines with no living descendant, counted from where each left a living line."""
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
    if not cand.size:
        return []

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

    out = []
    for c in cand:
        members = np.flatnonzero(line == c)
        peak = peak_tick = None
        if (died[members] >= 0).any():
            ev = np.concatenate([np.stack([tick[members], np.ones(members.size, int)], 1),
                                 np.stack([died[members][died[members] >= 0],
                                           -np.ones((died[members] >= 0).sum(), int)], 1)])
            ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]       # deaths before births on the same tick
            alive = np.cumsum(ev[:, 1])
            i = int(alive.argmax())
            peak, peak_tick = int(alive[i]), int(ev[i, 0])
        anchor = None if parent[c] < 0 else int(below[parent[c]])
        out.append(dict(anchor=anchor, y0=int(tick[c]), y1=int(end[c]), births=int(size[c]), peak=peak,
                        peak_tick=peak_tick, founder=bool(parent[c] < 0)))
    return out
