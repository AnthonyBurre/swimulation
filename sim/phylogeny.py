"""Family trees from a run's birth log (Ecosystem.lineage): the ancestry of the swimmers alive at
the end, traced back to the random newcomers ("founders") it started from.

Only lines with a living descendant are kept, and only the points where they split: a chain of
single births is one branch. Every living swimmer is a leaf at the run's last tick, so the tree
reads from the founders at the top down to today's population along the bottom.
"""

import numpy as np

from .ecology import LINEAGE

UID, PARENT, TICK = (LINEAGE.index(k) for k in ("uid", "parent", "tick"))


def family_tree(lineage, alive_uids, now, species_of=None):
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
        return (n["species"] in (None, 0), n["species"] or 0, -n["leaves"])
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
        while u >= 0 and len(children[u]) == 1 and children[u][0] >= 0:
            u = children[u][0]
        depth, v = 0, u
        while parent[v] >= 0:
            v, depth = parent[v], depth + 1
        mrca = (int(tick[u]), depth)
    return dict(nodes=nodes, children=children, roots=roots, n_leaves=x,
                founders=int((parent < 0).sum()), births=int((parent >= 0).sum()), mrca=mrca,
                ancestors=int(on.sum()))
