"""Top-down candidate search (TaxoClass Sect. 3.2.1) and the greedy path of the Hier-0Shot-TC baseline
(plus a variant that picks its root among the 2 best by their best child).

`sims` is a callable: a list of class ids -> a mapping {class id: P(entailment)} holding at least those ids.
On the GPU it runs the NLI model (src/nli.py); in tests it reads stored scores.

The search keeps the 2 best roots. At level l each class in the queue proposes its top (l + 2) children by
score, and the (l + 1)^2 proposals with the highest path score (Eq. 1) form the next queue. The modes differ
only in which parents give a class its path score:
  proposer   the queue parents that proposed it, updated while the level is walked
  queue      every parent in the current queue, scores frozen at the start of the level (diagnostic only)
  all_paths  every parent, recursively up to the roots (needs scores off the search path)
Ties keep the first-seen order in proposer and queue, and go to the lower class id in all_paths.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

from src.data import Taxonomy

Sims = Callable[[list[int]], Mapping[int, float]]
MODES = ("proposer", "queue", "all_paths")


def greedy_path(tax: Taxonomy, sims: Sims, roots: list[int] | None = None) -> list[int]:
    """From the roots (or `roots`) down to a leaf, the child with the highest score at each level (ties: lower id)."""
    path: list[int] = []
    options = tax.get_roots() if roots is None else roots
    while options:
        s = sims(options)
        best = min(options, key=lambda c: (-s[c], c))
        path.append(best)
        options = tax.get_children(best)
    return path


def child_root_path(tax: Taxonomy, sims: Sims, times_root: bool = False) -> list[int]:
    """greedy_path under one of the 2 best roots (the first queue of `explore`, ties: lower id): the one whose best
    child scores higher, or with `times_root` whose sim(root) * best child sim (the Eq. 1 path score at depth 2) is
    higher (ties: lower id)."""
    s = sims(tax.get_roots())
    top2 = sorted(tax.get_roots(), key=lambda c: (-s[c], c))[:2]

    def value(r: int) -> float:
        kids = tax.get_children(r)
        k = sims(kids)
        return max(k[c] for c in kids) * (s[r] if times_root else 1.0)

    return greedy_path(tax, sims, roots=[min(top2, key=lambda r: (-value(r), r))])


def child_root_path_steps(tax: Taxonomy, known: dict[int, float], times_root: bool = False):
    """child_root_path as a generator in the manner of product_path_steps (it yields the class ids it needs and
    that `known` lacks, and returns the path), for a run that starts without saved scores."""
    def ask(ids: list[int]):
        if missing := [c for c in ids if c not in known]:
            yield missing

    yield from ask(tax.get_roots())
    top2 = sorted(tax.get_roots(), key=lambda c: (-known[c], c))[:2]
    yield from ask([c for r in top2 for c in tax.get_children(r)])

    def value(r: int) -> float:
        return max(known[c] for c in tax.get_children(r)) * (known[r] if times_root else 1.0)

    path = [min(top2, key=lambda r: (-value(r), r))]
    while kids := tax.get_children(path[-1]):
        yield from ask(kids)
        path.append(min(kids, key=lambda c: (-known[c], c)))
    return path


def mid_lookahead_path(tax: Taxonomy, sims: Sims, path: list[int]) -> list[int]:
    """`path` with its second class chosen one level ahead: of the 2 best children of the root, the one whose
    sim * best child sim is higher (the Eq. 1 path score one level down; ties: lower id), followed by that best
    child. Only where neither the root nor the number of labels can change: `path` has 3 classes, both candidates
    have children, every one of them is scored, and both best children are leaves. Otherwise `path` is returned."""
    if len(path) != 3:
        return path
    mids = tax.get_children(path[0])
    s = sims(mids)
    top2 = sorted(mids, key=lambda c: (-s[c], c))[:2]
    kids = [c for m in top2 for c in tax.get_children(m)]
    if len(top2) < 2 or not all(tax.get_children(m) for m in top2):
        return path
    k = sims(kids)
    if any(c not in k for c in kids):
        return path
    best = {m: min(tax.get_children(m), key=lambda c: (-k[c], c)) for m in top2}
    if any(tax.get_children(c) for c in best.values()):
        return path
    win = min(top2, key=lambda m: (-s[m] * k[best[m]], m))
    return [path[0], win, best[win]]


def product_path(tax: Taxonomy, sims: Sims, path: list[int], roots: list[int],
                 weight: Mapping[int, float] | None = None) -> list[int]:
    """The 3-class root-to-leaf path under `roots` with the highest product of its three sims (the Eq. 1 path score;
    ties: lower class ids), when `path` has 3 classes; otherwise, or when no path qualifies, `path`. A second class
    qualifies when all its children are scored and the best of them is a leaf, and it brings that leaf. With
    roots = [path[0]] the root and the number of labels stay as in `path`; with the 2 best roots the root can move.
    `weight` multiplies the sim of the classes it lists wherever a sim is used (a keyword bonus);
    without it nothing changes."""
    if len(path) != 3:
        return path
    w = weight or {}
    found = []
    for r in roots:
        mids = tax.get_children(r)
        s = sims([r] + mids)
        for m in mids:
            kids = tax.get_children(m)
            k = sims(kids) if kids else {}
            if not kids or m not in s or any(c not in k for c in kids):
                continue
            leaf = min(kids, key=lambda c: (-k[c] * w.get(c, 1.0), c))
            if not tax.get_children(leaf):
                found.append((-(s[r] * w.get(r, 1.0) * (s[m] * w.get(m, 1.0)) * (k[leaf] * w.get(leaf, 1.0))),
                              [r, m, leaf]))
    return min(found)[1] if found else path


def product_path_steps(tax: Taxonomy, known: dict[int, float], path: list[int], roots: list[int],
                       weight: Mapping[int, float] | None = None):
    """product_path as a generator for a caller that can score any class: it yields the class ids it needs and
    that `known` lacks, the caller adds their scores to `known` and resumes it, and it returns the path. The same
    maximum over every second class under `roots`, but the children of a root or of a second class are asked for
    only while the product can still reach the best one found. A sim that is not known yet is at most 1, so with
    `weight` it counts as 1 times the weight of its class (the plain bound of 1 would be too low for a
    weighted search). Roots and second classes are tried best first; ties
    as in product_path."""
    if len(path) != 3:
        return path
    w = weight or {}

    def value(c: int) -> float:
        return known[c] * w.get(c, 1.0)

    def ceiling(classes: list[int]) -> float:      # the most that the weighted sim of an unscored class can be
        return max((w.get(c, 1.0) for c in classes), default=0.0)

    best: tuple[float, list[int]] | None = None
    if missing := [c for c in roots if c not in known]:
        yield missing
    for r in sorted(roots, key=lambda c: (-value(c), c)):
        mids = tax.get_children(r)
        if best and value(r) * max((w.get(m, 1.0) * ceiling(tax.get_children(m)) for m in mids), default=0.0) < -best[0]:
            continue
        if missing := [c for c in mids if c not in known]:
            yield missing
        for m in sorted(mids, key=lambda c: (-value(c), c)):
            kids = tax.get_children(m)
            if best and value(r) * value(m) * ceiling(kids) < -best[0]:
                continue
            if not kids:
                continue
            if missing := [c for c in kids if c not in known]:
                yield missing
            leaf = min(kids, key=lambda c: (-value(c), c))
            if not tax.get_children(leaf):
                found = (-(value(r) * value(m) * value(leaf)), [r, m, leaf])
                best = min(best, found) if best else found
    return best[1] if best else path


def product_path_bounded(tax: Taxonomy, sims: Sims, path: list[int], roots: list[int],
                         weight: Mapping[int, float] | None = None) -> list[int]:
    """product_path_steps driven by a `sims` callable that can score any class (src.nli.cached)."""
    known: dict[int, float] = {}
    steps = product_path_steps(tax, known, path, roots, weight)
    try:
        need = next(steps)
        while True:
            known.update({c: v for c, v in sims(need).items() if c in need})
            need = next(steps)
    except StopIteration as done:
        return done.value


def mean_path(tax: Taxonomy, sims: Sims, roots: list[int], weight: Mapping[int, float] | None = None) -> list[int]:
    """The path from one of `roots` down to a class without children, of any number of classes, with the highest
    geometric mean of its sims (ties: lower class ids). Paths of 2, 3 and 4 classes are compared with one another,
    which the product of product_path cannot do (a longer path multiplies more sims below 1); among paths of one
    length the order is that of the product. Every class under `roots` must be scored. `weight` as in product_path."""
    w = weight or {}
    found: list[tuple[float, list[int]]] = []

    def walk(path: list[int], product: float) -> None:
        kids = tax.get_children(path[-1])
        if not kids:
            found.append((-(product ** (1.0 / len(path))), path))
            return
        s = sims(kids)
        for c in kids:
            walk(path + [c], product * (s[c] * w.get(c, 1.0)))

    s = sims(roots)
    for r in roots:
        walk([r], s[r] * w.get(r, 1.0))
    return min(found)[1]


def mean_path_steps(tax: Taxonomy, known: dict[int, float], roots: list[int],
                    weight: Mapping[int, float] | None = None):
    """mean_path as a generator in the manner of product_path_steps: it yields the class ids it needs and that
    `known` lacks, and returns the path. The children of a class are asked for only while a path through it can
    still reach the best one found: a sim that is not known yet is at most 1, so j more classes below a class add
    at most the largest product of their weights (1 without `weight`). Classes are tried best first."""
    w = weight or {}

    def value(c: int) -> float:
        return known[c] * w.get(c, 1.0)

    caps: dict[int, dict[int, float]] = {}

    def cap(c: int) -> dict[int, float]:
        """{j: the most that the weights of j more classes below c multiply to}, for every j that ends a path."""
        if c not in caps:
            kids = tax.get_children(c)
            caps[c] = {} if kids else {0: 1.0}
            for k in kids:
                for j, v in cap(k).items():
                    caps[c][j + 1] = max(caps[c].get(j + 1, 0.0), w.get(k, 1.0) * v)
        return caps[c]

    def reach(product: float, n: int, c: int) -> float:
        """The highest geometric mean of a path whose first n classes end in c and multiply to `product`."""
        return max((product * v) ** (1.0 / (n + j)) for j, v in cap(c).items())

    best: tuple[float, list[int]] | None = None

    def walk(path: list[int], product: float):
        nonlocal best
        kids = tax.get_children(path[-1])
        if not kids:
            found = (-(product ** (1.0 / len(path))), path)
            best = min(best, found) if best else found
            return
        if missing := [c for c in kids if c not in known]:
            yield missing
        for c in sorted(kids, key=lambda c: (-value(c), c)):
            if not best or reach(product * value(c), len(path) + 1, c) >= -best[0]:
                yield from walk(path + [c], product * value(c))

    if missing := [c for c in roots if c not in known]:
        yield missing
    for r in sorted(roots, key=lambda c: (-value(c), c)):
        if not best or reach(value(r), 1, r) >= -best[0]:
            yield from walk([r], value(r))
    return best[1]


def best_below(tax: Taxonomy, known: dict[int, float], root: int, beat: float,
               weight: Mapping[int, float] | None = None):
    """A generator in the manner of product_path_steps: the [root, second class, leaf] path under `root` with the
    highest sim(second class) * sim(leaf), if that is above `beat`; otherwise None. The root's own sim is not
    used. A second class qualifies as in product_path (all children scored, the best one a leaf); its children are
    asked for only while it can still get above `beat` and reach the best found. `weight` as in product_path.
    Used to compare the path of a document with the best path under another root."""
    w = weight or {}

    def value(c: int) -> float:
        return known[c] * w.get(c, 1.0)

    mids = tax.get_children(root)
    if missing := [c for c in mids if c not in known]:
        yield missing
    best: tuple[float, list[int]] | None = None
    for m in sorted(mids, key=lambda c: (-value(c), c)):
        kids = tax.get_children(m)
        ceiling = value(m) * max((w.get(c, 1.0) for c in kids), default=0.0)
        if ceiling <= beat or (best and ceiling < -best[0]):
            continue
        if missing := [c for c in kids if c not in known]:
            yield missing
        leaf = min(kids, key=lambda c: (-value(c), c))
        if not tax.get_children(leaf) and value(m) * value(leaf) > beat:
            found = (-(value(m) * value(leaf)), [root, m, leaf])
            best = min(best, found) if best else found
    return best[1] if best else None


def path_scores(tax: Taxonomy, sims: Sims, classes: list[int]) -> dict[int, float]:
    """Eq. 1 over every parent: ps(root) = sim(root), ps(c) = sim(c) * max over parents p of ps(p)."""
    need: set[int] = set()
    stack = list(classes)
    while stack:
        c = stack.pop()
        if c not in need:
            need.add(c)
            stack.extend(tax.get_parents(c))
    order = sorted(need, key=lambda c: (tax.depth_max[c], c))      # parents before children
    s = sims(order)
    ps: dict[int, float] = {}
    for c in order:
        ps[c] = s[c] * max((ps[p] for p in tax.get_parents(c)), default=1.0)
    return {c: ps[c] for c in classes}


def explore(tax: Taxonomy, sims: Sims, mode: str) -> list[int]:
    """Candidate classes of one document, in the order they enter the queue."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    def ranked(items: list[int], score: Mapping[int, float]) -> list[int]:
        if mode == "all_paths":
            return sorted(items, key=lambda c: (-score[c], c))
        return sorted(items, key=lambda c: -score[c])               # stable: first-seen order on ties

    s = sims(tax.get_roots())
    queue = ranked(tax.get_roots(), s)[:2]
    ps = {r: s[r] for r in queue}
    candidates = list(queue)
    level = 1
    while queue:
        s = sims(list(dict.fromkeys(ch for c in queue for ch in tax.get_children(c))))
        frozen = {c: ps[c] for c in queue}
        pool: list[int] = []
        for c in queue:
            for ch in ranked(tax.get_children(c), s)[:level + 2]:
                if mode == "proposer" and (ch not in ps or ps[c] * s[ch] > ps[ch]):
                    ps[ch] = ps[c] * s[ch]
                pool.append(ch)
        if not pool:
            break
        pool = list(dict.fromkeys(pool))
        if mode == "queue":
            for ch in pool:
                best = max(frozen[p] * s[ch] for p in tax.get_parents(ch) if p in frozen)
                ps[ch] = max(ps.get(ch, 0.0), best)
        elif mode == "all_paths":
            ps.update(path_scores(tax, sims, pool))
        queue = ranked(pool, ps)[:(level + 1) ** 2]
        candidates += [c for c in queue if c not in candidates]
        level += 1
    return candidates


def rivals(tax: Taxonomy, cid: int) -> list[int]:
    """Eq. 2 competitors of a class: its parents and its siblings."""
    return tax.get_parents(cid) + tax.get_siblings(cid)


def terminal_children(tax: Taxonomy, parent: int) -> list[int]:
    """The children of `parent` that have no children."""
    return [c for c in tax.get_children(parent) if not tax.get_children(c)]


def last_by(tax: Taxonomy, path: list[int], value: Callable[[int], float]) -> list[int]:
    """`path` with its last class replaced by the terminal child of the class before it (its terminal siblings,
    itself included) that has the highest `value`; ties: the lower class id. The classes before the last stay.
    A path whose last class is the only terminal child is returned as it is.
    One signal picks the path, another its last class."""
    kids = terminal_children(tax, path[-2])
    return path[:-1] + [max(kids, key=lambda c: (value(c), -c))] if len(kids) > 1 else path
