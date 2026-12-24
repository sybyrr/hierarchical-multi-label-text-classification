"""Confident core classes (TaxoClass Sect. 3.2.2), an answer rule on them and the Eq. 7 training targets.

conf(D, c) = sim(D, c) - max over the parents and siblings c' of c of sim(D, c')       (Eq. 2)
c is a core class of D if conf(D, c) >= the median of conf(D', c) over the documents D'
that have c as a candidate (Eq. 3).
All values are Python floats (fp64); the scores themselves are fp32 probabilities.
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping

from src.data import Taxonomy
from src.search import rivals


def confidence(tax: Taxonomy, sims: Mapping[int, float], cid: int) -> float:
    """Eq. 2. Every rival needs a score: a missing one raises KeyError instead of counting as 0."""
    return sims[cid] - max(sims[r] for r in rivals(tax, cid))


def class_medians(confs: Iterable[Mapping[int, float]]) -> dict[int, float]:
    """Per class, the median conf over the documents where it is a candidate (one mapping per document)."""
    per_class: dict[int, list[float]] = defaultdict(list)
    for doc in confs:
        for c, v in doc.items():
            per_class[c].append(v)
    return {c: statistics.median(per_class[c]) for c in sorted(per_class)}


def core_classes(conf: Mapping[int, float], medians: Mapping[int, float]) -> list[int]:
    """Candidates (in their order) whose conf reaches their class median; a class without a median is skipped."""
    return [c for c, v in conf.items() if c in medians and v >= medians[c]]


def top_core(conf: Mapping[int, float], medians: Mapping[int, float], k: int = 3) -> list[int]:
    """The core classes with the highest conf, at most k (ties: lower class id)."""
    return sorted(core_classes(conf, medians), key=lambda c: (-conf[c], c))[:k]


def relative_filter(core: Iterable[int], sims: Mapping[int, float], candidates: Iterable[int],
                    ratio: float = 0.5) -> list[int]:
    """The core classes whose sim is at least `ratio` times the best
    sim among all candidates of the document (the best is taken before the median filter)."""
    top = max(sims[c] for c in candidates)
    return [c for c in core if sims[c] >= ratio * top]


ANCESTORS = ("negative", "ignore", "positive")
EXCLUDE = ("core", "frontier", "none")
PARENTS = ("positive", "ignore", "negative")


def eq7_targets(tax: Taxonomy, core: Iterable[int], ancestors: str = "negative", exclude: str = "core",
                parents: str = "positive") -> tuple[frozenset[int], frozenset[int]]:
    """Eq. 7 for one document: positives = the core classes and their parents; excluded from the loss = the children
    of the core classes that are not positive. Every other class is a negative. The defaults are the paper's rule.

    ancestors  what the ancestors of a core class beyond its parents are: "negative" (the paper: like any other
               class), "ignore" (left out of the loss) or "positive".
    exclude    whose children are left out of the loss: "core" (the paper: every core class), "frontier" (only core
               classes without a positive child; where a core class already has a positive child, its other
               children are that child's siblings and stay negatives) or "none".
    parents    what the parents of a core class that are not core themselves are: "positive" (the paper),
               "ignore" (left out of the loss; when the core is one path these are the parents off the path that
               a class with several parents brings in) or "negative" (like any other class).
    """
    if ancestors not in ANCESTORS or exclude not in EXCLUDE or parents not in PARENTS:
        raise ValueError(f"ancestors must be one of {ANCESTORS}, exclude one of {EXCLUDE}, parents one of {PARENTS}")
    core = list(core)
    up = {p for c in core for p in tax.get_parents(c)} - set(core)
    pos = set(core) | up
    far, stack = set(), list(pos)
    while stack:
        for p in tax.get_parents(stack.pop()):
            if p not in pos and p not in far:
                far.add(p)
                stack.append(p)
    if ancestors == "positive":
        pos |= far
    if parents != "positive":
        pos -= up
    sources = {"core": core, "none": [],
               "frontier": [c for c in core if not any(k in pos for k in tax.get_children(c))]}[exclude]
    excluded = {k for c in sources for k in tax.get_children(c)}
    if ancestors == "ignore":
        excluded |= far
    if parents == "ignore":
        excluded |= up
    return frozenset(pos), frozenset(excluded - pos)
