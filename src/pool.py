"""Reviews that open alike, and which reviews teach their leaf. Not in the paper, and not used by
the final model.

A review of this corpus opens with product-name-like text, and many reviews of train and test open with the same
tokens. The same opening does not mean the same product (a flea treatment "for dogs" and "for cats" share their
first 8 tokens), so this is called pooling the evidence of reviews that open alike, not finding the product.

  opening_groups / whole_groups / nearest   which rows are averaged with a row
  average                                   the scores of a row replaced by the mean over its own set of rows
  surer_half / shuffled                     the reviews that teach their leaf: for every leaf the half with the
                                            widest gap between the best and the second path, and its control
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import torch

WORD = re.compile(r"[a-z0-9]+")
OPENING = 8          # tokens a group shares; fixed before any result, not tuned


def tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


def opening_groups(toks: list[list[str]], n: int = OPENING) -> list[list[int]]:
    """The rows that share their first n tokens, groups of two or more, rows ascending."""
    groups: dict[tuple, list[int]] = defaultdict(list)
    for k, t in enumerate(toks):
        groups[tuple(t[:n])].append(k)
    return [g for g in groups.values() if len(g) >= 2]


def whole_groups(toks: list[list[str]], n: int = OPENING) -> list[tuple[int, ...]]:
    """For every row its opening group (ascending), itself alone when it has none."""
    out = [(k,) for k in range(len(toks))]
    for g in opening_groups(toks, n):
        for k in g:
            out[k] = tuple(g)
    return out


def shared(a: list[str], b: list[str]) -> int:
    """The number of tokens two reviews open with in common."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def nearest(toks: list[list[str]], n: int = OPENING) -> list[tuple[int, ...]]:
    """For every row the rows it is averaged with, ascending: itself and, of its opening group, the rows that share
    the longest opening with it. The relation is not symmetric: a row can be in the set of a row whose set it does
    not have."""
    out = [(k,) for k in range(len(toks))]
    for g in opening_groups(toks, n):
        for k in g:
            share = [(shared(toks[k], toks[j]), j) for j in g if j != k]
            top = max(v for v, _ in share)
            out[k] = tuple(sorted([k] + [j for v, j in share if v == top]))
    return out


def average(values: torch.Tensor, sets: list[tuple[int, ...]]) -> torch.Tensor:
    """`values` (rows, anything) with row k replaced by the mean of the rows sets[k]. One set of rows is averaged
    once, in ascending row order, and the mean goes only to the rows whose set it is (not to every member: a member
    with another set keeps its own mean), so the result does not depend on the order the rows are visited in."""
    out = values.clone()
    rows: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for k, s in enumerate(sets):
        if len(s) > 1:
            rows[s].append(k)
    for s, ks in rows.items():
        out[ks] = values[list(s)].mean(0)
    return out


def units_of(sets: list[tuple[int, ...]], rows: int) -> list[list[int]]:
    """The first `rows` rows (the train reviews) by the set they are averaged over: the rows of one unit have one
    and the same averaged score. Units in the order of their first row."""
    units: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for k in range(rows):
        units[sets[k]].append(k)
    return list(units.values())


def surer_half(gap: np.ndarray, leaf: np.ndarray, units: list[list[int]]) -> np.ndarray:
    """True for the reviews that teach their leaf. For every leaf (the last class of a review's best path) the
    units are taken whole from the widest gap down (a unit's gap = the widest of its reviews; equal gaps: the unit
    with the lower first row) until half of the leaf's reviews, rounded up, are in. With every review its own unit
    this is the upper half by rank."""
    teach = np.zeros(len(gap), dtype=bool)
    by_leaf: dict[int, list[list[int]]] = defaultdict(list)
    for u in units:
        by_leaf[int(leaf[u[0]])].append(u)
    for blocks in by_leaf.values():
        blocks.sort(key=lambda u: (-gap[u].max(), min(u)))
        want = (sum(map(len, blocks)) + 1) // 2
        got = 0
        for u in blocks:
            if got >= want:
                break
            teach[u] = True
            got += len(u)
    return teach


def shuffled(teach: np.ndarray, path: np.ndarray, units: list[list[int]], seed: int) -> np.ndarray:
    """The control of surer_half: the units of one best path and one size trade their flags at random, so every
    path keeps its number of teaching reviews. The draw is fixed by more than the seed: (path, unit size) ascending,
    inside it the units in the order of their first row."""
    buckets: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    for u in units:
        buckets[(int(path[u[0]]), len(u))].append(u)
    rng = np.random.default_rng(seed)
    out = teach.copy()
    for key in sorted(buckets):
        flags = np.array([teach[u[0]] for u in buckets[key]])
        for u, bit in zip(buckets[key], rng.permutation(flags)):
            out[u] = bit
    return out
