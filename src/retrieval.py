"""A path for a document without the NLI model and without a trained classifier: the root-to-leaf path whose class
names and keywords are closest to the review, by TF-IDF over words and adjacent word pairs.

It reads only the taxonomy, the provided keywords and the corpus. The final model uses `terminal_paths` alone.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from src.data import Taxonomy, load_keywords

WORD = re.compile(r"[a-z0-9]+")


def features(text: str) -> list[str]:
    """Words and adjacent word pairs."""
    words = WORD.findall(text.lower())
    return words + [a + " " + b for a, b in zip(words, words[1:])]


def terminal_paths(tax: Taxonomy) -> list[tuple[int, ...]]:
    """Every root-to-leaf path (a class with two parents ends several), in the order of their class ids."""
    paths: list[tuple[int, ...]] = []
    todo = [(r,) for r in tax.get_roots()]
    while todo:
        p = todo.pop()
        kids = tax.get_children(p[-1])
        if kids:
            todo += [(*p, c) for c in kids]
        else:
            paths.append(p)
    return sorted(paths)


class PathIndex:
    """`best(text)` = the path with the highest cosine between the review and the text of the path (the name and the
    keywords of each class on it). Term weight = (1 + log count) * (1 + log((N + 1) / (df + 1))), df counted on
    `train_texts`; the review's own length does not change the order, so it is not normalised. Ties: first path."""

    def __init__(self, tax: Taxonomy, train_texts: list[str]) -> None:
        _, parsed = load_keywords(tax)
        self.paths = terminal_paths(tax)
        counts = []
        for path in self.paths:
            count: Counter = Counter()
            for c in path:
                keywords = [k.replace("_", " ").lower() for k in parsed[c]] if len(parsed[c]) > 1 else []
                for field in [tax.id2raw[c].replace("_", " ")] + keywords:
                    count.update(features(field))
            counts.append(count)
        terms = sorted(set().union(*counts))
        self.row = {t: i for i, t in enumerate(terms)}
        df = Counter(t for text in train_texts for t in set(features(text)) if t in self.row)
        self.idf = np.array([1 + math.log((len(train_texts) + 1) / (df[t] + 1)) for t in terms])
        weights = np.zeros((len(self.paths), len(terms)))
        for j, count in enumerate(counts):
            for t, f in count.items():
                weights[j, self.row[t]] = (1 + math.log(f)) * self.idf[self.row[t]]
        self.weights = weights / np.linalg.norm(weights, axis=1, keepdims=True)

    def best(self, text: str) -> list[int]:
        query = np.zeros(len(self.row))
        for t, f in Counter(t for t in features(text) if t in self.row).items():
            query[self.row[t]] = (1 + math.log(f)) * self.idf[self.row[t]]
        return list(self.paths[int((self.weights @ query).argmax())])
