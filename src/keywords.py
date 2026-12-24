"""The provided class keywords as lexical evidence for a teacher (not used by the final model).

A keyword phrase of data/class_related_keywords.txt counts for a class when exactly one class lists it, it is not
the name of any class, and its class is not one of the four whose line has no comma (their text cannot be split
into keywords, src/data.py load_keywords). Phrases and text are compared as sequences of [a-z0-9]+ words, so an
underscore inside a keyword separates two words of one phrase.
"""
from __future__ import annotations

import re
from collections import defaultdict

from src.data import Taxonomy, load_keywords

WORD = re.compile(r"[a-z0-9]+")
Phrases = dict[tuple[str, ...], int]


def class_phrases(tax: Taxonomy) -> Phrases:
    """phrase (tuple of words) -> the one class that lists it."""
    _, parsed = load_keywords(tax)
    owners: dict[tuple[str, ...], set[int]] = defaultdict(set)
    for c, keywords in parsed.items():
        for k in keywords:
            owners[tuple(WORD.findall(k.lower()))].add(c)
    no_comma = {c for c, keywords in parsed.items() if len(keywords) == 1}
    names = {tuple(WORD.findall(raw.lower())) for raw in tax.id2raw.values()}
    return {p: next(iter(cs)) for p, cs in owners.items() if len(cs) == 1 and p not in names and not cs & no_comma}


def classes_in(text: str, phrases: Phrases) -> set[int]:
    """The classes with at least one phrase in `text`."""
    words = WORD.findall(text.lower())
    longest = max(map(len, phrases), default=0)
    return {phrases[tuple(words[i:i + n])] for i in range(len(words)) for n in range(1, longest + 1)
            if tuple(words[i:i + n]) in phrases}


# --- which root a review belongs to, from the keywords of every class under each root ----------------------------

def root_phrases(tax: Taxonomy) -> tuple[dict[tuple[str, ...], str], dict[str, int]]:
    """(spelling as a word tuple -> phrase, phrase -> root) for the phrases that point to exactly one root.

    A phrase is a class name or a keyword of a class under the root (the root included), with underscores as
    spaces. A phrase, the phrase plus "s" and the phrase without its final "s" are spellings of one phrase;
    phrases that share a spelling are merged (the alphabetically first one names the group) before ownership
    is decided, so "sweet" and "sweets" count once. Spellings of more than 4 words are not looked for."""
    _, parsed = load_keywords(tax)
    roots_of: dict[str, set[int]] = defaultdict(set)
    for r in tax.get_roots():
        todo, below = [r], {r}
        while todo:
            for c in tax.get_children(todo.pop()):
                if c not in below:
                    below.add(c)
                    todo.append(c)
        for c in below:
            keywords = [k.replace("_", " ").lower() for k in parsed[c]] if len(parsed[c]) > 1 else []
            for p in [tax.id2raw[c].replace("_", " ")] + keywords:
                roots_of[" ".join(p.split())].add(r)
    spelled: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for p in roots_of:
        for form in {p, p + "s", p[:-1] if p.endswith("s") else p}:
            if form and form == " ".join(form.split()) and len(form.split()) <= 4:
                spelled[tuple(form.split())].add(p)
    group = {p: p for p in roots_of}

    def head(p: str) -> str:
        while group[p] != p:
            p = group[p]
        return p

    for phrases in spelled.values():
        heads = sorted({head(p) for p in phrases})
        for h in heads[1:]:
            group[h] = heads[0]
    owners: dict[str, set[int]] = defaultdict(set)
    for p, rs in roots_of.items():
        owners[head(p)] |= rs
    owner = {p: next(iter(rs)) for p, rs in owners.items() if len(rs) == 1}
    spellings = {words: head(next(iter(phrases))) for words, phrases in spelled.items()
                 if head(next(iter(phrases))) in owner}
    return spellings, owner


def phrase_spans(text: str, spellings: dict[tuple[str, ...], str]) -> dict[str, list[tuple[int, int]]]:
    """phrase -> the (start, end) positions, in whitespace tokens, where one of its spellings occurs."""
    tokens = text.lower().split()
    spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i in range(len(tokens)):
        for n in range(1, min(4, len(tokens) - i) + 1):
            p = spellings.get(tuple(tokens[i:i + n]))
            if p is not None:
                spans[p].append((i, i + n))
    return spans


def phrase_weights(texts: list[str], spellings: dict[tuple[str, ...], str]) -> tuple[dict[str, int], int]:
    """(phrase -> number of `texts` containing it, len(texts)): the weights are always taken from the train corpus,
    so that the rule is the same on train and test."""
    df: dict[str, int] = defaultdict(int)
    for t in texts:
        for p in phrase_spans(t, spellings):
            df[p] += 1
    return df, len(texts)


def root_vote(text: str, spellings: dict[tuple[str, ...], str], owner: dict[str, int],
              df: dict[str, int], n: int) -> int | None:
    """The root the keywords point to, or None. Each phrase found adds log(n / documents containing it) to its
    root. The best root needs at least twice the second root's sum and two of its phrases at places that do not
    overlap (a minimum of evidence fixed in advance, not a tuned threshold)."""
    import math
    spans = phrase_spans(text, spellings)
    sums: dict[int, float] = {}
    for p in sorted(spans):
        sums[owner[p]] = sums.get(owner[p], 0.0) + math.log(n / max(df.get(p, 0), 1))
    ranked = sorted(sums.items(), key=lambda kv: -kv[1])
    if not ranked or (len(ranked) > 1 and ranked[0][1] < 2 * ranked[1][1]):
        return None
    mine = [p for p in spans if owner[p] == ranked[0][0]]
    apart = any(a[1] <= b[0] or b[1] <= a[0] for j, p in enumerate(mine) for q in mine[j + 1:]
                for a in spans[p] for b in spans[q])
    return ranked[0][0] if apart else None
