"""Class vectors made from the corpus, in the manner of TELEClass sections 3.2 and 3.3.

From the paths a teacher gave the train reviews:
  1  corpus terms of a class, per parent: words and pairs of neighbouring words ranked by
         log(1 + df(t, D0(c))) * exp(BM25(t, c)) / sum over the parent's children g of exp(BM25(t, g))
     where D0(c) = the reviews on whose path c lies, the sum is over the children with a review and includes c
     itself, and BM25 takes the reviews of a class as one pseudo document (tf = reviews with the term, length =
     reviews of the class, k1 1.2, b 0.75, idf inside the group). The six roots are one group. The TOP best per
     parent; a term must be in MIN_DF reviews of the class and a class needs MIN_DOCS reviews to get terms.
  2  the terms of a class = those, its provided keywords and its name; its evidence = the reviews of D0(c) that
     contain one of them as a run of words
  3  the class vector = the unit vector of (the vector of the class text + the vectors of its evidence): the
     class text counts as one review, so a class without evidence keeps its text vector
Differences from the paper: the first paths come from an NLI teacher (not an LLM), phrases are 1 or 2 words (no
AutoPhrase), no term-to-name embedding similarity, the encoder is E5 (not MPNet), the class text is in the mean,
no similarity gap and no top 75%.
The final model uses no corpus terms: its class vectors are sums over reviews (scripts/simple_pipeline.py first_labels).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F

from src.data import Taxonomy, load_keywords

WORD = re.compile(r"[a-z0-9]+")
STOP = set("""a about above after again against all am an and any are as at be because been before being below between
both but by can could did do does doing don down during each few for from further had has have having he her here hers
him his how i if in into is it its just me more most my no nor not now of off on once only or other our out over own
s same she should so some such t than that the their them then there these they this those through to too under until
up very was we were what when where which while who whom why will with would you your yours get got one two also much
many really even well like use used using great good love bought buy product products amazon would've ve ll re d m
im ive dont didnt doesnt cant wont isnt wasnt thats theres""".split())
K1, B = 1.2, 0.75
TOP, MIN_DOCS, MIN_DF = 20, 20, 5
Term = tuple[str, ...]


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def candidates(tokens: list[str]) -> set[Term]:
    """The words of a review and its pairs of neighbouring words, without stop words, short words and numbers."""
    ok = [len(w) > 2 and w not in STOP and not w.isdigit() for w in tokens]
    one = {(w,) for w, good in zip(tokens, ok) if good}
    two = {(a, b) for (a, b), (ga, gb) in zip(zip(tokens, tokens[1:]), zip(ok, ok[1:])) if ga and gb}
    return one | two


def distinctiveness(scores: dict[int, float], cid: int) -> float:
    """exp(BM25) of `cid` over the sum of exp(BM25) of its group, `cid` included."""
    return math.exp(scores[cid]) / sum(math.exp(v) for v in scores.values())


def mine_terms(tax: Taxonomy, tokens: dict[str, list[str]], paths: dict[str, list[int]]) -> dict[int, list[Term]]:
    """Step 1: the corpus terms of every class (empty below MIN_DOCS reviews), the TOP per parent in rank order,
    parents in the taxonomy's order, a term kept once. Equal scores: the lower term."""
    df: dict[int, Counter] = defaultdict(Counter)
    size: Counter = Counter()
    for i, path in paths.items():
        found = candidates(tokens[i])
        for c in path:
            df[c].update(found)
            size[c] += 1
    out: dict[int, list[Term]] = {}
    for c in sorted(tax.id2raw):
        picked: dict[Term, None] = {}
        for parent in (tax.get_parents(c) or [None]) if size[c] >= MIN_DOCS else []:
            group = [g for g in (tax.get_children(parent) if parent is not None else tax.get_roots()) if size[g] > 0]
            mean = sum(size[g] for g in group) / len(group)
            scored = []
            for t, n in df[c].items():
                if n < MIN_DF:
                    continue
                having = sum(df[g][t] > 0 for g in group)
                idf = math.log(1 + (len(group) - having + 0.5) / (having + 0.5))
                bm25 = {g: idf * df[g][t] * (K1 + 1) / (df[g][t] + K1 * (1 - B + B * size[g] / mean)) for g in group}
                scored.append((-(math.log(1 + n) * distinctiveness(bm25, c)), t))
            picked.update(dict.fromkeys(t for _, t in sorted(scored)[:TOP]))
        out[c] = list(picked)
    return out


def class_terms(tax: Taxonomy, mined: dict[int, list[Term]]) -> dict[int, set[Term]]:
    """Step 2, first half: the mined terms, the provided keywords (an unsplit keyword line is left out) and the name."""
    _, parsed = load_keywords(tax)
    out = {}
    for c in tax.id2raw:
        keywords = [tuple(words(k)) for k in parsed[c]] if len(parsed[c]) > 1 else []
        out[c] = {t for t in [*mined.get(c, []), *keywords, tuple(words(tax.class_name(c)))] if t}
    return out


def evidence(tokens: dict[str, list[str]], paths: dict[str, list[int]], terms: dict[int, set[Term]]) -> dict[int, list[str]]:
    """Step 2, second half: for every class the reviews on whose path it lies and that contain one of its terms."""
    out: dict[int, list[str]] = defaultdict(list)
    lengths = {c: sorted({len(t) for t in ts}) for c, ts in terms.items()}
    for i, path in paths.items():
        w = tokens[i]
        for c in path:
            if any(tuple(w[k:k + n]) in terms[c] for n in lengths[c] for k in range(len(w) - n + 1)):
                out[c].append(i)
    return out


def members(paths: dict[str, list[int]]) -> dict[int, list[str]]:
    """For every class the reviews on whose path it lies: the evidence when no terms are used (class vectors
    "reviews")."""
    out: dict[int, list[str]] = defaultdict(list)
    for i, path in paths.items():
        for c in path:
            out[c].append(i)
    return out


def class_sums(text_vecs: torch.Tensor, doc_vecs: torch.Tensor, row: dict[str, int],
               docs: dict[int, list[str]]) -> torch.Tensor:
    """By class id, the class text vector plus the vectors of its evidence reviews (`row`: review id -> row of
    `doc_vecs`), not yet a unit vector."""
    total = text_vecs.clone()
    for c, ids in docs.items():
        total[c] += doc_vecs[[row[i] for i in ids]].sum(0)
    return total


def class_vectors(text_vecs: torch.Tensor, doc_vecs: torch.Tensor, row: dict[str, int],
                  docs: dict[int, list[str]]) -> torch.Tensor:
    """Step 3: by class id, the unit vector of class_sums."""
    return F.normalize(class_sums(text_vecs, doc_vecs, row, docs), dim=1)


def cosines_without_own_text(sums: torch.Tensor, doc_vecs: torch.Tensor, rows: list[int], same_text: list[list[int]],
                             paths: dict[int, list[int]], queries: torch.Tensor | None = None) -> torch.Tensor:
    """The cosines (len(rows) x classes) of the reviews `rows` of `doc_vecs` with the class vectors of `sums`,
    when a review is itself among the evidence: for review rows[n] the vectors of the evidence reviews
    same_text[n] (rows of `doc_vecs`: the reviews with its text, itself included) are taken out of the sums of the
    classes of their paths (`paths`: evidence row -> its classes) before those classes are made unit vectors.
    The sums are what is changed; taking a review out of a unit class vector would not undo its share.
    `queries` (one row per row of `doc_vecs`): vectors that meet the class vectors in the place of the reviews' own;
    the evidence stays in `doc_vecs`."""
    queries = doc_vecs if queries is None else queries
    cos = queries[rows] @ F.normalize(sums, dim=1).T
    for n, (r, group) in enumerate(zip(rows, same_text)):
        gone: dict[int, torch.Tensor] = {}
        for j in group:
            for c in paths[j]:
                gone[c] = gone.get(c, 0) + doc_vecs[j]
        for c, g in gone.items():
            cos[n, c] = queries[r] @ F.normalize(sums[c] - g, dim=0)
    return cos
