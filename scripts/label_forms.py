"""One round of scripts/both_ways.py with the labels in another form. The final model uses the form `ownkept`;
the other forms are ablations.

    python scripts/label_forms.py path back <name>      # then run, train, run, forth, run as in both_ways.py

path       a review is taught its chosen path alone (0 / 1), without the class probabilities.
prob       a review is taught the class probabilities alone, without its chosen path (the first labels: the softmax over
           the paths). The configs get `soft_targets_free`: such values need not lie on the path's side of 0.5.
nowritten  the labels of both_ways.py (1/2 the path + 1/2 the probabilities), without the LLM-written reviews: neither in
           the class vectors of the first labels nor among the documents the E5 models learn.
nowrittendocs  the labels of both_ways.py; the written reviews stay in the class vectors of the first labels and are not
           among the documents the E5 models learn (their two uses apart; with `nowritten` both are gone).
plain      the labels of both_ways.py, with the first labels made from plain class vectors: the class vector = the mean of
           the reviews NLI assigned to the class + the mean of its written reviews (the written reviews alone for a class
           without assigned reviews). The class text (name + given keywords) is not in it and a review's own vector is
           not taken out of it. Only step `back` differs.
ownkept    the labels of both_ways.py, with the first labels made from class vectors that keep the class text and do not
           take a review's own vector out: the class vector = the mean of the class text and the reviews NLI assigned to
           the class + the mean of its written reviews. Only step `back` differs.

Steps, files, configs and the choice of the path are those of both_ways.py; the values the next model is taught differ
(nowritten: the documents). A form is switched on in main() by replacing functions of simple_pipeline, both_ways and
src/enrich.py for this process.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

import both_ways as bw  # noqa: E402
import simple_pipeline as sp  # noqa: E402
from src import enrich  # noqa: E402


def path_only(docs: list[dict], soft: torch.Tensor) -> tuple[list[dict], torch.Tensor]:
    """The 0 / 1 rows of the documents' paths in the place of 1/2 the path + 1/2 the probabilities."""
    return docs, sp.member[[sp.paths.index(tuple(d["core"])) for d in docs]]


def prob_only(docs: list[dict], soft: torch.Tensor) -> tuple[list[dict], torch.Tensor]:
    """The probabilities in the place of 1/2 the path + 1/2 the probabilities."""
    return docs, (2 * soft - path_only(docs, soft)[1]).clamp_(0, 1)


def as_made(docs: list[dict], soft: torch.Tensor) -> tuple[list[dict], torch.Tensor]:
    return docs, soft


def plain_cosines(sums: torch.Tensor, doc_vecs: torch.Tensor, rows: list[int], same_text: list[list[int]],
                  paths: dict[int, list[int]], queries: torch.Tensor | None = None) -> torch.Tensor:
    """In the place of enrich.cosines_without_own_text, for `plain`. With the class text at zero, simple_pipeline.first_labels
    hands over sums = R + (n + 1) * g (R, n: the sum and the number of the reviews assigned to the class, g: the mean of its
    written reviews). One g is taken off where n >= 1, which leaves R + max(n, 1) * g: the direction of R / n + g."""
    blob = torch.load(sp.LLM / "path_reviews_vecs.pt")
    at, g, n_g, n = {t: k for k, t in enumerate(blob["texts"])}, torch.zeros_like(sums), torch.zeros(len(sums)), torch.zeros(len(sums))
    for r in sp.written_reviews():
        g[r["path"]] += blob["vecs"][[at[t] for t in r["reviews"]]].sum(0)
        n_g[r["path"]] += len(r["reviews"])
    for p in paths.values():
        n[p] += 1
    vecs = sums - (g / n_g.clamp(min=1)[:, None]) * (n >= 1)[:, None]
    return (doc_vecs if queries is None else queries)[rows] @ F.normalize(vecs, dim=1).T


def kept_cosines(sums: torch.Tensor, doc_vecs: torch.Tensor, rows: list[int], same_text: list[list[int]],
                 paths: dict[int, list[int]], queries: torch.Tensor | None = None) -> torch.Tensor:
    """In the place of enrich.cosines_without_own_text, for `ownkept`: the class vectors as summed, nothing taken out."""
    return (doc_vecs if queries is None else queries)[rows] @ F.normalize(sums, dim=1).T


FORMS = {"path": path_only, "prob": prob_only, "nowritten": as_made, "nowrittendocs": as_made, "plain": as_made, "ownkept": as_made}


def main() -> None:
    name = sys.argv.pop(1)
    form, half, first, student = FORMS[name], bw.labels, sp.first_labels, sp.student
    bw.labels = lambda split, p: form(*half(split, p))
    sp.first_labels = lambda: form(*first())
    if name == "prob":
        sp.student = lambda *a, **k: student(*a, **k, soft_targets_free=True)
    if name == "nowritten":
        sp.written_reviews = lambda: []
    if name == "nowrittendocs":
        sp.written_docs = lambda: ([], sp.member[[]])
    if name == "plain":
        load = torch.load
        torch.load = lambda f, *a, **k: torch.zeros_like(load(f, *a, **k)) if "class_text" in str(f) else load(f, *a, **k)
        enrich.cosines_without_own_text = plain_cosines
    if name == "ownkept":
        enrich.cosines_without_own_text = kept_cosines
    bw.main()


if __name__ == "__main__":
    main()
