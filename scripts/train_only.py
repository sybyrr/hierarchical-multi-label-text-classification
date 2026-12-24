"""One round of both-way labelling with no test review in any training step:
the train reviews are split into two halves that label each other, and the final model learns the train reviews alone.

    python scripts/train_only.py first  <name>                    # CPU
    python scripts/run.py configs/stage3_<name>_b_e5_s1.json      # GPU: an E5 learns half B (first labels) + the written reviews
    python scripts/train_only.py a      <name>                    # GPU, 2 minutes: it labels half A
    python scripts/run.py configs/stage3_<name>_a_e5_s1.json      # GPU: an E5 learns half A (these labels) + the written reviews
    python scripts/train_only.py final  <name>                    # GPU, 2 minutes: it labels half B
    python scripts/run.py configs/stage3_<name>_s1.json           # GPU: the final model learns A + B
    python scripts/train_only.py answer <name> 1                  # CPU

The steps mirror both_ways.py with half B in the place of the test reviews and half A in the place of the train reviews.
The first labels are those of simple_pipeline.first_labels made from the train reviews alone (class vectors, neighbours).
Labels: the neighbour rule among the half that is labelled, path = the terminal path with the highest mean p,
soft = 1/2 the path + 1/2 p. answer writes one_rule.csv (the answer's neighbour rule among the test reviews) and plain.csv
(the model's own probabilities: nothing of another test review).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import both_ways as bw  # noqa: E402
import simple_pipeline as sp  # noqa: E402
from all_neighbours import train_probabilities  # noqa: E402
from src.data import load_corpus  # noqa: E402
from src.submission import select_labels, write_submission  # noqa: E402

SPLIT_SEED = 0


def half_b() -> torch.Tensor:
    """True for the train reviews of half B (a random half, in the order of the corpus)."""
    n = len(load_corpus("train"))
    b = torch.zeros(n, dtype=torch.bool)
    b[torch.randperm(n, generator=torch.Generator().manual_seed(SPLIT_SEED))[: n // 2]] = True
    return b


def first_labels_of_train() -> tuple[list[dict], torch.Tensor]:
    """simple_pipeline.first_labels with an empty test corpus."""
    corpus, vectors = sp.load_corpus, sp.vectors
    sp.load_corpus = lambda split: corpus(split) if split == "train" else []
    sp.vectors = lambda split: vectors(split) if split == "train" else torch.zeros(0, vectors("train").shape[1])
    try:
        return sp.first_labels()
    finally:
        sp.load_corpus, sp.vectors = corpus, vectors


def labelled(run: str, keep: torch.Tensor) -> tuple[list[dict], torch.Tensor]:
    """The train reviews of `keep` with the path and the soft values a run gives them (it must not have learned them)."""
    learned = {r["id"] for r in sp.read_jsonl(sp.ROOT / json.loads((sp.NEW / run / "run.json").read_text(encoding="utf-8"))["overrides"]["core"]) if r["core"]}
    train = load_corpus("train")
    if learned & {d["id"] for d, k in zip(train, keep.tolist()) if k}:
        raise SystemExit(f"{run} learned reviews it is asked to label")
    p = sp.with_neighbours(train_probabilities(run)[keep], sp.vectors("train")[keep])
    best = (p @ sp.mean).argmax(dim=1)
    docs = [{"id": d["id"], "text": d["text"], "core": list(sp.paths[j])} for d, j in zip([d for d, k in zip(train, keep.tolist()) if k], best.tolist())]
    return docs, 0.5 * sp.member[best] + 0.5 * p


def first(name: str) -> dict:
    b, (rows, soft), (more, own) = half_b(), first_labels_of_train(), sp.written_docs()
    docs = [r for r, k in zip(rows, b.tolist()) if k]
    return sp.student(f"stage3_{name}_b_e5", bw.folder(f"{name}_b_e5"), "e5", len(docs), docs + more, torch.cat([soft[b], own]), seeds=[1], **sp.E5)


def a(name: str) -> dict:
    (docs, soft), (more, own) = labelled(f"stage3_{name}_b_e5_s1", ~half_b()), sp.written_docs()
    return sp.student(f"stage3_{name}_a_e5", bw.folder(f"{name}_a_e5"), "e5", len(docs), docs + more, torch.cat([soft, own]), seeds=[1], **sp.E5)


def final(name: str) -> dict:
    b, made = half_b(), sp.NEW / f"labels_{name}_a_e5"
    blob, cores = torch.load(made / "e5_soft_targets.pt"), {r["id"]: r["core"] for r in sp.read_jsonl(made / "core.jsonl")}
    docs_b, soft_b = labelled(f"stage3_{name}_a_e5_s1", b)
    by_id, train = {d["id"]: d for d in docs_b}, load_corpus("train")
    docs = [by_id.get(d["id"]) or {**d, "core": cores[d["id"]]} for d in train]
    if blob["ids"][: int((~b).sum())] != [d["id"] for d, k in zip(train, b.tolist()) if not k]:
        raise SystemExit("the labels of half A are not in the order of the corpus")
    soft = torch.zeros(len(train), soft_b.shape[1])
    soft[b], soft[~b] = soft_b, blob["target"][: int((~b).sum())]
    return sp.student(f"stage3_{name}", bw.folder(name), "final", len(train), docs, soft, seeds=sp.SEEDS)


def answer(name: str, seeds: list[int]) -> dict:
    ids = [d["id"] for d in load_corpus("test")]
    for s in seeds:
        run = f"stage3_{name}_s{s}"
        write_submission(sp.NEW / run / "one_rule.csv", ids, select_labels(sp.predicted(run)))
        write_submission(sp.NEW / run / "plain.csv", ids, select_labels(torch.load(sp.NEW / run / "probs_test.pt").float()))
    return {}


def main() -> None:
    step, name = sys.argv[1], sys.argv[2]
    print(json.dumps({"first": first, "a": a, "final": final}[step](name) if step != "answer" else answer(name, list(map(int, sys.argv[3:]))), indent=1))


if __name__ == "__main__":
    main()
