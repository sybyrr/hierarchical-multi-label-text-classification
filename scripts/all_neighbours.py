"""The answer's neighbour rule with the neighbours looked for among all 49,145 provided reviews, not only the test reviews (no training).

    python scripts/all_neighbours.py <family>        # GPU, about 3 minutes for three bert-base models

Predicts the train reviews with outputs/new/<family>_s1 ~ s3 (saved as probs_train.pt) and writes <family>_s<seed>/all_neighbours.csv.
The final models learned the labels of both corpora, so the probabilities of the train neighbours are those of taught reviews, like
those of the test neighbours.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import simple_pipeline as sp  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data import load_corpus  # noqa: E402
from src.model import TaxoClassifier  # noqa: E402
from src.submission import read_submission, select_labels, write_submission  # noqa: E402
from src.train import predict, tokenize  # noqa: E402


def train_probabilities(run: str) -> torch.Tensor:
    """Of the train reviews by a finished run; stops unless the model gives the saved test probabilities again."""
    sp.predicted(run)                       # finished, with the present config
    cfg, test = load_config(sp.ROOT / "configs" / f"{run}.json"), load_corpus("test")
    torch.cuda.set_per_process_memory_fraction(14.0 * 2**30 / torch.cuda.get_device_properties(0).total_memory)       # the cap of scripts/run.py
    model = TaxoClassifier(sp.tax, cfg).to("cuda")
    model.load_state_dict(torch.load(sp.NEW / run / "model.pt", map_location="cuda"))
    again = predict(model, cfg, tokenize(model, [cfg.doc_prefix + d["text"] for d in test], cfg.max_len_doc))      # all of them: the same batches
    gap = (again - torch.load(sp.NEW / run / "probs_test.pt", map_location="cpu").float()).abs().max().item()
    if not gap <= 1e-4:                     # a gap that is not a number stops too
        raise SystemExit(f"{run}: not the model that wrote the saved test probabilities, off by {gap}")
    p = predict(model, cfg, tokenize(model, [cfg.doc_prefix + d["text"] for d in load_corpus("train")], cfg.max_len_doc)).float().cpu()
    if p.shape != (len(load_corpus("train")), len(sp.tax.id2raw)) or not torch.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise SystemExit(f"{run}: not one probability for every train review and class")
    torch.save(p, sp.NEW / run / "probs_train.pt")
    print(f"{run}: {len(p)} train reviews, test probabilities again within {gap:.1e}")
    return p


def main() -> None:
    family, ids, vecs = sys.argv[1], [d["id"] for d in load_corpus("test")], torch.cat([sp.vectors("train"), sp.vectors("test")])
    for s in sp.SEEDS:
        run = f"{family}_s{s}"
        both = torch.cat([train_probabilities(run), torch.load(sp.NEW / run / "probs_test.pt").float()])
        rows = select_labels(sp.with_neighbours(both, vecs)[-len(ids):])
        now = read_submission(sp.NEW / run / "one_rule.csv")
        write_submission(sp.NEW / run / "all_neighbours.csv", ids, rows)
        print("   rows unlike one_rule.csv:", sum(set(now[i]) != set(r) for i, r in zip(ids, rows)))


if __name__ == "__main__":
    main()
