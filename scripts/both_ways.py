"""Both corpora labelled by a model that learned the other one, on top of scripts/simple_pipeline.py.

    python scripts/both_ways.py back  <name>                        # CPU
    python scripts/run.py configs/stage3_<name>_back_e5_s1.json     # GPU: an E5 learns the test reviews (first labels) + the written reviews
    python scripts/both_ways.py train <name>                        # GPU, 2 minutes: it labels the train reviews
    python scripts/run.py configs/stage3_<name>_forth_e5_s1.json    # GPU: an E5 learns the train reviews (these labels) + the written reviews
    python scripts/both_ways.py forth <name>                        # CPU: it labels the test reviews

train  writes what the E5 of `forth` learns. With --test-labels <run> also a control: the final model stage3_<name>_s1 ~ s3 =
       these train labels + the test labels of <run>.
forth  writes the final model stage3_<name>_forth_s1 ~ s3 = the same train labels + the test labels of the E5 of `forth`.

A further round is a new <name> whose `back` gets --test-labels stage3_<name before>_forth_e5_s1.
--seed 2 trains the two E5 models with another seed (the names end in _s2), --final-seeds 2 writes the final model for that seed only.

Labels are made as in simple_pipeline.relabel: p after the neighbour rule among the reviews that are labelled, path = the
terminal path with the highest mean p, soft = 1/2 the path + 1/2 p. Written to outputs/new/labels_<name>_{back,forth_e5,final,forth}/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import simple_pipeline as sp  # noqa: E402
from all_neighbours import train_probabilities  # noqa: E402
from src.data import load_corpus  # noqa: E402
from src.submission import select_labels, write_submission  # noqa: E402


def folder(name: str) -> Path:
    out = sp.NEW / f"labels_{name}"
    out.mkdir()
    return out


def labels(split: str, p: torch.Tensor) -> tuple[list[dict], torch.Tensor]:
    """The documents of the corpus with their path, and their soft values."""
    best = (p @ sp.mean).argmax(dim=1)
    tag = "test:" if split == "test" else ""
    docs = [{"id": f"{tag}{d['id']}", "text": d["text"], "core": list(sp.paths[j])} for d, j in zip(load_corpus(split), best.tolist())]
    return docs, 0.5 * sp.member[best] + 0.5 * p


def back(args: argparse.Namespace) -> None:
    n, (more, own) = len(load_corpus("train")), sp.written_docs()
    if args.test_labels:
        docs, soft = labels("test", sp.predicted(args.test_labels))
    else:
        rows, values = sp.first_labels()
        docs, soft = rows[n:], values[n:]
    out = folder(f"{args.name}_back")
    print(json.dumps(sp.student(f"stage3_{args.name}_back_e5", out, "e5", 0, docs + more, torch.cat([soft, own]), seeds=[args.seed], **sp.E5), indent=1))


def predicted_train(run: str) -> torch.Tensor:
    """The class probabilities of the train reviews by a run that learned none of them, after the neighbour rule."""
    learned = json.loads((sp.NEW / run / "run.json").read_text(encoding="utf-8"))["overrides"]["core"]
    if any(r["core"] for r in sp.read_jsonl(sp.ROOT / learned)):
        raise SystemExit(f"{run} learned train reviews")
    return sp.with_neighbours(train_probabilities(run), sp.vectors("train"))


def train(args: argparse.Namespace) -> None:
    n, (docs, soft), (more, own) = len(load_corpus("train")), labels("train", predicted_train(f"stage3_{args.name}_back_e5_s{args.seed}")), sp.written_docs()
    sp.student(f"stage3_{args.name}_forth_e5", folder(f"{args.name}_forth_e5"), "e5", n, docs + more, torch.cat([soft, own]), seeds=[args.seed], **sp.E5)
    if args.test_labels:
        tested, test_soft = labels("test", sp.predicted(args.test_labels))
        sp.student(f"stage3_{args.name}", folder(f"{args.name}_final"), "final", n, docs + tested, torch.cat([soft, test_soft]), seeds=args.final_seeds)


def forth(args: argparse.Namespace) -> None:
    n, made = len(load_corpus("train")), sp.NEW / f"labels_{args.name}_forth_e5"
    blob, cores = torch.load(made / "e5_soft_targets.pt"), {r["id"]: r["core"] for r in sp.read_jsonl(made / "core.jsonl")}
    docs = [{**d, "core": cores[d["id"]]} for d in load_corpus("train")]
    if blob["ids"][:n] != [d["id"] for d in docs]:
        raise SystemExit("the train labels are not in the order of the corpus")
    p = sp.predicted(f"stage3_{args.name}_forth_e5_s{args.seed}")
    tested, test_soft = labels("test", p)
    out = folder(f"{args.name}_forth")
    write_submission(out / "relabel_test.csv", [d["id"] for d in load_corpus("test")], select_labels(p))
    sp.student(f"stage3_{args.name}_forth", out, "final", n, docs + tested, torch.cat([blob["target"][:n], test_soft]), seeds=args.final_seeds)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["back", "train", "forth"])
    ap.add_argument("name")
    ap.add_argument("--test-labels", help="the run whose test probabilities label the test reviews. train: for the control. back: for the E5, in the "
                                          "place of the first labels (a further round: <run> = the E5 of the round before, stage3_<name>_forth_e5_s1)")
    ap.add_argument("--seed", type=int, default=1, help="of the two E5 models")
    ap.add_argument("--final-seeds", type=int, nargs="+", default=sp.SEEDS)
    args = ap.parse_args()
    {"back": back, "train": train, "forth": forth}[args.step](args)


if __name__ == "__main__":
    main()
