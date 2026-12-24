"""The control of both-way labelling: the two E5 models of the first round
label the reviews they LEARNED, in the place of the reviews of the other corpus.

    python scripts/self_labels.py <name>        # GPU, 2 minutes: the train probabilities of the E5 that learned train

Writes the final model stage3_<name>_s1 ~ s3 = the train labels by stage3_simple_e5_s1 (it learned the first labels of the
train reviews) + the test labels by stage3_bothways_back_e5_s1 (it learned the first labels of the test reviews).
It needs the runs of `simple_pipeline.py first simple` and `both_ways.py back bothways`. Its pair is stage3_bothways_s1 ~ s3: the same two models, each labelling the corpus it did not learn. Labels are made as
in both_ways.py (the neighbour rule among the reviews that are labelled, 1/2 the path + 1/2 the probabilities).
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

LEARNED_TRAIN, LEARNED_TEST = "stage3_simple_e5_s1", "stage3_bothways_back_e5_s1"


def main() -> None:
    name, n = sys.argv[1], len(load_corpus("train"))
    docs, soft = bw.labels("train", sp.with_neighbours(train_probabilities(LEARNED_TRAIN), sp.vectors("train")))
    tested, test_soft = bw.labels("test", sp.predicted(LEARNED_TEST))
    print(json.dumps(sp.student(f"stage3_{name}", bw.folder(name), "final", n, docs + tested, torch.cat([soft, test_soft]), seeds=sp.SEEDS), indent=1))


if __name__ == "__main__":
    main()
