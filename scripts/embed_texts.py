"""The E5 vectors that the first labels and the neighbour rule read: the reviews, the class texts, the LLM-written reviews.

    python scripts/embed_texts.py [--device cpu] [--batch-size 64]        # GPU, about 7 minutes

Every text goes through the released encoder as src/embed.py describes. Writes (git-ignored)
  outputs/new/_shared/embed_e5-large-v2_{train,test}.pt    in the order of the corpus
  outputs/new/_shared/class_text_e5-large-v2.pt            by class id, "<name>: <keyword>, <keyword>, ..."
  outputs/llm/path_reviews_vecs.pt                         every review of outputs/llm/path_reviews.jsonl
A file that is there already is kept.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import Taxonomy, load_corpus  # noqa: E402
from src.embed import E5_NAME, MAX_TOKENS, PREFIX, Encoder, class_texts  # noqa: E402

SHARED, LLM = ROOT / "outputs" / "new" / "_shared", ROOT / "outputs" / "llm"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    encoder = Encoder(E5_NAME, args.device, args.batch_size)

    def corpus(split: str) -> dict:
        docs = load_corpus(split)
        return {"model": E5_NAME, "prefix": PREFIX, "max_tokens": MAX_TOKENS, "ids": [d["id"] for d in docs],
                "vecs": encoder([d["text"] for d in docs])}

    def written() -> dict:
        with (LLM / "path_reviews.jsonl").open(encoding="utf-8") as f:
            texts = list(dict.fromkeys(t for line in f for t in json.loads(line)["reviews"]))
        return {"texts": texts, "vecs": encoder(texts)}

    for file, make in ((SHARED / "embed_e5-large-v2_train.pt", lambda: corpus("train")),
                       (SHARED / "embed_e5-large-v2_test.pt", lambda: corpus("test")),
                       (SHARED / "class_text_e5-large-v2.pt", lambda: encoder(class_texts(Taxonomy.load()))),
                       (LLM / "path_reviews_vecs.pt", written)):
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(make(), file)
        print(file.relative_to(ROOT).as_posix(), flush=True)


if __name__ == "__main__":
    main()
