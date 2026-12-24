"""Embedding similarity as a teacher signal, and the E5 encoder.

A review and a class are compared by the cosine of their vectors from one text encoder, and the path of a review
is the root-to-end path whose classes have the highest mean cosine with it. No NLI model and no training.
Class vectors made from the corpus: src/enrich.py.

The encoder is E5 (intfloat/e5-large-v2, used as released). Its training data holds no Amazon data set by the
paper's list (CCPairs, MS-MARCO, NQ, NLI). Its model card
asks for the "query: " prefix on every text when the vectors are used for anything but passage retrieval, average
pooling over the attention mask, and at most 512 tokens.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from src.data import Taxonomy, load_keywords

E5_NAME = "intfloat/e5-large-v2"
PREFIX = "query: "
MAX_TOKENS = 512


class Encoder:
    """Callable texts -> unit vectors (n, hidden size) on the CPU, in the order given (fp32)."""

    def __init__(self, name: str = E5_NAME, device: str = "cuda", batch_size: int = 64) -> None:
        self.device, self.batch_size = torch.device(device), batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        # fp32 stated: transformers 5 loads a model in the dtype its checkpoint is saved in (src/nli.py)
        self.model = AutoModel.from_pretrained(name, dtype=torch.float32).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, texts: list[str]) -> torch.Tensor:
        out = torch.empty(len(texts), self.model.config.hidden_size)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))      # similar lengths share a batch
        for k in range(0, len(order), self.batch_size):
            idx = order[k:k + self.batch_size]
            enc = self.tokenizer([PREFIX + texts[i] for i in idx], truncation=True, max_length=MAX_TOKENS,
                                 padding=True, return_tensors="pt").to(self.device)
            hidden = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"][..., None]
            out[idx] = F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1).float().cpu()
        return out


def class_texts(tax: Taxonomy) -> list[str]:
    """By class id: "<name>: <keyword>, <keyword>, ..." with the underscores of a keyword as spaces. The four
    classes whose keyword line cannot be split (src/data.py load_keywords) are their name alone."""
    _, parsed = load_keywords(tax)
    return [tax.class_name(c) + (": " + ", ".join(k.replace("_", " ") for k in parsed[c]) if len(parsed[c]) > 1 else "")
            for c in sorted(tax.id2raw)]


def centred(vecs: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    """`vecs` with `mean` taken from every row, each row a unit vector again (`center`: the review vectors share
    one large direction, the mean of the train review vectors has length 0.88)."""
    return F.normalize(vecs - mean, dim=1)


def best_paths(doc_vecs: torch.Tensor, class_vecs: torch.Tensor, paths: list[tuple[int, ...]]) -> list[list[int]]:
    """For every row of `doc_vecs` the path of `paths` whose classes (rows of `class_vecs`, by class id) have the
    highest mean cosine with it; ties go to the earlier path (src.retrieval.terminal_paths: the lower class ids)."""
    return paths_by_cosine(doc_vecs @ class_vecs.T, paths)


def paths_by_cosine(cos: torch.Tensor, paths: list[tuple[int, ...]]) -> list[list[int]]:
    """best_paths from the cosines themselves (documents x classes)."""
    mean = torch.zeros(len(paths), cos.shape[1])
    for j, path in enumerate(paths):
        mean[j, list(path)] = 1.0 / len(path)
    best = (cos @ mean.T).argmax(dim=1)
    return [list(paths[j]) for j in best.tolist()]
