"""Zero-shot document-class similarity (TaxoClass Sect. 3.1).

sim(D, c) = the NLI model's P(entailment) with the review as premise and "this product is about <class name>."
as hypothesis. The model is used as released (fine-tuned on MNLI by its authors, no Amazon data); it is not trained here.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import Taxonomy

MODEL_NAME = "roberta-large-mnli"
TEMPLATE = "this product is about {name}."      # paper Sect. 4.4, Amazon-531
MAX_LENGTH = 500                                 # paper Sect. 4.1
DTYPE = "float32"                                # the dtype the model is loaded in; the settings records state it
# `hypothesis: parent` (the final model): a class below the roots is asked about together with its parent, so a class with several parents has one sentence and one score per parent
PARENT_TEMPLATE = "this product is about {parent}, specifically {name}."


class ParentContexts:
    """The taxonomy with one node per (parent, class): what the searches of src/search.py need (get_roots,
    get_children) when the hypothesis names the parent. A root, and a class under its first parent, keep the class
    id; every further (parent, class) gets a new id above the class ids, in the order of (class id, parent)."""

    def __init__(self, tax: Taxonomy) -> None:
        self.tax = tax
        self.node: dict[tuple[int, int], int] = {}            # (parent class, class) -> node id
        free = max(tax.id2raw) + 1
        for c in sorted(tax.id2raw):
            for k, p in enumerate(tax.get_parents(c)):
                self.node[(p, c)] = c if k == 0 else free
                free += k > 0
        self.pair = {n: pc for pc, n in self.node.items()}    # node id -> (parent class, class); no roots
        self.hypotheses = {r: TEMPLATE.format(name=tax.class_name(r)) for r in tax.get_roots()} | {
            n: PARENT_TEMPLATE.format(parent=tax.class_name(p), name=tax.class_name(c)) for n, (p, c) in self.pair.items()}

    def get_roots(self) -> list[int]:
        return self.tax.get_roots()

    def get_children(self, node: int) -> list[int]:
        c = self.class_of(node)
        return [self.node[(c, k)] for k in self.tax.get_children(c)]

    def class_of(self, node: int) -> int:
        return self.pair[node][1] if node in self.pair else node

    def nodes_of(self, cid: int) -> list[int]:
        return [self.node[(p, cid)] for p in self.tax.get_parents(cid)] or [cid]


class NLIScorer:
    """Callable (text, class ids) -> {class id: P(entailment)}.

    With fp16 the forward pass runs under autocast; the softmax and the returned probabilities are fp32.
    """

    def __init__(self, tax: Taxonomy, device: str = "cuda", fp16: bool = False, batch_size: int = 64,
                 model_name: str = MODEL_NAME, hypotheses: Mapping[int, str] | None = None) -> None:
        self.device, self.fp16, self.batch_size = torch.device(device), fp16, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # fp32 whatever the checkpoint stores: transformers 5 loads a model in its saved dtype, and the DeBERTa-v3
        # multi-NLI model is saved in fp16. In half precision the same pair's score moved by up to 0.007 with the
        # padding of its batch
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, dtype=getattr(torch, DTYPE)).to(self.device).eval()
        assert next(self.model.parameters()).dtype == getattr(torch, DTYPE)
        # the entailment column differs between models (roberta-large-mnli 2 "ENTAILMENT", bart-large-mnli 2
        # "entailment", the DeBERTa-v3 multi-NLI model 0), so it is read from the model's own config
        self.entail = next(i for name, i in self.model.config.label2id.items() if name.lower() == "entailment")
        # by class id; `hypotheses` replaces them (ParentContexts: by node id)
        self.hypotheses = dict(hypotheses) if hypotheses else {c: TEMPLATE.format(name=tax.class_name(c)) for c in tax.id2raw}
        self.pairs = 0                           # (document, class) pairs scored so far

    @torch.no_grad()
    def __call__(self, text: str, class_ids: list[int]) -> dict[int, float]:
        out: dict[int, float] = {}
        for i in range(0, len(class_ids), self.batch_size):
            ids = class_ids[i:i + self.batch_size]
            enc = self.tokenizer([text] * len(ids), [self.hypotheses[c] for c in ids], truncation=True,
                                 padding=True, max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
                logits = self.model(**enc).logits
            out.update(zip(ids, torch.softmax(logits.float(), dim=-1)[:, self.entail].tolist()))
        self.pairs += len(class_ids)
        return out

    @torch.no_grad()
    def score_pairs(self, pairs: list[tuple[str, int]]) -> list[float]:
        """P(entailment) of (text, class id) pairs from many documents, in the order given. Batches are filled with
        pairs of similar text length, so few tokens are padding."""
        out = [0.0] * len(pairs)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
        for k in range(0, len(order), self.batch_size):
            idx = order[k:k + self.batch_size]
            enc = self.tokenizer([pairs[i][0] for i in idx], [self.hypotheses[pairs[i][1]] for i in idx],
                                 truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
                logits = self.model(**enc).logits
            for i, v in zip(idx, torch.softmax(logits.float(), dim=-1)[:, self.entail].tolist()):
                out[i] = v
        self.pairs += len(pairs)
        return out


def premise_room(tokenizer, tax: Taxonomy, hypotheses: Mapping[int, str] | None = None) -> int:
    """The number of premise tokens that fit next to the longest hypothesis: every class sees at least this much
    of a review (484 for roberta-large-mnli and the Amazon-531 class names). `hypotheses`: other sentences than
    the class name ones (a scorer's own)."""
    sentences = list(hypotheses.values()) if hypotheses else [TEMPLATE.format(name=tax.class_name(c)) for c in tax.id2raw]
    longest = max(map(len, tokenizer(sentences, add_special_tokens=False)["input_ids"]))
    return MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=True) - longest


def seen_text(tokenizer, text: str, room: int) -> str:
    """`text` cut to its first `room` tokens, without a word cut in half at the end."""
    spans = tokenizer(text, add_special_tokens=False, truncation=True, max_length=room + 1,
                      return_offsets_mapping=True, verbose=False)["offset_mapping"]
    if len(spans) <= room:
        return text
    end = spans[room - 1][1]
    if end < len(text) and text[end].isalnum():
        while end > 0 and text[end - 1].isalnum():
            end -= 1
    return text[:end]


def cached(scorer: NLIScorer, text: str, known: Mapping[int, float] | None = None
           ) -> tuple[Callable[[list[int]], dict[int, float]], dict[int, float]]:
    """A `sims` callable for src.search that scores each class at most once for this text, and its store.

    `known` seeds the store with saved scores: only the rest go to the model.
    """
    store: dict[int, float] = dict(known or {})

    def sims(class_ids: list[int]) -> dict[int, float]:
        missing = [c for c in dict.fromkeys(class_ids) if c not in store]
        if missing:
            store.update(scorer(text, missing))
        return store

    return sims, store
