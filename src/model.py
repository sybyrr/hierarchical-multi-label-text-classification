"""The TaxoClass classifier (Sect. 3.3.1): a document encoder, a class encoder and a bilinear match.

Document:  BERT [CLS].
Class:     a 2-layer GCN (Eq. 4-5) over the class's ego network (itself, its parents, its children). Node features
           are the mean of the frozen BERT word embeddings of the class name's word pieces; the class vector is the
           mean over the ego network's nodes after the last layer.
Match:     logit_ij = c_j^T B D_i, p_ij = sigmoid(logit_ij). The paper's Eq. 6 wraps the product in exp(); the
           code leaves it out.

Settings that leave the paper: `class_encoder: table` (the final model) puts one trainable vector per class,
started at the class name features, in the place of the GCN; `logit_offset: prior` adds one constant, set
from the training targets by the runner and not trained, to every logit.
`doc_extra` adds to [CLS] a linear map, zero at the start, of the mean last hidden
state over the word pieces of the review's opening, or over all of its word pieces.
`doc_pool: class_tokens` puts in the place of [CLS] a mixture of the token states that
differs by class: logit_ij = c_j^T B sum_t a_tj h_t, a_tj = softmax over t of sqrt(dim) cos(h_t, c_j).
"""
from __future__ import annotations

import math
import random
import re
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

from src.config import Config
from src.data import Taxonomy
from src.pool import OPENING

MAX_LEN_CLASS_NAME = 16     # word pieces of a class name


def egonets(tax: Taxonomy) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per class: node ids (itself first, then parents, then children; padded with 0), a 0/1 mask, and the
    normalized adjacency D^-1/2 (A + I) D^-1/2 of that ego network. Shapes (C, M), (C, M), (C, M, M)."""
    nodes = [list(dict.fromkeys([c] + tax.get_parents(c) + tax.get_children(c))) for c in sorted(tax.id2raw)]
    size = max(map(len, nodes))
    idx = torch.zeros(len(nodes), size, dtype=torch.long)
    mask = torch.zeros(len(nodes), size)
    adj = torch.zeros(len(nodes), size, size)
    edges = set(tax.edges)
    for c, ns in enumerate(nodes):
        n = len(ns)
        idx[c, :n] = torch.tensor(ns)
        mask[c, :n] = 1.0
        a = torch.eye(n)
        for i, u in enumerate(ns):
            for j, v in enumerate(ns):
                if (u, v) in edges:
                    a[i, j] = a[j, i] = 1.0
        d = a.sum(dim=1).pow(-0.5)
        adj[c, :n, :n] = d[:, None] * a * d[None, :]
    return idx, mask, adj


def parent_share(tax: Taxonomy, links: str = "taxonomy", seed: int = 143825) -> torch.Tensor:
    """(classes, classes) I + P for `class_encoder: table_parent`: row c of P holds 1 / (number of parents) on the
    parents of class c, so (I + P) @ rows gives every class its own row plus the mean of its parents' rows.
    links "shuffled" is the control: inside every group of classes with the same top-level category (by the first
    parent upwards) and the same depth, the parent sets are handed round at random (fixed seed), so a class shares
    with classes that are not its parents while every group keeps its parent sets."""
    ids = sorted(tax.id2raw)
    parents = {c: list(tax.get_parents(c)) for c in ids}
    if links == "shuffled":
        groups: dict[tuple[int, int], list[int]] = {}
        for c in ids:
            top = c
            while tax.get_parents(top):
                top = tax.get_parents(top)[0]
            groups.setdefault((top, tax.depth_min[c]), []).append(c)
        rng = random.Random(seed)
        for members in groups.values():
            sets = [parents[c] for c in members]
            rng.shuffle(sets)
            parents.update(zip(members, sets))
    elif links != "taxonomy":
        raise ValueError(f"parent_links {links!r}: taxonomy or shuffled")
    share = torch.eye(len(ids))
    for c in ids:
        for p in parents[c]:
            share[c, p] += 1.0 / len(parents[c])
    return share


class EgonetGCN(nn.Module):
    """All ego networks in one batched pass; returns one vector per class."""

    def __init__(self, dim: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)

    def forward(self, feat: torch.Tensor, idx: torch.Tensor, mask: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = feat[idx]                                           # (C, M, dim)
        for i, lin in enumerate(self.layers):
            h = F.relu(torch.bmm(adj, lin(h)))                  # Eq. 4: ReLU after every layer
            if i + 1 < len(self.layers):
                h = self.dropout(h)
        return (h * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)


class TaxoClassifier(nn.Module):
    def __init__(self, tax: Taxonomy, cfg: Config, encoder: tuple | None = None) -> None:
        """`encoder` = (tokenizer, document encoder) in the place of the pretrained pair (unit tests)."""
        super().__init__()
        if cfg.class_encoder not in ("gcn", "table", "table_parent", "linear", "linear_random") or cfg.logit_offset not in ("none", "prior"):
            raise ValueError(f"class_encoder {cfg.class_encoder!r} or logit_offset {cfg.logit_offset!r} is not known")
        if cfg.doc_extra not in ("none", "opening", "all"):
            raise ValueError(f"doc_extra {cfg.doc_extra!r} is not known")
        if cfg.doc_pool not in ("cls", "class_tokens") or (cfg.doc_pool != "cls" and cfg.doc_extra != "none"):
            raise ValueError(f"doc_pool {cfg.doc_pool!r} is not known or does not go with doc_extra {cfg.doc_extra!r}")
        self.tokenizer, self.bert = encoder or (AutoTokenizer.from_pretrained(cfg.doc_encoder),
                                                AutoModel.from_pretrained(cfg.doc_encoder))
        dim = self.bert.config.hidden_size
        self.register_buffer("class_feat", self._class_features(tax))
        for name, t in zip(("ego_idx", "ego_mask", "ego_adj"), egonets(tax)):
            self.register_buffer(name, t)
        gcn = EgonetGCN(dim, cfg.gcn_layers, cfg.gcn_dropout)      # built for both encoders: B below then starts
        if cfg.class_encoder == "gcn":                             # from the same random numbers under one seed
            self.gcn = gcn
        elif cfg.class_encoder == "table":
            self.class_table = nn.Parameter(self.class_feat.clone())
        elif cfg.class_encoder.startswith("linear"):
            pass        # set below from B
        else:       # the rows whose shared sums are the class name features: the same class vectors as "table" at the start
            share = parent_share(tax, cfg.parent_links).double()
            rows = torch.linalg.solve(share, self.class_feat.double())
            if (share @ rows - self.class_feat.double()).abs().max() > 1e-6:
                raise ValueError(f"parent_links {cfg.parent_links!r}: the shared sums cannot be started at the class name features")
            self.register_buffer("class_share", share.float())
            self.class_table = nn.Parameter(rows.float())
        B = torch.eye(dim) + cfg.b_init_noise * torch.randn(dim, dim)
        if cfg.class_encoder.startswith("linear"):     # W = class_table alone is trained; B stays the identity
            rows = self.class_feat @ B.t()
            if cfg.class_encoder == "linear_random":
                noise = torch.randn_like(rows)
                rows = noise * rows.norm(dim=1, keepdim=True) / noise.norm(dim=1, keepdim=True)
            self.class_table = nn.Parameter(rows)
            self.register_buffer("B", torch.eye(dim), persistent=False)
        else:
            self.B = nn.Parameter(B)
        # in the state dict only when it is used, so the models saved before it existed still load
        self.register_buffer("logit_offset", torch.zeros(()), persistent=cfg.logit_offset != "none")
        self.doc_extra = cfg.doc_extra
        if cfg.doc_extra != "none":
            self.doc_plus = nn.Parameter(torch.zeros(dim, dim))    # zeros, not nn.Linear: no random number is drawn
        self.doc_pool = cfg.doc_pool
        if cfg.doc_extra != "none" or cfg.doc_pool != "cls":
            for name, t in self._piece_kinds().items():
                self.register_buffer(name, t, persistent=False)

    def _piece_kinds(self) -> dict[str, torch.Tensor]:
        """Per vocabulary id: is the word piece a special token, does it begin a word, does it begin a word that
        holds a letter a-z or a digit. BERT splits a text at spaces and at every punctuation mark before it cuts
        word pieces, so such a word is one alphanumeric token of src/pool.py (which reads [a-z0-9]+)."""
        pieces = self.tokenizer.convert_ids_to_tokens(list(range(len(self.tokenizer))))
        special = torch.zeros(len(pieces), dtype=torch.bool)
        special[self.tokenizer.all_special_ids] = True
        begins = torch.tensor([not p.startswith("##") for p in pieces])
        alnum = torch.tensor([bool(re.search("[a-z0-9]", p)) for p in pieces]) & begins & ~special
        return {"piece_special": special, "piece_begins": begins, "piece_alnum": alnum}

    def extra_mask(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, opening: int = OPENING) -> torch.Tensor:
        """(batch, length) True on the word pieces whose hidden states are averaged: under "all" every word piece of
        the review (no special token), under "opening" the word pieces of its first `opening` alphanumeric tokens
        (a word piece that continues a word belongs to that word)."""
        real = attention_mask.bool() & ~self.piece_special[input_ids]
        if self.doc_extra == "all":
            return real
        begins, alnum = self.piece_begins[input_ids], self.piece_alnum[input_ids]
        word = begins.long().cumsum(dim=1)                                      # the word a piece belongs to, from 1
        of_alnum = torch.zeros(word.shape[0], word.shape[1] + 1, dtype=torch.long, device=word.device)
        of_alnum.scatter_add_(1, word, alnum.long())                           # 1 from the piece that begins such a word
        return real & of_alnum.gather(1, word).bool() & (alnum.long().cumsum(dim=1) <= opening)

    @torch.no_grad()
    def _class_features(self, tax: Taxonomy) -> torch.Tensor:
        """Mean BERT word embedding (the static lookup table, frozen) of each class name's word pieces."""
        table = self.bert.embeddings.word_embeddings.weight
        feats = []
        for c in sorted(tax.id2raw):
            ids = self.tokenizer.encode(tax.class_name(c), add_special_tokens=False, truncation=True,
                                        max_length=MAX_LEN_CLASS_NAME)
            feats.append(table[ids].mean(dim=0))
        return torch.stack(feats).clone()

    def class_reps(self) -> torch.Tensor:
        if hasattr(self, "class_share"):
            return self.class_share @ self.class_table
        if hasattr(self, "class_table"):
            return self.class_table
        return self.gcn(self.class_feat, self.ego_idx, self.ego_mask, self.ego_adj)

    def match(self, docs: torch.Tensor, reps: torch.Tensor) -> torch.Tensor:
        """Logits (documents, classes): the bilinear match plus the constant offset. Training (forward) and
        prediction (src/train.py logits) both come through here, so the offset is applied exactly once in each.
        Under `doc_pool: class_tokens` docs are the token states (documents, length, dim), zero where not read."""
        if docs.dim() == 3:
            with torch.autocast(docs.device.type, enabled=False):
                h, c = docs.float(), reps.float()
                score = math.sqrt(h.shape[2]) * F.normalize(h, dim=2) @ F.normalize(c, dim=1).t()
                weight = score.masked_fill(~h.any(dim=2, keepdim=True), -math.inf).softmax(dim=1)
                return (weight * (h @ self.B.float() @ c.t())).sum(dim=1) + self.logit_offset
        return docs @ self.B @ reps.t() + self.logit_offset

    def encode_docs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.doc_pool == "class_tokens":
            read = attention_mask.bool() & ~self.piece_special[input_ids]
            read[:, 0] = True                       # [CLS]
            return hidden * read.unsqueeze(-1).to(hidden.dtype)
        docs = hidden[:, 0]
        if self.doc_extra != "none":
            pick = self.extra_mask(input_ids, attention_mask).unsqueeze(-1).to(hidden.dtype)
            docs = docs + ((hidden * pick).sum(dim=1) / pick.sum(dim=1).clamp(min=1)) @ self.doc_plus.t()
        return docs

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                class_reps: torch.Tensor | None = None) -> torch.Tensor:
        """Logits (batch, classes). Pass `class_reps` to reuse them over many batches (prediction)."""
        docs = self.encode_docs(input_ids, attention_mask)
        reps = self.class_reps() if class_reps is None else class_reps
        return self.match(docs, reps)


class CosineClassifier(nn.Module):
    """`match: cosine`: the document is the mean last hidden state over the attention
    mask (how E5 is used, src/embed.py), a class is one trainable vector, logit_ij = alpha * cos(D_i, c_j) + beta.
    The class vectors, alpha and beta are set by the runner before training (`class_init`, src/train.py fit_scale).
    It has the members the training loop uses of TaxoClassifier: tokenizer, bert, class_table, class_reps,
    encode_docs, match."""

    def __init__(self, tax: Taxonomy, cfg: Config, encoder: tuple | None = None) -> None:
        super().__init__()
        # fp32 stated: transformers 5 loads a model in the dtype its checkpoint is saved in (src/nli.py)
        self.tokenizer, self.bert = encoder or (AutoTokenizer.from_pretrained(cfg.doc_encoder),
                                                AutoModel.from_pretrained(cfg.doc_encoder, dtype=torch.float32))
        self.class_table = nn.Parameter(torch.zeros(len(tax.id2raw), self.bert.config.hidden_size))
        self.alpha = nn.Parameter(torch.ones(()))
        self.beta = nn.Parameter(torch.zeros(()))

    def class_reps(self) -> torch.Tensor:
        return self.class_table

    def match(self, docs: torch.Tensor, reps: torch.Tensor) -> torch.Tensor:
        """Logits (documents, classes); the cosine is taken in fp32 whatever the encoder ran in (alpha is tens in
        size: a half-precision cosine would move the logits in steps of about 0.03)."""
        with torch.autocast(docs.device.type, enabled=False):
            return self.alpha * (F.normalize(docs.float(), dim=1) @ F.normalize(reps.float(), dim=1).t()) + self.beta

    def encode_docs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        keep = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * keep).sum(dim=1) / keep.sum(dim=1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                class_reps: torch.Tensor | None = None) -> torch.Tensor:
        docs = self.encode_docs(input_ids, attention_mask)
        return self.match(docs, self.class_reps() if class_reps is None else class_reps)


class CachedDocs(nn.Module):
    """In the place of an encoder that is not trained (`freeze_encoder`): the document vectors were made once, a
    document is the one "token" that is its row number, and the hidden state of that token is its vector."""

    def __init__(self, vecs: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("vecs", vecs, persistent=False)        # not in model.pt: remade from the encoder
        self.config = SimpleNamespace(hidden_size=vecs.shape[1])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=self.vecs[input_ids])
