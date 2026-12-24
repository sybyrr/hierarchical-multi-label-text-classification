"""Run settings for the classifier stages (Stage A = training on labels, Stage B = self-training) and for
teacher runs (a path for every document without training).

The defaults are the TaxoClass baseline of this project, not the final model. A run changes them through configs/<RUN_NAME>.json,
which holds only the keys that differ; an unknown key is an error, so a typo cannot silently run the baseline.
Values the paper does not give (and the baseline fixes anyway) are marked "not in the paper".
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    seed: int = 1
    # train supervision: a jsonl of {"id", "core": [class ids]}. Documents with an empty core are skipped.
    core: str = "outputs/new/stage2t_train_core/core.jsonl"
    # Eq. 7 counts the loader must reproduce before training starts, e.g. {"positive": 324459, "excluded": 620356}
    expect_targets: dict = field(default_factory=dict)
    # Eq. 7 variants (src/core.py eq7_targets); the defaults are the paper's rule
    ancestors: str = "negative"       # ancestors of a core class beyond its parents: negative / ignore / positive
    exclude_children: str = "core"    # whose children are left out of the loss: core / frontier / none, or the
                                      # control "relocated" (as many as "core", elsewhere; src/train.py targets)
    core_parents: str = "positive"    # parents of a core class that are not core themselves: positive / ignore /
                                      # negative (like any other class)
    repeat_rare_leaf: int = 0         # a leaf (last class of a core) that ends fewer cores than this has its
                                      # documents listed ceil(this / count) times per epoch; 0 = off. Not in the paper
    loss: str = "bce"                 # "bce" = Eq. 8, every class its own yes / no. "path_ce" = the taught path against
                                      # all terminal paths: softmax over the paths of the SUM of their class logits
                                      # (the likelihood of independent yes / no outputs given that the answer is one
                                      # whole path), cross-entropy to the taught path, no loss mask; the class
                                      # probabilities of a prediction are then the sums of the path probabilities
                                      # through each class. Not in the paper
                                      # "path_soft_ce" = the same path softmax against a distribution over the
                                      # terminal paths (`path_targets`) in the place of the one taught path.
                                      # "path_bce" = Eq. 8 on the class probabilities of the path softmax (a class
                                      # gets the probabilities of the paths through it), with the 0 / 1 or soft class
                                      # targets and the loss mask of "bce": the classes are scored as under "bce",
                                      # but their probabilities obey the hierarchy. Both not in the paper
    path_targets: str = ""            # loss path_soft_ce: a .pt of {"ids", "target"},
                                      # a distribution over the terminal paths for every train document
    soft_targets: str = ""            # a .pt of {"ids", "target"} (scripts/simple_pipeline.py student): the BCE target
                                      # of every train document instead of its 0 / 1 labels. The loss mask and
                                      # expect_targets still come from `core`. Not in the paper
    soft_targets_free: bool = False   # True: soft_targets need not lie on the side of 0.5 that `core` gives (labels
                                      # that are a model's probabilities alone, scripts/label_forms.py). Not in the paper
    extra_docs: str = ""              # a jsonl of {"id", "text", "core"}: documents trained on after the train corpus,
                                      # each with its own path (test reviews, LLM-written reviews).
                                      # `soft_targets` and `expect_targets` must then cover them too. Not in the paper
    leaf_docs: str = ""               # a .pt of {"ids", "teach"}: a train document
                                      # whose `teach` is False has every leaf class left out of the loss (its root
                                      # and middle classes are taught as before). The mask of expect_targets is
                                      # the mask with those leaves out. Not in the paper

    doc_encoder: str = "bert-base-uncased"
    max_len_doc: int = 500            # paper Sect. 4.1
    mask_inputs: float = 0.0          # Stage A: this share of the word pieces of every training document is replaced by
                                      # [MASK], drawn anew each time the document is seen; [CLS] and [SEP] stay, and
                                      # prediction reads the whole text. 0 = off. Not in the paper
    doc_extra: str = "none"           # what is added to [CLS] as the document vector: "none" (the paper), or a
                                      # trainable linear map, zero at the start, of the mean last hidden state of
                                      # "opening" = the word pieces of the review's first 8 alphanumeric tokens
                                      # (src/pool.py OPENING), or of "all" = every word piece of the review (the
                                      # control with the same parameters). The map is trained at lr_bert. Not in
                                      # the paper
    doc_pool: str = "cls"             # "cls" = one document vector for all classes, BERT [CLS] (the paper), or
                                      # "class_tokens": every class reads its own mixture of the last hidden states of
                                      # [CLS] and the word pieces, weighted by the softmax of sqrt(dim) * cosine with the
                                      # class vector. No parameter is added. Not in the paper
    class_encoder: str = "gcn"        # "gcn" (the paper) or "table": one trainable vector per class that starts at
                                      # the class name features, no GCN. Not in the paper
                                      # "table_parent": the vector of a class is its own row plus the mean of its
                                      # parents' rows (`parent_links`); the rows start where the class vectors equal
                                      # those of "table", so only the way the gradient is shared differs
                                      # "linear": one trainable weight matrix W in the place of the class table and
                                      # B (logits = docs @ W^T), started at the table model's C B^T so the logits
                                      # before training are those of "table"; "linear_random": W started at random
                                      # rows of the same norms
    parent_links: str = "taxonomy"    # class_encoder table_parent: "taxonomy" = the real parents, or the control
                                      # "shuffled" = the parent sets handed round among the classes of one top-level
                                      # category and one depth
    gcn_layers: int = 2
    gcn_dropout: float = 0.1          # not in the paper
    b_init_noise: float = 0.01        # B = identity + noise * N(0, 1); not in the paper
    match: str = "bilinear"           # "bilinear" = the paper's c^T B D on BERT [CLS] (src/model.py TaxoClassifier), or
                                      # "cosine" = the document is the mean last hidden state over its tokens, a class
                                      # is one trainable vector, logit = alpha * cosine + beta (CosineClassifier; no
                                      # GCN, no B). alpha and beta start at the fit of the training targets on the
                                      # cosines before training. Not in the paper
    class_init: str = ""              # match cosine: a .pt of (classes, hidden size) vectors the classes start from
    doc_prefix: str = ""              # put before every review (E5 asks for "query: ")
    freeze_encoder: bool = False      # match cosine: the encoder is not trained; the document vectors are made once
    logit_offset: str = "none"        # "none" or "prior": log(positives / negatives) of the training targets inside
                                      # the loss mask, one constant added to every class logit in training and in
                                      # prediction. It is not trained. Not in the paper

    batch_size: int = 64              # paper Sect. 4.4
    micro_batch: int = 16             # documents per forward pass. The gradients of a batch are summed before the
                                      # update (batch 64 of 500 tokens in one pass peaks at 13 GiB on a 16 GiB card).
                                      # The loss is the same sum, but each pass draws its own dropout, the GCN's
                                      # included, so the update is not the one a single pass of 64 would give
    epochs: int = 5                   # not in the paper
    lr_bert: float = 5e-5             # paper Sect. 4.4
    lr_head: float = 4e-3             # paper Sect. 4.4 (GCN, B)
    lr_scale: float = 1e-2            # match cosine: the learning rate of alpha and beta (they are tens in size; the
                                      # class vectors, unit vectors at the start, take lr_head)
    lr_schedule: str = "constant"     # "constant" (the baseline) or "warmup_linear": every learning rate rises in a
                                      # straight line over the first `warmup` share of the batches and falls in a
                                      # straight line after it, to 1 / (batches left + 1) of itself at the last one
    warmup: float = 0.1
    weight_decay: float = 0.01        # not in the paper
    grad_clip: float = 1.0            # not in the paper
    amp: bool = True                  # fp16 forward in training; not in the paper
    checkpoint_at_update: int = 0     # Stage A: also keep model_at_<n>.pt after this many updates; 0 = off

    # the answer rule (src/submission.py select_labels)
    pred_top_k: int = 3
    pred_min_labels: int = 2
    pred_threshold: float = 0.5

    # self-training (Stage B). init = the Stage A run whose checkpoint it starts from; "" = no self-training
    st_init: str = ""
    st_epochs: int = 1                # not in the paper (it gives a batch loop)
    st_lr_bert: float = 1e-6          # paper Sect. 4.4
    st_lr_head: float = 5e-4          # paper Sect. 4.4
    st_update_q_every: int = 25       # paper Algorithm 1
    st_max_updates: int = 0           # updates per self-training epoch; 0 = the whole corpus once. The paper gives
                                      # no length


@dataclass(frozen=True)
class TeacherConfig:
    """Settings of a teacher run (scripts/teacher.py): a path for every document from NLI scores and rules, no
    training. The defaults are the exact path product over all 6 roots; every
    other value is a deviation from the paper's search and from that baseline."""
    split: str = "test"               # "test" -> answer sheet, "train" -> path core for the classifier
    rule: str = "product"             # "product" = NLI scores and the path product (the settings below);
                                      # "retrieval" = no NLI: the path whose names and keywords are closest to
                                      # the review (src/retrieval.py), the settings below are not used
                                      # "embedding" = no NLI: the path whose classes have the highest mean cosine
                                      # with the review (src/embed.py; embed_model, class_vectors, core)
    more: list = field(default_factory=list)   # earlier score files of the same split whose new scores count as saved
    model: str = "roberta-large-mnli" # the NLI model of every score (src.nli.MODEL_NAME). Another model starts from
                                      # no saved scores (those are roberta-large-mnli's) and scores every level itself
    path_score: str = "product"       # "product" = the product of the three sims of a 3-class path; a document whose
                                      # eq1 path has 2 or 4 classes keeps that path
                                      # "mean" = the geometric mean of the sims, over paths of every length
    hypothesis: str = "name"          # "name" = "this product is about {class name}." (one score per class);
                                      # "parent" = below the roots the sentence names the parent as well, one score
                                      # per (parent, class) (src/nli.py ParentContexts); no saved scores, as `model`
    roots: int = 6                    # 2 = the 2 best roots by sim, 6 = all
    keyword_bonus: float = 0.0        # > 0: the sim of a class whose own keyword phrase is in the review is
                                      # multiplied by it (src/keywords.py class_phrases)
    keyword_root: bool = False        # True: where the keywords under another root are clear (src/keywords.py
                                      # root_vote), the best path under that root replaces the path if its
                                      # sim(second class) * sim(leaf) is higher
    root_order: str = ""              # a file of root scores from another NLI model (its maker is not in this repo):
                                      # each document keeps its own six root sims but hands them out in that
                                      # model's order of the roots; everything below the roots is unchanged
    root_file: str = ""               # a file of (id, root) (its maker is not in this repo): where its root differs
                                      # from the path's, the best path under that root (sim(second class) *
                                      # sim(leaf)) replaces the path
    embed_model: str = "intfloat/e5-large-v2"   # rule "embedding": the encoder of reviews and classes
    class_vectors: str = "text"       # rule "embedding": "text" = a class is the vector of its name and keywords;
                                      # "corpus" = that vector together with the train reviews that `core` puts on
                                      # the class and that mention one of its terms (src/enrich.py)
                                      # "reviews" = that vector together with every train review that `core` puts
                                      # on the class (no terms)
    core: str = ""                    # class_vectors "corpus" / "reviews": the train paths, a core.jsonl of a
                                      # teacher run
    center: bool = False              # rule "embedding": True = the mean vector of the train reviews (those whose
                                      # text is no test review's) is taken from every review vector and class text
                                      # vector, each made a unit vector again, before anything else
    last: str = ""                    # the last class of the path is chosen again among its terminal siblings
                                      # (src.search.last_by) by the other signal: "nli" with rule "embedding" =
                                      # by the parent sentence of `model` (hypothesis "parent"; `more` = saved
                                      # scores); "embedding" with rule "product" = by the cosine with the class text


def load_config(path: Path, kind: type = Config):
    overrides = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = sorted(set(overrides) - {f.name for f in fields(kind)})
    if unknown:
        raise KeyError(f"unknown config keys in {path}: {unknown}")
    return kind(**overrides)


def snapshot(cfg) -> dict:
    return asdict(cfg)
