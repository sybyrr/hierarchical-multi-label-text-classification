"""Stage A: train the classifier on the core classes (TaxoClass Sect. 3.3.2, Eq. 7-8), and predict.

Eq. 7 for a document with core classes C: positives = C and the parents of C; the children of C that are not
positive are left out of the loss; every other class is a negative. Eq. 8: binary cross-entropy summed over the
classes of a document (the batch is averaged, so the batch size does not change the scale; a batch is fed in
micro-batches whose gradients are summed, which gives the same update with less memory). Documents without a
core class are not trained on. Token ids are padded to the longest document of each batch (in training rounded up
to a multiple of PAD_MULTIPLE, so the GPU allocator sees few distinct shapes, but never past the encoder's number
of positions), not to max_len.
"""
from __future__ import annotations

import random
import time
from collections import Counter
from collections.abc import Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.config import Config
from src.core import eq7_targets
from src.data import Taxonomy
from src.model import TaxoClassifier

PREDICT_BATCH = 128
PAD_MULTIPLE = 100


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def targets(tax: Taxonomy, cores: Iterable[Iterable[int]], ancestors: str = "negative", exclude: str = "core",
            parents: str = "positive", seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """(labels, loss mask), one row per document: label 1 on the Eq. 7 positives, mask 0 on the excluded classes.
    exclude="relocated" is a control: each document leaves out as many classes as under "core", drawn (seeded, in
    document order) from the classes "core" keeps as negatives, so the children "core" leaves out are negatives."""
    cores = list(cores)
    y = torch.zeros(len(cores), len(tax.id2raw))
    mask = torch.ones_like(y)
    rng = random.Random(seed)
    for i, core in enumerate(cores):
        pos, excluded = eq7_targets(tax, core, ancestors, "core" if exclude == "relocated" else exclude, parents)
        if exclude == "relocated":
            excluded = rng.sample(sorted(set(range(y.shape[1])) - pos - excluded), len(excluded))
        y[i, sorted(pos)] = 1.0
        mask[i, sorted(excluded)] = 0.0
    return y, mask


def without_leaves(mask: torch.Tensor, tax: Taxonomy, teach: torch.Tensor) -> torch.Tensor:
    """The loss mask with every leaf (a class without children) left out for the documents whose `teach` is False:
    such a document is taught its root and middle classes only (`leaf_docs`)."""
    leaves = torch.tensor([c for c in sorted(tax.id2raw) if not tax.get_children(c)])
    out = mask.clone()
    out[torch.nonzero(~teach)[:, :1], leaves] = 0.0
    return out


def path_matrix(paths: list[tuple[int, ...]], classes: int) -> torch.Tensor:
    """(paths, classes) with 1 where the class lies on the path. Two paths never hold the same set of classes
    (checked), so a set of classes names one path."""
    if len({frozenset(p) for p in paths}) != len(paths):
        raise ValueError("two terminal paths hold the same classes")
    member = torch.zeros(len(paths), classes)
    for j, p in enumerate(paths):
        member[j, list(p)] = 1.0
    return member


def path_index(cores: Iterable[Iterable[int]], paths: list[tuple[int, ...]]) -> torch.Tensor:
    """The row of `paths` each core is; a core that is not a terminal path is an error."""
    at = {tuple(p): j for j, p in enumerate(paths)}
    cores = [tuple(c) for c in cores]
    missing = sum(c not in at for c in cores)
    if missing:
        raise ValueError(f"{missing} cores are not terminal paths")
    return torch.tensor([at[c] for c in cores])


def path_marginals(z: torch.Tensor, member: torch.Tensor) -> torch.Tensor:
    """Class probabilities (documents, classes) under `loss: path_ce`: the probability of every terminal path is the
    softmax of the sum of its class logits, a class gets the probabilities of the paths through it."""
    return (torch.softmax(z.float() @ member.T, dim=1) @ member).clamp_(0.0, 1.0)


def path_log_marginals(z: torch.Tensor, member: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """log p_c and log(1 - p_c) for every class (documents, classes) under the path softmax of path_marginals: the
    log-sum-exp of the log path probabilities over the paths through the class, and over the other paths. Every
    class must lie on a path and off another one (true of a taxonomy with more than one root)."""
    log_q = torch.log_softmax(z.float() @ member.T, dim=1)[:, None, :]
    on, off = torch.log(member).T[None], torch.log(1 - member).T[None]       # 0 where it applies, -inf elsewhere
    return torch.logsumexp(log_q + on, dim=2), torch.logsumexp(log_q + off, dim=2)


def tokenize(model: TaxoClassifier, texts: list[str], max_len: int) -> list[list[int]]:
    return model.tokenizer(texts, truncation=True, max_length=max_len)["input_ids"]


def pad(model: TaxoClassifier, rows: list[list[int]], device: torch.device,
        multiple: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """input_ids and attention_mask of one batch, padded to its longest row rounded up to a multiple of `multiple`,
    but not past the encoder's number of positions (501 tokens rounded to 600 do not fit an encoder of 512)."""
    longest = max(map(len, rows))
    width = -(-longest // multiple) * multiple
    limit = getattr(getattr(getattr(model, "bert", None), "config", None), "max_position_embeddings", None)
    if limit:
        width = max(longest, min(width, limit))
    ids = torch.full((len(rows), width), model.tokenizer.pad_token_id, dtype=torch.long)
    att = torch.zeros(len(rows), width, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        att[i, :len(r)] = 1
    return ids.to(device), att.to(device)


def repeat_rare(cores: list[list[int]], at_least: int) -> list[int]:
    """Document indices with the documents of rare leaves repeated. The last class of a core is its leaf; a leaf
    that ends `count` < at_least cores has each of its documents listed ceil(at_least / count) times, so every leaf
    ends at least `at_least` of the listed documents. The other documents are listed once."""
    count = Counter(c[-1] for c in cores)
    return [i for i, c in enumerate(cores) for _ in range(max(1, -(-at_least // count[c[-1]])))]


def param_groups(model: TaxoClassifier, lr_bert: float, lr_head: float, lr_scale: float = 0.0) -> list[dict]:
    """The encoder, the head and (`match: cosine`) alpha and beta, each with its learning rate; no empty group."""
    # doc_plus (`doc_extra`) is part of the document vector: at lr_head one Adam step would add more than [CLS] holds
    names = [n for n, _ in model.named_parameters() if n.startswith("bert.") or n == "doc_plus"]
    bert = [p for n, p in model.named_parameters() if n in names]
    head = [p for n, p in model.named_parameters() if n not in names and n not in ("alpha", "beta")]
    scale = [p for n, p in model.named_parameters() if n in ("alpha", "beta")]
    groups = ({"params": bert, "lr": lr_bert}, {"params": head, "lr": lr_head}, {"params": scale, "lr": lr_scale})
    return [g for g in groups if g["params"]]


def lr_factor(schedule: str, warmup: float, batch: int, total: int) -> float:
    """The share of its configured learning rate every parameter group uses at the batch-th of `total` batches
    (counted from 1)."""
    if schedule == "constant":
        return 1.0
    if schedule == "warmup_linear":
        rise = max(1, round(warmup * total))
        return batch / rise if batch <= rise else (total - batch + 1) / (total - rise + 1)
    raise ValueError(f"lr_schedule {schedule!r}: constant or warmup_linear")


def scale_rates(optimizer: torch.optim.Optimizer, full: list[float], factor: float) -> None:
    """Every parameter group of the optimizer at `factor` of its full learning rate."""
    if len(full) != len(optimizer.param_groups):
        raise ValueError("one full learning rate per parameter group")
    for group, lr in zip(optimizer.param_groups, full):
        group["lr"] = lr * factor


def fit_scale(cos: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, steps: int = 100) -> tuple[float, float, dict]:
    """alpha and beta that minimise the cross-entropy of sigmoid(alpha * cos + beta) to `target` over the pairs
    inside the loss mask, and what they were fitted on. Newton steps in fp64 on the standardised cosines (the
    cosines of one encoder lie in a narrow band far from 0, so alpha is large and the raw problem ill-conditioned)."""
    keep = mask > 0
    s, t = cos[keep].double(), target[keep].double()
    mean, std = s.mean(), s.std()
    x = (s - mean) / std
    a, b = torch.zeros((), dtype=torch.float64), torch.logit(t.mean())
    for _ in range(steps):
        p = torch.sigmoid(a * x + b)
        w = p * (1 - p)
        grad = torch.stack([((p - t) * x).mean(), (p - t).mean()])
        hess = torch.stack([torch.stack([(w * x * x).mean(), (w * x).mean()]), torch.stack([(w * x).mean(), w.mean()])])
        step = torch.linalg.solve(hess, grad)
        a, b = a - step[0], b - step[1]
        if step.abs().max() < 1e-12:
            break
    p = torch.sigmoid(a * x + b)
    loss = -(t * torch.log(p) + (1 - t) * torch.log1p(-p)).mean()
    alpha, beta = (a / std).item(), (b - a * mean / std).item()
    return alpha, beta, {"alpha": alpha, "beta": beta, "pairs": int(keep.sum()), "cosine_mean": mean.item(),
                         "cosine_std": std.item(), "slope_on_standardised": a.item(), "intercept_on_standardised": b.item(),
                         "target_mean": t.mean().item(), "cross_entropy_per_pair": loss.item(),
                         "last_newton_step": step.abs().max().item()}


def hide_pieces(model: TaxoClassifier, ids: torch.Tensor, share: float, generator: torch.Generator) -> torch.Tensor:
    """ids with about `share` of the word pieces replaced by [MASK]; [CLS], [SEP] and padding are never replaced."""
    tok = model.tokenizer
    keep = torch.isin(ids, torch.tensor([tok.cls_token_id, tok.sep_token_id, tok.pad_token_id], device=ids.device))
    hit = (torch.rand(ids.shape, generator=generator) < share).to(ids.device)
    return ids.masked_fill(hit & ~keep, tok.mask_token_id)


def fit(model: TaxoClassifier, cfg: Config, tokens: list[list[int]], y: torch.Tensor, mask: torch.Tensor,
        log: Callable[[str], None] = print, on_update: Callable[[int], None] | None = None,
        trace=None, stop_after_updates: int = 0,
        paths: tuple[torch.Tensor, torch.Tensor | None] | None = None) -> list[float]:
    """Train for cfg.epochs; returns the mean loss of each epoch. A non-finite loss raises. `on_update(n)` is called
    after the n-th batch. Under fp16 the scaler skips the optimizer when a gradient overflows, so batches and
    applied updates differ: `trace` (src/trace.py Trace) records both, and `stop_after_updates` ends the training
    once that many updates were applied (0 = off). `paths` = (path_matrix, path_index of every document) trains
    `loss: path_ce` in the place of Eq. 8; `y` and `mask` are then not used. With a float (documents, paths) matrix
    in the place of the path_index it trains `loss: path_soft_ce`, with None `loss: path_bce` (which reads `y` and
    `mask`)."""
    device = next(model.parameters()).device
    amp = cfg.amp and device.type == "cuda"
    optimizer = torch.optim.AdamW(param_groups(model, cfg.lr_bert, cfg.lr_head, cfg.lr_scale), weight_decay=cfg.weight_decay)
    full = [group["lr"] for group in optimizer.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    taken = [0]                                     # optimizer updates really applied
    optimizer.register_step_post_hook(lambda *_: taken.__setitem__(0, taken[0] + 1))
    bce = nn.BCEWithLogitsLoss(reduction="none")
    if paths is not None:
        member, taught = paths[0].to(device), paths[1]
    order = torch.Generator().manual_seed(cfg.seed)
    hide = torch.Generator().manual_seed(cfg.seed)   # its own stream: the order and the dropout stay those without it
    steps = (len(tokens) + cfg.batch_size - 1) // cfg.batch_size
    history: list[float] = []
    start = time.time()
    model.train()
    for epoch in range(1, cfg.epochs + 1):
        perm = torch.randperm(len(tokens), generator=order).tolist()
        running = 0.0
        for step in range(steps):
            # one batch = one update unless the scaler skips it; it goes through the model micro_batch documents at
            # a time, shortest first
            idx = sorted(perm[step * cfg.batch_size:(step + 1) * cfg.batch_size], key=lambda i: len(tokens[i]))
            batch = (epoch - 1) * steps + step + 1
            watch = trace is not None and trace.wants(batch, step + 1 == steps)
            if cfg.lr_schedule != "constant":
                scale_rates(optimizer, full, lr_factor(cfg.lr_schedule, cfg.warmup, batch, cfg.epochs * steps))
            optimizer.zero_grad(set_to_none=True)
            loss = 0.0
            for k in range(0, len(idx), cfg.micro_batch):
                part = idx[k:k + cfg.micro_batch]
                ids, att = pad(model, [tokens[i] for i in part], device, PAD_MULTIPLE)
                if cfg.mask_inputs:
                    ids = hide_pieces(model, ids, cfg.mask_inputs, hide)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    logits = model(ids, att)
                if paths is None:
                    y_part, mask_part = y[part].to(device), mask[part].to(device)
                    part_loss = (bce(logits.float(), y_part) * mask_part).sum() / len(idx)
                elif taught is None:
                    y_part, mask_part = y[part].to(device), mask[part].to(device)
                    log_yes, log_no = path_log_marginals(logits, member)
                    part_loss = (-(y_part * log_yes + (1 - y_part) * log_no) * mask_part).sum() / len(idx)
                elif taught.is_floating_point():
                    scores, taught_part = logits.float() @ member.T, taught[part].to(device)
                    part_loss = -(taught_part * torch.log_softmax(scores, dim=1)).sum() / len(idx)
                else:
                    scores, taught_part = logits.float() @ member.T, taught[part].to(device)
                    part_loss = F.cross_entropy(scores, taught_part, reduction="sum") / len(idx)
                if not torch.isfinite(part_loss):
                    raise FloatingPointError(f"loss is {part_loss.item()} at epoch {epoch}, step {step + 1}")
                scaler.scale(part_loss).backward()
                loss += part_loss.item()
                if watch and paths is None:
                    trace.see(logits.detach().float(), y_part, mask_part)
                elif watch and taught is not None and not taught.is_floating_point():
                    trace.see_paths(scores.detach(), taught_part, member)
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += loss
            if trace is not None:
                trace.after_batch(batch, taken[0], scaler.get_scale(), float(norm), loss, step + 1 == steps)
            if on_update:
                on_update(batch)
            if stop_after_updates and taken[0] >= stop_after_updates:
                log(f"stopped after {taken[0]} updates ({batch} batches)")
                return history + [running / (step + 1)]
            if (step + 1) % 50 == 0 or step + 1 == steps:
                done = (epoch - 1) * steps + step + 1
                spent = time.time() - start
                log(f"epoch {epoch}/{cfg.epochs} step {step + 1}/{steps} loss {loss:.4f} "
                    f"eta {spent / done * (cfg.epochs * steps - done) / 60:.1f} min")
        history.append(running / steps)
        log(f"epoch {epoch}: mean loss {history[-1]:.4f}")
    return history


@torch.no_grad()
def doc_vectors(model: TaxoClassifier, cfg: Config, tokens: list[list[int]]) -> torch.Tensor:
    """The document vectors (documents, hidden size) of the encoder as it stands, fp32 on the CPU, in the order of
    `tokens` (`freeze_encoder`: they are made once and the encoder is put aside, src/model.py CachedDocs)."""
    device = next(model.parameters()).device
    amp = cfg.amp and device.type == "cuda"
    model.eval()
    out = torch.zeros(len(tokens), model.bert.config.hidden_size)
    by_length = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    for k in range(0, len(tokens), PREDICT_BATCH):
        idx = by_length[k:k + PREDICT_BATCH]
        ids, att = pad(model, [tokens[i] for i in idx], device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out[idx] = model.encode_docs(ids, att).float().cpu()
    return out


@torch.no_grad()
def logits(model: TaxoClassifier, cfg: Config, tokens: list[list[int]]) -> torch.Tensor:
    """Logits (documents, classes) on the CPU, in the order of `tokens`. The document encoder runs under fp16 when
    cfg.amp; the match with the class vectors is fp32, so near-equal classes do not collapse into ties."""
    device = next(model.parameters()).device
    amp = cfg.amp and device.type == "cuda"
    model.eval()
    reps = model.class_reps().float()
    out = torch.zeros(len(tokens), reps.shape[0])
    by_length = sorted(range(len(tokens)), key=lambda i: len(tokens[i]))
    for k in range(0, len(tokens), PREDICT_BATCH):
        idx = by_length[k:k + PREDICT_BATCH]
        ids, att = pad(model, [tokens[i] for i in idx], device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            docs = model.encode_docs(ids, att)
        out[idx] = model.match(docs.float(), reps).cpu()
    return out


def predict(model: TaxoClassifier, cfg: Config, tokens: list[list[int]],
            member: torch.Tensor | None = None) -> torch.Tensor:
    """Class probabilities (documents, classes) on the CPU, in the order of `tokens`: sigmoid of the logits, or
    under a path loss (`loss` other than bce) the path_marginals over `member` (path_matrix)."""
    z = logits(model, cfg, tokens)
    if cfg.loss != "bce":
        return path_marginals(z, member)
    return torch.sigmoid(z)


def target_logits(z: torch.Tensor) -> torch.Tensor:
    """logit of the Eq. 10 target from logits z (documents, classes), in fp64. With p = sigmoid(z) and f_j the sum
    of p over the documents, q = (p^2 / f) / (p^2 / f + (1 - p)^2 / (N - f)), which is
    logit(q) = 2 z - logit(mean_i p_ij); no eps terms.
    Rank classes by this, not by q: in fp32 q reaches exactly 1 for several classes of a document."""
    z = z.double()
    return 2 * z - (torch.logsumexp(F.logsigmoid(z), dim=0) - torch.logsumexp(F.logsigmoid(-z), dim=0))


def target_distribution(z: torch.Tensor) -> torch.Tensor:
    """Eq. 10: the target Q of self-training, sigmoid(target_logits(z)) in fp32."""
    return torch.sigmoid(target_logits(z)).float()


def bernoulli_kl(q: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Per element KL(Bernoulli(q) || Bernoulli(sigmoid(z))), from the logits (finite for saturated z)."""
    return torch.xlogy(q, q) + torch.xlogy(1 - q, 1 - q) - q * F.logsigmoid(z) - (1 - q) * F.logsigmoid(-z)


def self_train(model: TaxoClassifier, cfg: Config, tokens: list[list[int]], log: Callable[[str], None] = print,
               on_refresh: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None) -> list[float]:
    """Stage B (Sect. 3.4, Algorithm 1): minimise KL(Q || P) on unlabeled documents, Q recomputed from the whole
    corpus every cfg.st_update_q_every updates. The loss is summed over the classes of a document and averaged
    over the batch, like Stage A. Returns the mean KL of each epoch. `on_refresh(update, z, Q)` sees every Q."""
    device = next(model.parameters()).device
    amp = cfg.amp and device.type == "cuda"
    optimizer = torch.optim.AdamW(param_groups(model, cfg.st_lr_bert, cfg.st_lr_head), weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    order = torch.Generator().manual_seed(cfg.seed)
    steps = (len(tokens) + cfg.batch_size - 1) // cfg.batch_size
    if cfg.st_max_updates:
        steps = min(steps, cfg.st_max_updates)                  # the first batches of the epoch's permutation
    history: list[float] = []
    start = time.time()
    update = 0
    q = torch.empty(0)
    for epoch in range(1, cfg.st_epochs + 1):
        perm = torch.randperm(len(tokens), generator=order).tolist()
        running = 0.0
        for step in range(steps):
            if update % cfg.st_update_q_every == 0:
                z = logits(model, cfg, tokens)
                q = target_distribution(z)
                if not torch.isfinite(q).all():
                    raise FloatingPointError(f"Q is not finite at update {update}")
                if on_refresh:
                    on_refresh(update, z, q)
                model.train()
            idx = sorted(perm[step * cfg.batch_size:(step + 1) * cfg.batch_size], key=lambda i: len(tokens[i]))
            optimizer.zero_grad(set_to_none=True)
            loss = 0.0
            for k in range(0, len(idx), cfg.micro_batch):
                part = idx[k:k + cfg.micro_batch]
                ids, att = pad(model, [tokens[i] for i in part], device, PAD_MULTIPLE)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    out = model(ids, att)
                part_loss = bernoulli_kl(q[part].to(device), out.float()).sum() / len(idx)
                if not torch.isfinite(part_loss):
                    raise FloatingPointError(f"KL is {part_loss.item()} at epoch {epoch}, step {step + 1}")
                scaler.scale(part_loss).backward()
                loss += part_loss.item()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += loss
            update += 1
            if (step + 1) % 50 == 0 or step + 1 == steps:
                done = (epoch - 1) * steps + step + 1
                spent = time.time() - start
                log(f"[ST] epoch {epoch}/{cfg.st_epochs} step {step + 1}/{steps} KL {loss:.4f} "
                    f"eta {spent / done * (cfg.st_epochs * steps - done) / 60:.1f} min")
        history.append(running / steps)
        log(f"[ST] epoch {epoch}: mean KL {history[-1]:.4f}")
    return history
