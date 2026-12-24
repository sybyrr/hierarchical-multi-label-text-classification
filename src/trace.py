"""A record of how a Stage A training starts and where it stands at the end of every epoch
(skipped optimizer updates, GCN coordinates that are zero for every class).

The record reads what the loop already has (the logits of the batch, the scaler, the gradient norm) and the weights.
It draws no random number and changes no state, so a run with it is the same run as without it.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from src.model import TaxoClassifier

DETAIL = 20     # the first batches whose numbers are all kept
EARLY = 100     # optimizer updates up to which the first GCN layer is kept coordinate by coordinate
EVERY = 5       # after DETAIL, every this many batches until EARLY updates; after that only at the end of an epoch


@torch.no_grad()
def alive(model: TaxoClassifier) -> list[torch.Tensor]:
    """Per GCN layer, the output coordinates that are not zero for at least one node of one class, computed from
    the weights without dropout (the standard condition; a training forward drops units before the last layer)."""
    h = model.class_feat[model.ego_idx]
    out = []
    for lin in model.gcn.layers:
        h = F.relu(torch.bmm(model.ego_adj, lin(h)))
        out.append((h * model.ego_mask.unsqueeze(-1)).abs().sum(dim=(0, 1)) > 0)
    return out


def bits(flags: torch.Tensor) -> str:
    """0 / 1 flags as a hex string, the first flag in the highest bit."""
    text = "".join("1" if f else "0" for f in flags.tolist())
    return f"{int(text, 2):0{(len(text) + 3) // 4}x}"


class Trace:
    def __init__(self, model: TaxoClassifier) -> None:
        self.model = model
        self.gcn = hasattr(model, "gcn")
        self.batches = self.updates = 0
        self.skipped: list[int] = []            # batches after which the optimizer did not move
        self.scale: list[list[float]] = []      # [batch, the scaler's value after it], whenever it changed
        self.points: list[dict] = []
        self.layer1 = {}                        # {updates: bits of the first GCN layer}, 0 = before training
        self.seen: int | None = None            # class vector coordinates not zero in the last training forward
        self.sums: dict | None = None
        if self.gcn:
            self.hook = model.gcn.register_forward_hook(
                lambda _m, _i, out: setattr(self, "seen", int((out.detach() != 0).any(dim=0).sum())))
            self.layer1["0"] = bits(alive(model)[0])
        else:
            self.start = model.class_table.detach().clone()

    def wants(self, batch: int, last: bool) -> bool:
        """Whether `see` should be given the logits of this batch."""
        return batch <= DETAIL or last or (self.updates < EARLY and batch % EVERY == 0)

    def see(self, logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> None:
        """One micro-batch of a watched batch: fp32 logits, targets, loss mask."""
        p = logits.sigmoid()
        pull = (p - y) * mask                                   # d loss / d logit
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none") * mask
        s = self.sums = self.sums or dict.fromkeys(("docs", "pos", "neg", "prob", "pull", "common"), 0.0)
        s["docs"] += len(logits)
        s["pos"] += float((bce * y).sum())
        s["neg"] += float((bce * (1 - y)).sum())
        s["prob"] += float(p.sum())
        s["pull"] += float(pull.square().sum())
        s["common"] += float(pull.mean(dim=1).square().sum()) * pull.shape[1]

    def see_paths(self, scores: torch.Tensor, taught: torch.Tensor, member: torch.Tensor) -> None:
        """One micro-batch of a watched batch under `loss: path_ce`: path scores, the taught path of every document,
        the path matrix. "positives" then holds the whole cross-entropy and the probability sum is the expected
        number of classes on a path."""
        q = scores.softmax(dim=1)
        hit = F.one_hot(taught, scores.shape[1]).to(q.dtype)
        pull = (q - hit) @ member                               # d loss / d class logit
        s = self.sums = self.sums or dict.fromkeys(("docs", "pos", "neg", "prob", "pull", "common"), 0.0)
        s["docs"] += len(scores)
        s["pos"] += float(F.cross_entropy(scores, taught, reduction="sum"))
        s["prob"] += float((q @ member).sum())
        s["pull"] += float(pull.square().sum())
        s["common"] += float(pull.mean(dim=1).square().sum()) * pull.shape[1]

    def after_batch(self, batch: int, updates: int, scale: float, grad_norm: float, loss: float, last: bool) -> None:
        """After the scaler's step of this batch. `updates` = optimizer updates applied so far. The numbers `see`
        gathered describe the batch's forward pass, the live coordinates the weights after its update."""
        self.batches = batch
        if updates == self.updates:
            self.skipped.append(batch)
        if not self.scale or self.scale[-1][1] != scale:
            self.scale.append([batch, scale])
        moved, self.updates = updates != self.updates, updates
        if self.gcn and moved and updates <= EARLY:
            self.layer1[str(updates)] = bits(alive(self.model)[0])
        if self.sums is None:
            return
        s, self.sums = self.sums, None
        point = {"batch": batch, "updates": updates, "epoch_end": last, "loss": round(loss, 4),
                 "loss_on_positives": round(s["pos"] / s["docs"], 4), "loss_on_negatives": round(s["neg"] / s["docs"], 4),
                 "probability_sum_per_document": round(s["prob"] / s["docs"], 3),
                 "share_of_the_pull_common_to_all_classes": round(s["common"] / s["pull"], 5) if s["pull"] else None,
                 "gradient_norm_before_clipping": round(grad_norm, 4) if math.isfinite(grad_norm) else None}
        if self.gcn:
            point["alive_per_layer_without_dropout"] = [int(a.sum()) for a in alive(self.model)]
            point["alive_last_layer_in_this_forward"] = self.seen
        else:
            now = self.model.class_table.detach()
            point["class_table_distance_from_start_median"] = round(float((now - self.start).norm(dim=1).median()), 4)
            point["class_table_cosine_to_start_median"] = round(float(F.cosine_similarity(now, self.start, dim=1).median()), 4)
        self.points.append(point)

    def record(self) -> dict:
        if self.gcn:
            self.hook.remove()
        return {"batches": self.batches, "updates": self.updates, "skipped_batches": self.skipped,
                "scaler": self.scale, "points": self.points, "first_layer_alive_by_update": self.layer1}
