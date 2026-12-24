"""Kaggle answer sheet: choose labels from class probabilities, write and read `id,label` CSV files."""
from __future__ import annotations

import csv
from pathlib import Path

import torch


def select_labels(probs: torch.Tensor, top_k: int = 3, min_labels: int = 2,
                  threshold: float = 0.5) -> list[list[int]]:
    """The answer rule for every row of an (N, classes) tensor.

    Always the `min_labels` most probable classes, then the next ones up to `top_k` whose probability is
    >= `threshold`. Equal probabilities go to the lower class id. Each row is in descending probability.
    """
    vals, idxs = torch.sort(probs, dim=1, descending=True, stable=True)
    keep = vals[:, :top_k] >= threshold
    keep[:, :min_labels] = True
    return [row[mask].tolist() for row, mask in zip(idxs[:, :top_k], keep)]


def write_submission(path: Path, ids: list[str], labels: list[list[int]]) -> None:
    """Header `id,label`, then one row per document with its class ids ascending and comma-joined
    (`0,"10,60,64"`). csv module defaults, CRLF line ends."""
    if len(ids) != len(labels):
        raise ValueError(f"ids ({len(ids)}) and labels ({len(labels)}) differ in length")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label"])
        for pid, row in zip(ids, labels):
            w.writerow([pid, ",".join(map(str, sorted(row)))])


def read_submission(path: Path) -> dict[str, list[int]]:
    """`id,label` rows -> {id: [class ids]} in file order."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        return {row["id"]: [int(x) for x in row["label"].split(",") if x] for row in csv.DictReader(f)}
