"""Label-free diagnostics for a Kaggle submission CSV.

    python scripts/diag_submission.py <submission.csv> [--ref <other.csv>]

No ground truth is needed. The numbers describe the shape of the predictions (labels per
row, taxonomy depth, whether the labels form a parent->child chain, how concentrated they
are) and, with --ref, how far they are from another submission. They catch collapse and
underfit, and help read a Kaggle score change. scripts/run.py stores the same dict in run.json.
"""
import argparse
import json
import os
import sys
from collections import Counter
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.submission import read_submission as load_submission  # noqa: E402


def class_depths(handler) -> Dict[int, int]:
    """Depth of every class, roots = 1 (longest path for multi-parent classes)."""
    memo: Dict[int, int] = {}

    def depth(cid: int) -> int:
        if cid not in memo:
            parents = handler.get_parents(cid)
            memo[cid] = 1 + max(depth(p) for p in parents) if parents else 1
        return memo[cid]

    return {cid: depth(cid) for cid in handler.id2name}


def is_chain(labels: List[int], handler) -> bool:
    """True if the labels can be ordered so that each one is a child of the previous one.

    Such an order must start at the only label with no parent among the labels, and so on down. Walking it
    directly replaces the earlier search over all orders, which grew as n! for rows with many labels.
    """
    rest = set(labels)
    if len(rest) != len(labels):       # a class is not its own parent
        return False
    prev = None
    while rest:
        tops = [c for c in rest if not any(p in rest for p in handler.get_parents(c))]
        if len(tops) != 1 or (prev is not None and prev not in handler.get_parents(tops[0])):
            return False
        prev = tops[0]
        rest.remove(prev)
    return True


def summarize(preds: List[List[int]], handler, ref: Optional[List[List[int]]] = None) -> dict:
    n = len(preds)
    depths = class_depths(handler)
    flat = [c for p in preds for c in p]
    class_rows = Counter(c for p in preds for c in set(p))
    chain = [is_chain(p, handler) for p in preds]
    rooted = [ok and min(depths[c] for c in p) == 1 for ok, p in zip(chain, preds)]
    out = {
        "rows": n,
        "labels_per_row": dict(sorted(Counter(len(p) for p in preds).items())),
        "avg_labels": round(len(flat) / n, 4),
        "distinct_classes": len(class_rows),
        "top_classes": [[handler.class_name(c), round(k / n, 4)] for c, k in class_rows.most_common(5)],
        "depth_share": {d: round(k / len(flat), 4) for d, k in sorted(Counter(depths[c] for c in flat).items())},
        "rows_with_root": round(sum(any(depths[c] == 1 for c in p) for p in preds) / n, 4),
        "chain_rows": round(sum(chain) / n, 4),
        "rooted_chain_rows": round(sum(rooted) / n, 4),
    }
    if ref is not None:
        jac = [len(set(a) & set(b)) / len(set(a) | set(b)) for a, b in zip(preds, ref)]
        out["vs_ref"] = {
            "identical_rows": round(sum(set(a) == set(b) for a, b in zip(preds, ref)) / n, 4),
            "mean_jaccard": round(sum(jac) / n, 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("submission")
    ap.add_argument("--ref", help="another submission CSV to compare against (same ids)")
    args = ap.parse_args()

    from src.data import Taxonomy

    sub = load_submission(args.submission)
    ref = None
    if args.ref:
        ref_map = load_submission(args.ref)
        ref = [ref_map[i] for i in sub]
    print(json.dumps(summarize(list(sub.values()), Taxonomy.load(), ref), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
