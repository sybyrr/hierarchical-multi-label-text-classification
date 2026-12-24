"""Answer sheets from saved NLI test scores, without training: the early baselines of this project. No GPU.
The final model uses only `is_path`.

    python scripts/stage2_submit.py greedy --scores <test.jsonl> --out-dir <dir>                  # 2b
    python scripts/stage2_submit.py child_root --scores <test.jsonl> --out-dir <dir>              # 2b, root rule
    python scripts/stage2_submit.py child_root_samelen --scores <test.jsonl> --out-dir <dir>      # probe
    python scripts/stage2_submit.py child_root_eq1 --scores <test.jsonl> --out-dir <dir>          # 2b, root rule
    python scripts/stage2_submit.py child_root_eq1_mid --scores <test.jsonl> --out-dir <dir>      # 2b, mid rule
    python scripts/stage2_submit.py child_root_eq1_midall --scores <test.jsonl> --out-dir <dir>   # 2b, mid rule, all
    python scripts/stage2_submit.py child_root_eq1_prod2 --scores <test.jsonl> --out-dir <dir>    # 2b, 2 roots
    python scripts/stage2_submit.py child_root_eq1_prod2 --scores <test.jsonl> --refill <refill2.jsonl> --out-dir <dir>                 # exact
    python scripts/stage2_submit.py child_root_eq1_prod6 --scores <test.jsonl> --refill <refill2.jsonl> <refill6.jsonl> --out-dir <dir>  # 6 roots
    python scripts/stage2_submit.py core --scores <test.jsonl> --medians <medians.json> --out-dir <dir>  # 2c

The scores come from `scripts/nli_scores.py --split test --modes all_paths --rivals` (fp32).
greedy: the Hier-0Shot-TC path, root to leaf with the best child at each level; the check is valid ids, real
edges and a leaf at the end. child_root: the same path under whichever of the 2 best roots has the better best
child (src/search.py child_root_path), from the saved scores. child_root_samelen: the
child_root path where it has as many labels as the greedy one, else the greedy path (a probe that splits the
child_root change into the rows whose length changed and the rest; not a predictor). child_root_eq1: child_root
with the roots compared by sim(root) * best child sim (the Eq. 1 path score at depth 2). child_root_eq1_mid: the
child_root_eq1 path with its second class chosen one level ahead (src/search.py mid_lookahead_path; the root and the
number of labels of every row stay as in child_root_eq1). child_root_eq1_midall: the same choice over every
second class under the eq1 root (src/search.py product_path). child_root_eq1_prod2: product_path over the 2 best
roots, so the root can move too (the number of labels stays). child_root_eq1_prod6: the same over all 6 roots.
--refill adds the scores of scripts/stage2_product_refill.py to the saved ones for these two, which makes the rule
exact (every second class that could win is compared); each row's path must then equal the path in the last
refill file, else nothing is written. core: the all_paths
candidates whose conf (Eq. 2) reaches the train median of their class, at most 3 by conf (ties:
lower id); classes without a train median are skipped, and a row with no core takes the whole greedy path (up to 4
labels). A repeated test id or a path that fails the check stops the run before anything is written. Writes
submission.csv and run.json (checks and the label-free diagnostics of scripts/diag_submission.py).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from diag_submission import summarize  # noqa: E402
from src.core import confidence, top_core  # noqa: E402
from src.data import Taxonomy, load_corpus  # noqa: E402
from src.search import child_root_path, mid_lookahead_path, product_path  # noqa: E402
from src.submission import write_submission  # noqa: E402


def read_rows(path: Path, ids: list[str]) -> dict[str, dict]:
    """The test rows of a scores file by id, exactly one per corpus document (else ValueError)."""
    with path.open(encoding="utf-8") as f:
        rows = [d for d in map(json.loads, f) if d["split"] == "test"]
    repeated = sorted(i for i, n in Counter(d["id"] for d in rows).items() if n > 1)
    if repeated:
        raise ValueError(f"{path} repeats {len(repeated)} test ids, e.g. {repeated[:5]}")
    by_id = {d["id"]: d for d in rows}
    if by_id.keys() != set(ids):
        raise ValueError(f"{path} holds {len(by_id)} test documents, the corpus {len(ids)}")
    return by_id


def is_path(tax: Taxonomy, labels: list[int]) -> bool:
    """A root, then a child of the previous class at each step, ending at a leaf."""
    if not labels or not all(c in tax.id2raw for c in labels) or labels[0] not in tax.get_roots():
        return False
    steps = all(b in tax.get_children(a) for a, b in zip(labels, labels[1:]))
    return steps and not tax.get_children(labels[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("greedy", "child_root", "child_root_samelen", "child_root_eq1",
                                     "child_root_eq1_mid", "child_root_eq1_midall", "child_root_eq1_prod2",
                                     "child_root_eq1_prod6", "core"))
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--medians", type=Path, help="train medians from scripts/stage2t.py (core only)")
    ap.add_argument("--refill", type=Path, nargs="*", default=[],
                    help="files of scripts/stage2_product_refill.py, in the order they were made (prod2 / prod6)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "core" and not args.medians:
        ap.error("core needs --medians")

    tax = Taxonomy.load()
    ids = [d["id"] for d in load_corpus("test")]
    rows = read_rows(args.scores, ids)

    refill: dict[str, dict[int, float]] = {i: {} for i in ids}
    exact: dict[str, list[int]] = {}
    for file in args.refill:
        with file.open(encoding="utf-8") as f:
            exact = {d["id"]: d for d in map(json.loads, f)}
        if exact.keys() != set(ids):
            raise ValueError(f"{file} holds {len(exact)} test documents, the corpus {len(ids)}")
        for i, d in exact.items():
            refill[i].update({int(c): v for c, v in d["new"].items()})

    greedy = [rows[i]["greedy"] for i in ids]
    checks: dict = {"greedy_not_a_path": sum(not is_path(tax, p) for p in greedy)}
    if args.mode == "greedy":
        labels = greedy
    elif args.mode.startswith("child_root"):
        labels, reverted, mid_changed, root_changed, not_exact = [], 0, 0, 0, 0
        for i, path in zip(ids, greedy):
            s = {int(c): v for c, v in rows[i]["sims"].items()}
            new = child_root_path(tax, lambda _: s, times_root=args.mode.startswith("child_root_eq1"))
            if args.mode in ("child_root_eq1_mid", "child_root_eq1_midall", "child_root_eq1_prod2",
                             "child_root_eq1_prod6"):
                eq1 = new
                if args.mode == "child_root_eq1_mid":
                    new = mid_lookahead_path(tax, lambda _: s, eq1)
                else:
                    top2 = sorted(tax.get_roots(), key=lambda c: (-s[c], c))[:2]
                    roots = {"midall": [eq1[0]], "prod2": top2, "prod6": tax.get_roots()}[args.mode.split("_")[-1]]
                    full = s | refill[i]
                    new = product_path(tax, lambda _: full, eq1, roots)
                    not_exact += bool(args.refill) and new != exact[i]["path"]
                if len(new) != len(eq1) or (new[0] != eq1[0] and not args.mode.endswith(("prod2", "prod6"))):
                    raise ValueError(f"test {i}: the rule changed the root or the number of labels")
                mid_changed += new != eq1
                root_changed += new[0] != eq1[0]
            back = args.mode == "child_root_samelen" and len(new) != len(path)
            reverted += back
            labels.append(path if back else new)
        checks.update({"child_root_not_a_path": sum(not is_path(tax, p) for p in labels),
                       "rows_back_to_greedy_for_length": reverted, "rows_changed_by_mid_rule": mid_changed,
                       "roots_changed_vs_eq1": root_changed, "rows_unlike_the_refill_path": not_exact,
                       "label_sets_changed_vs_greedy": sum(set(a) != set(b) for a, b in zip(labels, greedy)),
                       "labels_per_row": dict(sorted(Counter(map(len, labels)).items()))})
    else:
        medians = {int(c): v for c, v in json.loads(args.medians.read_text(encoding="utf-8")).items()}
        labels, no_median, empty = [], 0, 0
        for i, path in zip(ids, greedy):
            s = {int(c): v for c, v in rows[i]["sims"].items()}
            conf = {c: confidence(tax, s, c) for c in rows[i]["candidates"]["all_paths"]}
            no_median += sum(c not in medians for c in conf)
            top = top_core(conf, medians)
            empty += not top
            labels.append(top or path)
        checks.update({"candidates_without_median": no_median, "rows_empty_core_greedy": empty,
                       "labels_per_row": dict(sorted(Counter(map(len, labels)).items()))})
    failed = {k: v for k, v in checks.items() if k.endswith("_not_a_path") and v}
    if failed:
        raise ValueError(f"rows that are not a root-to-leaf path: {failed}; nothing written")
    if checks.get("rows_unlike_the_refill_path"):
        raise ValueError(f"{checks['rows_unlike_the_refill_path']} rows differ from the refill path; nothing written")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_submission(args.out_dir / "submission.csv", ids, labels)
    record = {
        "stage": "2c" if args.mode == "core" else "2b", "mode": args.mode, "date": time.strftime("%Y-%m-%d %H:%M"),
        "git": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip(),
        "scores": args.scores.resolve().relative_to(ROOT).as_posix(),
        "medians": args.medians.resolve().relative_to(ROOT).as_posix() if args.medians else None,
        "refill": [f.resolve().relative_to(ROOT).as_posix() for f in args.refill],
        "checks": checks, "diagnostics": summarize(labels, tax),
    }
    (args.out_dir / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
