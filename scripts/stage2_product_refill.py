"""Score the missing (document, class) pairs that the path-product rule needs to be exact (GPU, NLI model).
The final model uses only `score_settings`; the saved scores of the early baselines that the rest reads are not in this repo.

    python scripts/stage2_product_refill.py --split test --roots 2 --out <refill2.jsonl> [--limit 300] [--max-gpu-gb 3]
    python scripts/stage2_product_refill.py --split test --roots 6 --more <refill2.jsonl> --out <refill6.jsonl>

The path-product rule (src/search.py product_path) picks, among the 3-class paths under some roots, the one with
the highest product of its sims. On saved scores it can only compare the second classes whose children were all
scored by the earlier search. Here the same maximum is taken with the NLI model behind the saved scores
(src/search.py product_path_steps), under the 2 best roots (--roots 2) or under all 6 (--roots 6). Children are
scored only while the product can still reach the best one found, so most classes stay unscored.
Documents are worked on --window at a time: each search stops where it needs scores, the pairs of all of them go
through the model in large batches, and the searches resume. Per document one line: its id, the new scores and the
path. The file is appended to window by window and a rerun skips the ids already in it. --more adds the new
scores of earlier refill files to the saved ones. Like scripts/nli_scores.py, a file keeps the settings that
change a line (split, roots, model, template, max length, fp16, dtype) in `<out>.settings.json`: a rerun with other
settings stops, and so does a --more file made for another split or another kind of score (document ids repeat
across splits, so such a file would be taken silently). Saved scores: test =
outputs/new/_shared/test_nli_all_paths.jsonl, train = files read by a
module `stage2t` of an early version (not included). fp32, like every saved score.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from nli_scores import resume_ids, saved_settings  # noqa: E402
from src.data import Taxonomy, load_corpus  # noqa: E402
from src.nli import DTYPE, MAX_LENGTH, MODEL_NAME, TEMPLATE  # noqa: E402
from src.search import child_root_path, product_path_steps  # noqa: E402

TEST_SCORES = ROOT / "outputs" / "new" / "_shared" / "test_nli_all_paths.jsonl"


def saved_scores(split: str, docs: list[dict]) -> dict[str, dict[int, float]]:
    """Every saved score of the split, by document id (files of the early baselines, not in this repo)."""
    if split == "test":
        from stage2_submit import read_rows
        rows = read_rows(TEST_SCORES, [d["id"] for d in docs])
        return {i: {int(c): v for c, v in r["sims"].items()} for i, r in rows.items()}
    from stage2t import OUT, read_cache, read_jsonl
    cache, extra = read_cache(docs), read_jsonl(OUT / "refill.jsonl")
    return {i: {int(c): v for c, v in cache[i]["sims"].items()} | {int(c): v for c, v in extra[i]["new"].items()}
            for i in cache}


def score_settings(split: str, model: str = MODEL_NAME, template: str = TEMPLATE) -> dict:
    """What makes two saved scores of one document comparable."""
    return {"split": split, "model": model, "template": template, "max_length": MAX_LENGTH, "fp16": False,
            "dtype": DTYPE}


def check_more(path: Path, split: str, model: str = MODEL_NAME, template: str = TEMPLATE) -> None:
    """SystemExit unless `path` has a settings record for `split` and the same kind of score."""
    old = saved_settings(path)
    want = score_settings(split, model, template)
    if old is None or {k: old.get(k) for k in want} != want:
        raise SystemExit(f"{path} was written with settings {old}, this run needs {want}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("train", "test"), required=True)
    ap.add_argument("--roots", type=int, choices=(2, 6), required=True, help="the 2 best roots or all 6")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--more", type=Path, nargs="*", default=[], help="earlier refill files whose new scores count as saved")
    ap.add_argument("--limit", type=int, help="only the first N documents not yet in --out (a timing sample)")
    ap.add_argument("--window", type=int, default=512, help="documents searched together")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-gpu-gb", type=float, help="cap this process's GPU memory (the GPU is shared)")
    args = ap.parse_args()

    import torch

    from src.nli import NLIScorer

    if args.max_gpu_gb and args.device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(args.max_gpu_gb / total)
    tax = Taxonomy.load()
    docs = load_corpus(args.split)
    saved = saved_scores(args.split, docs)
    for path in args.more:
        check_more(path, args.split)
        with path.open(encoding="utf-8") as f:
            for d in map(json.loads, f):
                saved[d["id"]].update({int(c): v for c, v in d["new"].items()})
    done = resume_ids(args.out, {**score_settings(args.split), "roots": args.roots})
    todo = [d for d in docs if d["id"] not in done][:args.limit]
    print(f"{len(todo)} documents to do ({len(done)} already in {args.out})", flush=True)

    scorer = NLIScorer(tax, device=args.device, batch_size=args.batch_size)
    all_roots = tax.get_roots()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with args.out.open("a", encoding="utf-8") as f:
        for w in range(0, len(todo), args.window):
            window = todo[w:w + args.window]
            known = {d["id"]: dict(saved[d["id"]]) for d in window}
            paths: dict[str, list[int]] = {}
            steps = {}
            for d in window:
                s = saved[d["id"]]
                eq1 = child_root_path(tax, lambda _, s=s: s, times_root=True)
                roots = all_roots if args.roots == 6 else sorted(all_roots, key=lambda c: (-s[c], c))[:2]
                steps[d["id"]] = product_path_steps(tax, known[d["id"]], eq1, roots)
            text = {d["id"]: d["text"] for d in window}
            waiting = list(steps)
            while waiting:                       # every search runs until it needs scores or ends
                asked: list[tuple[str, int]] = []
                for i in waiting:
                    try:
                        asked += [(i, c) for c in next(steps[i])]
                    except StopIteration as end:
                        paths[i] = end.value
                for (i, c), v in zip(asked, scorer.score_pairs([(text[i], c) for i, c in asked])):
                    known[i][c] = v
                waiting = list(dict.fromkeys(i for i, _ in asked))
            for d in window:
                i = d["id"]
                new = {str(c): known[i][c] for c in sorted(known[i].keys() - saved[i].keys())}
                f.write(json.dumps({"id": i, "new": new, "path": paths[i]}) + "\n")
            f.flush()
            n = w + len(window)
            print(f"{n}/{len(todo)} docs, {scorer.pairs} new pairs, {(time.time() - start) / 60:.1f} min", flush=True)
    summary = {"split": args.split, "roots": args.roots, "docs": len(todo), "pairs": scorer.pairs,
               "seconds": round(time.time() - start, 1), "device": args.device, "fp16": False}
    if args.device == "cuda":
        summary["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
