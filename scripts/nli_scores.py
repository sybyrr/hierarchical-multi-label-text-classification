"""Score documents with the NLI model and run the top-down searches; writes one JSON line per document.

    python scripts/nli_scores.py --split train --ids-file <ids.txt> --out <out.jsonl>
        [--fp16] [--modes proposer,all_paths] [--rivals] [--batch-size 64] [--max-gpu-gb 6]

A line holds split, id, the greedy path, the candidates of each mode, every class score computed for the
document (`sims`, fp32 probabilities) and the seconds spent. --rivals also scores the Eq. 2 competitors (parents
and siblings) of every candidate. Documents already in --out are skipped, so an interrupted run resumes; the
settings that change a line (split, model, template, max length, fp16, modes, --rivals) are kept in
`<out>.settings.json` when the file is started, and a resume with other settings, or onto a file without that
record, stops before scoring. The last line printed is a JSON summary (documents, pairs, pairs per second, peak GPU memory).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import Taxonomy, load_corpus  # noqa: E402
from src.search import MODES, explore, greedy_path, rivals  # noqa: E402


def saved_settings(out: Path) -> dict | None:
    """The settings record of `out`, None without one. A record without "dtype" does not
    say whether the model ran in the half precision its checkpoint is saved in or in fp32. For such a file the dtype is taken from
    `<out>.dtype.json`, written after checking how the file was made; without it the dtype stays unknown and the
    file matches no run."""
    record = out.with_name(out.name + ".settings.json")
    if not record.exists():
        return None
    old = json.loads(record.read_text(encoding="utf-8"))
    checked = out.with_name(out.name + ".dtype.json")
    if "dtype" not in old and checked.exists():
        old["dtype"] = json.loads(checked.read_text(encoding="utf-8"))["dtype"]
    return old


def resume_ids(out: Path, settings: dict) -> set[str]:
    """Ids already in `out`, which must have been written with `settings` (else SystemExit); a new file gets them."""
    record = out.with_name(out.name + ".settings.json")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")
        return set()
    old = saved_settings(out)
    if old != settings:
        raise SystemExit(f"{out} was written with settings {old}, this run uses {settings}: give a new --out")
    with out.open(encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("train", "test"), required=True)
    ap.add_argument("--ids-file", type=Path, help="document ids, one per line (default: the whole split)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fp16", action="store_true", help="forward pass under fp16 autocast")
    ap.add_argument("--modes", default="all_paths", help=f"comma-separated, from {MODES}")
    ap.add_argument("--rivals", action="store_true", help="also score the Eq. 2 rivals of every candidate")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-gpu-gb", type=float, help="cap this process's GPU memory (the GPU is shared)")
    args = ap.parse_args()
    modes = args.modes.split(",")
    if not set(modes) <= set(MODES):
        ap.error(f"--modes must come from {MODES}")

    import torch

    from src.nli import DTYPE, MAX_LENGTH, MODEL_NAME, TEMPLATE, NLIScorer, cached

    if args.max_gpu_gb:
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(args.max_gpu_gb / total)

    tax = Taxonomy.load()
    docs = load_corpus(args.split)
    if args.ids_file:
        by_id = {d["id"]: d for d in docs}
        docs = [by_id[i] for i in args.ids_file.read_text(encoding="utf-8").split()]
    done = resume_ids(args.out, {"split": args.split, "model": MODEL_NAME, "template": TEMPLATE,
                                 "max_length": MAX_LENGTH, "fp16": args.fp16, "dtype": DTYPE, "modes": modes,
                                 "rivals": args.rivals})
    todo = [d for d in docs if d["id"] not in done]
    print(f"{len(todo)} documents to score ({len(done)} already in {args.out})", flush=True)

    scorer = NLIScorer(tax, fp16=args.fp16, batch_size=args.batch_size)
    start = time.time()
    with args.out.open("a", encoding="utf-8") as f:
        for n, d in enumerate(todo, 1):
            t = time.time()
            sims, store = cached(scorer, d["text"])
            rec = {"split": d["split"], "id": d["id"], "greedy": greedy_path(tax, sims),
                   "candidates": {m: explore(tax, sims, m) for m in modes}}
            if args.rivals:
                found = {c for cands in rec["candidates"].values() for c in cands}
                sims(sorted({r for c in found for r in rivals(tax, c)}))
            rec["sims"] = {str(c): store[c] for c in sorted(store)}
            rec["seconds"] = round(time.time() - t, 3)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(todo):
                spent = time.time() - start
                print(f"{n}/{len(todo)} docs, {scorer.pairs / spent:.0f} pairs/s, "
                      f"eta {spent / n * (len(todo) - n) / 60:.1f} min", flush=True)
    spent = time.time() - start
    print(json.dumps({"docs": len(todo), "pairs": scorer.pairs, "seconds": round(spent, 1),
                      "pairs_per_sec": round(scorer.pairs / max(spent, 1e-9), 1), "fp16": args.fp16,
                      "batch_size": args.batch_size,
                      "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}))


if __name__ == "__main__":
    main()
