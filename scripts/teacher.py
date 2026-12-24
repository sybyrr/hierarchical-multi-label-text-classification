"""Run one teacher experiment (a path for every document, no training) from its config file.

    python scripts/teacher.py configs/<RUN_NAME>.json [--device cpu] [--limit N | --ids-file F] [--max-gpu-gb G]

configs/<RUN_NAME>.json holds only the settings that differ from the baseline in src/config.py TeacherConfig (the
exact path product over all 6 roots); the file name is the RUN_NAME. A real run needs docs/experiments/<RUN_NAME>.md
first (purpose, change and criteria written before the result is known). It writes to outputs/new/<RUN_NAME>/:
  scores.jsonl        per document: the scores this run had to add, the path, and what the keyword rules did;
                      appended window by window, a rerun skips the ids already in it. Its settings (split, model,
                      template, max length, fp16, dtype and the whole config) are in scores.jsonl.settings.json, and a
                      rerun with other settings stops
  submission.csv      split "test": the path of every document (also copied to submission/<RUN_NAME>.csv)
  core.jsonl          split "train": {"id", "core": path}, the supervision file of scripts/run.py
  run.json            settings, git state, counts, checks, label-free diagnostics of the sheet, timings
--limit N or --ids-file F (document ids, one per line) run only those documents into outputs/new/_smoke/<RUN_NAME>/
(a timing or agreement sample; no sheet is written).

Rule "product" (the baseline): every path starts from the saved scores of the split (scripts/stage2_product_refill.py saved_scores, plus the
files in `more`) and from the eq1 path, whose number of classes decides whether the rules apply (3) or the eq1
path is kept (2 or 4), as before. Scores that a rule needs and that are not saved go through the NLI model in
large batches (fp32, the hypothesis of src/nli.py), only while they can still change the answer.
With another `model` than roberta-large-mnli nothing is saved: every score, the roots and the eq1 path included,
comes from that model in this run (or from the `more` files of earlier runs of the same model).
With `path_score: mean` the path is the one with the highest geometric mean of its sims among the paths of every
length (src.search.mean_path_steps); the eq1 path is not used.
With `hypothesis: parent` a class below the roots is scored once per parent, with a sentence that names the parent
(src.nli.ParentContexts); the keys of "new" in scores.jsonl are then node ids (a class id, or an id above the
class ids for a class under a later parent) and nothing is saved, as with another `model`.
With `root_order` the six root sims of a document are handed out in another NLI model's order of the roots
(such a file is not in this repo); the number of classes of the path still comes from the document's own
scores.
With `root_file` (a root for every document from a small model fitted on LLM root readings; not in this repo) a 3-class path whose root differs from the file's is replaced by the best path under the file's root
(sim(second class) * sim(leaf)).
Rule "retrieval": no NLI and no classifier, the path whose class names and keywords are closest to the review
(src/retrieval.py); it makes no scores.
Rule "embedding": no NLI, the path whose classes have the highest mean cosine with the review under a text encoder
(src/embed.py). `class_vectors: corpus` makes the class vectors from the train reviews on the paths of `core`
(src/enrich.py; the test split only); `class_vectors: reviews` does so from every review on those paths, without
terms, and keeps the 531 vectors in the run folder (class_vectors.pt). With split "train" it scores a train review
with the reviews of its own text taken out of the class sums (src.enrich.cosines_without_own_text) and writes all
train paths as core.jsonl. The `core` file must hold every train id once with a root-to-end path (read_core). `last` hands the choice of the last class,
among the terminal children of the class before it, to the other signal: "nli" under rule "embedding" (the parent
sentence of `model`), "embedding" under rule "product" (the cosine with the class text). `center` takes the mean vector of the train reviews from
every review and class text vector first (src.embed.centred). The review vectors of a whole split are kept in
outputs/new/_shared/embed_<model>_<split>.pt.
The final model uses rule "product" with the DeBERTa NLI model and `hypothesis: parent`; the other rules are earlier trials.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from diag_submission import summarize  # noqa: E402
from nli_scores import resume_ids  # noqa: E402
from src.config import TeacherConfig, load_config, snapshot  # noqa: E402
from src.core import eq7_targets  # noqa: E402
from src.data import Taxonomy, load_corpus  # noqa: E402
from src.keywords import class_phrases, classes_in, phrase_weights, root_phrases, root_vote  # noqa: E402
from src.retrieval import PathIndex, terminal_paths  # noqa: E402
from src.search import (best_below, child_root_path, child_root_path_steps, last_by, mean_path_steps,  # noqa: E402
                        product_path_steps)
from src.submission import write_submission  # noqa: E402
from stage2_product_refill import check_more, saved_scores, score_settings  # noqa: E402
from stage2_submit import is_path  # noqa: E402


def teacher_path(tax: Taxonomy, known: dict[int, float], eq1: list[int] | None, roots: list[int],
                 weight: dict[int, float], vote: int | None, always: bool = False, mean: bool = False):
    """The path of one document as a generator in the manner of src.search.product_path_steps (it yields the class
    ids whose scores it needs). Returns (path, switched): the path product under `roots` (with `mean` the best
    geometric mean over paths of every length; without an `eq1` path, the one of the scores of this run), then,
    when another source points to another root `vote`, the best path under that root: if its second class and
    leaf score higher (the keyword vote), or whenever that root has a 3-class path (`always`, a root given by a
    file)."""
    if mean:
        path = yield from mean_path_steps(tax, known, roots, weight)
    else:
        if eq1 is None:
            eq1 = yield from child_root_path_steps(tax, known, times_root=True)
        path = yield from product_path_steps(tax, known, eq1, roots, weight)
    if vote is None or len(path) != 3 or vote == path[0]:
        return path, False
    now = known[path[1]] * weight.get(path[1], 1.0) * (known[path[2]] * weight.get(path[2], 1.0))
    other = yield from best_below(tax, known, vote, 0.0 if always else now, weight)
    return (other, True) if other else (path, False)


def product_rows(tax: Taxonomy, cfg: TeacherConfig, todo: list[dict], args: argparse.Namespace, stats: dict):
    """The rows of scores.jsonl for `todo`, window by window, under the path product rule and its keyword toggles."""
    from src.nli import MODEL_NAME, NLIScorer, ParentContexts, premise_room, seen_text

    parent = cfg.hypothesis == "parent"
    tree = ParentContexts(tax) if parent else tax      # what the searches walk: classes, or (parent, class) nodes
    cold = cfg.model != MODEL_NAME or parent           # the saved scores are roberta-large-mnli's, by class name
    if cold and (cfg.root_order or cfg.roots != 6):
        raise SystemExit("root_order and roots: 2 read the saved roberta-large-mnli scores; this run has none")
    saved = {d["id"]: {} for d in load_corpus(cfg.split)} if cold else saved_scores(cfg.split, load_corpus(cfg.split))
    for name in cfg.more:
        check_more(ROOT / name, cfg.split, cfg.model, template(cfg))
        with (ROOT / name).open(encoding="utf-8") as f:
            for d in map(json.loads, f):
                saved[d["id"]].update({int(c): v for c, v in d["new"].items()})
    scorer = NLIScorer(tax, device=args.device, batch_size=args.batch_size, model_name=cfg.model,
                       hypotheses=tree.hypotheses if parent else None)
    all_roots = tax.get_roots()
    other_roots: dict[str, dict[int, float]] = {}
    if cfg.root_order:
        check_root_scores(ROOT / cfg.root_order, cfg.split)
        with (ROOT / cfg.root_order).open(encoding="utf-8") as f:
            other_roots = {d["id"]: {int(c): v for c, v in d["sims"].items()} for d in map(json.loads, f)}
    given: dict[str, int] = {}
    if cfg.root_file:
        if cfg.keyword_root:
            raise SystemExit("root_file and keyword_root both name another root; use one")
        record = (ROOT / cfg.root_file).with_name(Path(cfg.root_file).name + ".settings.json")
        if not record.exists() or json.loads(record.read_text(encoding="utf-8")).get("split") != cfg.split:
            raise SystemExit(f"{cfg.root_file} has no settings record for split {cfg.split}")
        with (ROOT / cfg.root_file).open(encoding="utf-8") as f:
            given = {d["id"]: d["root"] for d in map(json.loads, f)}
    if cfg.keyword_bonus:
        phrases = class_phrases(tax)
        room = premise_room(scorer.tokenizer, tax, scorer.hypotheses)
    if cfg.keyword_root:
        spellings, owner = root_phrases(tax)
        df, n_train = phrase_weights([d["text"] for d in load_corpus("train")], spellings)
    if cfg.last == "embedding":                      # reviews of `todo` x classes: the cosine with the class text
        from src.embed import Encoder, class_texts
        encoder = Encoder(cfg.embed_model, args.device, args.batch_size)
        cos = review_vectors(cfg.embed_model, encoder, cfg.split, todo) @ encoder(class_texts(tax)).T
        at = {d["id"]: k for k, d in enumerate(todo)}
    start = time.time()
    for w in range(0, len(todo), args.window):
        window = todo[w:w + args.window]
        known = {d["id"]: dict(saved[d["id"]]) for d in window}
        steps, bonus, votes, result = {}, {}, {}, {}
        for d in window:
            i, s = d["id"], saved[d["id"]]
            # from the document's own saved scores; without them the search finds it from the scores of this run
            eq1 = None if cold else child_root_path(tax, lambda _, s=s: s, times_root=True)
            if cfg.root_order:           # its six root sims, largest first, go to the roots in the other model's order
                order = sorted(all_roots, key=lambda c: (-other_roots[i][c], c))
                known[i].update(zip(order, sorted((s[c] for c in all_roots), reverse=True)))
                stats["top_root_moved"] = stats.get("top_root_moved", 0) + (order[0] != max(all_roots, key=lambda c: (s[c], -c)))
            roots = all_roots if cfg.roots == 6 else sorted(all_roots, key=lambda c: (-s[c], c))[:2]
            bonus[i] = sorted(classes_in(seen_text(scorer.tokenizer, d["text"], room), phrases)) if cfg.keyword_bonus else []
            votes[i] = root_vote(d["text"], spellings, owner, df, n_train) if cfg.keyword_root else given[i] if cfg.root_file else None
            weight = {n: cfg.keyword_bonus for c in bonus[i] for n in (tree.nodes_of(c) if parent else [c])}
            steps[i] = teacher_path(tree, known[i], eq1, roots, weight, votes[i],
                                    always=bool(cfg.root_file), mean=cfg.path_score == "mean")
        text = {d["id"]: d["text"] for d in window}
        waiting = list(steps)
        while waiting:                       # every search runs until it needs scores or ends
            asked: list[tuple[str, int]] = []
            for i in waiting:
                try:
                    asked += [(i, c) for c in next(steps[i])]
                except StopIteration as end:
                    result[i] = end.value
            for (i, c), v in zip(asked, scorer.score_pairs([(text[i], c) for i, c in asked])):
                known[i][c] = v
            waiting = list(dict.fromkeys(i for i, _ in asked))
        for d in window:
            i = d["id"]
            path, switched = result[i]
            path = [tree.class_of(n) for n in path] if parent else path
            if cfg.last == "embedding":
                path = last_by(tax, path, lambda c, k=at[i]: float(cos[k, c]))
            yield {"id": i, "new": {str(c): known[i][c] for c in sorted(known[i].keys() - saved[i].keys())},
                   "path": path, "bonus": bonus[i], "vote": votes[i], "switched": switched}
        stats["pairs"] = scorer.pairs
        print(f"{w + len(window)}/{len(todo)} docs, {scorer.pairs} new pairs, {(time.time() - start) / 60:.1f} min", flush=True)


def template(cfg: TeacherConfig) -> str:
    """The hypothesis sentence that the scores of this run answer (part of what makes two score files comparable)."""
    from src.nli import PARENT_TEMPLATE, TEMPLATE
    return PARENT_TEMPLATE if cfg.hypothesis == "parent" else TEMPLATE


def check_root_scores(path: Path, split: str) -> None:
    """SystemExit unless `path` is a root score file for `split` with the usual
    hypothesis and length. The model may differ, and so may the dtype it was loaded in: only the order of the
    roots is read."""
    record = path.with_name(path.name + ".settings.json")
    old = json.loads(record.read_text(encoding="utf-8")) if record.exists() else None
    want = {k: v for k, v in score_settings(split).items() if k not in ("model", "dtype")}
    if old is None or {k: old.get(k) for k in want} != want:
        raise SystemExit(f"{path} was written with settings {old}, this run needs {want} (any model)")


def read_core(path: Path, ids: list[str], tax: Taxonomy) -> dict[str, list[int]]:
    """The paths of a core.jsonl by document id. It must hold every id of `ids` once and nothing else, each with a
    root-to-end path: a missing, repeated or broken row would otherwise go into the class vectors unseen."""
    with path.open(encoding="utf-8") as f:
        rows = [(d["id"], d["core"]) for d in map(json.loads, f)]
    if sorted(i for i, _ in rows) != sorted(ids):
        raise SystemExit(f"{path} holds {len(rows)} rows ({len({i for i, _ in rows})} ids), not each of the {len(ids)} documents once")
    broken = [i for i, p in rows if not is_path(tax, p)]
    if broken:
        raise SystemExit(f"{path}: {len(broken)} rows are not a root-to-end path, the first is document {broken[0]}")
    return dict(rows)


def retrieval_rows(tax: Taxonomy, todo: list[dict]):
    """The rows of scores.jsonl for `todo` under the retrieval rule (no scores are made)."""
    index = PathIndex(tax, [d["text"] for d in load_corpus("train")])
    for d in todo:
        yield {"id": d["id"], "new": {}, "path": index.best(d["text"]), "bonus": [], "vote": None, "switched": False}


def review_vectors(embed_model: str, encoder, split: str, docs: list[dict]):
    """The vectors of `docs` (rows in their order), read from the split's file when there is one; a whole split
    is saved."""
    import torch

    from src.embed import MAX_TOKENS, PREFIX

    made = {"model": embed_model, "prefix": PREFIX, "max_tokens": MAX_TOKENS}
    file = ROOT / "outputs" / "new" / "_shared" / f"embed_{embed_model.split('/')[-1]}_{split}.pt"
    if file.exists():
        saved = torch.load(file)
        if {k: saved[k] for k in made} != made:
            raise SystemExit(f"{file} was made with {({k: saved[k] for k in made})}, this run uses {made}")
        row = {i: k for k, i in enumerate(saved["ids"])}
        return saved["vecs"][[row[d["id"]] for d in docs]]
    vecs = encoder([d["text"] for d in docs])
    if len(docs) == len(load_corpus(split)):
        torch.save({**made, "ids": [d["id"] for d in docs], "vecs": vecs}, file)
    return vecs


def nli_last_rows(tax: Taxonomy, cfg: TeacherConfig, todo: list[dict], paths: list[list[int]], args: argparse.Namespace,
                  stats: dict):
    """The rows of scores.jsonl for `todo` when the last class of each of `paths` is chosen again by the parent
    sentence (`last: nli`): the terminal children of the class before the last are scored (the scores of the `more`
    files count as saved) and the highest takes the place of the last class. One candidate: nothing is scored."""
    from src.nli import NLIScorer, ParentContexts
    from src.search import terminal_children

    tree = ParentContexts(tax)
    saved: dict[str, dict[int, float]] = {d["id"]: {} for d in todo}
    for name in cfg.more:
        check_more(ROOT / name, cfg.split, cfg.model, template(cfg))
        with (ROOT / name).open(encoding="utf-8") as f:
            for d in map(json.loads, f):
                if d["id"] in saved:
                    saved[d["id"]].update({int(c): v for c, v in d["new"].items()})
    scorer = NLIScorer(tax, device=args.device, batch_size=args.batch_size, model_name=cfg.model, hypotheses=tree.hypotheses)
    start = time.time()
    for w in range(0, len(todo), args.window):
        window = list(zip(todo[w:w + args.window], paths[w:w + args.window]))
        node = {d["id"]: {c: tree.node[(p[-2], c)] for c in kids} if len(kids := terminal_children(tax, p[-2])) > 1 else {}
                for d, p in window}
        asked = [(d["id"], n) for d, _ in window for n in node[d["id"]].values() if n not in saved[d["id"]]]
        text = {d["id"]: d["text"] for d, _ in window}
        new: dict[str, dict[int, float]] = {d["id"]: {} for d, _ in window}
        for (i, n), v in zip(asked, scorer.score_pairs([(text[i], n) for i, n in asked])):
            new[i][n] = v
        for d, p in window:
            i = d["id"]
            score = saved[i] | new[i]
            yield {"id": i, "new": {str(n): v for n, v in sorted(new[i].items())},
                   "path": last_by(tax, p, lambda c, i=i: score[node[i][c]]), "bonus": [], "vote": None, "switched": False}
        stats["pairs"] = scorer.pairs
        print(f"{w + len(window)}/{len(todo)} docs, {scorer.pairs} new pairs, {(time.time() - start) / 60:.1f} min", flush=True)


def embedding_rows(tax: Taxonomy, cfg: TeacherConfig, todo: list[dict], args: argparse.Namespace, stats: dict):
    """The rows of scores.jsonl for `todo` under the embedding rule (no scores are made, but for `last: nli`)."""
    from src import enrich
    from src.embed import Encoder, best_paths, centred, class_texts, paths_by_cosine

    encoder = Encoder(cfg.embed_model, args.device, args.batch_size)
    mean = None                                                   # `center`: the vector taken from every vector

    def vectors(split: str, docs: list[dict]):
        vecs = review_vectors(cfg.embed_model, encoder, split, docs)
        return vecs if mean is None else centred(vecs, mean)

    class_vecs = encoder(class_texts(tax))
    if cfg.center or cfg.class_vectors != "text":
        train = load_corpus("train")
        tokens = {d["id"]: enrich.words(d["text"]) for d in train}
        in_test = {" ".join(enrich.words(d["text"])) for d in load_corpus("test")}
        text = {d["id"]: " ".join(tokens[d["id"]]) for d in train}
        pool = [k for k, d in enumerate(train) if text[d["id"]] not in in_test]              # no copy of a test review
    if cfg.center:
        mean = review_vectors(cfg.embed_model, encoder, "train", train)[pool].mean(0)
        class_vecs = centred(class_vecs, mean)
        stats["center"] = {"train_reviews_in_the_mean": len(pool), "length_of_the_mean_vector": round(mean.norm().item(), 4)}
    if cfg.class_vectors != "text":
        if cfg.split != "test" and cfg.class_vectors == "corpus":
            raise SystemExit("class vectors with corpus terms are built for the test sheet; train paths need the 5-fold "
                             "procedure, which is not built")
        core = read_core(ROOT / cfg.core, [d["id"] for d in train], tax)
        paths = {train[k]["id"]: core[train[k]["id"]] for k in pool}
        if cfg.class_vectors == "corpus":
            mined = enrich.mine_terms(tax, tokens, paths)
            docs = enrich.evidence(tokens, paths, enrich.class_terms(tax, mined))
        else:                                                     # "reviews": no terms, every review of the class
            mined, docs = {c: [] for c in tax.id2raw}, enrich.members(paths)
        row, train_vecs = {d["id"]: k for k, d in enumerate(train)}, vectors("train", train)
        sums = enrich.class_sums(class_vecs, train_vecs, row, docs)
        class_vecs = enrich.class_vectors(class_vecs, train_vecs, row, docs)
        stats["class_vecs"] = class_vecs
        assigned = Counter(c for p in paths.values() for c in p)
        stats["class_detail"] = {str(c): {"assigned": assigned[c], "evidence": len(docs.get(c, [])),
                                          "corpus_terms": [" ".join(t) for t in mined[c]]} for c in sorted(tax.id2raw)}
        stats["embedding"] = {"train_reviews_used": len(paths), "train_reviews_left_out_as_test_copies": len(train) - len(pool),
                              "classes_with_corpus_terms": sum(bool(v) for v in mined.values()),
                              "classes_without_corpus_terms": sum(not v for v in mined.values()),
                              "classes_without_evidence": sum(not docs.get(c) for c in tax.id2raw),
                              "evidence_pairs": sum(map(len, docs.values()))}
    if cfg.split == "train" and cfg.class_vectors == "reviews":
        # a train review is among the evidence of its own classes: it is scored with every pool review of its text
        # (itself included) taken out of those classes. A copy of a test review is in no class vector.
        same: dict[str, list[int]] = {}
        for k in pool:
            same.setdefault(text[train[k]["id"]], []).append(k)
        rows = [row[d["id"]] for d in todo]
        groups = [same.get(text[train[r]["id"]], []) for r in rows]
        cos = enrich.cosines_without_own_text(sums, train_vecs, rows, groups, {k: core[train[k]["id"]] for k in pool})
        paths = paths_by_cosine(cos, terminal_paths(tax))
        stats["embedding"] |= {"texts_in_the_vectors": len(same), "texts_with_copies": sum(len(v) > 1 for v in same.values()),
                               "reviews_with_a_copy": sum(len(v) for v in same.values() if len(v) > 1),
                               "scored_outside_the_vectors": sum(not g for g in groups)}
    else:
        paths = best_paths(vectors(cfg.split, todo), class_vecs, terminal_paths(tax))
    if cfg.last == "nli":
        del encoder                                               # the NLI model takes its place on the device
        yield from nli_last_rows(tax, cfg, todo, paths, args, stats)
        return
    for d, path in zip(todo, paths):
        yield {"id": d["id"], "new": {}, "path": path, "bonus": [], "vote": None, "switched": False}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config", type=Path)
    ap.add_argument("--limit", type=int, help="only the first N documents (a sample, into _smoke)")
    ap.add_argument("--ids-file", type=Path, help="only these document ids, one per line (a sample, into _smoke)")
    ap.add_argument("--window", type=int, default=512, help="documents searched together")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-gpu-gb", type=float, help="cap this process's GPU memory")
    args = ap.parse_args()

    import torch

    cfg: TeacherConfig = load_config(args.config, TeacherConfig)
    if cfg.rule not in ("product", "retrieval", "embedding"):
        sys.exit(f"unknown rule {cfg.rule!r}")
    if cfg.path_score not in ("product", "mean"):
        sys.exit(f"unknown path_score {cfg.path_score!r}")
    if cfg.hypothesis not in ("name", "parent") or cfg.class_vectors not in ("text", "corpus", "reviews"):
        sys.exit(f"unknown hypothesis {cfg.hypothesis!r} or class_vectors {cfg.class_vectors!r}")
    if (cfg.last, cfg.rule) not in (("", cfg.rule), ("nli", "embedding"), ("embedding", "product")) or (
            cfg.last == "nli" and cfg.hypothesis != "parent"):
        sys.exit(f"last: {cfg.last!r} goes with rule embedding and hypothesis parent (nli) or with rule product (embedding)")
    run_name = args.config.stem
    sample = args.limit is not None or args.ids_file is not None
    run_dir = ROOT / "outputs" / "new" / ("_smoke" if sample else "") / run_name
    plan = ROOT / "docs" / "experiments" / f"{run_name}.md"
    if not sample and not plan.exists():
        sys.exit(f"write docs/experiments/{run_name}.md first: purpose, change, criteria")
    if args.max_gpu_gb and args.device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(args.max_gpu_gb / total)

    tax = Taxonomy.load()
    docs = load_corpus(cfg.split)
    if args.ids_file:
        wanted = set(args.ids_file.read_text(encoding="utf-8").split())
        docs = [d for d in docs if d["id"] in wanted]
    docs = docs[:args.limit]

    out = run_dir / "scores.jsonl"
    # these settings were added after the first runs: left out of the record at their default, so that those runs
    # can resume
    late = {"root_file": "", "path_score": "product", "hypothesis": "name", "embed_model": TeacherConfig().embed_model,
            "class_vectors": "text", "core": "", "last": "", "center": False}
    done = resume_ids(out, {**score_settings(cfg.split, cfg.model, template(cfg)),
                            **{k: v for k, v in snapshot(cfg).items() if not (k in late and v == late[k])}})
    if not sample and not (run_dir / "plan_at_start.md").exists():
        shutil.copyfile(plan, run_dir / "plan_at_start.md")
    todo = [d for d in docs if d["id"] not in done]
    print(f"run={run_name} {len(todo)} documents to do ({len(done)} already in {out})", flush=True)

    start, stats = time.time(), {"pairs": 0}
    with out.open("a", encoding="utf-8") as f:
        made = {"retrieval": lambda: retrieval_rows(tax, todo), "embedding": lambda: embedding_rows(tax, cfg, todo, args, stats),
                "product": lambda: product_rows(tax, cfg, todo, args, stats)}[cfg.rule]()
        for n, row in enumerate(made):
            f.write(json.dumps(row) + "\n")
            if n % args.window == args.window - 1:
                f.flush()

    with out.open(encoding="utf-8") as f:
        rows = {d["id"]: d for d in map(json.loads, f)}
    ids = [d["id"] for d in docs]
    if rows.keys() != set(ids):
        raise ValueError(f"{out} holds {len(rows)} documents, this run {len(ids)}")
    paths = [rows[i]["path"] for i in ids]
    record = {
        "stage": "teacher", "run": run_name, "date": time.strftime("%Y-%m-%d %H:%M"),
        "git": {"commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
                "uncommitted": subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts", "configs"], cwd=ROOT,
                                              capture_output=True, text=True).stdout.splitlines()},
        "config": snapshot(cfg), "overrides": json.loads(args.config.read_text(encoding="utf-8")),
        "model": {"product": cfg.model, "embedding": cfg.embed_model}.get(cfg.rule), "device": args.device, "documents": len(ids), "sample": sample,
        "new_pairs_in_file": sum(len(rows[i]["new"]) for i in ids),
        "this_call": {"documents": len(todo), "new_pairs": stats["pairs"], "seconds": round(time.time() - start, 1)},
        "top_root_moved_by_root_order": stats.get("top_root_moved"), "embedding": stats.get("embedding"),
        "center": stats.get("center"),
        "keywords": {"documents_with_a_bonus_class": sum(bool(rows[i]["bonus"]) for i in ids),
                     "documents_with_a_root_vote": sum(rows[i]["vote"] is not None for i in ids),
                     "paths_moved_to_the_voted_root": sum(rows[i]["switched"] for i in ids)},
        "checks": {"not_a_path": sum(not is_path(tax, p) for p in paths),
                   "labels_per_row": dict(sorted(Counter(map(len, paths)).items()))},
        "diagnostics": summarize(paths, tax),
    }
    if args.device == "cuda" and cfg.rule != "retrieval":
        record["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    if record["checks"]["not_a_path"]:
        raise ValueError(f"{record['checks']['not_a_path']} rows are not a root-to-leaf path; nothing written")
    if not sample and cfg.split == "test":
        write_submission(run_dir / "submission.csv", ids, paths)
        shutil.copyfile(run_dir / "submission.csv", ROOT / "submission" / f"{run_name}.csv")
    if not sample and cfg.split == "train":
        with (run_dir / "core.jsonl").open("w", encoding="utf-8") as f:
            for i, p in zip(ids, paths):
                f.write(json.dumps({"id": i, "core": p}) + "\n")
        targets = [eq7_targets(tax, p, exclude="frontier") for p in paths]
        record["targets"] = {"core_pairs": sum(map(len, paths)), "frontier_positive": sum(len(t[0]) for t in targets),
                             "frontier_excluded": sum(len(t[1]) for t in targets)}
    if "class_detail" in stats:
        (run_dir / "class_vectors.json").write_text(json.dumps(stats["class_detail"], ensure_ascii=False, indent=1) + "\n",
                                                    encoding="utf-8")
        if not sample:                       # the vectors themselves (by class id): the predictor, if this form is kept
            torch.save(stats["class_vecs"], run_dir / "class_vectors.pt")
    (run_dir / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in record.items() if k != "diagnostics"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
