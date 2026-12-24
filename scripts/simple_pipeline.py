"""The parts every configuration shares (first labels, the neighbour rule, student inputs, answers) and the simplest configuration:
first labels -> one E5 labels the test reviews -> bert-base + class table -> answers. The final model uses these parts through
scripts/label_forms.py (form `ownkept`) and scripts/both_ways.py.

    python scripts/simple_pipeline.py first   <name>            # CPU, about 2 minutes
    python scripts/run.py configs/stage3_<name>_e5_s1.json      # GPU, 40 minutes
    python scripts/simple_pipeline.py relabel <name>            # CPU
    python scripts/run.py configs/stage3_<name>_s1.json         # GPU, 22 minutes (and s2, s3)
    python scripts/simple_pipeline.py answer  <name>            # CPU

The one neighbour rule, in all three steps: 3/4 of a review's own + 1/4 of the mean of the five nearest reviews (cosine of
the E5 vectors, the review itself left out).

first    a class vector = class text + the train and test reviews whose NLI path holds the class + the LLM-written reviews
         with as much weight. A review (its vector after the neighbour rule; the reviews of its own text are taken out of
         the sums) gets the terminal path with the highest mean cosine, and soft = 1/2 the path + 1/2 the softmax over the
         paths. Writes the E5 student's inputs: the train reviews and the written reviews (these with their own path as 0 / 1).
relabel  the test reviews get the E5 student's probabilities p after the neighbour rule: path = the terminal path with the
         highest mean p, soft = 1/2 the path + 1/2 p. The train reviews keep their first labels.
answer   p of the final model after the neighbour rule; the two most probable classes, the third when p >= 0.5.

scripts/run.py wants a note docs/experiments/<run>.md for every run; `first` stops when the name is taken.

Inputs made before: the NLI paths (scripts/teacher.py: outputs/new/teacher_deberta_parent_{train,test}), the written reviews
(outputs/llm/path_reviews.jsonl) and the E5 vectors (scripts/embed_texts.py).
Writes outputs/new/labels_<name>/, the documents with their texts in outputs/new/_shared/ (git-ignored) and
configs/stage3_<name>_*.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import enrich  # noqa: E402
from src.data import Taxonomy, load_corpus  # noqa: E402
from src.retrieval import terminal_paths  # noqa: E402
from src.submission import read_submission, select_labels, write_submission  # noqa: E402
from src.train import path_matrix, targets  # noqa: E402

NEW, LLM, SHARED = ROOT / "outputs" / "new", ROOT / "outputs" / "llm", ROOT / "outputs" / "new" / "_shared"
NEIGHBOURS, SHARE = 5, 0.25
TEMPERATURE = 0.0019462169133161252     # of the softmax over the paths: median of (best - second best) / log 3 over the train
#                                         reviews under an earlier version of the first labels. Kept since
E5 = {"doc_encoder": "intfloat/e5-large-v2", "doc_prefix": "query: ", "max_len_doc": 512, "micro_batch": 8}
SETTINGS = {"exclude_children": "none", "core_parents": "negative", "class_encoder": "table", "lr_bert": 2e-05, "lr_schedule": "warmup_linear"}
SEEDS = (1, 2, 3)                       # of the final model; one seed makes one answer sheet, three measure the method

tax = Taxonomy.load()
paths = terminal_paths(tax)
member = path_matrix(paths, len(tax.id2raw))
mean = (member / member.sum(1, keepdim=True)).T


def vectors(split: str) -> torch.Tensor:
    blob = torch.load(SHARED / f"embed_e5-large-v2_{split}.pt")
    if blob["ids"] != [d["id"] for d in load_corpus(split)]:
        raise SystemExit(f"the E5 vectors of {split} are not in the order of the corpus")
    return blob["vecs"].float()


def with_neighbours(x: torch.Tensor, vecs: torch.Tensor) -> torch.Tensor:
    """Equal cosines: the lower row first."""
    near = []
    for a in range(0, len(vecs), 2000):
        top = (vecs[a:a + 2000] @ vecs.T).topk(250, dim=1)
        for k, (js, ss) in enumerate(zip(top.indices.tolist(), top.values.tolist()), start=a):
            near.append([j for _, j in sorted((-s, j) for j, s in zip(js, ss)) if j != k][:NEIGHBOURS])
    return (1 - SHARE) * x + SHARE * x[torch.tensor(near)].mean(1)


def predicted(run: str) -> torch.Tensor:
    """The class probabilities of the test reviews by a finished run of the present config, after the neighbour rule."""
    record, p = json.loads((NEW / run / "run.json").read_text(encoding="utf-8")), torch.load(NEW / run / "probs_test.pt").float()
    if record["status"] != "done" or record["overrides"] != json.loads((ROOT / "configs" / f"{run}.json").read_text(encoding="utf-8")):
        raise SystemExit(f"{run} did not finish or ran with another config")
    if p.shape != (len(load_corpus("test")), len(tax.id2raw)) or not torch.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise SystemExit(f"{run}: not one probability for every test review and class")
    return with_neighbours(p, vectors("test"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def student(run: str, out: Path, tag: str, n: int, docs: list[dict], soft: torch.Tensor, **settings) -> dict:
    """Write what scripts/run.py reads: the first n documents are train reviews, the others `extra_docs`."""
    ids, cores, seeds, settings = [d["id"] for d in docs], [d["core"] for d in docs], settings.pop("seeds"), {**SETTINGS, **settings}
    y, mask = targets(tax, cores, exclude=settings["exclude_children"], parents=settings["core_parents"])
    if len(set(ids)) != len(soft) or len(ids) != len(soft) or not torch.isfinite(soft).all() or soft.min() < 0 or soft.max() > 1 or (not settings.get("soft_targets_free") and (((soft >= 0.5) != (y == 1)) & (mask > 0)).any()):
        raise SystemExit("a soft target is not a number in 0 .. 1 or on the other side of 0.5")
    files = {"core": out / "core.jsonl", "soft_targets": out / f"{tag}_soft_targets.pt", "extra_docs": SHARED / f"{out.name}_{tag}_docs.jsonl"}
    known = {d["id"]: d["core"] for d in docs[:n]}
    write_jsonl(files["core"], [{"id": d["id"], "core": known.get(d["id"], [])} for d in load_corpus("train")])     # [] = not learned
    write_jsonl(files["extra_docs"], docs[n:])
    torch.save({"ids": ids, "target": soft}, files["soft_targets"])
    want = {"core_pairs": sum(map(len, cores)), "positive": int(y.sum()), "excluded": int((1 - mask).sum()),
            "paths_sha256": hashlib.sha256("".join(f"{i}:{','.join(map(str, c))}\n" for i, c in zip(ids, cores)).encode()).hexdigest(),
            "labels_sha256": digest(y), "mask_sha256": digest(mask), "soft_sha256": digest(soft)}
    for s in seeds:
        cfg = {"seed": s, **{k: f.relative_to(ROOT).as_posix() for k, f in files.items()}, **settings, "expect_targets": want}
        (ROOT / "configs" / f"{run}_s{s}.json").write_text(json.dumps(cfg) + "\n", encoding="utf-8")
    return want


def written_reviews() -> list[dict]:
    return [r for r in read_jsonl(LLM / "path_reviews.jsonl") if r["purpose"] == "path_reviews"]


def written_docs() -> tuple[list[dict], torch.Tensor]:
    """The written reviews as documents, and their own paths as 0 / 1."""
    docs = [{"id": f"written:{'-'.join(map(str, r['path']))}:{k}", "text": t, "core": r["path"]} for r in written_reviews() for k, t in enumerate(r["reviews"], 1)]
    return docs, member[[paths.index(tuple(d["core"])) for d in docs]]


def first_labels() -> tuple[list[dict], torch.Tensor]:
    """The train reviews, then the test reviews (`test:` before the id), with the path of the first teacher; their soft values."""
    train, test = load_corpus("train"), load_corpus("test")
    docs, vecs = train + test, torch.cat([vectors("train"), vectors("test")])
    nli = {r["id"]: r["core"] for r in read_jsonl(NEW / "teacher_deberta_parent_train" / "core.jsonl")}
    sheet, by_classes = read_submission(NEW / "teacher_deberta_parent_test" / "submission.csv"), {frozenset(p): p for p in paths}
    evidence = [list(nli[d["id"]]) for d in train] + [list(by_classes[frozenset(sheet[d["id"]])]) for d in test]

    blob = torch.load(LLM / "path_reviews_vecs.pt")
    at, sums = {t: k for k, t in enumerate(blob["texts"])}, torch.load(SHARED / "class_text_e5-large-v2.pt")
    extra, n_extra, count = torch.zeros_like(sums), torch.zeros(len(sums)), torch.ones(len(sums))
    for r in written_reviews():
        v = blob["vecs"][[at[t] for t in r["reviews"]]].sum(0)
        for c in r["path"]:
            extra[c] += v
            n_extra[c] += len(r["reviews"])
    for k, p in enumerate(evidence):
        sums[p] += vecs[k]
        count[p] += 1
    same: dict[tuple, list[int]] = defaultdict(list)
    text = [tuple(enrich.words(d["text"])) for d in docs]
    for k, t in enumerate(text):
        same[t].append(k)
    score = enrich.cosines_without_own_text(sums + extra * (count / n_extra.clamp(min=1))[:, None], vecs, list(range(len(docs))),
                                            [same[t] for t in text], dict(enumerate(evidence)), with_neighbours(vecs, vecs)) @ mean
    best = score.max(dim=1)
    soft = (0.5 * member[best.indices] + 0.5 * torch.softmax((score - best.values[:, None]) / TEMPERATURE, dim=1) @ member).clamp_(0, 1)
    rows = [{"id": i, "text": d["text"], "core": list(paths[j])} for i, d, j in
            zip([d["id"] for d in train] + [f"test:{d['id']}" for d in test], docs, best.indices.tolist())]
    return rows, soft


def first(name: str, out: Path) -> dict:
    out.mkdir()
    n, (rows, soft), (more, own) = len(load_corpus("train")), first_labels(), written_docs()
    write_submission(out / "first_test.csv", [d["id"] for d in load_corpus("test")], [d["core"] for d in rows[n:]])
    return {"e5": student(f"stage3_{name}_e5", out, "e5", n, rows[:n] + more, torch.cat([soft[:n], own]), seeds=[1], **E5)}


def relabel(name: str, out: Path) -> dict:
    train, test = load_corpus("train"), load_corpus("test")
    n, rows, blob, p = len(train), read_jsonl(out / "core.jsonl"), torch.load(out / "e5_soft_targets.pt"), predicted(f"stage3_{name}_e5_s1")
    if not [d["id"] for d in train] == [r["id"] for r in rows] == blob["ids"][:n]:
        raise SystemExit("the first labels are not in the order of the train corpus")
    best = (p @ mean).argmax(dim=1)
    docs = [{**d, "core": r["core"]} for d, r in zip(train, rows)]
    docs += [{"id": f"test:{d['id']}", "text": d["text"], "core": list(paths[j])} for d, j in zip(test, best.tolist())]
    write_submission(out / "relabel_test.csv", [d["id"] for d in test], select_labels(p))
    return {"final": student(f"stage3_{name}", out, "final", n, docs, torch.cat([blob["target"][:n], 0.5 * member[best] + 0.5 * p]), seeds=SEEDS)}


def answer(name: str, out: Path) -> dict:
    for s in SEEDS:
        write_submission(NEW / f"stage3_{name}_s{s}" / "one_rule.csv", [d["id"] for d in load_corpus("test")], select_labels(predicted(f"stage3_{name}_s{s}")))
    return {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["first", "relabel", "answer"])
    ap.add_argument("name")
    args = ap.parse_args()
    out = NEW / f"labels_{args.name}"
    record = {"first": first, "relabel": relabel, "answer": answer}[args.step](args.name, out)
    if record:
        f = out / "labels.json"
        f.write_text(json.dumps({**(json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}), **record}, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
