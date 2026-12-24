"""LLM-written reviews for every terminal path of the taxonomy: all 511 paths, five reviews in one call, two real
reviews in the prompt as style examples, and a comparison without them on some paths.

The result is in this repo (outputs/llm/path_reviews.jsonl). This script is kept as the record of the prompt: it picks the style
examples with two result files of an earlier version of the project (teacher_e5_mean_parent_train, pool_openings) that are not included.

    python scripts/llm_path_reviews.py --pilot      30 paths first, to check the prompt
    python scripts/llm_path_reviews.py              all 511 paths, then 40 paths without examples
    python scripts/llm_path_reviews.py --no-calls   the plan of the calls only

One call = one path: the model sees the path by its names, the other categories under the same parent (the
products must not fit those better), and two real train reviews of other products under the same top-level category
as examples of the format (a review of this corpus opens with the product title, in lower case, with the
punctuation set off by spaces). It returns five reviews of five different products. No corpus review is labelled by
the model. Every call goes through src/llm.py (ledger "pipeline": the reviews are meant to enter the teacher's class
vectors and the student's training documents): purpose "path_reviews" (511) and "path_reviews_plain" (40, the same
prompt without the examples).

Fixed before any call (seeds in the code):
  examples   two train reviews the teacher puts under the same top-level category with a gap between its best and
             second path in the upper quarter, not under the parent of the path's last class (a path of two classes:
             not on that last class); their first 80 words
  pilot      10 paths whose last class the teacher's train paths end on 0 times, 10 on 1 to 29 times, 10 on more
  plain      20 paths of the first kind and 20 others, drawn apart from the pilot
Writes outputs/llm/path_reviews.jsonl: one line per call with the path, the example ids and the five reviews.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import llm  # noqa: E402
from src.data import Taxonomy, load_corpus  # noqa: E402
from src.retrieval import terminal_paths  # noqa: E402

NEW = ROOT / "outputs" / "new"
SEED = 143825
REVIEWS = 5
SYSTEM = ("You write synthetic customer reviews for a research data set on product categories. Use only the category "
          "information and the format examples supplied. Return only the specified JSON object.")
USER = ("Category path of an online store, from the top-level category down to the most specific category:\n{path}\n"
        "{others}"
        "Write five customer reviews of five different products that belong in the most specific category of this path. "
        "Each review opens with the product title (brand, product name, and a size or variant where natural) and goes "
        "straight on with what the customer says about that product, 40 to 120 words in all. Write in lower case with "
        "the punctuation set off by spaces{as_examples}. Make the five products, the customers and their opinions differ "
        "from one another, some pleased and some not. Do not name the categories unless a customer naturally would.\n"
        "{examples}"
        "Return a JSON object with the keys review_1 to review_5.")
SCHEMA = {"type": "object", "additionalProperties": False, "required": [f"review_{k}" for k in range(1, REVIEWS + 1)],
          "properties": {f"review_{k}": {"type": "string"} for k in range(1, REVIEWS + 1)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--no-calls", action="store_true")
    args = ap.parse_args()
    tax = Taxonomy.load()
    train = load_corpus("train")
    paths = terminal_paths(tax)
    name = tax.class_name

    # ---- what the plan of the calls reads from the teacher: how often a leaf is taught, where the sure reviews are ---
    with (NEW / "teacher_e5_mean_parent_train" / "core.jsonl").open(encoding="utf-8") as f:
        taught = [json.loads(line)["core"] for line in f]
    times = Counter(p[-1] for p in taught)
    top = torch.load(NEW / "pool_openings" / "scores.pt")["plain"][:len(train)].topk(2, dim=1).values
    gap = (top[:, 0] - top[:, 1]).tolist()
    sure = sorted(gap)[3 * len(gap) // 4]
    by_root: dict[int, list[int]] = {}
    for k, p in enumerate(taught):
        if gap[k] >= sure:
            by_root.setdefault(p[0], []).append(k)

    def examples(path: tuple[int, ...]) -> list[int]:
        apart = path[-2] if len(path) > 2 else path[-1]      # a path of two classes: its parent is the top level itself
        pool = [k for k in by_root[path[0]] if apart not in taught[k]]
        return random.Random(f"{SEED} examples {path}").sample(pool, 2)

    kind = {p: "never" if times[p[-1]] == 0 else "few" if times[p[-1]] < 30 else "many" for p in paths}
    order = random.Random(SEED).sample(paths, len(paths))
    pilot = [p for k in ("never", "few", "many") for p in [q for q in order if kind[q] == k][:10]]
    rest = [p for p in order if p not in pilot]
    plain = [q for q in rest if kind[q] == "never"][:20] + [q for q in rest if kind[q] != "never"][:20]
    calls = [("path_reviews", p) for p in (pilot if args.pilot else pilot + rest)]
    if not args.pilot:
        calls += [("path_reviews_plain", p) for p in plain]
    print(json.dumps({"paths": len(paths), "by_times_taught": dict(Counter(kind.values())), "pilot": len(pilot),
                      "plain": len(plain), "calls": dict(Counter(purpose for purpose, _ in calls))}, ensure_ascii=False))
    if args.no_calls:
        return

    answer_format = {"type": "json_schema", "json_schema": {"name": "path_reviews", "strict": True, "schema": SCHEMA}}
    rows = []
    for purpose, path in calls:
        others = [name(c) for c in tax.get_children(path[-2]) if c != path[-1]]
        shown = examples(path) if purpose == "path_reviews" else []
        user = USER.format(
            path=" > ".join(map(name, path)),
            others=f"Other categories under \"{name(path[-2])}\" (the products must not fit one of these better): {'; '.join(others)}\n" if others else "",
            as_examples=" , as in the examples" if shown else "",
            examples="".join(f"Example {n} (a real review of another product; it shows the format only): "
                             f"{json.dumps(' '.join(train[k]['text'].split()[:80]))}\n" for n, k in enumerate(shown, 1)))
        answer = json.loads(llm.ask(purpose, " ".join(map(str, path)), [{"role": "system", "content": SYSTEM},
                                                                         {"role": "user", "content": user}],
                                    ledger="pipeline", limit=len(paths) if purpose == "path_reviews" else len(plain),
                                    max_tokens=1300, temperature=0.7, response_format=answer_format))
        rows.append({"purpose": purpose, "path": list(path), "names": " > ".join(map(name, path)), "times_taught": times[path[-1]],
                     "examples": [train[k]["id"] for k in shown], "reviews": [answer[f"review_{k}"] for k in range(1, REVIEWS + 1)]})
    out = ROOT / "outputs" / "llm" / "path_reviews.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    words = [len(r.split()) for row in rows for r in row["reviews"]]
    print(json.dumps({"calls": len(rows), "reviews": len(words), "words_min_median_max": [min(words), sorted(words)[len(words) // 2], max(words)],
                      "usage": llm.usage()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
