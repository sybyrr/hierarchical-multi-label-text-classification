"""Read the task data: the class taxonomy, the class keywords and the two corpora.

Facts about the data: 531 classes, 568 parent -> child edges, 6 roots, 25 classes with two
parents (the taxonomy is a DAG, not a tree), train 29,487 and test 19,658 documents.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLITS = ("train", "test")


def _lines(path: Path) -> list[str]:
    """Non-empty lines without the line end (the data files use CRLF)."""
    with path.open(encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f if line.strip()]


class Taxonomy:
    """Classes and parent -> child edges.

    Parent and child lists keep the file order.
    """

    def __init__(self, names: list[str], edges: list[tuple[int, int]]) -> None:
        self.id2raw = dict(enumerate(names))                       # 0 -> "grocery_gourmet_food"
        self.id2name = {c: raw.replace("_", " ").strip() for c, raw in self.id2raw.items()}
        self.edges = edges
        self.parents: dict[int, list[int]] = {c: [] for c in self.id2raw}
        self.children: dict[int, list[int]] = {c: [] for c in self.id2raw}
        for p, c in edges:
            self.parents[c].append(p)
            self.children[p].append(c)
        self.roots = [c for c in self.id2raw if not self.parents[c]]
        self.depth_min, self.depth_max = self._depths()
        self.max_depth = max(self.depth_max.values())

    @classmethod
    def load(cls, data_dir: Path = DATA_DIR) -> Taxonomy:
        """classes.txt rows are `<id>\\t<name>` with ids 0..n-1 in order; class_hierarchy.txt rows are `<parent>\\t<child>`."""
        names = []
        for i, line in enumerate(_lines(data_dir / "classes.txt")):
            cid, name = line.split("\t")
            if int(cid) != i:
                raise ValueError(f"classes.txt row {i} has id {cid}")
            names.append(name.strip())
        edges = [(int(p), int(c)) for p, c in (line.split() for line in _lines(data_dir / "class_hierarchy.txt"))]
        return cls(names, edges)

    def _depths(self) -> tuple[dict[int, int], dict[int, int]]:
        """Shortest and longest root -> class path, a root being depth 1. A class with two parents can sit
        at two depths. Visits classes in topological order, so a cycle in the edges raises."""
        waiting = {c: len(ps) for c, ps in self.parents.items()}
        shallow = {c: 1 for c in self.roots}
        deep = dict(shallow)
        queue, visited = deque(self.roots), 0
        while queue:
            p = queue.popleft()
            visited += 1
            for c in self.children[p]:
                shallow[c] = min(shallow.get(c, shallow[p] + 1), shallow[p] + 1)
                deep[c] = max(deep.get(c, 0), deep[p] + 1)
                waiting[c] -= 1
                if waiting[c] == 0:
                    queue.append(c)
        if visited != len(self.id2raw):
            raise ValueError("class_hierarchy.txt has a cycle")
        return shallow, deep

    def class_name(self, cid: int) -> str:
        return self.id2name[cid]

    def get_parents(self, cid: int) -> list[int]:
        return self.parents[cid]

    def get_children(self, cid: int) -> list[int]:
        return self.children[cid]

    def get_roots(self) -> list[int]:
        return list(self.roots)

    def get_siblings(self, cid: int) -> list[int]:
        """Classes sharing a parent with `cid`, ascending. The roots are siblings of one another under the
        virtual root above the taxonomy, so a root's Eq. 2 rivals are the other roots."""
        if not self.parents[cid]:
            return [r for r in self.roots if r != cid]
        return sorted({s for p in self.parents[cid] for s in self.children[p] if s != cid})


def load_corpus(split: str, data_dir: Path = DATA_DIR) -> list[dict[str, str]]:
    """`<split>_corpus.txt` rows `<id>\\t<text>` -> [{"split", "id", "text"}] in file order.

    Train and test ids both start at 0, so a document is identified by (split, id), never by the id alone.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    docs = []
    for line in _lines(data_dir / f"{split}_corpus.txt"):
        pid, text = line.split("\t", 1)
        docs.append({"split": split, "id": pid, "text": text})
    return docs


def load_keywords(tax: Taxonomy, data_dir: Path = DATA_DIR) -> tuple[dict[int, str], dict[int, list[str]]]:
    """class_related_keywords.txt rows `<class name>:<keywords>` -> (raw text after the colon, parsed list) by class id.

    Parsing rule: split the raw text on ","; strip each piece; drop empty pieces; keep underscores.
    527 classes parse to 10 keywords. Four (cameras_camcorders, gourmet_gifts, standard, teethers) have no comma:
    their text is one underscore-joined string whose keyword boundaries cannot be recovered, so they parse to a
    single piece. The raw text is returned so that a later experiment can choose another rule for them.
    """
    raw2id = {raw: c for c, raw in tax.id2raw.items()}
    raw: dict[int, str] = {}
    for line in _lines(data_dir / "class_related_keywords.txt"):
        name, text = line.split(":", 1)
        raw[raw2id[name]] = text
    parsed = {c: [k.strip() for k in text.split(",") if k.strip()] for c, text in raw.items()}
    return raw, parsed
