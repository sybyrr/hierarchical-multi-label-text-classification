"""The answer sheet one_rule.csv (neighbour rule, top two + the third at 0.5) of finished runs: one_rule.py <run> [<run> ...]"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import simple_pipeline as sp  # noqa: E402
from src.data import load_corpus  # noqa: E402
from src.submission import select_labels, write_submission  # noqa: E402

ids = [d["id"] for d in load_corpus("test")]
for run in sys.argv[1:]:
    write_submission(sp.NEW / run / "one_rule.csv", ids, select_labels(sp.predicted(run)))
    print("wrote", run)
