# Run notes

`scripts/teacher.py` and `scripts/run.py` start a run only when `docs/experiments/<run name>.md` exists: purpose and setting are written down before the result is known. The notes here cover the final pipeline. For another run, add a note with its name.

- `stage3_` is the prefix of every classifier run, `back` / `forth` the direction of the labelling (test -> train / train -> test), `_s1` the seed.
- "Public" is the Kaggle public score, "whole test" the score on all 19,658 test reviews, computed after the model was fixed.
