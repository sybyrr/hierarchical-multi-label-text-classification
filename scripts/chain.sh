#!/bin/bash
# One round of both-way labelling as one job: an E5 learns the test labels -> labels train -> an E5 learns them -> labels test
# -> final BERT(s) -> answer sheets. The `back` labels (step 1 of the label command) must exist already.
# usage: chain.sh "<label command>" <name> <final seed> [<final seed> ...]      e.g. chain.sh "scripts/label_forms.py path" bothpath 1
# The Python that runs the steps is $PYTHON (default: python). Logs go to outputs/logs/.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; LABEL=$1; N=$2; shift 2
OUT=outputs/logs; LOG=$OUT/chain_$N.log; mkdir -p $OUT
say() { echo "$(date '+%m-%d %H:%M') $*" >> $LOG; }
say "e5 back";     $PY scripts/run.py configs/stage3_${N}_back_e5_s1.json > $OUT/chain_${N}_back_e5.out 2>&1
say "label train"; $PY $LABEL train $N >> $LOG 2>&1
say "e5 forth";    $PY scripts/run.py configs/stage3_${N}_forth_e5_s1.json > $OUT/chain_${N}_forth_e5.out 2>&1
say "label test";  CUDA_VISIBLE_DEVICES=-1 $PY $LABEL forth $N --final-seeds "$@" >> $LOG 2>&1
for s in "$@"; do say "bert $s"; $PY scripts/run.py configs/stage3_${N}_forth_s$s.json > $OUT/chain_${N}_forth_s$s.out 2>&1; done
say "sheets";      CUDA_VISIBLE_DEVICES=-1 $PY scripts/one_rule.py stage3_${N}_forth_e5_s1 $(for s in "$@"; do echo stage3_${N}_forth_s$s; done) >> $LOG 2>&1
say "done"
