#!/bin/bash
# Two rounds of both-way labelling as one job, when the first round's final BERT is not needed:
# round 1 = an E5 learns the test labels -> labels train -> an E5 learns them; round 2 = chain.sh on that E5's test labels.
# The `back` labels of round 1 must exist already.
# usage: two_rounds.sh "<label command of round 1>" <name of round 1> <name of round 2> <final seed> [<final seed> ...]
#        e.g. two_rounds.sh "scripts/label_forms.py ownkept" round1 round2 1
# The Python that runs the steps is $PYTHON (default: python). Logs go to outputs/logs/.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; LABEL=$1; N=$2; M=$3; shift 3
OUT=outputs/logs; LOG=$OUT/chain_$N.log; mkdir -p $OUT
say() { echo "$(date '+%m-%d %H:%M') $*" >> $LOG; }
say "e5 back";      $PY scripts/run.py configs/stage3_${N}_back_e5_s1.json > $OUT/chain_${N}_back_e5.out 2>&1
say "label train";  $PY $LABEL train $N >> $LOG 2>&1
say "e5 forth";     $PY scripts/run.py configs/stage3_${N}_forth_e5_s1.json > $OUT/chain_${N}_forth_e5.out 2>&1
say "round 2 back"; CUDA_VISIBLE_DEVICES=-1 $PY scripts/both_ways.py back $M --test-labels stage3_${N}_forth_e5_s1 >> $LOG 2>&1
say "round 2 as chain_$M.log"
bash scripts/chain.sh "scripts/both_ways.py" $M "$@"
say "done"
