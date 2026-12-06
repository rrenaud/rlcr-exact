#!/bin/bash
# Stage A digit-head experiment (docs/digit_head_stageA.md): A2 exact with the lm_head digit rows trainable, paired by
# seed with the existing rlcr11 A2 runs.  usage: digit_head_submit.sh smoke | main | extra
#   smoke: PREREG_SMOKE=1 (4 steps, 2 checkpoints, dev greedy eval with the rows patched into vLLM)
#   main:  head lr x0.01 at A2 (s102) and A2r1 (s1102), head lr x0.1 at A2 (s102)
#   extra: head lr x0.01 at A2r2 (s2102), the third pair
cd /home/rrenaud/rlcr-exact
git diff --quiet HEAD -- scripts src docs/prereg || { echo "commit first"; exit 1; }
rev=$(git rev-parse --short HEAD)
sub() {  # sub CID MULT MINUTES [env...]
  local cid=$1 mult=$2 mins=$3; shift 3
  gpuq submit --experiment rlcr-digit-head-A --priority low --expected-minutes $mins --cwd /home/rrenaud/rlcr-exact \
    --description "digit-head@$rev $cid exact hd$mult $*" -- env HEAD_LR_MULT=$mult "$@" /bin/bash scripts/prereg_run.sh $cid exact
}
case ${1:?smoke|main|extra} in
  smoke) sub A2 0.01 30 PREREG_SMOKE=1;;
  main) sub A2 0.01 150; sub A2r1 0.01 150; sub A2 0.1 150;;
  extra) sub A2r2 0.01 150;;
  *) echo "smoke | main | extra"; exit 1;;
esac
