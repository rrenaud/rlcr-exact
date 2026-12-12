#!/bin/bash
# Dev dumps of each run's final checkpoint. Conversions to sampler weights run first, each in its own short process
# (a free-tier training slot for seconds); sampling then needs no slot. Touches data_tinker/dump/converted_<run>.
# usage: dump_chain.sh PID_EXACT302 PID_SAMPLED302
cd "$(dirname "$0")/.."; export TINKER_API_KEY=$(cat ~/.tinker_api_key); P=/home/rrenaud/envs/tinker/bin/python
D=data_tinker/dump; mkdir -p $D
alive() { n=0; for p in "$@"; do kill -0 $p 2>/dev/null && n=$((n+1)); done; echo $n; }
convert() {  # run -> $D/sampler_<run>.txt
  [ -s $D/sampler_$1.txt ] && return 0
  while [ $(alive $PIDS) -ge 2 ]; do sleep 30; done
  st=$(python3 -c "import json;print(json.load(open('data_tinker/pair/$1/state.json'))['path'])")
  $P tk/to_sampler.py $st ${1}_final > $D/sampler_$1.tmp && grep -q sampler_weights $D/sampler_$1.tmp && mv $D/sampler_$1.tmp $D/sampler_$1.txt
}
PIDS="$1 $2"
[ -s $D/base.jsonl ] || $P tk/dump_dev.py $D/base.jsonl || exit 1
for run in exact_s300 sampled_s300 exact_s301 sampled_s301; do convert $run || { echo "convert $run failed"; exit 1; }; done
touch $D/converted_s300_s301
for run in exact_s300 sampled_s300 exact_s301 sampled_s301; do
  [ -s $D/$run.jsonl ] || $P tk/dump_dev.py $D/$run.jsonl --state $(cat $D/sampler_$run.txt) || exit 1
done
for run in sampled_s302 exact_s302; do
  while ! grep -q '"event": "done"' data_tinker/pair/$run/log.jsonl; do sleep 60; done
  convert $run || { echo "convert $run failed"; exit 1; }
  [ -s $D/$run.jsonl ] || $P tk/dump_dev.py $D/$run.jsonl --state $(cat $D/sampler_$run.txt) || exit 1
done
echo CHAIN DONE
