#!/bin/bash
# usage: watch.sh STALE_MIN DIR:PID ...  exits when every run is done, or at the first death / stale log.
stale=$1; shift
while true; do
  alive=0
  for dp in "$@"; do
    d=${dp%%:*} p=${dp##*:}
    if grep -q '"event": "done"' $d/log.jsonl 2>/dev/null; then continue; fi
    if ! kill -0 $p 2>/dev/null; then echo "DIED $d (pid $p)"; tail -5 $d/stdout.log; exit 1; fi
    age=$(( ($(date +%s) - $(stat -c %Y $d/log.jsonl 2>/dev/null || date +%s)) / 60 ))
    if [ $age -ge $stale ]; then echo "STALE $d: log ${age} min old"; tail -2 $d/log.jsonl; exit 2; fi
    alive=1
  done
  [ $alive = 0 ] && { echo "ALL DONE"; exit 0; }
  sleep 60
done
