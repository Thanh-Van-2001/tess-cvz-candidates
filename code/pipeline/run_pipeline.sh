#!/bin/bash
# usage: setsid nohup nice -n 19 ./run_pipeline.sh ../meta/targets.csv > ../logs/pipeline.log 2>&1 < /dev/null &
# fetch (10 download threads) runs alongside the search (5 processes); search re-runs until fetch is done.
cd /path/to/work/code
PY=../.venv/bin/python
TG=$1
NPROC=${2:-5}
echo "start $(date -u) targets=$TG nproc=$NPROC pid=$$"
echo $$ > ../logs/pipeline.pid
nice -n 19 $PY fetch.py $TG 10 > ../logs/fetch.log 2>&1 &
FPID=$!
echo $FPID > ../logs/fetch.pid
sleep 60
while kill -0 $FPID 2>/dev/null; do
  nice -n 19 $PY search.py $TG $NPROC search.jsonl >> ../logs/search.log 2>&1
  sleep 60
done
nice -n 19 $PY search.py $TG $NPROC search.jsonl >> ../logs/search.log 2>&1
nice -n 19 $PY vet.py search.jsonl > ../logs/vet.log 2>&1
echo "PIPELINE DONE $(date -u)"
