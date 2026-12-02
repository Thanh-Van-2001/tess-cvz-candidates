#!/bin/bash
# waits for run_pipeline.sh (pid in logs/pipeline.pid) to finish, then runs finalize.sh 60
cd /path/to/work/code
P=$(cat ../logs/pipeline.pid)
while kill -0 $P 2>/dev/null; do sleep 300; done
./finalize.sh 60
