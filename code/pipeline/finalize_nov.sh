#!/bin/bash
# finalize without re-running vet (uses current shortlist.csv)
cd /path/to/work/code
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=../.venv/bin/python
N=${1:-40}
nice -n 19 $PY confirm_spoc.py shortlist.csv $N > ../logs/confirm.log 2>&1
nice -n 19 $PY plots.py shortlist.csv $N search.jsonl > ../logs/plots.log 2>&1
nice -n 19 $PY refine.py shortlist.csv $N > ../logs/refine.log 2>&1
nice -n 19 $PY summarize.py > ../logs/summary.log 2>&1
echo "FINALIZE DONE $(date -u)" >> ../logs/summary.log
