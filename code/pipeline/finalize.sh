#!/bin/bash
# vet -> TESS-SPOC independent check -> grades -> plots -> ephemeris/neighbour refine -> graded table (top N)
cd /path/to/work/code
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=../.venv/bin/python
N=${1:-40}
nice -n 19 $PY vet.py search.jsonl > ../logs/vet.log 2>&1
nice -n 19 $PY confirm_spoc.py shortlist.csv $N > ../logs/confirm.log 2>&1
rm -f ../results/refined.csv
nice -n 19 $PY summarize.py > ../logs/summary_prelim.log 2>&1
nice -n 19 $PY plots.py shortlist.csv $N search.jsonl > ../logs/plots.log 2>&1
nice -n 19 $PY refine.py shortlist.csv $N > ../logs/refine.log 2>&1
nice -n 19 $PY summarize.py > ../logs/summary.log 2>&1
echo "FINALIZE DONE $(date -u)" >> ../logs/summary.log
