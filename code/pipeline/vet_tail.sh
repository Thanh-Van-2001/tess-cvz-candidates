#!/bin/bash
cd /path/to/work/code
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PV=../.venv_vet/bin/python
nice -n 19 $PV pixvet_fetch.py ../pixvet/cands_tail.csv 5 > ../logs/pixvet_fetch_tail.log 2>&1
nice -n 19 $PV pixvet_locate.py ../pixvet/cands_tail.csv > ../logs/locate_tail.log 2>&1
cp ../pixvet/locate_summary.csv ../pixvet/locate_summary_tail.csv; cp ../pixvet/locate_summary_all.csv ../pixvet/locate_summary.csv
nice -n 19 $PV gaia_bg.py $(../.venv/bin/python -c "import pandas as pd; c=pd.read_csv(\"../pixvet/cands_tail.csv\"); print(\" \".join(f\"{r.tic}:{r.ra}:{r.dec}\" for r in c.itertuples()))") > ../logs/gaia_bg_tail.log 2>&1
nice -n 19 $PV tri_run.py ../pixvet/cands_tail.csv 1000000 > ../logs/tri_tail.log 2>&1
echo TAIL DONE >> ../logs/tri_tail.log
