#!/bin/bash
# TRICERATOPS (N=1e6) for the new grade-A candidates, then pixel localisation once cutouts are in; one core
cd /path/to/work/code
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PV=../.venv_vet/bin/python
nice -n 19 $PV tri_run.py ../pixvet/cands_new.csv 1000000 >> ../logs/tri_new.log 2>&1
while ! grep -q "FETCH DONE" ../logs/pixvet_fetch_new.log; do sleep 60; done
nice -n 19 $PV pixvet_locate.py ../pixvet/cands_new.csv > ../logs/locate_new.log 2>&1
cp ../pixvet/locate_summary.csv ../pixvet/locate_summary_new.csv
echo NEW DONE >> ../logs/locate_new.log
