#!/bin/bash
cd /path/to/work/code
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for rep in 1 2; do nice -n 19 ../.venv_vet/bin/python tri_run.py ../pixvet/cands_new.csv 1000000 >> ../logs/tri_new.log 2>&1; done
echo NEWTRI DONE >> ../logs/tri_new.log
