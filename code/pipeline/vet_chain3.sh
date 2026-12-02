#!/bin/bash
# TRICERATOPS repeats 2-3 for the signals that survived the pixel test, then batman/emcee fits; one core, nice 19
cd /path/to/work/code
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PV=../.venv_vet/bin/python
S="TIC382098683_P4.352 TIC300447058_P2.948 TIC375033375_P3.751 TIC32154846_P16.108 TIC32154846_P33.003"
for rep in 2 3; do nice -n 19 $PV tri_run.py ../pixvet/cands.csv 1000000 $S >> ../logs/tri.log 2>&1; done
echo TRI DONE >> ../logs/tri.log
nice -n 19 $PV fit_transit.py ../pixvet/cands.csv ../pixvet/stellar.csv $S > ../logs/fit.log 2>&1
echo FIT DONE >> ../logs/fit.log
