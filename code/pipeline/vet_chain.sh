#!/bin/bash
# pixel-level localisation -> TRICERATOPS x3 (N=1e6) -> batman/emcee fits; one core, nice 19
cd /path/to/work/code
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PV=../.venv_vet/bin/python
while ! grep -q "FETCH DONE" ../logs/pixvet_fetch.log; do sleep 60; done
nice -n 19 $PV pixvet_locate.py ../pixvet/cands.csv > ../logs/locate.log 2>&1
echo LOCATE DONE >> ../logs/locate.log
for rep in 1 2 3; do nice -n 19 $PV tri_run.py ../pixvet/cands.csv 1000000 >> ../logs/tri.log 2>&1; done
echo TRI DONE >> ../logs/tri.log
nice -n 19 $PV fit_transit.py ../pixvet/cands.csv ../pixvet/stellar.csv > ../logs/fit.log 2>&1
echo FIT DONE >> ../logs/fit.log
