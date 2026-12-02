"""TLS (limb-darkened transit model) cross-check of BLS candidates in a narrow period window.

usage: python tls_check.py TIC:P [TIC:P ...]
reports TLS period/T0/depth/duration, SNR, odd-even mismatch and transit counts (single-threaded).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import sys
import numpy as np
import pandas as pd
from transitleastsquares import transitleastsquares
from common import META, RES
import search as S

tg = pd.read_csv(META / "targets.csv").set_index("tic")
out = []
for arg in sys.argv[1:]:
    tic, P = arg.split(":")
    tic, P = int(tic), float(P)
    L = S.prep(S.load_star(tic))
    tb, fb, eb = S.bin_search(L["t"], L["f"], L["sig"], L["sec"], 20.0 / 1440)
    R = float(tg.loc[tic, "rad"]) if tic in tg.index else 1.0
    M = float(tg.loc[tic, "mass"]) if tic in tg.index and np.isfinite(tg.loc[tic, "mass"]) else 1.0
    model = transitleastsquares(tb, fb, eb)
    r = model.power(period_min=P * 0.997, period_max=P * 1.003, oversampling_factor=5, duration_grid_step=1.07,
                    R_star=R, M_star=M, R_star_min=0.1, R_star_max=2.0, M_star_min=0.1, M_star_max=2.0,
                    use_threads=1, show_progress_bar=False)
    row = dict(tic=tic, P_in=P, tls_P=r.period, tls_P_err=r.period_uncertainty, tls_T0_btjd=r.T0,
               tls_depth_ppm=(1 - r.depth) * 1e6, tls_dur_hr=r.duration * 24, tls_snr=r.snr,
               tls_odd_even_mismatch_sig=r.odd_even_mismatch, tls_transit_count=r.transit_count,
               tls_distinct_transit_count=r.distinct_transit_count, tls_rp_rs=r.rp_rs)
    print(row, flush=True)
    out.append(row)
pd.DataFrame(out).to_csv(RES / "tls_check.csv", index=False)
