"""Small injection-recovery test of the search (single process).
usage: python inject.py N seed
Injects trapezoid transits (Rp 1.2-3 R_earth, P 1-40 d, b=0.3) into real target light curves and runs run_star.
Recovered = a 'sig' with SDE>=9 and red-noise SNR>=7.3 at P (or 0.5/2x) within 0.5%.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import sys
import json
import numpy as np
import pandas as pd
from common import META, RES, LC
import search as S

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
tg = pd.read_csv(META / "targets.csv")
tg = tg[[(LC / f"{t}.npz").exists() for t in tg.tic]]
pick = tg.sample(N, random_state=int(rng.integers(1e9)))
orig_load = S.load_star
out = []
for r in pick.to_dict("records"):
    d = orig_load(int(r["tic"]))
    if d is None:
        continue
    R, M = float(r["rad"]), float(r["mass"]) if np.isfinite(r["mass"]) else 1.0
    P = float(np.exp(rng.uniform(np.log(1.0), np.log(40.0))))
    rp = float(rng.uniform(1.2, 3.0))
    depth = (rp / (R * 109.076)) ** 2
    a_r = (S.G_DAY * M * P ** 2 / (4 * np.pi ** 2)) ** (1 / 3) / (R * S.RSUN_AU)
    T14 = P / np.pi * np.arcsin(np.sqrt((1 + np.sqrt(depth)) ** 2 - 0.3 ** 2) / a_r)
    t0 = float(d["t"].min() + rng.uniform(0, P))
    ph = S.phase(d["t"].astype(float), P, t0)
    model = S.trapezoid(ph, 0.0, depth, T14, 0.2)
    dd = dict(d)
    for k in ("f", "fs", "fl"):
        dd[k] = (d[k] * model).astype(np.float32)
    S.load_star = lambda tic, _d=dd: _d
    recs = S.run_star(r)
    S.load_star = orig_load
    hit = False
    for x in recs:
        if x.get("status") == "sig" and x["sde"] >= 9 and x.get("snr_pink", 0) >= 7.3:
            for k in (1.0, 0.5, 2.0):
                if abs(x["P"] / (P * k) - 1) < 0.005:
                    hit = True
    row = dict(tic=int(r["tic"]), P=P, rp=rp, depth_ppm=depth * 1e6, T14_hr=T14 * 24, R=R, tmag=r["Tmag"],
               recovered=hit, found=[(round(x["P"], 4), round(x["sde"], 1)) for x in recs if x.get("status") == "sig"])
    print(row, flush=True)
    out.append(row)
pd.DataFrame(out).to_csv(RES / "injection_test.csv", index=False)
print("recovered", sum(o["recovered"] for o in out), "of", len(out))
