"""Injection-recovery for the completeness figure.

usage: python inject2.py N nproc seed
Each injection: a random target from meta/targets.csv (light curve on disk), P log-uniform in [1, 100] d,
Rp log-uniform in [0.7, 4] R_earth, b uniform in [0, 0.9], random epoch; a trapezoid transit (depth (Rp/R*)^2,
T14 and ingress from the TIC R*, M*, circular orbit) multiplies the QLP flux (best, small and large apertures).
The full search (search.run_star) is run unchanged.  Recovered = a returned signal within 0.5% of P (or P/2, 2P)
with SDE>=9, red-noise SNR>=7.3, >=3 transits and no dominant single event (vetting steps 1-2).
Appends one JSON line per injection to results/injections.jsonl (resume-safe: seeds are per-index).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import sys
import json
import time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from common import META, RES, LC
import search as S

OUT = RES / "injections.jsonl"


def one(args):
    idx, seed, row = args
    rng = np.random.default_rng(seed * 100003 + idx)
    d = S.load_star(int(row["tic"]))
    if d is None:
        return dict(idx=idx, status="nodata")
    R = float(row["rad"])
    M = float(row["mass"]) if np.isfinite(row["mass"]) else 1.0
    P = float(np.exp(rng.uniform(np.log(1.0), np.log(100.0))))
    rp = float(np.exp(rng.uniform(np.log(0.7), np.log(4.0))))
    b = float(rng.uniform(0, 0.9))
    k = rp / (R * 109.076)
    a_r = (S.G_DAY * M * P ** 2 / (4 * np.pi ** 2)) ** (1 / 3) / (R * S.RSUN_AU)
    inc = np.arccos(b / a_r)
    T14 = P / np.pi * np.arcsin(min(1.0, np.sqrt(max((1 + k) ** 2 - b ** 2, 0)) / (a_r * np.sin(inc))))
    T23 = P / np.pi * np.arcsin(min(1.0, np.sqrt(max((1 - k) ** 2 - b ** 2, 0)) / (a_r * np.sin(inc))))
    f12 = float(np.clip((T14 - T23) / T14, 0.05, 1.0)) if T14 > 0 else 1.0
    t = d["t"].astype(float)
    t0 = float(t.min() + rng.uniform(0, P))
    model = S.trapezoid(S.phase(t, P, t0), 0.0, k ** 2, T14, f12)
    dd = dict(d)
    for key in ("f", "fs", "fl"):
        dd[key] = (d[key] * model).astype(np.float32)
    S.load_star = lambda tic, _d=dd: _d
    t1 = time.time()
    recs = S.run_star(row)
    hit, best = False, None
    for x in recs:
        if x.get("status") != "sig":
            continue
        for kf in (1.0, 0.5, 2.0):
            if abs(x["P"] / (P * kf) - 1) < 0.005:
                best = x
                lim = 0.6 if x["ntr"] <= 4 else 0.5
                if (x["sde"] >= 9 and x.get("snr_pink", 0) >= 7.3 and x["ntr"] >= 3 and x["single_dom"] < lim):
                    hit = True
    ntr_exp = int(np.sum([np.any(np.abs(t - (t0 + n * P)) < T14 / 2) for n in range(int((t.max() - t0) / P) + 1)]))
    return dict(idx=idx, tic=int(row["tic"]), P=P, rp=rp, b=b, depth_ppm=k ** 2 * 1e6, T14_hr=T14 * 24, R=R,
                tmag=float(row["Tmag"]), nsec=int(row["nsec"]), ntr_inj=ntr_exp, recovered=hit,
                found_sde=best["sde"] if best else None, found_snr=best.get("snr_pink") if best else None,
                runtime=time.time() - t1, status="ok")


def main():
    N, nproc, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    tg = pd.read_csv(META / "targets.csv")
    tg = tg[[(LC / f"{t}.npz").exists() for t in tg.tic]].reset_index(drop=True)
    done = set()
    if OUT.exists():
        done = {json.loads(l)["idx"] for l in open(OUT)}
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(tg), N)
    jobs = [(i, seed, tg.iloc[pick[i]].to_dict()) for i in range(N) if i not in done]
    print(len(jobs), "injections to run", flush=True)
    with Pool(nproc, maxtasksperchild=20) as pool:
        for n, res in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
            with open(OUT, "a") as fh:
                fh.write(json.dumps(res) + "\n")
            if n % 20 == 0:
                print(n, flush=True)
    print("INJECT DONE", flush=True)


if __name__ == "__main__":
    main()
