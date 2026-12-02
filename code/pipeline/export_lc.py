"""Export detrended QLP data around transits for TRICERATOPS and transit fits (runs in the pipeline venv).
usage: python export_lc.py ../pixvet/cands.csv
writes pixvet/lc_<name>.npz: t (BTJD), f (flattened, normalised), e (per-point sigma), cad (cadence, d),
       and the folded/binned arrays tf, ff, ef (days from mid-transit) for TRICERATOPS.
Other signals on the same star are masked out first.
"""
import sys
import numpy as np
import pandas as pd
import search as S

c = pd.read_csv(sys.argv[1])
for r in c.to_dict("records"):
    L = S.prep(S.load_star(int(r["tic"])))
    t, f, e, sec = L["t"], L["f"], L["sig"], L["sec"]
    keep = np.ones(t.size, bool)
    for o in c[(c.tic == r["tic"]) & (c.name != r["name"])].to_dict("records"):
        keep &= np.abs(S.phase(t, o["P"], o["T0_btjd"])) > 1.0 * o["T14_d"]
    t, f, e, sec = t[keep], f[keep], e[keep], sec[keep]
    ph = S.phase(t, r["P"], r["T0_btjd"])
    win = np.abs(ph) < 3.0 * r["T14_d"]
    # local cadence per point (30 min in Y1, 10 min binned later)
    cad = np.full(t.size, 10 / 1440.0)
    cad[sec <= 13] = 30 / 1440.0
    # folded + binned for TRICERATOPS (6-min bins within +-3 T14)
    edges = np.arange(-3 * r["T14_d"], 3 * r["T14_d"] + 1e-9, 0.0042)
    idx = np.digitize(ph[win], edges) - 1
    tf, ff, ef = [], [], []
    for i in range(len(edges) - 1):
        m = idx == i
        if m.sum() >= 5:
            w = 1 / e[win][m] ** 2
            tf.append(np.sum(ph[win][m] * w) / w.sum())
            ff.append(np.sum(f[win][m] * w) / w.sum())
            ef.append(1 / np.sqrt(w.sum()))
    np.savez(f"/path/to/work/pixvet/lc_{r['name']}.npz", t=t[win], f=f[win], e=e[win], cad=cad[win],
             sec=sec[win], tf=np.array(tf), ff=np.array(ff), ef=np.array(ef))
    print(r["name"], win.sum(), len(tf), np.median(ef) * 1e6, flush=True)
