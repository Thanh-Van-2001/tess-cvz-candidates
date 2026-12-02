"""Count QLP sectors per TIC from the QLP target lists (s0001..s0105).
Writes meta/qlp_multisector.parquet with tic, ra, dec, nsec, sectors (str), first/last sector,
for stars with nsec >= NMIN."""
import sys
import numpy as np
import pandas as pd
from common import META

NMIN = int(sys.argv[1]) if len(sys.argv) > 1 else 15
files = sorted((META / "qlp_tl").glob("s0*.csv"))
tics, secs = [], []
for f in files:
    s = int(f.stem[1:])
    d = pd.read_csv(f, header=0, names=["tic", "ra", "dec"], dtype={"tic": np.int64, "ra": float, "dec": float})
    # keep |ecliptic latitude| > 55 deg (only these can collect many sectors)
    eps = np.radians(23.4393)
    a, dd = np.radians(d.ra.to_numpy()), np.radians(d.dec.to_numpy())
    sb = np.sin(dd) * np.cos(eps) - np.cos(dd) * np.sin(eps) * np.sin(a)
    t = d.tic.to_numpy()[np.abs(sb) > np.sin(np.radians(55.0))]
    del d
    tics.append(t)
    secs.append(np.full(t.size, s, dtype=np.int16))
    print(f.name, t.size, flush=True)
tics = np.concatenate(tics)
secs = np.concatenate(secs)
u, inv, cnt = np.unique(tics, return_inverse=True, return_counts=True)
print("unique TIC", u.size, "nsec>=", NMIN, (cnt >= NMIN).sum())
keep_u = cnt >= NMIN
m = keep_u[inv]
tk, sk = tics[m], secs[m]
order = np.lexsort((sk, tk))
tk, sk = tk[order], sk[order]
ut, start = np.unique(tk, return_index=True)
groups = np.split(sk, start[1:])
df = pd.DataFrame(dict(tic=ut, nsec=[g.size for g in groups],
                       first=[int(g[0]) for g in groups], last=[int(g[-1]) for g in groups],
                       sectors=[",".join(map(str, g)) for g in groups]))
# coordinates from the last sector file containing the star
want = set(ut.tolist())
coords = {}
for f in files[::-1]:
    d = pd.read_csv(f)
    d.columns = ["tic", "ra", "dec"]
    d = d[d.tic.isin(want)]
    for r in d.itertuples(index=False):
        coords[int(r.tic)] = (r.ra, r.dec)
    want -= set(d.tic.tolist())
    if not want:
        break
df["ra"] = [coords.get(int(t), (np.nan, np.nan))[0] for t in df.tic]
df["dec"] = [coords.get(int(t), (np.nan, np.nan))[1] for t in df.tic]
print(df.nsec.describe())
print("hist nsec:", np.bincount(df.nsec)[NMIN:])
tmp = META / "qlp_multisector.parquet.part"
df.to_parquet(tmp)
tmp.replace(META / "qlp_multisector.parquet")
print("wrote", len(df))
