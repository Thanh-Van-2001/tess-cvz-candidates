"""Final target list: CVZ dwarfs with many QLP sectors incl. recent ones, FFI-only, not known hosts.

usage: python select_final.py N [NSEC_MIN]
writes meta/targets.csv (ranked) and meta/selection_funnel.txt
"""
import sys
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from common import META, CAT, atomic_write_df

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2400
NSEC = int(sys.argv[2]) if len(sys.argv) > 2 else 25
log = []
tic = pd.read_parquet(META / "tic_cvz_dwarfs.parquet")
tic["ID"] = pd.to_numeric(tic.ID, errors="coerce").astype("Int64")
tic = tic[tic.ID.notna()].astype({"ID": np.int64})
log.append(("TIC dwarfs Tmag 8.5-12.5, R<1.5, within ~18 deg of ecliptic poles", len(tic)))
ms = pd.read_parquet(META / "qlp_multisector.parquet")
df = tic.merge(ms[["tic", "nsec", "first", "last", "sectors"]], left_on="ID", right_on="tic", how="inner")
log.append(("  with >=15 QLP sectors", len(df)))
df = df[(df.nsec >= NSEC) & (df["last"] >= 87)]
log.append((f"  with >={NSEC} QLP sectors and data from Year 7+ (sector>=87)", len(df)))

# 2-min (SPOC) target history, sectors 1-56
n2 = {}
for f in sorted((META / "twomin").glob("all_targets_S*.csv")):
    t = pd.read_csv(f, comment="#", header=None, usecols=[0]).iloc[:, 0]
    t = pd.to_numeric(t, errors="coerce").dropna().astype(np.int64)
    for x in t.to_numpy():
        n2[x] = n2.get(x, 0) + 1
df["n2min"] = df.tic.map(n2).fillna(0).astype(int)
known = pd.read_csv(CAT / "known.csv")
excl = set(known.loc[known.source.isin(["TOI", "CTOI"]), "tic"].dropna().astype(int)) | \
    set(known.loc[(known.source == "EB") & (known.disp == "incat"), "tic"].dropna().astype(int))
df = df[~df.tic.isin(excl)]
log.append(("  not a TOI / CTOI / TESS-EB host", len(df)))
c = SkyCoord(df.ra.values * u.deg, df.dec.values * u.deg)
mc = (c.separation(SkyCoord(80.89 * u.deg, -69.76 * u.deg)).deg < 8) | \
    (c.separation(SkyCoord(13.19 * u.deg, -72.83 * u.deg)).deg < 4)
df = df[~mc]
log.append(("  outside LMC (8 deg) / SMC (4 deg)", len(df)))
for k in ("Teff", "rad", "mass", "contratio", "Tmag", "logg"):
    df[k] = pd.to_numeric(df[k], errors="coerce")
df = df[(df.contratio.fillna(0) < 0.25) & (df.Teff.between(3000, 6500)) & df.duplicate_id.isna()]
log.append(("  contratio<0.25, 3000<Teff<6500 K, not a TIC duplicate", len(df)))
ffi = df[df.n2min == 0].copy()
log.append(("  FFI-only (never a SPOC 2-min target in S1-S56)", len(ffi)))
# sensitivity score: depth of a 2 R_earth planet / noise(Tmag) * sqrt(Nsec)
ffi["score"] = (1.0 / ffi.rad.clip(lower=0.2) ** 2) * 10 ** (-0.2 * (ffi.Tmag - 10)) * np.sqrt(ffi.nsec)
ffi = ffi.sort_values("score", ascending=False)
sel = ffi.head(N).copy()
log.append((f"  selected top {N} by sensitivity score", len(sel)))
sel = sel.rename(columns={})
out = sel[["tic", "ra", "dec", "Tmag", "Teff", "logg", "rad", "mass", "contratio", "nsec", "first", "last",
           "n2min", "score", "GAIA", "sectors"]]
atomic_write_df(out, META / "targets.csv")
txt = "\n".join(f"{a:<80s} {b}" for a, b in log)
(META / "selection_funnel.txt").write_text(txt + "\n")
print(txt)
print(out.describe().T[["count", "mean", "min", "50%", "max"]].to_string())
print("north/south:", (out.dec > 0).sum(), (out.dec < 0).sum())
