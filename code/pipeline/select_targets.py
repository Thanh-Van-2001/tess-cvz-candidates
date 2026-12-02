"""Select search targets: many-sector QLP stars, dwarfs, not known TOI/CTOI/EB hosts.

usage: python select_targets.py NMIN_SECTORS LAST_SECTOR_MIN
writes meta/tic_params.parquet (TIC columns for multi-sector stars) and meta/candidates_pool.csv
"""
import sys
import time
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Catalogs
from common import META, CAT

NMIN = int(sys.argv[1]) if len(sys.argv) > 1 else 20
LASTMIN = int(sys.argv[2]) if len(sys.argv) > 2 else 87

ms = pd.read_parquet(META / "qlp_multisector.parquet")
print("multi-sector stars", len(ms))
ms = ms[(ms.nsec >= NMIN) & (ms["last"] >= LASTMIN)].copy()
print(f"nsec>={NMIN} & last>={LASTMIN}:", len(ms))

known = pd.read_csv(CAT / "known.csv")
excl = set(known.loc[known.source.isin(["TOI", "CTOI"]), "tic"].dropna().astype(int)) | \
    set(known.loc[(known.source == "EB") & (known.disp == "incat"), "tic"].dropna().astype(int))
ms["known_host"] = ms.tic.isin(excl)
print("known TOI/CTOI/EB hosts among them:", ms.known_host.sum())

# Magellanic Clouds: crowded, skip
c = SkyCoord(ms.ra.values * u.deg, ms.dec.values * u.deg)
lmc = SkyCoord(80.89 * u.deg, -69.76 * u.deg)
smc = SkyCoord(13.19 * u.deg, -72.83 * u.deg)
ms["in_mc"] = (c.separation(lmc).deg < 8) | (c.separation(smc).deg < 4)
print("in LMC/SMC regions:", ms.in_mc.sum())

cache = META / "tic_params.parquet"
cols = ["ID", "ra", "dec", "Tmag", "Teff", "logg", "rad", "mass", "rho", "lumclass", "contratio", "plx", "d",
        "objType", "disposition", "duplicate_id", "GAIA", "Vmag", "Jmag", "Kmag", "e_Teff", "e_rad", "e_mass"]
have = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=cols)
need = sorted(set(ms.tic.astype(int)) - set(have.ID.astype(int) if len(have) else []))
print("TIC rows to query:", len(need), flush=True)
chunks = [need[i:i + 400] for i in range(0, len(need), 400)]
got = [have] if len(have) else []
for i, ch in enumerate(chunks):
    for k in range(4):
        try:
            r = Catalogs.query_criteria(catalog="Tic", ID=ch).to_pandas()
            r = r[[x for x in cols if x in r.columns]]
            got.append(r)
            break
        except Exception as e:  # noqa: BLE001 - retried, then reported
            print("retry", i, repr(e)[:200], flush=True)
            time.sleep(5 * (k + 1))
    else:
        print("FAILED chunk", i, flush=True)
    if i % 10 == 0:
        print(f"chunk {i+1}/{len(chunks)}", flush=True)
        tic = pd.concat(got, ignore_index=True)
        tic.to_parquet(str(cache) + ".part")
        (META / "tic_params.parquet.part").replace(cache)
tic = pd.concat(got, ignore_index=True) if got else have
tic["ID"] = tic.ID.astype(int)
tic.to_parquet(str(cache) + ".part")
(META / "tic_params.parquet.part").replace(cache)

df = ms.merge(tic.drop(columns=["ra", "dec"]), left_on="tic", right_on="ID", how="left")
for k in ("Tmag", "Teff", "logg", "rad", "mass", "contratio", "plx"):
    df[k] = pd.to_numeric(df[k], errors="coerce")
df.to_parquet(META / "multisector_with_tic.parquet")
print(df[["Tmag", "Teff", "logg", "rad", "contratio"]].describe())
