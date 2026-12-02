"""Query TIC dwarfs (Tmag 8.5-12.5, R<1.5) in cones tiling both ecliptic-pole regions (<=15 deg).
writes meta/tic_cvz_dwarfs.parquet"""
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord, BarycentricTrueEcliptic
import astropy.units as u
from astroquery.mast import Catalogs
from common import META

warnings.filterwarnings("ignore")
COLS = ["ID", "ra", "dec", "eclat", "Tmag", "Teff", "e_Teff", "logg", "rad", "e_rad", "mass", "rho", "lumclass",
        "contratio", "plx", "d", "GAIA", "Vmag", "Jmag", "Kmag", "TWOMflag", "objType", "disposition", "duplicate_id"]
centers = []
for sgn in (+1, -1):
    for rho, n in ((0, 1), (5, 7), (10, 13), (14.5, 18)):
        for k in range(n):
            lam = 360.0 * k / n
            beta = sgn * (90 - rho)
            c = SkyCoord(lon=lam * u.deg, lat=beta * u.deg, frame=BarycentricTrueEcliptic()).icrs
            centers.append((float(c.ra.deg), float(c.dec.deg)))


def q(c):
    for k in range(4):
        try:
            r = Catalogs.query_criteria(catalog="Tic", coordinates=f"{c[0]} {c[1]}", radius=4.2,
                                        Tmag=[8.5, 12.5], lumclass="DWARF", rad=[0.1, 1.5], objType="STAR")
            df = r.to_pandas()
            return df[[x for x in COLS if x in df.columns]]
        except Exception as e:  # noqa: BLE001
            print("retry", c, repr(e)[:120], flush=True)
            time.sleep(10 * (k + 1))
    print("FAILED", c, flush=True)
    return pd.DataFrame()


t0 = time.time()
with ThreadPoolExecutor(3) as ex:
    parts = []
    for i, df in enumerate(ex.map(q, centers)):
        parts.append(df)
        print(i + 1, len(centers), len(df), f"{time.time()-t0:.0f}s", flush=True)
tic = pd.concat(parts, ignore_index=True).drop_duplicates("ID")
tic.to_parquet(META / "tic_cvz_dwarfs.parquet.part")
(META / "tic_cvz_dwarfs.parquet.part").replace(META / "tic_cvz_dwarfs.parquet")
print("unique", len(tic))
