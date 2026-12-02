"""Fit inputs for new candidates: mid-baseline reference epoch + TIC stellar parameters (appended to stellar.csv).
usage: python make_fit_cands.py in.csv out.csv"""
import sys
import numpy as np
import pandas as pd
from astroquery.mast import Catalogs

PV = "/path/to/work/pixvet/"
c = pd.read_csv(sys.argv[1])
rows = []
for r in c.to_dict("records"):
    z = np.load(PV + f"lc_{r['name']}.npz")
    tmid = np.median(z["t"])
    n = np.round((tmid - r["T0_btjd"]) / r["P"])
    r["T0_btjd"] = r["T0_btjd"] + n * r["P"]
    r["T14_d"] = max(r["T14_d"], 0.08)
    rows.append(r)
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
st = pd.read_csv(PV + "stellar.csv")
need = sorted(set(c.tic) - set(st.tic))
if need:
    t = Catalogs.query_criteria(catalog="Tic", ID=need).to_pandas().rename(columns={"ID": "tic"})
    t["tic"] = t.tic.astype(np.int64)
    st = pd.concat([st, t[st.columns]], ignore_index=True)
    st.to_csv(PV + "stellar.csv", index=False)
print(pd.DataFrame(rows)[["name", "P", "T0_btjd", "T14_d"]])
print(st[st.tic.isin(c.tic)][["tic", "Tmag", "Teff", "rad", "e_rad", "mass", "rho", "e_rho", "contratio"]])
