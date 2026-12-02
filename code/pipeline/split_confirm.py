"""Split results/shortlist.csv into K chunks (results/shortlist_part{k}.csv) for parallel TESS-SPOC checks.
usage: python split_confirm.py K"""
import sys
import numpy as np
import pandas as pd
from common import RES

K = int(sys.argv[1])
s = pd.read_csv(RES / "shortlist.csv")
tics = s.tic.drop_duplicates().to_numpy()          # chunk by star so two workers never share a TIC's files
part = {t: n % K for n, t in enumerate(tics)}
for k in range(K):
    s[s.tic.map(part) == k].to_csv(RES / f"shortlist_part{k}.csv", index=False)
print(len(s), "signals in", K, "chunks")
