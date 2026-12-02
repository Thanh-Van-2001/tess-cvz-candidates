"""Cross-match the paper's signals against two recent FFI candidate catalogues by TIC ID and period:
RAVEN (Lafarga et al. 2026; Zenodo 19661443: nsfp09, vet, val, val_rp8 tables) and the T16 Planet Hunt
(Roth et al. 2026; Harvard Dataverse doi:10.7910/DVN/CWEUGW candidate_table, singleTransit_candidate_table).
usage: python -I prior_xmatch.py <raven_dir> <t16_dir> <candidates.csv> <out.csv>"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def per_match(p1, p2, tol=0.003):
    for k in (1 / 3, 0.5, 1.0, 2.0, 3.0):
        if abs(p1 / (p2 * k) - 1) < tol:
            return k
    return None


rd, td = Path(sys.argv[1]), Path(sys.argv[2])
cand = pd.read_csv(sys.argv[3])
raven = {n: pd.read_csv(rd / f"{n}_table.csv") for n in ("nsfp09", "vet", "val", "val_rp8")}
t16 = pd.read_csv(td / "candidate_table.txt")
t16s = pd.read_csv(td / "single_table.txt")
rows = []
for r in cand.itertuples():
    P = r.P_bls
    out = dict(name=r.name, tic=r.tic, P=P)
    for n, t in raven.items():
        m = t[t.ticid == r.tic]
        hits = [x for x in m.bls_per if per_match(P, x)]
        out[f"raven_{n}"] = len(hits) > 0
        out[f"raven_{n}_anyP"] = len(m) > 0
    m = t16[t16.TICID == r.tic]
    out["t16"] = any(per_match(P, x) for x in m.P_med)
    out["t16_anyP"] = len(m) > 0
    out["t16_single"] = bool((t16s.TICID == r.tic).any()) if "TICID" in t16s.columns else False
    rows.append(out)
o = pd.DataFrame(rows)
o.to_csv(sys.argv[4], index=False)
print(o.to_string(index=False))
print("RAVEN table sizes:", {n: len(t) for n, t in raven.items()}, "T16:", len(t16), len(t16s))
