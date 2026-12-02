"""Run the TESS-SPOC independent check on one chunk and write results/confirm_spoc_part{k}.csv.
usage: python confirm_part.py k"""
import sys
import pandas as pd
import confirm_spoc as C
from common import RES

k = int(sys.argv[1])
src = RES / f"shortlist_part{k}.csv"
sys.argv = ["confirm_spoc.py", src.name, "100000"]
orig = pd.DataFrame.to_csv


def to_csv_redirect(self, path=None, *a, **kw):
    if path is not None and str(path).endswith("confirm_spoc.csv"):
        path = RES / f"confirm_spoc_part{k}.csv"
    return orig(self, path, *a, **kw)


pd.DataFrame.to_csv = to_csv_redirect
C.main()
