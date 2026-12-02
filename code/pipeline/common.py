import os
import json
from pathlib import Path

ROOT = Path("/path/to/work")
CAT = ROOT / "catalogs"
META = ROOT / "meta"
LC = ROOT / "lc"            # reduced per-star npz
RAW = ROOT / "raw"          # transient FITS (deleted after reduction)
RES = ROOT / "results"
PLOTS = ROOT / "plots"
LOGS = ROOT / "logs"
for d in (CAT, META, LC, RAW, RES, PLOTS, LOGS):
    d.mkdir(parents=True, exist_ok=True)

QLP_URL = ("https://archive.stsci.edu/hlsps/qlp/s{s:04d}/{a}/{b}/{c}/{d}/"
           "hlsp_qlp_tess_ffi_s{s:04d}-{t16}_tess_v01_llc.fits")


def qlp_url(tic, sector):
    t16 = f"{int(tic):016d}"
    return QLP_URL.format(s=int(sector), a=t16[0:4], b=t16[4:8], c=t16[8:12], d=t16[12:16], t16=t16)


def atomic_write_df(df, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_savez(path, **arrs):
    path = Path(path)
    tmp = path.with_name(path.name + ".part.npz")
    import numpy as np
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=float) + "\n")
        f.flush()
