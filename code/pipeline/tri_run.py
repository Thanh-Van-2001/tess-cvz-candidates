"""TRICERATOPS FPP/NFPP for the shortlist (runs in .venv_vet).

usage: python tri_run.py cands.csv [N] [name ...]
- TIC neighbours: triceratops' own MAST TIC query (10 px radius).
- Field-star population: Gaia DR3 via the AIP TAP mirror (ESA archive refused anonymous jobs: queue limit 429);
  same ADQL as triceratops, only the endpoint is swapped.
- FFI cutouts (22x22) for 4 sectors (2 from Year 1, 2 from Year 3) are downloaded atomically by us and handed to
  triceratops instead of lightkurve's own (non-atomic, home-dir cache) download.
- Aperture per sector: pixels within 2.5 px of the target (QLP-like). QLP flux is treated as NOT dilution corrected.
- Folded/binned QLP light curve from export_lc.py.
writes pixvet/tri_<name>.csv (scenario table) and appends to pixvet/tri_summary.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import io
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.io.votable import parse_single_table

ROOT = Path("/path/to/work/pixvet")
TCUT = ROOT / "tri_cut"
TCUT.mkdir(exist_ok=True)
os.chdir(ROOT)


class _Job:
    def __init__(self, adql):
        self.adql = adql

    def get_results(self):
        for k in range(4):
            try:
                r = requests.post("https://gaia.aip.de/tap/sync",
                                  data=dict(REQUEST="doQuery", LANG="ADQL", QUERY=self.adql, MAXREC=200000),
                                  timeout=900)
                return parse_single_table(io.BytesIO(r.content)).to_table()
            except Exception:
                time.sleep(20 * (k + 1))
        raise RuntimeError("AIP Gaia query failed")


class GaiaShim:
    ROW_LIMIT = -1

    def launch_job(self, adql, verbose=False):
        return _Job(adql)

    launch_job_async = launch_job


import astroquery.gaia  # noqa: E402
astroquery.gaia.Gaia = GaiaShim()
import lightkurve  # noqa: E402
import triceratops.triceratops as tr  # noqa: E402

CUR = {}


def get_cut(tic, ra, dec, s):
    dest = TCUT / f"{tic}_s{s:04d}_22.fits"
    if dest.exists():
        return dest
    url = f"https://mast.stsci.edu/tesscut/api/v0.1/astrocut?ra={ra}&dec={dec}&y=22&x=22&sector={s}"
    for k in range(4):
        try:
            r = requests.get(url, timeout=900)
            z = zipfile.ZipFile(io.BytesIO(r.content))
            nm = [n for n in z.namelist() if n.endswith(".fits")][0]
            part = dest.with_name(dest.name + ".part")
            part.write_bytes(z.read(nm))
            os.replace(part, dest)
            return dest
        except Exception:
            time.sleep(15 * (k + 1))
    return None


class _Res:
    def __init__(self, path):
        self.hdu = fits.open(path)


class _SR:
    def __init__(self, path):
        self.path = path

    def download_all(self, **kw):
        if self.path is None:
            raise RuntimeError("no cutout")
        return [_Res(self.path)]


def fake_search_tesscut(target=None, sector=None, **kw):
    return _SR(CUR.get(int(sector)))


lightkurve.search_tesscut = fake_search_tesscut


def pick_sectors(secs):
    y1 = [s for s in secs if s <= 13]
    y3 = [s for s in secs if 27 <= s <= 39]
    out = y1[:: max(1, len(y1) // 2)][:2] + y3[:: max(1, len(y3) // 2)][:2]
    return out or secs[:4]


def run(r, N):
    secs = sorted({int(x) for x in str(r["sectors"]).split(",") if x})
    use = pick_sectors(secs)
    CUR.clear()
    for s in use:
        CUR[s] = get_cut(int(r["tic"]), r["ra"], r["dec"], s)
    use = [s for s in use if CUR.get(s) is not None]
    bg = ROOT / f"{int(r['tic'])}_gaia_background.csv"
    target = tr.target(ID=int(r["tic"]), sectors=np.array(use), search_radius=10,
                       trilegal_fname=str(bg) if bg.exists() else None)   # reuse the Gaia field population
    aps = []
    for pc in target.pix_coords:
        cx, cy = pc[0]
        cols, rows = np.meshgrid(np.arange(np.floor(cx) - 3, np.floor(cx) + 4),
                                 np.arange(np.floor(cy) - 3, np.floor(cy) + 4))
        m = np.hypot(cols - cx, rows - cy) <= 2.5
        aps.append(np.column_stack([cols[m], rows[m]]))
    lc = np.load(ROOT / f"lc_{r['name']}.npz")
    target.calc_depths(tdepth=float(r["depth"]), all_ap_pixels=aps, dilution_corrected=False)
    st = target.stars
    t0 = time.time()
    target.calc_probs(time=lc["tf"], flux_0=lc["ff"], flux_err_0=float(np.median(lc["ef"])), P_orb=float(r["P"]),
                      N=N, parallel=False, verbose=0, exptime=0.0069, nsamples=10, dilution_corrected=False)
    pr = target.probs
    pr.to_csv(ROOT / f"tri_{r['name']}.csv", index=False)
    near = st[st["tdepth"] > 0][["ID", "Tmag", "sep (arcsec)", "tdepth"]].head(8)
    res = dict(name=r["name"], tic=int(r["tic"]), FPP=float(target.FPP), NFPP=float(target.NFPP), N=N,
               sectors_used=",".join(map(str, use)), runtime_s=round(time.time() - t0),
               n_stars_can_host=int((st["tdepth"] > 0).sum()),
               top_scenarios="; ".join(f"{a}:{b}:{p:.3g}" for a, b, p in
                                       pr.sort_values("prob", ascending=False)[["ID", "scenario", "prob"]]
                                       .head(4).itertuples(index=False)),
               possible_hosts="; ".join(f"TIC{int(x.ID)} T={x.Tmag:.1f} sep={x._3:.0f}\" req.depth={x.tdepth:.3g}"
                                        for x in near.itertuples()),
               gaia_background=str(target.trilegal_fname))
    print(res, flush=True)
    return res


def main():
    c = pd.read_csv(sys.argv[1])
    N = int(sys.argv[2]) if len(sys.argv) > 2 else 1000000
    names = sys.argv[3:]
    for r in c.to_dict("records"):
        if names and r["name"] not in names:
            continue
        try:
            res = run(r, N)
        except Exception as e:  # noqa: BLE001 - reported, never faked
            import traceback
            res = dict(name=r["name"], tic=int(r["tic"]), FPP=np.nan, NFPP=np.nan, error=traceback.format_exc()[-600:])
            print(res, flush=True)
        f = ROOT / "tri_summary.csv"
        pd.DataFrame([res]).to_csv(f, mode="a", header=not f.exists(), index=False)


if __name__ == "__main__":
    main()
