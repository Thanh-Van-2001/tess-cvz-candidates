"""TESScut (SPOC FFI) cutouts -> per-sector in-transit difference images.

usage: python pixvet_fetch.py cands.csv [nthreads]
cands.csv: name,tic,ra,dec,P,T0_btjd,T14_d,sectors   (one row per signal; same TIC may repeat)
For every (TIC, sector) an 11x11 cutout is downloaded once (.part -> rename), and for every signal on that TIC:
  per transit epoch: diff = mean(out-of-transit, both sides) - mean(in-transit)   [per pixel, flux units]
  D = mean over epochs, sD = std over epochs / sqrt(Ne), O = mean out-of-transit image
saved to pixvet/diff/<name>_s<sector>.npz together with the cutout WCS header; the FITS is then deleted.
"""
import io
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from astropy.io import fits

ROOT = Path("/path/to/work/pixvet")
CUT = ROOT / "cut"
DIFF = ROOT / "diff"
for d in (CUT, DIFF):
    d.mkdir(parents=True, exist_ok=True)
API = "https://mast.stsci.edu/tesscut/api/v0.1/astrocut?ra={ra}&dec={dec}&y=11&x=11&sector={s}"


def fetch(tic, ra, dec, s):
    dest = CUT / f"{tic}_s{s:04d}.fits"
    if dest.exists():
        return dest
    for k in range(4):
        try:
            r = requests.get(API.format(ra=ra, dec=dec, s=s), timeout=600)
            if r.status_code != 200 or len(r.content) < 1000:
                time.sleep(10 * (k + 1))
                continue
            z = zipfile.ZipFile(io.BytesIO(r.content))
            names = [n for n in z.namelist() if n.endswith(".fits")]
            if not names:
                return None
            part = dest.with_name(dest.name + ".part")
            with open(part, "wb") as fh:
                fh.write(z.read(names[0]))
            os.replace(part, dest)
            return dest
        except Exception as e:  # noqa: BLE001 - retried; final failure logged by caller
            last = repr(e)[:120]
            time.sleep(10 * (k + 1))
    print("FAIL", tic, s, flush=True)
    return None


def diff_images(path, sigs):
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        t = np.asarray(d["TIME"], float)
        f = np.asarray(d["FLUX"], float)
        q = np.asarray(d["QUALITY"])
        whdr = h[2].header.tostring()
    good = (q == 0) & np.isfinite(t) & np.all(np.isfinite(f.reshape(len(t), -1)), axis=1)
    t, f = t[good], f[good]
    out = []
    # per-pixel white-noise level per cadence from first differences (robust; slow trends cancel)
    dflux = np.diff(f, axis=0)
    sig_pt = 1.4826 * np.median(np.abs(dflux - np.median(dflux, 0)), axis=0) / np.sqrt(2)
    for sg in sigs:
        P, T0, T14 = sg["P"], sg["T0_btjd"], sg["T14_d"]
        if t.size < 100:
            continue
        ep = np.round((t - T0) / P)
        dt = t - (T0 + ep * P)
        diffs, outs, var = [], [], []
        for e in np.unique(ep):
            m = ep == e
            tin = m & (np.abs(dt) < 0.4 * T14)
            w = max(T14, 0.1)
            left = m & (dt < -0.75 * T14) & (dt > -0.75 * T14 - w)
            right = m & (dt > 0.75 * T14) & (dt < 0.75 * T14 + w)
            if tin.sum() < 2 or left.sum() < 2 or right.sum() < 2:
                continue
            o = 0.5 * (f[left].mean(0) + f[right].mean(0))
            diffs.append(o - f[tin].mean(0))
            outs.append(o)
            var.append(sig_pt ** 2 * (1.0 / tin.sum() + 0.25 * (1.0 / left.sum() + 1.0 / right.sum())))
        if len(diffs) < 1:
            continue
        diffs = np.array(diffs)
        D = diffs.mean(0)
        sD_noise = np.sqrt(np.sum(var, 0)) / len(diffs)
        sD_ep = diffs.std(0, ddof=1) / np.sqrt(len(diffs)) if len(diffs) >= 2 else np.full(D.shape, np.nan)
        O = np.mean(outs, 0)
        out.append((sg["name"], D, sD_noise, sD_ep, O, len(diffs), whdr))
    return out


def work(args):
    tic, ra, dec, s, sigs = args
    todo = [sg for sg in sigs if not (DIFF / f"{sg['name']}_s{s:04d}.npz").exists()]
    if not todo:
        return
    p = fetch(tic, ra, dec, s)
    if p is None:
        return
    try:
        for name, D, sDn, sDe, O, ne, whdr in diff_images(p, todo):
            tmp = DIFF / f"{name}_s{s:04d}.part.npz"
            np.savez(tmp, D=D, sD_noise=sDn, sD_ep=sDe, O=O, ne=ne, wcs=whdr, sector=s)
            os.replace(tmp, DIFF / f"{name}_s{s:04d}.npz")
        print("ok", tic, s, flush=True)
    except Exception as e:  # noqa: BLE001
        print("ERR", tic, s, repr(e)[:150], flush=True)
    finally:
        p.unlink(missing_ok=True)


def main():
    c = pd.read_csv(sys.argv[1])
    nth = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = []
    for tic, g in c.groupby("tic"):
        sigs = g.to_dict("records")
        secs = sorted({int(x) for x in str(g.iloc[0]["sectors"]).split(",") if x})
        for s in secs:
            jobs.append((int(tic), float(g.iloc[0]["ra"]), float(g.iloc[0]["dec"]), s, sigs))
    print(len(jobs), "cutouts", flush=True)
    with ThreadPoolExecutor(nth) as ex:
        list(ex.map(work, jobs))
    print("FETCH DONE", flush=True)


if __name__ == "__main__":
    main()
