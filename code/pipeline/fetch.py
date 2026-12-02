"""Download QLP FFI light curves for targets, reduce to one compressed npz per star, delete FITS.

usage: python fetch.py targets.csv [nthreads]
targets.csv needs columns tic, sectors ("1,2,3").
Per sector we keep QUALITY==0 cadences, bin 200 s data to 10 min, store
 t, f (KSPSAP), fe, fs (small ap), fl (large ap), bkg, cx, cy (SAP_X/Y), sec.
Downloads are written to .part then os.replace'd; reduced npz also atomic.
"""
import os
import sys
import time
import traceback
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from common import LC, RAW, LOGS, qlp_url, atomic_savez, append_jsonl

BIN = 10.0 / 1440.0
_local = threading.local()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "tess-ffi-research/0.1"
    return _local.s


def download(url, dest, tries=4):
    part = dest.with_name(dest.name + ".part")
    for k in range(tries):
        try:
            r = session().get(url, timeout=120)
            if r.status_code == 404:
                return "404"
            r.raise_for_status()
            with open(part, "wb") as fh:
                fh.write(r.content)
            os.replace(part, dest)
            return "ok"
        except Exception as e:  # noqa: BLE001 - network retry, logged on final failure
            err = repr(e)
            time.sleep(2 * (k + 1))
    return "fail:" + err


def bin_sector(t, cols, width):
    """mean-bin all columns onto width-day bins (per sector, never across gaps)."""
    if np.nanmedian(np.diff(t)) > 0.8 * width:
        return t, cols, np.ones(t.size, dtype=np.int16)
    k = np.floor((t - t[0]) / width).astype(np.int64)
    uk, idx, n = np.unique(k, return_inverse=True, return_counts=True)
    tb = np.bincount(idx, weights=t) / n
    out = {}
    for name, c in cols.items():
        out[name] = np.bincount(idx, weights=c) / n
    return tb, out, n.astype(np.int16)


def read_sector(path):
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        hdr0 = h[0].header
        t = np.asarray(d["TIME"], float)
        q = np.asarray(d["QUALITY"])
        # QLP renamed KSPSAP_* -> DET_* in later sectors
        pre = "KSPSAP_FLUX" if "KSPSAP_FLUX" in d.columns.names else "DET_FLUX"
        f = np.asarray(d[pre], float)
        m = (q == 0) & np.isfinite(t) & np.isfinite(f)
        cols = {}
        for k, name in (("f", pre), ("fe", pre + "_ERR"), ("fs", pre + "_SML"),
                        ("fl", pre + "_LAG"), ("bkg", "SAP_BKG"), ("cx", "SAP_X"), ("cy", "SAP_Y"),
                        ("sap", "SAP_FLUX")):
            v = np.asarray(d[name], float)[m]
            cols[k] = np.where(np.isfinite(v), v, np.nan)
        meta = {k: hdr0.get(k) for k in ("TESSMAG", "TEFF", "RADIUS", "LOGG", "MASS", "RA_OBJ", "DEC_OBJ",
                                          "CAMERA", "CCD")}
    t = t[m]
    if t.size < 50:
        return None, meta
    # normalise flux-like columns by their median (sap/bkg kept raw)
    for k in ("f", "fs", "fl"):
        med = np.nanmedian(cols[k])
        cols[k] = cols[k] / med if np.isfinite(med) and med != 0 else cols[k] * np.nan
    # QLP SAP_FLUX / KSPSAP_FLUX are already normalised and KSPSAP_FLUX_ERR is relative
    for k in cols:
        cols[k] = np.where(np.isfinite(cols[k]), cols[k], np.nanmedian(cols[k]))
    tb, cb, n = bin_sector(t, cols, BIN)
    cb["fe"] = cb["fe"] / np.sqrt(n)
    return (tb, cb, n), meta


def process_star(tic, sectors, pool):
    out = LC / f"{tic}.npz"
    if out.exists():
        return "exists", 0
    jobs = {}
    for s in sectors:
        dest = RAW / f"{tic}_s{s:04d}.fits"
        jobs[pool.submit(download, qlp_url(tic, s), dest)] = (s, dest)
    parts, meta, n404, nfail = [], {}, 0, 0
    for fut in as_completed(jobs):
        s, dest = jobs[fut]
        st = fut.result()
        if st == "404":
            n404 += 1
            continue
        if st != "ok":
            nfail += 1
            append_jsonl(LOGS / "fetch_fail.jsonl", dict(tic=int(tic), sector=int(s), err=st))
            continue
        try:
            r, m = read_sector(dest)
            meta = meta or m
            if r is not None:
                tb, cb, n = r
                parts.append((s, tb, cb, n, m.get("CAMERA"), m.get("CCD")))
        except Exception:
            append_jsonl(LOGS / "fetch_fail.jsonl", dict(tic=int(tic), sector=int(s), err=traceback.format_exc()[-300:]))
            nfail += 1
        finally:
            try:
                dest.unlink()
            except FileNotFoundError:
                pass
    if nfail > max(2, len(sectors) // 4):
        return f"fail({nfail})", 0   # retry later, do not write partial star
    if not parts:
        atomic_savez(out, empty=np.array([1]))
        return "empty", 0
    parts.sort(key=lambda x: x[0])
    arr = {k: np.concatenate([p[2][k] for p in parts]).astype(np.float32)
           for k in ("f", "fe", "fs", "fl", "bkg", "cx", "cy")}
    t = np.concatenate([p[1] for p in parts])
    sec = np.concatenate([np.full(p[1].size, p[0], np.int16) for p in parts])
    nb = np.concatenate([p[3] for p in parts])
    cam = np.array([[p[0], p[4] or 0, p[5] or 0] for p in parts], np.int16)
    metaarr = np.array([meta.get(k) if meta.get(k) is not None else np.nan
                        for k in ("TESSMAG", "TEFF", "RADIUS", "LOGG", "MASS", "RA_OBJ", "DEC_OBJ")], float)
    atomic_savez(out, t=t, sec=sec, nb=nb, cam=cam, meta=metaarr, **arr)
    return "ok", len(parts)


def main():
    tg = pd.read_csv(sys.argv[1])
    nthreads = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    pool = ThreadPoolExecutor(nthreads)
    t0 = time.time()
    done = 0
    for i, r in enumerate(tg.itertuples(index=False)):
        secs = [int(x) for x in str(r.sectors).split(",") if x]
        st, ns = process_star(int(r.tic), secs, pool)
        if st != "exists":
            done += 1
        if i % 20 == 0 or st.startswith("fail"):
            print(f"{i+1}/{len(tg)} TIC {r.tic} {st} nsec={ns} elapsed={time.time()-t0:.0f}s", flush=True)
    print("FETCH DONE", done, time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
