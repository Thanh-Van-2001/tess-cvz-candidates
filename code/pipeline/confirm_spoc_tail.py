"""Independent-pipeline check: fold TESS-SPOC FFI (PDCSAP, s1-s86) light curves at the QLP ephemeris,
and measure the depth per TESS year in both QLP and SPOC data.

usage: python confirm_spoc.py shortlist.csv N
writes results/confirm_spoc.csv and plots/TIC<tic>_P<P>_spoc.png
"""
import os
import sys
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from wotan import flatten
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RES, RAW, PLOTS, META
import search as S

URL = ("https://archive.stsci.edu/hlsps/tess-spoc/s{s:04d}/target/{a}/{b}/{c}/{d}/"
       "hlsp_tess-spoc_tess_phot_{t16}-s{s:04d}_tess_v1_lc.fits")
YEARS = (("Y1", 1, 13), ("Y3", 27, 39), ("Y5", 61, 69), ("Y7", 87, 200))


def get_spoc(tic, sectors):
    t16 = f"{int(tic):016d}"
    ts, fs, ss = [], [], []
    sess = requests.Session()
    for s in sectors:
        if s > 86:
            continue
        url = URL.format(s=s, a=t16[0:4], b=t16[4:8], c=t16[8:12], d=t16[12:16], t16=t16)
        dest = RAW / f"spoc_{tic}_s{s:04d}.fits"
        try:
            r = sess.get(url, timeout=120)
            if r.status_code != 200:
                continue
            with open(str(dest) + ".part", "wb") as fh:
                fh.write(r.content)
            os.replace(str(dest) + ".part", dest)
            with fits.open(dest) as h:
                d = h[1].data
                t = np.asarray(d["TIME"], float)
                f = np.asarray(d["PDCSAP_FLUX"], float)
                q = np.asarray(d["QUALITY"])
            m = np.isfinite(t) & np.isfinite(f) & (q == 0)
            if m.sum() > 100:
                ts.append(t[m])
                fs.append(f[m] / np.nanmedian(f[m]))
                ss.append(np.full(m.sum(), s))
        except Exception:
            pass
        finally:
            if dest.exists():
                dest.unlink()
    if not ts:
        return None
    return np.concatenate(ts), np.concatenate(fs), np.concatenate(ss)


def depth_at(t, f, sec, P, t0, dur):
    ph = S.phase(t, P, t0)
    core = np.abs(ph) < 0.4 * dur
    oot = (np.abs(ph) > dur) & (np.abs(ph) < 3 * dur)
    if core.sum() < 3 or oot.sum() < 10:
        return np.nan, np.nan, 0
    ep = np.round((t - t0) / P)
    ntr = np.unique(ep[core]).size
    sigD = S.binned_noise(t[np.abs(ph) > dur], f[np.abs(ph) > dur], sec[np.abs(ph) > dur], dur)
    d = np.median(f[oot]) - np.mean(f[core])
    return d, sigD / np.sqrt(max(ntr, 1)), ntr


def per_year(t, f, sec, P, t0, dur):
    out = {}
    for lab, lo, hi in YEARS:
        m = (sec >= lo) & (sec <= hi)
        d, e, n = depth_at(t[m], f[m], sec[m], P, t0, dur) if m.sum() > 200 else (np.nan, np.nan, 0)
        out[lab] = (d, e, n)
    return out


def main():
    sl = pd.read_csv(RES / (sys.argv[1] if len(sys.argv) > 1 else "shortlist.csv"))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    tg = pd.read_csv(META / "targets.csv").set_index("tic")
    rows = []
    for r in sl.head(n).itertuples():
        secs = [int(x) for x in str(tg.loc[r.tic, "sectors"]).split(",")] if r.tic in tg.index else list(range(1, 87))
        L = S.prep(S.load_star(int(r.tic)))
        qy = per_year(L["t"], L["f"], L["sec"], r.P, r.t0, r.dur)
        sp = get_spoc(r.tic, secs)
        row = dict(tic=int(r.tic), P=r.P)
        for k, (d, e, nn) in qy.items():
            row[f"qlp_{k}_depth"], row[f"qlp_{k}_err"], row[f"qlp_{k}_n"] = d, e, nn
        if sp is not None:
            t, f, s = sp
            o = np.argsort(t)
            t, f, s = t[o], f[o], s[o]
            ff = flatten(t, f, method="biweight", window_length=S.WINDOW, break_tolerance=0.4, edge_cutoff=0.0)
            ok = np.isfinite(ff)
            t, ff, s = t[ok], ff[ok], s[ok]
            d, e, nn = depth_at(t, ff, s, r.P, r.t0, r.dur)
            row.update(spoc_depth=d, spoc_err=e, spoc_ntr=nn, spoc_nsec=int(np.unique(s).size),
                       spoc_snr=d / e if e and e > 0 else np.nan)
            for k, (d2, e2, n2) in per_year(t, ff, s, r.P, r.t0, r.dur).items():
                row[f"spoc_{k}_depth"], row[f"spoc_{k}_err"] = d2, e2
            # plot QLP vs SPOC fold
            fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
            w = 3 * r.dur
            edges = np.linspace(-w, w, 41)
            for a, (tt, fl, lab) in zip(ax, ((L["t"], L["f"], "QLP s1-s98"), (t, ff, "TESS-SPOC PDCSAP s1-s86"))):
                ph = S.phase(tt, r.P, r.t0)
                m = np.abs(ph) < w
                idx = np.digitize(ph[m], edges) - 1
                xb = [ph[m][idx == i].mean() for i in range(40) if (idx == i).sum() > 2]
                yb = [np.mean(fl[m][idx == i]) for i in range(40) if (idx == i).sum() > 2]
                eb = [np.std(fl[m][idx == i]) / np.sqrt((idx == i).sum()) for i in range(40) if (idx == i).sum() > 2]
                a.errorbar(np.array(xb) * 24, (np.array(yb) - 1) * 1e6, np.array(eb) * 1e6, fmt="o", ms=3)
                a.axhline(-r.depth * 1e6, ls=":", color="r")
                a.set_title(lab, fontsize=9)
                a.set_xlabel("hours")
            ax[0].set_ylabel("ppm")
            fig.suptitle(f"TIC {int(r.tic)} P={r.P:.5f} d: QLP depth {r.depth*1e6:.0f} ppm; "
                         f"SPOC depth {row['spoc_depth']*1e6:.0f}+-{row['spoc_err']*1e6:.0f} ppm", fontsize=10)
            fig.tight_layout()
            out = PLOTS / f"TIC{int(r.tic)}_P{r.P:.4f}_spoc.png"
            fig.savefig(str(out) + ".part.png", dpi=80)
            plt.close(fig)
            os.replace(str(out) + ".part.png", out)
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        rows.append(row)
    pd.DataFrame(rows).to_csv(RES / "confirm_spoc_tail.csv", index=False)


if __name__ == "__main__":
    main()
