"""Locate the source of a transit signal from per-sector difference images (pixvet_fetch.py output).

usage: python pixvet_locate.py cands.csv
Per sector: fit the out-of-transit image O with Gaussian PSFs at the Gaia DR3 positions (common width sigma and a
common WCS shift dx,dy; free non-negative amplitudes + background).  Then, on a sky grid around the target, fit the
difference image D with one PSF (same sigma/shift; amplitude>=0 + constant) -> chi2_s(grid).  Sum over sectors,
take the minimum as the source position.  Errors: bootstrap over sectors.  For the target and every Gaia neighbour
report the offset from the best position in arcsec and in bootstrap sigma, and Delta-chi2.
writes pixvet/locate_<name>.json, pixvet/locate_<name>.png, pixvet/locate_summary.csv
"""
import io
import json
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from astropy.io import fits
from astropy.io.votable import parse_single_table
from astropy.wcs import WCS
from scipy.stats import chi2 as chi2d, norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = Path("/path/to/work/pixvet")
DIFF = ROOT / "diff"
HALF, STEP = 60.0, 1.5
RFIT = 3.5   # fit only pixels within RFIT px of the target (the photometric aperture region)     # grid half-width and step [arcsec]


def gaia_cone(ra, dec, r_arcsec=150):
    """Neighbour list from the TIC (Gaia-based positions, epoch J2000 + proper motions; Tmag used for flux).
    Column 'g' holds Tmag (TESS band), 'source_id' the TIC ID."""
    import time
    from astroquery.mast import Catalogs
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    for k in range(4):
        try:
            t = Catalogs.query_region(SkyCoord(ra * u.deg, dec * u.deg), radius=r_arcsec * u.arcsec,
                                      catalog="TIC").to_pandas()
            break
        except Exception:
            time.sleep(15 * (k + 1))
    else:
        raise RuntimeError("TIC query failed")
    t = t[~t.disposition.fillna("").isin(["ARTIFACT", "SPLIT", "DUPLICATE"])]
    t = t[pd.to_numeric(t.Tmag, errors="coerce").notna()]
    return pd.DataFrame(dict(source_id=t.ID.astype(np.int64).values, ra=t.ra.values, dec=t.dec.values,
                             pmra=pd.to_numeric(t.pmRA, errors="coerce").values,
                             pmdec=pd.to_numeric(t.pmDEC, errors="coerce").values,
                             g=pd.to_numeric(t.Tmag, errors="coerce").values))


def gauss(x0, y0, sig, nx=11, ny=11):
    """x0,y0 arrays (n,) -> (n, ny*nx) Gaussian images, pixel-integrated approx (centre sampling)."""
    yy, xx = np.mgrid[0:ny, 0:nx]
    g = np.exp(-0.5 * (((xx[None] - x0[:, None, None]) ** 2 + (yy[None] - y0[:, None, None]) ** 2) / sig ** 2))
    return g.reshape(len(x0), -1) / (2 * np.pi * sig ** 2)


def fit_direct(O, xs, ys, fl):
    """grid search sigma, dx, dy; linear non-negative-ish amplitudes for bright stars + const."""
    o = O.ravel()
    best = (np.inf, 0.9, 0.0, 0.0)
    keep = fl > fl.max() * 10 ** (-0.4 * 5)
    xs, ys = xs[keep], ys[keep]
    for sig in np.arange(0.55, 1.45, 0.1):
        for dx in np.arange(-0.6, 0.61, 0.1):
            for dy in np.arange(-0.6, 0.61, 0.1):
                G = gauss(xs + dx, ys + dy, sig)
                M = np.vstack([G, np.ones(o.size)]).T
                a, res, *_ = np.linalg.lstsq(M, o, rcond=None)
                r = np.sum((M @ a - o) ** 2)
                if r < best[0]:
                    best = (r, sig, dx, dy)
    return best[1:]


def sector_chi2(D, sD, sig, gx, gy, pixmask=None):
    d = D.ravel()
    w = 1.0 / np.clip(sD.ravel(), np.nanmedian(sD) * 0.3, None) ** 2
    if pixmask is not None:
        w = w * pixmask.ravel()
    G = gauss(gx, gy, sig)                       # (ngrid, npix)
    Sw, Sd = w.sum(), (w * d).sum()
    Sg = G @ w
    Sgg = (G ** 2) @ w
    Sgd = G @ (w * d)
    det = Sgg * Sw - Sg ** 2
    A = (Sgd * Sw - Sg * Sd) / det
    c = (Sd - A * Sg) / Sw
    neg = A < 0                                  # amplitude must be a flux decrease
    A = np.where(neg, 0.0, A)
    c = np.where(neg, Sd / Sw, c)
    chi = (w * d ** 2).sum() - 2 * A * Sgd - 2 * c * Sd + A ** 2 * Sgg + 2 * A * c * Sg + c ** 2 * Sw
    return chi, A


def locate(row, gaia):
    files = sorted(DIFF.glob(f"{row['name']}_s*.npz"))
    ra0, dec0 = row["ra"], row["dec"]
    cosd = np.cos(np.radians(dec0))
    # TIC (J2000) positions propagated to ~2022.0
    dt = 22.0
    gra = gaia.ra + np.nan_to_num(gaia.pmra) * dt / 3.6e6 / cosd
    gdec = gaia.dec + np.nan_to_num(gaia.pmdec) * dt / 3.6e6
    gxi = (gra - ra0) * cosd * 3600
    get = (gdec - dec0) * 3600
    gflux = 10 ** (-0.4 * (gaia.g - gaia.g.min()))
    # target = Gaia source closest to the TIC position
    it = int(np.argmin(np.hypot(gxi, get)))
    xi = np.arange(-HALF, HALF + 1e-6, STEP)
    XI, ET = np.meshgrid(xi, xi)
    chis, secs, amps, tgt_amp = [], [], [], []
    for fpath in files:
        z = np.load(fpath, allow_pickle=False)
        D, O, ne = z["D"], z["O"], int(z["ne"])
        sDn, sDe = z["sD_noise"], z["sD_ep"]
        # white-noise error from the pixel time series; inflate by the epoch-to-epoch scatter when it is
        # measurable (>=6 epochs), otherwise by a fixed 1.3 red-noise allowance
        sD = np.maximum(sDn, sDe) if ne >= 3 and np.isfinite(sDe).all() else 1.5 * sDn
        if not (np.isfinite(D).all() and np.isfinite(sD).all()) or np.any(sD <= 0):
            continue
        hdr = fits.Header.fromstring(str(z["wcs"]))
        w = WCS(hdr)
        sx, sy = w.all_world2pix(gra.values, gdec.values, 0)
        sig, dx, dy = fit_direct(O, np.asarray(sx), np.asarray(sy), gflux.values)
        px, py = w.all_world2pix(ra0 + XI.ravel() / 3600 / cosd, dec0 + ET.ravel() / 3600, 0)
        yy, xx = np.mgrid[0:D.shape[0], 0:D.shape[1]]
        pm = (np.hypot(xx - (sx[it] + dx), yy - (sy[it] + dy)) <= RFIT).astype(float)
        chi, A = sector_chi2(D, sD, sig, np.asarray(px) + dx, np.asarray(py) + dy, pm)
        chis.append(chi)
        amps.append(A)
        secs.append(int(z["sector"]))
        # amplitude of the target in the direct image, for a depth sanity check
        Gt = gauss(np.array([sx[it] + dx]), np.array([sy[it] + dy]), sig)[0]
        tgt_amp.append(float(np.sum(Gt * O.ravel()) / np.sum(Gt ** 2)))
    if not chis:
        raise RuntimeError("no usable sectors")
    chis = np.array(chis)
    tot = chis.sum(0)
    j = int(np.argmin(tot))
    best = np.array([XI.ravel()[j], ET.ravel()[j]])
    dchi = (tot - tot[j]).reshape(XI.shape)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(400):
        idx = rng.integers(0, len(chis), len(chis))
        jb = int(np.argmin(chis[idx].sum(0)))
        boots.append((XI.ravel()[jb], ET.ravel()[jb]))
    boots = np.array(boots)
    cov = np.cov(boots.T) + np.eye(2) * (STEP / np.sqrt(12)) ** 2
    icov = np.linalg.inv(cov)

    def at(xx, yy):
        k = np.argmin(np.hypot(XI.ravel() - xx, ET.ravel() - yy))
        return float(tot[k] - tot[j])

    def sig_of(xx, yy):
        v = np.array([xx, yy]) - best
        m2 = float(v @ icov @ v)
        return float(norm.isf(chi2d.sf(m2, 2) / 2)) if m2 > 0 else 0.0, m2

    stars = []
    for k in range(len(gaia)):
        dist = float(np.hypot(gxi[k] - best[0], get[k] - best[1]))
        if np.hypot(gxi[k], get[k]) > 120:
            continue
        s_boot, _ = sig_of(gxi[k], get[k])
        dc = at(gxi[k], get[k]) if max(abs(gxi[k]), abs(get[k])) <= HALF else np.nan
        s_chi = float(norm.isf(chi2d.sf(dc, 2) / 2)) if np.isfinite(dc) and dc > 0 else 0.0
        stars.append(dict(source_id=int(gaia.source_id.iloc[k]), g=float(gaia.g.iloc[k]),
                          sep_target=float(np.hypot(gxi[k] - gxi[it], get[k] - get[it])),
                          dist_best=dist, sigma_boot=s_boot, dchi2=dc, sigma_chi2=s_chi, is_target=(k == it)))
    stars = sorted(stars, key=lambda s: s["dist_best"])
    off_t = float(np.hypot(best[0] - gxi[it], best[1] - get[it]))
    s_t, _ = sig_of(gxi[it], get[it])
    jb = j
    Abest = np.array([a[jb] for a in amps])
    depth_implied = float(np.median(Abest / np.array(tgt_amp)))
    res = dict(name=row["name"], tic=int(row["tic"]), nsec=len(secs), best_dxi=float(best[0]), best_deta=float(best[1]),
               offset_from_target_arcsec=off_t, boot_sigma_xi=float(np.sqrt(cov[0, 0])),
               boot_sigma_eta=float(np.sqrt(cov[1, 1])), offset_sigma_boot=s_t,
               dchi2_target=at(gxi[it], get[it]),
               sigma_chi2_target=float(norm.isf(chi2d.sf(at(gxi[it], get[it]), 2) / 2)) if at(gxi[it], get[it]) > 0 else 0.0, depth_implied_if_on_target=depth_implied, depth_lc=row["depth"],
               stars=stars[:12])
    # plot
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    im = ax[0].imshow(np.sqrt(np.clip(dchi, 0, 100)), origin="lower", extent=[-HALF, HALF, -HALF, HALF],
                      cmap="viridis_r")
    plt.colorbar(im, ax=ax[0], label="sqrt(Delta chi2)")
    ax[0].contour(XI, ET, dchi, levels=[2.30, 6.18, 11.8], colors="w", linewidths=0.8)
    sz = np.clip(80 * 10 ** (-0.2 * (gaia.g - gaia.g.min())), 4, 120)
    m = (np.abs(gxi) <= HALF) & (np.abs(get) <= HALF)
    ax[0].scatter(gxi[m], get[m], s=sz[m], facecolors="none", edgecolors="r")
    ax[0].plot(gxi[it], get[it], "r+", ms=14)
    ax[0].plot(best[0], best[1], "kx", ms=10)
    ax[0].scatter(boots[:, 0], boots[:, 1], s=2, c="k", alpha=0.2)
    ax[0].set_xlim(HALF, -HALF)
    ax[0].set_xlabel("dRA*cos(dec) [arcsec] (East left)")
    ax[0].set_ylabel("dDec [arcsec]")
    ax[0].set_title(f"{row['name']}: best offset {off_t:.1f}\" ({s_t:.1f} sigma), {len(secs)} sectors", fontsize=9)
    # per-sector best positions
    for c_ in chis:
        k = int(np.argmin(c_))
        ax[1].plot(XI.ravel()[k], ET.ravel()[k], "b.", alpha=0.5)
    ax[1].scatter(gxi[m], get[m], s=sz[m], facecolors="none", edgecolors="r")
    ax[1].plot(gxi[it], get[it], "r+", ms=14)
    ax[1].plot(best[0], best[1], "kx", ms=10)
    ax[1].set_xlim(HALF, -HALF)
    ax[1].set_ylim(-HALF, HALF)
    ax[1].set_title("per-sector best positions (blue); Gaia DR3 (red, size~flux); +target, x combined", fontsize=9)
    ax[1].set_xlabel("dRA*cos(dec) [arcsec]")
    fig.tight_layout()
    out = ROOT / f"locate_{row['name']}.png"
    fig.savefig(str(out) + ".part.png", dpi=85)
    plt.close(fig)
    import os
    os.replace(str(out) + ".part.png", out)
    (ROOT / f"locate_{row['name']}.json").write_text(json.dumps(res, indent=1))
    np.savez(ROOT / f"locate_{row['name']}.npz", XI=XI, ET=ET, dchi=dchi, gxi=np.asarray(gxi), get=np.asarray(get),
             tmag=np.asarray(gaia.g), tic=np.asarray(gaia.source_id), it=it, best=best, boots=boots,
             secs=np.array(secs))
    return res


def main():
    c = pd.read_csv(sys.argv[1])
    names = sys.argv[2:] if len(sys.argv) > 2 else None
    rows = []
    gcache = {}
    for r in c.to_dict("records"):
        if names and r["name"] not in names:
            continue
        if r["tic"] not in gcache:
            g = gaia_cone(r["ra"], r["dec"])
            gt = g.iloc[np.argmin(np.hypot((g.ra - r["ra"]) * np.cos(np.radians(r["dec"])), g.dec - r["dec"]))].g
            gcache[r["tic"]] = g[g.g < gt + 8].reset_index(drop=True)
        res = locate(r, gcache[r["tic"]])
        st = res.pop("stars")
        near = [s for s in st if not s["is_target"]][:3]
        res["closest_neighbours"] = "; ".join(f"TIC{s['source_id']} T={s['g']:.1f} sep_t={s['sep_target']:.0f}\" "
                                             f"dist={s['dist_best']:.1f}\" (dchi2={s['dchi2']:.1f}, {s['sigma_chi2']:.1f}sig; boot {s['sigma_boot']:.1f}sig)"
                                             for s in near)
        print(res, flush=True)
        rows.append(res)
    pd.DataFrame(rows).to_csv(ROOT / "locate_summary.csv", index=False)


if __name__ == "__main__":
    main()
