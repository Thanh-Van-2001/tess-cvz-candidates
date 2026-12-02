"""Refine ephemerides of shortlisted signals and check neighbours.

usage: python refine.py shortlist.csv N
 - least-squares trapezoid fit to unfolded data (t0, P, depth, T14, ingress fraction) -> 1-sigma errors
   (Jacobian covariance scaled by reduced chi2), reference epoch at the middle of the data
 - TIC neighbours within 150": flux ratio and the eclipse depth a neighbour would need to mimic the signal
 - Gaia DR3 eclipsing-binary table within 60"
writes results/refined.csv
"""
import sys
import time
import numpy as np
import pandas as pd
import requests
from scipy.optimize import least_squares
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Catalogs
from common import RES
import search as S


def fit_unfolded(L, P, t0, dur, depth):
    t, f, sig = L["t"], L["f"], L["sig"]
    ph = S.phase(t, P, t0)
    m = np.abs(ph) < 2.5 * dur
    t, f, sig = t[m], f[m], sig[m]
    ep = np.round((t - t0) / P)
    eref = np.round(np.median(ep))
    T0 = t0 + eref * P

    def model(p):
        Tc, Pp, dp, T14, f12 = p
        x = S.phase(t, Pp, Tc)
        return S.trapezoid(x, 0.0, dp, T14, f12)

    def res(p):
        return (model(p) - f) / sig
    p0 = [T0, P, max(depth, 1e-5), dur, 0.3]
    lb = [T0 - dur / 2, P * (1 - 1e-3), 0, 0.2 * dur, 0.0]
    ub = [T0 + dur / 2, P * (1 + 1e-3), 0.5, 3 * dur, 1.0]
    best = None
    for f12 in (0.1, 0.4, 0.8):
        p0[4] = f12
        try:
            s = least_squares(res, p0, bounds=(lb, ub), x_scale=[dur / 10, P * 1e-5, depth, dur / 5, 0.2])
            if best is None or s.cost < best.cost:
                best = s
        except Exception:
            pass
    J = best.jac
    chi2r = 2 * best.cost / max(1, t.size - 5)
    try:
        cov = np.linalg.inv(J.T @ J) * max(chi2r, 1.0)
        err = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        err = np.full(5, np.nan)
    Tc, Pp, dp, T14, f12 = best.x
    return dict(T0_btjd=Tc, T0_err=err[0], P_fit=Pp, P_err=err[1], depth_fit=dp, depth_fit_err=err[2],
                T14_fit=T14, T14_err=err[3], f12_fit=f12, chi2r=chi2r)


def neighbours(ra, dec, tmag, depth):
    for k in range(3):
        try:
            nb = Catalogs.query_region(SkyCoord(ra * u.deg, dec * u.deg), radius=150 * u.arcsec,
                                       catalog="TIC").to_pandas()
            break
        except Exception:
            time.sleep(5)
    else:
        return dict(nb_note="TIC query failed")
    nb = nb[nb.dstArcSec > 2.0]
    nb = nb[pd.to_numeric(nb.Tmag, errors="coerce").notna()]
    nb["dT"] = nb.Tmag - tmag
    nb["need_depth"] = depth * 10 ** (0.4 * nb.dT)
    cand = nb[(nb.need_depth < 0.5)]
    close = cand[cand.dstArcSec < 63]
    note = ";".join(f"TIC{int(r.ID)} {r.dstArcSec:.0f}\" T={r.Tmag:.1f} need{r.need_depth*100:.0f}%"
                    for r in cand.sort_values("need_depth").head(4).itertuples())
    return dict(n_nb_150=int(len(nb)), n_neb_possible=int(len(cand)), n_neb_possible_63=int(len(close)),
                brightest_nb_dT=float(nb.dT.min()) if len(nb) else np.nan, nb_note=note)


def gaia_eb(ra, dec, rad_deg=0.0167):
    """Gaia DR3 eclipsing-binary table within 60\" (AIP TAP mirror; ESA archive was unreachable)."""
    import io
    from astropy.io.votable import parse_single_table
    q = ("SELECT v.source_id, v.frequency, g.phot_g_mean_mag, "
         "DISTANCE(POINT('ICRS',g.ra,g.dec),POINT('ICRS',{ra},{dec}))*3600 AS sep "
         "FROM gaiadr3.vari_eclipsing_binary AS v JOIN gaiadr3.gaia_source AS g ON g.source_id=v.source_id "
         "WHERE 1=CONTAINS(POINT('ICRS',g.ra,g.dec),CIRCLE('ICRS',{ra},{dec},{r}))").format(ra=ra, dec=dec, r=rad_deg)
    try:
        for k in range(4):
            r = requests.post("https://gaia.aip.de/tap/sync", data=dict(REQUEST="doQuery", LANG="ADQL", QUERY=q),
                              timeout=180)
            if r.status_code == 200 and r.content.strip():
                break
            time.sleep(15 * (k + 1))
        tab = parse_single_table(io.BytesIO(r.content)).to_table()
        out = []
        for row in tab:
            per = 1.0 / float(row["frequency"]) if float(row["frequency"]) > 0 else np.nan
            out.append(f"GaiaEB {row['source_id']} G={float(row['phot_g_mean_mag']):.1f} P={per:.4f} "
                       f"sep={float(row['sep']):.0f}\"")
        return ";".join(out)
    except Exception as e:  # noqa: BLE001
        return "gaia query failed " + repr(e)[:80]


def main():
    sl = pd.read_csv(RES / (sys.argv[1] if len(sys.argv) > 1 else "shortlist.csv"))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    out = []
    for r in sl.head(n).itertuples():
        d = S.load_star(int(r.tic))
        L = S.prep(d)
        fit = fit_unfolded(L, r.P, r.t0, r.dur, r.depth)
        nb = neighbours(r.ra, r.dec, r.tmag, r.depth)
        g = gaia_eb(r.ra, r.dec)
        row = dict(tic=int(r.tic), P_bls=r.P, **fit, **nb, gaia_eb=g)
        row["T0_bjd"] = row["T0_btjd"] + 2457000.0
        print(row, flush=True)
        out.append(row)
    pd.DataFrame(out).to_csv(RES / "refined.csv", index=False)


if __name__ == "__main__":
    main()
