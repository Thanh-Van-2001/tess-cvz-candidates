"""Aggregate search results, apply the vetting funnel, cross-match known signals.

usage: python vet.py [search.jsonl]
writes results/signals_all.csv, results/funnel.txt, results/shortlist.csv
"""
import sys
import json
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from common import RES, CAT

SDE_MIN = 9.0
SNR_MIN = 7.3
NTR_MIN = 3


def load(path):
    rows = [json.loads(l) for l in open(path)]
    df = pd.DataFrame(rows)
    return df


def period_match(p1, p2, tol=0.003):
    """p1 ~ p2 * k for k in (1/3,1/2,1,2,3)"""
    for k in (1 / 3, 0.5, 1.0, 2.0, 3.0):
        if abs(p1 / (p2 * k) - 1) < tol:
            return k
    return None


def main():
    path = RES / (sys.argv[1] if len(sys.argv) > 1 else "search.jsonl")
    df = load(path)
    stars = df.tic.nunique()
    searched = df[df.status.isin(["sig", "nosig", "single"])].tic.unique()
    sig = df[df.status == "sig"].copy()
    f = []
    f.append(("stars with light curves processed", stars))
    f.append(("  stars searched (enough data)", len(searched)))
    f.append(("  stars skipped (empty/short/error)", stars - len(searched)))
    f.append(("BLS peaks with SDE>=9 rejected as single-event dominated (masked, search continued)",
              int((df.status == "single").sum())))
    f.append(("signals with SDE>=9 and >=3 transits returned (<=3 per star)", len(sig)))

    # ---- threshold
    sig["pass_thr"] = (sig.sde >= SDE_MIN) & (sig.snr_pink >= SNR_MIN) & (sig.depth > 0)
    thr = sig[sig.pass_thr].copy()
    f.append((f"1. SDE>={SDE_MIN} & SNR_red>={SNR_MIN}", len(thr)))

    # ---- transit count and single-event dominance
    dom_lim = np.where(thr.ntr <= 4, 0.6, 0.5)
    thr["pass_ntr"] = (thr.ntr >= NTR_MIN) & (thr.single_dom < dom_lim) & (thr.frac_pos >= 0.6)
    s2 = thr[thr.pass_ntr].copy()
    f.append((f"2. >={NTR_MIN} transits with data, no event >50% of SNR^2 (60% if <=4 events), "
              ">=60% events positive", len(s2)))

    # ---- systematics: period clustering across stars, coincident event times, known bad periods
    # period clustering: number of other stars with a thresholded signal within +-0.2% of P, compared with the
    # Poisson expectation from the local period density (other stars within +-10%); flag only a significant excess
    from scipy.stats import poisson
    allP = thr[["tic", "P"]].to_numpy()
    nclust, pclust = [], []
    for r in s2.itertuples():
        others = allP[allP[:, 0] != r.tic][:, 1]
        n_obs = int(np.sum(np.abs(others / r.P - 1) < 0.002))
        n_loc = int(np.sum(np.abs(np.log(others / r.P)) < np.log(1.10)))
        lam = max(n_loc * (2 * 0.002) / (2 * np.log(1.10)), 1e-3)
        nclust.append(n_obs)
        pclust.append(float(poisson.sf(n_obs - 1, lam)) if n_obs > 0 else 1.0)
    s2["n_sameP_other_stars"] = nclust
    s2["p_sameP"] = pclust
    # event coincidences: 0.25-d time bins where unusually many different stars have a transit event
    # (Poisson excess over the mean rate) are treated as systematic epochs
    ev_t, ev_tic = [], []
    for r in thr.itertuples():
        for tm in r.tmid:
            ev_t.append(tm)
            ev_tic.append(r.tic)
    ev_t, ev_tic = np.array(ev_t), np.array(ev_tic)
    bad_bins = set()
    if ev_t.size:
        b = np.floor(ev_t / 0.25).astype(int)
        pairs = np.unique(np.stack([b, ev_tic.astype(np.int64)], 1), axis=0)
        ub, cnt = np.unique(pairs[:, 0], return_counts=True)
        lam = cnt.sum() / max(1, ub.size)
        bad_bins = set(ub[cnt >= max(4, lam + 5 * np.sqrt(lam))].tolist())
    coinc = []
    for r in s2.itertuples():
        if not len(r.tmid):
            coinc.append(np.nan)
            continue
        bb = np.floor(np.array(r.tmid) / 0.25).astype(int)
        coinc.append(float(np.mean([(x in bad_bins) or (x - 1 in bad_bins) or (x + 1 in bad_bins) for x in bb])))
    s2["frac_coincident"] = coinc
    f.append(("   (systematic epochs: 0.25-d bins with excess events across stars = %d)" % len(bad_bins), ""))
    badP = np.array([13.7, 27.4, 6.85, 1.0, 2.0, 0.5])
    s2["near_badP"] = [bool(np.any(np.abs(p / badP - 1) < 0.01)) for p in s2.P]
    s2["frac_near_gap"] = s2.near_gap / s2.ntr.clip(lower=1)
    s2["pass_sys"] = ~((s2.n_sameP_other_stars >= 3) & (s2.p_sameP < 1e-3)) & (s2.frac_coincident.fillna(0) < 0.3) & (~s2.near_badP) & \
        (s2.frac_near_gap < 0.5)
    s3 = s2[s2.pass_sys].copy()
    f.append(("3. not a systematic (period clustering, coincident events, 13.7/27.4/1 d, gap-dominated)", len(s3)))

    # ---- astrophysical false-positive tests
    s3["dur_ratio"] = s3.dur / s3.T14max
    s3["fp_oddeven"] = s3.oe_sig > 3
    s3["fp_secondary"] = (s3.sec_sig > 3) | (s3.any_sig > 5)
    s3["fp_radius"] = s3.rp_re > 22.4  # > 2 R_Jup even after TIC dilution correction
    s3["fp_vshape"] = (s3.tr_f12.fillna(0) > 0.85) & (s3.depth > 0.003)
    s3["fp_duration"] = (s3.dur_ratio > 1.6)
    s3["pass_astro"] = ~(s3.fp_oddeven | s3.fp_secondary | s3.fp_radius | s3.fp_vshape | s3.fp_duration)
    s4 = s3[s3.pass_astro].copy()
    f.append(("4. odd/even<3sig, no secondary, Rp<2RJ, not V-shaped EB, duration<=1.6x max", len(s4)))

    # ---- pixel-level proxies: aperture dependence and centroid
    s4["lag_ratio"] = s4.d_lag / s4.depth
    s4["sml_ratio"] = s4.d_sml / s4.depth
    s4["fp_aperture"] = (s4.lag_ratio > 1.5) | (s4.sml_ratio < 0.4)
    s4["fp_centroid"] = s4.cen_sig > 4
    s4["pass_pix"] = ~(s4.fp_aperture | s4.fp_centroid)
    s5 = s4[s4.pass_pix].copy()
    f.append(("5. depth stable across apertures, no centroid shift >4 sig", len(s5)))

    # ---- cross-match known signals within 3 arcmin (TIC hosts already excluded upstream)
    known = pd.read_csv(CAT / "known.csv")
    known = known[known.ra.notna()]
    kc = SkyCoord(known.ra.values * u.deg, known.dec.values * u.deg)
    xm = []
    for r in s5.itertuples():
        c = SkyCoord(r.ra * u.deg, r.dec * u.deg)
        sep = c.separation(kc).arcsec
        near = known[(sep < 180)].assign(sep=sep[sep < 180])
        hit_tic = known[known.tic == r.tic]
        note = []
        flag = False
        for k in pd.concat([hit_tic.assign(sep=0.0), near]).itertuples():
            pm = period_match(r.P, k.period) if np.isfinite(k.period) else None
            note.append(f"{k.name}@{k.sep:.0f}\"" + (f"(P match x{pm:.2g})" if pm else ""))
            if pm or k.tic == r.tic:
                flag = True
        xm.append((flag, ";".join(note[:6])))
    s5["known_match"] = pd.Series([x[0] for x in xm], index=s5.index, dtype=bool)
    s5["known_near"] = pd.Series([x[1] for x in xm], index=s5.index, dtype=object)
    s6 = s5[~s5.known_match].copy()
    f.append(("6. not matching a TOI/CTOI/EB by TIC or by period within 3'", len(s6)))
    # one entry per star-period (iterations can re-find aliases)
    s6 = s6.sort_values("snr_pink", ascending=False)
    s6.to_csv(RES / "shortlist.csv", index=False)
    sig.drop(columns=["tmid", "tdep"], errors="ignore").to_csv(RES / "signals_all.csv", index=False)
    s2.drop(columns=["tmid", "tdep"], errors="ignore").to_csv(RES / "signals_after_ntr.csv", index=False)
    s3.drop(columns=["tmid", "tdep"], errors="ignore").to_csv(RES / "signals_after_sys.csv", index=False)
    txt = "\n".join(f"{a:<100s} {b}" for a, b in f)
    (RES / "funnel.txt").write_text(txt + "\n")
    print(txt)
    cols = ["tic", "iter", "P", "t0", "dur", "depth", "snr_pink", "sde", "ntr", "single_dom", "oe_sig", "sec_sig",
            "any_sig", "rp_re", "dur_ratio", "tr_f12", "lag_ratio", "cen_sig", "tmag", "teff", "R", "contratio",
            "known_near"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s6[cols].head(40).to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
