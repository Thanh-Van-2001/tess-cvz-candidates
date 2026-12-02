"""Transit search on stitched multi-sector QLP light curves.

usage: python search.py targets.csv [nproc] [out.jsonl]
For each star: wotan biweight flatten -> 30-min bins -> astropy BLS (fast) over an Ofir-style
frequency grid (P 0.8-100 d) -> up to 3 iterations (mask & re-search) -> per-signal vetting
statistics on the 10-min data. One JSON line per signal (or a 'nosig' line per star).
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
import json
import time
import traceback
import warnings
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.optimize import least_squares
from astropy.timeseries import BoxLeastSquares
from wotan import flatten
from common import LC, RES, LOGS, append_jsonl

warnings.filterwarnings("ignore")
PMIN, PMAX = 0.8, 100.0
DURS = np.array([0.03, 0.045, 0.065, 0.09, 0.125, 0.17, 0.23, 0.31, 0.42])
SBIN = 30.0 / 1440.0
WINDOW = 1.25
NITER = 3
OS = 1.0
# period chunks: (pmin, pmax, search-bin width [d], durations)
CHUNKS = [(0.8, 4.0, 30.0 / 1440, DURS[:6]), (4.0, 20.0, 30.0 / 1440, DURS[1:8]),
          (20.0, 100.0, 60.0 / 1440, DURS[2:])]
G_DAY = 2.959122082855911e-4  # AU^3 / (Msun day^2)
RSUN_AU = 0.00465047


def mad_std(x):
    x = x[np.isfinite(x)]
    return 1.4826 * np.median(np.abs(x - np.median(x))) if x.size else np.nan


def load_star(tic):
    d = np.load(LC / f"{tic}.npz")
    if "t" not in d:
        return None
    out = {k: d[k] for k in d.files}
    return out


def prep(d):
    t = d["t"].astype(float)
    f = d["f"].astype(float)
    sec = d["sec"].astype(int)
    o = np.argsort(t)
    t, f, sec = t[o], f[o], sec[o]
    extra = {k: d[k][o].astype(float) for k in ("fs", "fl", "cx", "cy", "bkg")}
    flat, trend = flatten(t, f, method="biweight", window_length=WINDOW, break_tolerance=0.4,
                          edge_cutoff=0.0, return_trend=True)
    ok = np.isfinite(flat)
    # per-sector robust noise; drop hopeless sectors (noise > 4x median sector noise)
    sig = np.full(t.size, np.nan)
    snoise = {}
    for s in np.unique(sec):
        m = (sec == s) & ok
        if m.sum() < 100:
            ok &= sec != s
            continue
        snoise[s] = mad_std(flat[m])
    med_noise = np.median(list(snoise.values())) if snoise else np.nan
    for s, v in snoise.items():
        if not np.isfinite(v) or v > 4 * med_noise:
            ok &= sec != s
        else:
            sig[sec == s] = v
    # upward outliers and extreme isolated drops (single cadences > 10 sigma below neighbours)
    resid = (flat - 1.0) / sig
    ok &= ~(resid > 4.0)
    lo = resid < -10.0
    if lo.any():
        nb = np.zeros_like(lo)
        nb[1:] |= resid[:-1] < -3
        nb[:-1] |= resid[1:] < -3
        ok &= ~(lo & ~nb)
    ok &= np.isfinite(sig)
    res = dict(t=t[ok], f=flat[ok], sig=sig[ok], sec=sec[ok], raw=f[ok], trend=trend[ok])
    res.update({k: v[ok] for k, v in extra.items()})
    return res


def bin_search(t, f, sig, sec, width=SBIN):
    tb, fb, eb = [], [], []
    for s in np.unique(sec):
        m = sec == s
        ts, fs, ss = t[m], f[m], sig[m]
        k = np.floor((ts - ts[0]) / width).astype(int)
        uk, idx, n = np.unique(k, return_inverse=True, return_counts=True)
        w = 1.0 / ss ** 2
        sw = np.bincount(idx, weights=w)
        tb.append(np.bincount(idx, weights=ts * w) / sw)
        fb.append(np.bincount(idx, weights=fs * w) / sw)
        eb.append(1.0 / np.sqrt(sw))
    return np.concatenate(tb), np.concatenate(fb), np.concatenate(eb)


def period_grid(T, R, M, pmax, pmin=PMIN):
    """frequency grid with step so that phase drift over baseline T < D(P)/OS."""
    rho_fac = R / M ** (1.0 / 3.0)
    f = 1.0 / pmax
    fs = []
    fmax = 1.0 / pmin
    while f < fmax:
        P = 1.0 / f
        dexp = 0.54 * (P / 365.25) ** (1.0 / 3.0) * rho_fac  # central-transit duration [d]
        D = max(0.025, 0.5 * dexp)
        fs.append(f)
        f += D * f / (OS * T)
    return np.sort(1.0 / np.array(fs))


def sde_of(power):
    n = power.size
    blk = 4000
    nb = max(1, n // blk)
    edges = np.linspace(0, n, nb + 1).astype(int)
    cen = np.array([(edges[i] + edges[i + 1]) / 2 for i in range(nb)])
    med = np.array([np.median(power[edges[i]:edges[i + 1]]) for i in range(nb)])
    trend = np.interp(np.arange(n), cen, med) if nb > 1 else np.full(n, med[0])
    p = power - trend
    sd = np.std(p)
    return p / sd if sd > 0 else p * 0, trend


def phase(t, P, t0):
    return ((t - t0 + 0.5 * P) % P) - 0.5 * P


def box_depth(f, w, m_in, m_out):
    if m_in.sum() < 3 or m_out.sum() < 10:
        return np.nan, np.nan
    win = w[m_in]
    din = np.sum(f[m_in] * win) / win.sum()
    dout = np.median(f[m_out])
    return dout - din, 1.0 / np.sqrt(win.sum())


def binned_noise(t, f, sec, width):
    """robust std of out-of-transit flux binned at the transit duration (red-noise aware)."""
    vals = []
    for s in np.unique(sec):
        m = sec == s
        ts, fs = t[m], f[m]
        k = np.floor((ts - ts[0]) / width).astype(int)
        uk, idx, n = np.unique(k, return_inverse=True, return_counts=True)
        mb = np.bincount(idx, weights=fs) / n
        full = n >= max(2, 0.6 * n.max())
        vals.append(mb[full])
    v = np.concatenate(vals) if vals else np.array([])
    return mad_std(v) if v.size > 10 else np.nan


def trapezoid(ph, t0, depth, T14, f12):
    T12 = f12 * T14 / 2.0 if T14 > 0 else 0.0
    x = np.abs(ph - t0)
    y = np.zeros_like(ph)
    full = x <= T14 / 2 - T12
    ing = (x > T14 / 2 - T12) & (x < T14 / 2)
    y[full] = depth
    if T12 > 0:
        y[ing] = depth * (T14 / 2 - x[ing]) / T12
    return 1.0 - y


def fit_trapezoid(ph, f, dur, depth):
    m = np.abs(ph) < 2.5 * dur
    if m.sum() < 20:
        return dict(tr_ok=False)
    x, y = ph[m], f[m]
    o = np.argsort(x)
    x, y = x[o], y[o]
    nb = 60
    edges = np.linspace(-2.5 * dur, 2.5 * dur, nb + 1)
    idx = np.digitize(x, edges) - 1
    xb = np.array([x[idx == i].mean() if (idx == i).any() else np.nan for i in range(nb)])
    yb = np.array([np.median(y[idx == i]) if (idx == i).sum() > 2 else np.nan for i in range(nb)])
    ok = np.isfinite(xb) & np.isfinite(yb)
    if ok.sum() < 15:
        return dict(tr_ok=False)
    xb, yb = xb[ok], yb[ok]

    def r(p):
        return trapezoid(xb, *p) - yb
    best = None
    for f12 in (0.1, 0.5, 0.9):
        try:
            s = least_squares(r, [0.0, max(depth, 1e-5), dur, f12],
                              bounds=([-dur / 2, 0, dur * 0.2, 0.0], [dur / 2, 1.0, dur * 2.5, 1.0]))
            if best is None or s.cost < best.cost:
                best = s
        except Exception:
            pass
    if best is None:
        return dict(tr_ok=False)
    t0, dp, T14, f12 = best.x
    return dict(tr_ok=True, tr_dt0=t0, tr_depth=dp, tr_T14=T14, tr_f12=f12)


def vet_signal(L, P, t0, dur, star):
    t, f, sig, sec = L["t"], L["f"], L["sig"], L["sec"]
    w = 1.0 / sig ** 2
    ph = phase(t, P, t0)
    core = np.abs(ph) < 0.4 * dur
    intr = np.abs(ph) < 0.5 * dur
    oot = (np.abs(ph) > 1.0 * dur) & (np.abs(ph) < 3.0 * dur)
    depth, derr_w = box_depth(f, w, core, oot)
    oot_all = np.abs(ph) > 1.0 * dur
    sigD = binned_noise(t[oot_all], f[oot_all], sec[oot_all], dur)
    epoch = np.round((t - t0) / P).astype(int)
    cad = np.median(np.diff(t))
    ep_in = epoch[intr]
    ue, cnt = np.unique(ep_in, return_counts=True)
    # expected in-transit cadences per epoch, per local cadence (10 or 30 min)
    loc_cad = {}
    for e in ue:
        mm = intr & (epoch == e)
        dt = np.diff(t[(epoch == e) & (np.abs(ph) < 3 * dur)])
        loc_cad[e] = np.median(dt) if dt.size else cad
    good_ep = [e for e, c in zip(ue, cnt) if c >= 0.5 * dur / max(loc_cad[e], 1e-3)]
    ntr = len(good_ep)
    # per-transit depths
    per = []
    for e in good_ep:
        mi = core & (epoch == e)
        mo = oot & (epoch == e)
        if mi.sum() >= 2 and mo.sum() >= 5:
            d_e = np.median(f[mo]) - np.sum(f[mi] * w[mi]) / w[mi].sum()
            ee = sigD * np.sqrt(1.0) if np.isfinite(sigD) else 1.0 / np.sqrt(w[mi].sum())
            per.append((e, d_e, ee, float(np.mean(t[mi]))))
    per = np.array(per) if per else np.zeros((0, 4))
    snr_w = depth / derr_w if derr_w > 0 else np.nan
    snr_p = depth / sigD * np.sqrt(max(ntr, 1)) if np.isfinite(sigD) and sigD > 0 else np.nan
    if per.shape[0] >= 2:
        s2 = (per[:, 1] / per[:, 2]) ** 2 * np.sign(per[:, 1])
        dom = float(np.max(s2) / np.sum(np.clip(s2, 0, None))) if np.sum(np.clip(s2, 0, None)) > 0 else 1.0
        chi2 = float(np.sum(((per[:, 1] - depth) / per[:, 2]) ** 2) / max(1, per.shape[0] - 1))
        frac_pos = float(np.mean(per[:, 1] > 0))
    else:
        dom, chi2, frac_pos = 1.0, np.nan, np.nan
    # odd / even
    odd = core & (epoch % 2 == 1)
    even = core & (epoch % 2 == 0)
    d_odd, e_odd = box_depth(f, w, odd, oot & (epoch % 2 == 1))
    d_even, e_even = box_depth(f, w, even, oot & (epoch % 2 == 0))
    n_odd = len([e for e in good_ep if e % 2 == 1])
    n_even = ntr - n_odd
    if np.isfinite(sigD):
        e_odd = sigD / np.sqrt(max(n_odd, 1))
        e_even = sigD / np.sqrt(max(n_even, 1))
    oe_sig = abs(d_odd - d_even) / np.hypot(e_odd, e_even) if np.isfinite(d_odd) and np.isfinite(d_even) else np.nan
    # secondary at phase 0.5 and anywhere
    ph2 = phase(t, P, t0 + 0.5 * P)
    sec_in = np.abs(ph2) < 0.4 * dur
    sec_out = (np.abs(ph2) > 1.0 * dur) & (np.abs(ph2) < 3.0 * dur)
    d_sec, _ = box_depth(f, w, sec_in, sec_out)
    n_sec_ep = np.unique(np.round((t[sec_in] - t0 - 0.5 * P) / P)).size
    sec_sig = d_sec / (sigD / np.sqrt(max(n_sec_ep, 1))) if np.isfinite(sigD) and np.isfinite(d_sec) else np.nan
    # scan all phases for the most significant other dip (eccentric EB secondary)
    best_any, best_ph = 0.0, np.nan
    phn = (t - t0) % P
    step = max(dur / 3.0, 0.01)
    centers = np.arange(1.5 * dur, P - 1.5 * dur, step)
    if centers.size and centers.size < 20000:
        order = np.argsort(phn)
        phs, fsrt, wsrt = phn[order], f[order], w[order]
        cw = np.concatenate([[0], np.cumsum(wsrt)])
        cfw = np.concatenate([[0], np.cumsum(fsrt * wsrt)])
        lo = np.searchsorted(phs, centers - 0.4 * dur)
        hi = np.searchsorted(phs, centers + 0.4 * dur)
        sw = cw[hi] - cw[lo]
        good = sw > 0
        mean_in = np.where(good, (cfw[hi] - cfw[lo]) / np.where(good, sw, 1), np.nan)
        nep = np.maximum(1, np.round(ntr * 0.8))
        sig_any = (1.0 - mean_in) / (sigD / np.sqrt(nep)) if np.isfinite(sigD) else np.full(centers.size, np.nan)
        if np.isfinite(sig_any).any():
            j = np.nanargmax(sig_any)
            best_any, best_ph = float(sig_any[j]), float(centers[j] / P)
    # aperture dependence (small/large aperture depths, own flattening)
    ap = {}
    for k in ("fs", "fl"):
        try:
            fk = flatten(t, L[k], method="biweight", window_length=WINDOW, break_tolerance=0.4, edge_cutoff=0.0)
            okk = np.isfinite(fk)
            dk, _ = box_depth(fk[okk], w[okk], core[okk], oot[okk])
            ap[k] = dk
        except Exception:
            ap[k] = np.nan
    # centroid shift (in - out, per sector, averaged)
    shifts = []
    for s in np.unique(sec[intr]):
        ms = sec == s
        mi = ms & core
        mo = ms & oot
        if mi.sum() >= 3 and mo.sum() >= 10:
            dx = np.nanmean(L["cx"][mi]) - np.nanmean(L["cx"][mo])
            dy = np.nanmean(L["cy"][mi]) - np.nanmean(L["cy"][mo])
            ex = np.nanstd(L["cx"][mo]) / np.sqrt(mi.sum())
            ey = np.nanstd(L["cy"][mo]) / np.sqrt(mi.sum())
            shifts.append((dx, dy, ex, ey))
    if shifts:
        sh = np.array(shifts)
        wx, wy = 1 / sh[:, 2] ** 2, 1 / sh[:, 3] ** 2
        mx, my = np.sum(sh[:, 0] * wx) / wx.sum(), np.sum(sh[:, 1] * wy) / wy.sum()
        cen_sig = float(np.hypot(mx * np.sqrt(wx.sum()), my * np.sqrt(wy.sum())))
        cen_shift = float(np.hypot(mx, my))
    else:
        cen_sig, cen_shift = np.nan, np.nan
    # gaps: transits whose +-1.5 dur window has a data hole > 0.25 dur next to it
    near_gap = 0
    for e in good_ep:
        tm = t0 + e * P
        mm = np.abs(t - tm) < 1.5 * dur + 0.3
        tt = t[mm]
        if tt.size < 3 or np.max(np.diff(tt)) > 0.3 or tt.min() > tm - 1.5 * dur or tt.max() < tm + 1.5 * dur:
            near_gap += 1
    tr = fit_trapezoid(ph, f, dur, depth)
    # stellar expectations
    R, M = star["R"], star["M"]
    a_au = (G_DAY * M * P ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
    aR = a_au / (R * RSUN_AU)
    k = np.sqrt(max(depth, 0))
    T14max = P / np.pi * np.arcsin(min(1.0, (1 + k) / aR)) if aR > 1 else np.nan
    dil = 1.0 + (star["contratio"] if np.isfinite(star["contratio"]) else 0.0)
    rp_re = np.sqrt(max(depth, 0) * dil) * R * 109.076
    return dict(
        P=P, t0=t0, t0_btjd=t0, dur=dur, depth=depth, depth_err=derr_w, snr_white=snr_w, snr_pink=snr_p,
        sigD=sigD, ntr=ntr, n_epochs_any=int(len(ue)), single_dom=dom, chi2_tr=chi2, frac_pos=frac_pos,
        d_odd=d_odd, d_even=d_even, oe_sig=oe_sig, d_sec=d_sec, sec_sig=sec_sig, any_sig=best_any,
        any_phase=best_ph, d_sml=ap.get("fs"), d_lag=ap.get("fl"), cen_shift_px=cen_shift, cen_sig=cen_sig,
        near_gap=near_gap, T14max=T14max, aR=aR, rp_re=rp_re, dil=dil,
        tmid=[float(x) for x in per[:, 3]] if per.size else [], tdep=[float(x) for x in per[:, 1]] if per.size else [],
        **tr)


def _f(x):
    try:
        x = float(x)
        return x
    except (TypeError, ValueError):
        return np.nan


def run_star(row):
    tic = int(row["tic"])
    t_start = time.time()
    try:
        d = load_star(tic)
        if d is None:
            return [dict(tic=tic, status="empty")]
        meta = d["meta"]
        R = _f(row.get("rad"))
        R = R if np.isfinite(R) and R > 0 else (meta[2] if np.isfinite(meta[2]) and meta[2] > 0 else 1.0)
        M = _f(row.get("mass"))
        M = M if np.isfinite(M) and M > 0 else (meta[4] if np.isfinite(meta[4]) and meta[4] > 0 else 1.0)
        star = dict(R=float(R), M=float(M), contratio=_f(row.get("contratio")))
        L = prep(d)
        t = L["t"]
        if t.size < 2000:
            return [dict(tic=tic, status="short", npts=int(t.size))]
        T = t.max() - t.min()
        pmax_all = min(PMAX, T / 2.0)
        chunks = []
        for (p1, p2, wbin, durs) in CHUNKS:
            if p1 >= pmax_all:
                continue
            tb, fb, eb = bin_search(L["t"], L["f"], L["sig"], L["sec"], wbin)
            per = period_grid(T, star["R"], star["M"], min(p2, pmax_all), p1)
            chunks.append(dict(tb=tb, fb=fb, eb=eb, per=per, durs=durs, mask=np.ones(tb.size, bool)))
        nper = int(sum(c["per"].size for c in chunks))
        maskL = np.ones(t.size, bool)
        out = []
        n_single = 0

        def apply_mask(Pm, t0m, durm, single=False):
            for c in chunks:
                if single:
                    c["mask"] &= np.abs(c["tb"] - t0m) > 1.5 * durm
                else:
                    c["mask"] &= np.abs(phase(c["tb"], Pm, t0m)) > 1.5 * durm
            if single:
                return np.abs(t - t0m) > 1.5 * durm
            return np.abs(phase(t, Pm, t0m)) > 1.5 * durm

        for it in range(NITER):
            peaks = []
            for ci, c in enumerate(chunks):
                m = c["mask"]
                if m.sum() < 500:
                    continue
                bls = BoxLeastSquares(c["tb"][m], c["fb"][m], dy=c["eb"][m])
                r = bls.power(c["per"], c["durs"], objective="likelihood", method="fast", oversample=4)
                pw = np.asarray(r.power)
                pw[~np.isfinite(pw)] = 0
                sde, _ = sde_of(pw)
                taken = []
                for jj in np.argsort(sde)[::-1][:3000]:
                    p = float(r.period[jj])
                    if all(abs(p / q - 1) > 0.01 for q in taken):
                        taken.append(p)
                        peaks.append((float(sde[jj]), float(pw[jj]), p))
                    if len(taken) >= 4:
                        break
            peaks.sort(reverse=True)
            m30 = chunks[0]["mask"]
            bref = BoxLeastSquares(chunks[0]["tb"][m30], chunks[0]["fb"][m30], dy=chunks[0]["eb"][m30])
            accepted = None
            for (sdej, pwj, P0) in peaks[:6]:
                if sdej < 9.0:
                    break
                # alias check + refinement on 30-min data: P/2, P, 2P, 3P; alias must be >1.3x stronger
                alias = []
                for kf in (1.0, 0.5, 2.0, 3.0):
                    Pk = P0 * kf
                    if Pk < PMIN or Pk > pmax_all:
                        continue
                    dk = DURS[DURS < 0.5 * Pk * (1 - 1e-3)]
                    Pf = Pk * (1 + np.linspace(-3e-4, 3e-4, 121))
                    rf = bref.power(Pf, dk, objective="likelihood", method="fast", oversample=10)
                    jf = int(np.nanargmax(rf.power))
                    alias.append((kf, float(rf.power[jf]), float(rf.period[jf]), float(rf.transit_time[jf]),
                                  float(rf.duration[jf])))
                pick = [a for a in alias if a[0] == 1.0][0]
                for a in alias:
                    if a[0] != 1.0 and a[1] > 1.3 * pick[1]:
                        pick = a
                alias_k, P, t0, dur = pick[0], pick[2], pick[3], pick[4]
                Lm = {k: (v[maskL] if isinstance(v, np.ndarray) and v.size == t.size else v) for k, v in L.items()}
                v = vet_signal(Lm, P, t0, dur, star)
                if v["ntr"] >= 3 and v["single_dom"] < 0.6 and np.isfinite(v["depth"]) and v["depth"] > 0:
                    accepted = (sdej, pwj, alias_k, P, t0, dur, v)
                    break
                # single-event dominated: mask the dominant event and try the next peak
                n_single += 1
                if len(v["tmid"]):
                    tev = v["tmid"][int(np.argmax(v["tdep"]))]
                else:
                    ph_ = phase(Lm["t"], P, t0)
                    near = np.abs(ph_) < 0.5 * dur
                    tev = float(Lm["t"][near][np.argmin(Lm["f"][near])]) if near.any() else t0
                out.append(dict(tic=tic, status="single", iter=it, sde=sdej, P=P, t_event=tev, dur=dur,
                                ntr=v["ntr"], single_dom=v["single_dom"]))
                maskL &= apply_mask(P, tev, dur, single=True)
            if accepted is None:
                out.append(dict(tic=tic, status="nosig", iter=it, best_sde=peaks[0][0] if peaks else np.nan,
                                nper=nper, npts=int(t.size)))
                break
            sdej, pwj, alias_k, P, t0, dur, v = accepted
            rec = dict(tic=tic, status="sig", iter=it, sde=sdej, bls_power=pwj, alias_k=alias_k,
                       nper=nper, npts=int(t.size), nsec=int(np.unique(L["sec"]).size),
                       baseline=float(T), R=star["R"], M=star["M"], contratio=star["contratio"],
                       tmag=_f(row.get("Tmag")), teff=_f(row.get("Teff")),
                       ra=_f(row.get("ra")), dec=_f(row.get("dec")), **v)
            out.append(rec)
            # obvious eclipsing binary / strong variable: stop searching this star
            if (np.isfinite(v["sec_sig"]) and abs(v["sec_sig"]) > 7) or v["any_sig"] > 10 or v["depth"] > 0.05:
                break
            maskL &= apply_mask(P, t0, dur)
        out[-1]["runtime"] = time.time() - t_start
        return out
    except Exception:
        return [dict(tic=tic, status="error", err=traceback.format_exc()[-800:])]


def main():
    tg = pd.read_csv(sys.argv[1])
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    outp = RES / (sys.argv[3] if len(sys.argv) > 3 else "search.jsonl")
    done = set()
    if outp.exists():
        for line in open(outp):
            try:
                done.add(json.loads(line)["tic"])
            except Exception:
                pass
    rows = [r for r in tg.to_dict("records") if int(r["tic"]) not in done and (LC / f"{int(r['tic'])}.npz").exists()]
    print(f"{len(rows)} stars to search ({len(done)} done)", flush=True)
    t0 = time.time()
    n = 0
    with Pool(nproc, maxtasksperchild=50) as pool:
        for recs in pool.imap_unordered(run_star, rows, chunksize=1):
            for rec in recs:
                append_jsonl(outp, rec)
            n += 1
            if n % 10 == 0:
                print(f"{n}/{len(rows)} elapsed {time.time()-t0:.0f}s", flush=True)
    print("SEARCH DONE", n, time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
