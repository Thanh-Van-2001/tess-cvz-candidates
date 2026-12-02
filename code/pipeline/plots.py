"""Diagnostic plots for shortlisted signals.

usage: python plots.py shortlist.csv [N]
one PNG per signal: plots/TIC<tic>_P<period>.png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wotan import flatten
from common import RES, PLOTS
import search as S


def binned(x, y, edges):
    idx = np.digitize(x, edges) - 1
    xb, yb, eb = [], [], []
    for i in range(len(edges) - 1):
        m = idx == i
        if m.sum() >= 3:
            xb.append(x[m].mean())
            yb.append(np.mean(y[m]))
            eb.append(np.std(y[m]) / np.sqrt(m.sum()))
    return np.array(xb), np.array(yb), np.array(eb)


def plot_one(r):
    d = S.load_star(int(r.tic))
    L = S.prep(d)
    t, f, sec = L["t"], L["f"], L["sec"]
    P, t0, dur = r.P, r.t0, r.dur
    ph = S.phase(t, P, t0)
    ep = np.round((t - t0) / P).astype(int)
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1.2, 1.2, 1.2])
    # (a) full light curve, 2-h bins, transit epochs marked
    ax = fig.add_subplot(gs[0, :])
    tb, fb, _ = S.bin_search(t, f, L["sig"], sec, 2.0 / 24)
    ax.plot(tb, (fb - 1) * 1e3, ".", ms=1, color="k")
    tm = t0 + np.arange(np.floor((t.min() - t0) / P), np.ceil((t.max() - t0) / P) + 1) * P
    has = [np.any(np.abs(t - x) < dur / 2) for x in tm]
    for x, h in zip(tm, has):
        if h:
            ax.axvline(x, color="r", alpha=0.3, lw=0.8)
    ax.set_xlabel("BTJD")
    ax.set_ylabel("rel. flux - 1 [ppt]")
    ax.set_title(f"TIC {int(r.tic)}  P={P:.5f} d  T0={t0:.4f} BTJD  dur={dur*24:.2f} h  depth={r.depth*1e6:.0f} ppm  "
                 f"SNR={r.snr_pink:.1f} SDE={r.sde:.1f} Ntr={int(r.ntr)}  Tmag={r.tmag:.2f} Teff={r.teff:.0f} "
                 f"R*={r.R:.2f}  Rp~{r.rp_re:.1f} Re", fontsize=9)
    w = 3.0 * dur
    edges = np.linspace(-w, w, 61)
    # (b) phase fold
    ax = fig.add_subplot(gs[1, 0:2])
    m = np.abs(ph) < w
    ax.plot(ph[m] * 24, (f[m] - 1) * 1e6, ".", ms=1.5, color="0.7")
    xb, yb, eb = binned(ph[m], f[m], edges)
    ax.errorbar(xb * 24, (yb - 1) * 1e6, eb * 1e6, fmt="o", color="b", ms=3)
    if bool(r.get("tr_ok", False)) and np.isfinite(r.get("tr_T14", np.nan)):
        xx = np.linspace(-w, w, 500)
        ax.plot(xx * 24, (S.trapezoid(xx, r.tr_dt0, r.tr_depth, r.tr_T14, r.tr_f12) - 1) * 1e6, "r-")
    lim = max(4 * r.depth * 1e6, 5 * np.nanstd((f[~m] - 1)) * 1e6 / 3)
    ax.set_ylim(-1.8 * r.depth * 1e6 - 3 * np.nanmedian(eb) * 1e6, 1.0 * r.depth * 1e6 + 3 * np.nanmedian(eb) * 1e6)
    ax.set_xlabel("hours from mid-transit")
    ax.set_ylabel("ppm")
    ax.set_title("phase-folded (grey 10-min, blue binned, red trapezoid)", fontsize=9)
    # (c) odd / even
    ax = fig.add_subplot(gs[1, 2])
    for par, col, lab in ((1, "C1", "odd"), (0, "C2", "even")):
        mm = m & (ep % 2 == par)
        xb, yb, eb = binned(ph[mm], f[mm], edges)
        ax.errorbar(xb * 24, (yb - 1) * 1e6, eb * 1e6, fmt="o", ms=3, color=col, label=lab)
    ax.axhline(-r.depth * 1e6, color="k", ls=":")
    ax.legend(fontsize=8)
    ax.set_title(f"odd/even  diff={r.oe_sig:.1f} sigma", fontsize=9)
    ax.set_xlabel("hours")
    # (d) secondary at phase 0.5
    ax = fig.add_subplot(gs[2, 0])
    ph2 = S.phase(t, P, t0 + 0.5 * P)
    m2 = np.abs(ph2) < w
    xb, yb, eb = binned(ph2[m2], f[m2], edges)
    ax.errorbar(xb * 24, (yb - 1) * 1e6, eb * 1e6, fmt="o", ms=3, color="m")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"phase 0.5 (secondary)  {r.sec_sig:.1f} sigma; max other dip {r.any_sig:.1f} sig", fontsize=9)
    ax.set_xlabel("hours from phase 0.5")
    # (e) full phase
    ax = fig.add_subplot(gs[2, 1])
    phn = ((t - t0) / P + 0.25) % 1 - 0.25
    xb, yb, eb = binned(phn, f, np.linspace(-0.25, 0.75, 201))
    ax.plot(xb, (yb - 1) * 1e6, ".", color="k", ms=3)
    ax.set_xlabel("phase")
    ax.set_title("full phase, 200 bins", fontsize=9)
    # (f) aperture comparison
    ax = fig.add_subplot(gs[2, 2])
    for k, col, lab in (("f", "b", "best"), ("fs", "g", "small"), ("fl", "r", "large")):
        fk = L[k] if k != "f" else None
        if fk is not None:
            fk = flatten(t, fk, method="biweight", window_length=S.WINDOW, break_tolerance=0.4, edge_cutoff=0.0)
        else:
            fk = f
        ok = np.isfinite(fk) & m
        xb, yb, eb = binned(ph[ok], fk[ok], edges)
        ax.errorbar(xb * 24, (yb - 1) * 1e6, eb * 1e6, fmt="o-", ms=2, lw=0.5, color=col, label=lab)
    ax.legend(fontsize=8)
    ax.set_title(f"apertures: small/best={r.sml_ratio:.2f} large/best={r.lag_ratio:.2f}", fontsize=9)
    # (g) individual transits
    ax = fig.add_subplot(gs[3, 0:2])
    if len(r.tmid_list):
        tm, td = np.array(r.tmid_list), np.array(r.tdep_list)
        e = r.sigD if np.isfinite(r.sigD) else np.nan
        ax.errorbar(tm, td * 1e6, e * 1e6, fmt="o", ms=3)
        ax.axhline(r.depth * 1e6, color="r", ls="--")
        ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("BTJD")
    ax.set_ylabel("single-transit depth [ppm]")
    ax.set_title(f"per-transit depths (n={int(r.ntr)}, max single-event share {r.single_dom:.2f})", fontsize=9)
    # (h) fold per TESS year (depth should be consistent across years)
    ax = fig.add_subplot(gs[3, 2])
    off = 0
    step = max(1.5 * r.depth, 4 * np.nanmedian(eb) if np.isfinite(np.nanmedian(eb)) else 0) * 1e6
    for lab, lo, hi, col in (("Y1 s1-13", 1, 13, "C0"), ("Y3 s27-39", 27, 39, "C1"), ("Y5 s61-69", 61, 69, "C2"),
                             ("Y7 s87+", 87, 200, "C3"), ("other", 14, 26, "C4"), ("other", 40, 60, "C4"),
                             ("other", 70, 86, "C4")):
        mm = m & (sec >= lo) & (sec <= hi)
        if mm.sum() < 20:
            continue
        xb, yb, eb2 = binned(ph[mm], f[mm], np.linspace(-w, w, 19))
        if xb.size < 5:
            continue
        ax.errorbar(xb * 24, (yb - 1) * 1e6 - off, eb2 * 1e6, fmt="o", ms=2, color=col)
        ax.text(-w * 24, -off + 0.3 * step, lab, fontsize=7, color=col)
        ax.axhline(-off - r.depth * 1e6, color=col, ls=":", lw=0.7)
        off += step
    ax.set_title("fold per TESS year (dotted = global depth)", fontsize=9)
    ax.set_xlabel("hours")
    fig.tight_layout()
    out = PLOTS / f"TIC{int(r.tic)}_P{P:.4f}.png"
    fig.savefig(str(out) + ".part.png", dpi=90)
    plt.close(fig)
    import os
    os.replace(str(out) + ".part.png", out)
    return out


def main():
    sl = pd.read_csv(RES / (sys.argv[1] if len(sys.argv) > 1 else "shortlist.csv"))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    # per-transit info lives in the jsonl; re-attach
    import json
    rows = {}
    for l in open(RES / (sys.argv[3] if len(sys.argv) > 3 else "search.jsonl")):
        x = json.loads(l)
        if x.get("status") == "sig":
            rows[(x["tic"], round(x["P"], 6))] = x
    tl, dl = [], []
    for r in sl.itertuples():
        x = rows.get((r.tic, round(r.P, 6)), {})
        tl.append(x.get("tmid", []))
        dl.append(x.get("tdep", []))
    sl["tmid_list"] = tl
    sl["tdep_list"] = dl
    for r in sl.head(n).itertuples():
        try:
            print(plot_one(pd.Series(r._asdict())), flush=True)
        except Exception as e:  # noqa: BLE001
            print("plot fail", r.tic, repr(e))


if __name__ == "__main__":
    main()
