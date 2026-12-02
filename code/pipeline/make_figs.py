"""Paper figures (runs on the compute server in .venv_vet).  Inputs are pipeline outputs only.
usage: python make_figs.py [funnel folds loc diff completeness]
writes paper_out/fig_*.pdf (+ 600-dpi PNG)"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import batman
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS

ROOT = Path("/path/to/work")
PV, OUT = ROOT / "pixvet", ROOT / "paper_out"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42, "font.family": "serif"})
num = json.loads((OUT / "numbers.json").read_text())
cand = pd.read_csv(OUT / "candidates.csv")
G = 6.674e-8


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def short(nm):
    tic, p = nm[3:].split("_P")
    return f"TIC {tic}", float(p)


def fig_funnel():
    sel = num["selection"]
    fun = num["funnel"]
    labels = ["TIC dwarfs near pole (T 8.5-12.5)", "$\\geq$25 QLP sectors incl. Year 7", "not TOI/CTOI/EB host",
              "outside LMC/SMC", "contamination, $T_{\\rm eff}$ cuts", "FFI-only (no 2-min, S1-56)",
              "searched (top 2400 by sensitivity)"]
    vals_sel = [sel[0][1], sel[2][1], sel[3][1], sel[4][1], sel[5][1], sel[6][1], num["n_searched"]]
    fd = dict((a, b) for a, b in fun)
    get = lambda pre: [v for k, v in fd.items() if k.startswith(pre)][0]
    labels2 = ["BLS peaks, SDE$\\geq$9, $\\geq$3 transits", "1. SNR$_{\\rm red}\\geq$7.3", "2. transit count / single event",
               "3. not a systematic", "4. astrophysical FP tests", "5. aperture and centroid", "6. not a known signal",
               "7. TESS-SPOC $\\geq$5$\\sigma$, consistent", "grade A (QLP SNR$\\geq$10, years consistent)"]
    vals2 = [get("signals with"), get("1."), get("2."), get("3."), get("4."), get("5."), get("6."),
             num["n_spoc5_consistent"], num["grades"].get("A", 0)]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for a, lab, v, col, tt in ((ax[0], labels, vals_sel, "C0", "(a) target selection (stars)"),
                               (ax[1], labels2, vals2, "C1", "(b) search and vetting (signals)")):
        y = np.arange(len(v))[::-1]
        a.barh(y, v, color=col, alpha=0.8)
        a.set_xscale("log")
        a.set_yticks(y)
        a.set_yticklabels(lab)
        for yy, vv in zip(y, v):
            a.text(vv * 1.08, yy, f"{vv:,}", va="center", fontsize=6.5)
        a.set_xlim(1, max(v) * 8)
        a.set_title(tt)
    fig.tight_layout()
    save(fig, "fig_funnel")


def model_curve(f, tt):
    p = batman.TransitParams()
    P = f["P"]
    a = f["a_Rs"]
    p.t0, p.per, p.rp, p.a = 0.0, P, f["RpRs"], a
    p.inc = np.degrees(np.arccos(f["b"] / a))
    p.ecc, p.w, p.u, p.limb_dark = 0.0, 90.0, [2 * np.sqrt(f["q1"]) * f["q2"], np.sqrt(f["q1"]) * (1 - 2 * f["q2"])], "quadratic"
    return batman.TransitModel(p, tt, supersample_factor=5, exp_time=10 / 1440).light_curve(p)


def fig_folds():
    sel = cand[cand.verdict.isin(["candidate", "follow-up"])].reset_index(drop=True)
    n = len(sel)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(7.2, 2.0 * nrow))
    for ax, r in zip(axs.ravel(), sel.itertuples()):
        z = np.load(PV / f"lc_{r.name}.npz")
        fj = json.loads((PV / f"fit_{r.name}.json").read_text())
        f = {k: fj[k][0] for k in ("P", "RpRs", "b", "a_Rs", "q1", "q2")}
        T0 = fj["T0_BJD"][0] - 2457000.0
        ph = ((z["t"] - T0 + 0.5 * f["P"]) % f["P"]) - 0.5 * f["P"]
        w = 2.5 * fj["T14_hr"][0] / 24
        m = np.abs(ph) < w
        edges = np.linspace(-w, w, 41)
        idx = np.digitize(ph[m], edges) - 1
        x, y, e = [], [], []
        for i in range(40):
            k = idx == i
            if k.sum() > 5:
                ww = 1 / z["e"][m][k] ** 2
                x.append(np.sum(ph[m][k] * ww) / ww.sum())
                y.append(np.sum(z["f"][m][k] * ww) / ww.sum())
                e.append(1 / np.sqrt(ww.sum()))
        x, y, e = np.array(x), np.array(y), np.array(e)
        tt = np.linspace(-w, w, 400)
        mod = model_curve(f, tt)
        ax.errorbar(x * 24, (y - 1) * 1e6, e * 1e6, fmt="o", ms=2.2, lw=0.6, color="0.2")
        ax.plot(tt * 24, (mod - 1) * 1e6, color="C3", lw=1)
        lab, _ = short(r.name)
        ax.set_title(f"{lab}  P = {f['P']:.4f} d", fontsize=7.5)
        dep = fj["depth_ppm"][0]
        ax.set_ylim(-2.2 * dep, 1.2 * dep)
        ax.set_xlabel("hours from mid-transit")
        ax.set_ylabel("ppm")
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    save(fig, "fig_folds")


def fig_loc():
    n = len(cand)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(7.2, 1.95 * nrow))
    for ax, r in zip(axs.ravel(), cand.itertuples()):
        z = np.load(PV / f"locate_{r.name}.npz")
        XI, ET, dchi = z["XI"], z["ET"], z["dchi"]
        H = XI.max()
        im = ax.imshow(np.sqrt(np.clip(dchi, 0, 36)), origin="lower", extent=[-H, H, -H, H], cmap="Greys_r",
                       vmin=0, vmax=6)
        ax.contour(XI, ET, dchi, levels=[2.30, 11.8], colors=["C0", "C0"], linewidths=[0.8, 0.5],
                   linestyles=["-", "--"])
        gx, gy, tm, it = z["gxi"], z["get"], z["tmag"], int(z["it"])
        k = (np.abs(gx) < H) & (np.abs(gy) < H)
        sz = np.clip(40 * 10 ** (-0.25 * (tm - tm[it])), 3, 60)
        ax.scatter(gx[k], gy[k], s=sz[k], facecolors="none", edgecolors="C1", lw=0.7)
        ax.plot(gx[it], gy[it], "+", color="C3", ms=9, mew=1.2)
        b = z["boots"]
        ax.scatter(b[:, 0], b[:, 1], s=0.5, color="C2", alpha=0.3)
        ax.plot(z["best"][0], z["best"][1], "x", color="C2", ms=6, mew=1.2)
        ax.set_xlim(H, -H)
        ax.set_ylim(-H, H)
        lab, p = short(r.name)
        ax.set_title(f"{lab} ({p:.2f} d)", fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    fig.text(0.5, 0.0, "$\\Delta\\alpha\\cos\\delta$ (arcsec, East left)", ha="center")
    fig.text(0.0, 0.5, "$\\Delta\\delta$ (arcsec)", va="center", rotation="vertical")
    fig.tight_layout(rect=(0.015, 0.015, 1, 1))
    save(fig, "fig_loc")


def fig_diff():
    picks = ["TIC382098683_P4.352", "TIC300447058_P2.948", "TIC294329587_P1.888"]
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for j, nm in enumerate(picks):
        files = sorted((PV / "diff").glob(f"{nm}_s*.npz"))
        best, bs = None, -1
        for fp in files:
            z = np.load(fp)
            if int(z["ne"]) < 3:
                continue
            sDe = z["sD_ep"]
            s = np.nanmax(z["D"] / np.maximum(z["sD_noise"], np.nan_to_num(sDe, nan=0)))
            if s > bs:
                best, bs = fp, s
        z = np.load(best)
        w = WCS(fits.Header.fromstring(str(z["wcs"])))
        L = np.load(PV / f"locate_{nm}.npz")
        ra0 = dec0 = None
        meta = pd.read_csv(PV / "cands_paper.csv").set_index("name").loc[nm]
        cosd = np.cos(np.radians(meta.dec))
        gra = meta.ra + L["gxi"] / 3600 / cosd
        gdec = meta.dec + L["get"] / 3600
        sx, sy = w.all_world2pix(gra, gdec, 0)
        it = int(L["it"])
        bx, by = w.all_world2pix(meta.ra + L["best"][0] / 3600 / cosd, meta.dec + L["best"][1] / 3600, 0)
        tm = L["tmag"]
        for i, (img, ttl) in enumerate(((z["O"], "out-of-transit"), (z["D"], "out $-$ in (difference)"))):
            ax = axs[i, j]
            ax.imshow(img, origin="lower", cmap="viridis")
            k = (sx > -0.5) & (sx < img.shape[1] - 0.5) & (sy > -0.5) & (sy < img.shape[0] - 0.5) & (tm < tm[it] + 6)
            ax.scatter(sx[k], sy[k], s=np.clip(30 * 10 ** (-0.25 * (tm[k] - tm[it])), 3, 40), facecolors="none",
                       edgecolors="w", lw=0.6)
            ax.plot(sx[it], sy[it], "+", color="r", ms=9, mew=1.3)
            if i == 1:
                ax.plot(bx, by, "x", color="orange", ms=8, mew=1.3)
            lab, p = short(nm)
            ax.set_title(f"{lab}, S{int(z['sector'])}, {ttl}", fontsize=6.5)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    save(fig, "fig_diff")


def fig_completeness():
    ij = pd.read_csv(OUT / "injections.csv")
    Pb = np.logspace(0, 2, 7)
    Rb = np.logspace(np.log10(0.7), np.log10(4.0), 7)
    H = np.full((len(Rb) - 1, len(Pb) - 1), np.nan)
    N = np.zeros_like(H)
    for i in range(len(Rb) - 1):
        for j in range(len(Pb) - 1):
            m = (ij.rp >= Rb[i]) & (ij.rp < Rb[i + 1]) & (ij.P >= Pb[j]) & (ij.P < Pb[j + 1])
            N[i, j] = m.sum()
            if m.sum() >= 3:
                H[i, j] = ij.recovered[m].mean()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
    pc = ax[0].pcolormesh(Pb, Rb, H, cmap="viridis", vmin=0, vmax=1)
    for i in range(len(Rb) - 1):
        for j in range(len(Pb) - 1):
            if np.isfinite(H[i, j]):
                ax[0].text(np.sqrt(Pb[j] * Pb[j + 1]), np.sqrt(Rb[i] * Rb[i + 1]), f"{H[i, j]:.2f}\n({int(N[i, j])})",
                           ha="center", va="center", fontsize=5.5, color="w" if H[i, j] < 0.6 else "k")
    sel = cand[cand.verdict.isin(["candidate", "follow-up"])]
    ax[0].scatter(sel.P, sel.Rp_Re, marker="*", s=40, color="C3", edgecolors="k", lw=0.4, label="candidates")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("period (d)")
    ax[0].set_ylabel("$R_p$ ($R_\\oplus$)")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    plt.colorbar(pc, ax=ax[0], label="recovered fraction")
    for lo, hi, col in ((1, 10, "C0"), (10, 30, "C1"), (30, 100, "C2")):
        m = (ij.P >= lo) & (ij.P < hi)
        rb = np.logspace(np.log10(0.7), np.log10(4.0), 9)
        x, y, e = [], [], []
        for i in range(len(rb) - 1):
            k = m & (ij.rp >= rb[i]) & (ij.rp < rb[i + 1])
            if k.sum() >= 4:
                p_ = ij.recovered[k].mean()
                x.append(np.sqrt(rb[i] * rb[i + 1]))
                y.append(p_)
                e.append(np.sqrt(p_ * (1 - p_) / k.sum()))
        ax[1].errorbar(x, y, e, fmt="o-", ms=3, color=col, label=f"P = {lo}-{hi} d")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("$R_p$ ($R_\\oplus$)")
    ax[1].set_ylabel("recovered fraction")
    ax[1].set_ylim(-0.03, 1.03)
    ax[1].legend()
    fig.tight_layout()
    save(fig, "fig_completeness")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["funnel", "folds", "loc", "diff", "completeness"]
    for t in todo:
        globals()["fig_" + t]()
        print("done", t, flush=True)
