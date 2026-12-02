"""batman + emcee transit fit of QLP data (runs in .venv_vet, single thread).

usage: python fit_transit.py cands.csv stellar.csv [name ...]
stellar.csv: tic, rad, e_rad, mass, rho, e_rho (TIC; rho in solar units), contratio
Free: T0, P, k=Rp/Rs, b, rho_star [solar], q1, q2 (Kipping), f0.  Priors: uniform, except a Gaussian rho_star prior
from the TIC (assumes the planet orbits the target, circular orbit).  Y1 (30 min) supersampled x7, later data
(10-min bins) x3.  Derived: depth (model), T14, a/Rs, inc, Rp [R_earth] = k * R* (TIC) * sqrt(1+contratio)
(QLP flux is not dilution corrected).
writes pixvet/fit_<name>.json and fit_<name>.png
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import batman
import emcee
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("/path/to/work/pixvet")
G = 6.674e-8
RHO_SUN = 1.408
NW, NSTEP, NBURN = 28, 4000, 1500


def ars_from(rho_sol, P):
    return (G * rho_sol * RHO_SUN * (P * 86400) ** 2 / (3 * np.pi)) ** (1 / 3)


def setup(t, cad, T0, P):
    groups = []
    for c, ss in ((30 / 1440, 7), (10 / 1440, 3)):
        m = np.isclose(cad, c)
        if m.sum() == 0:
            continue
        p = batman.TransitParams()
        p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w, p.u, p.limb_dark = T0, P, 0.02, 15, 89, 0, 90, [0.4, 0.2], "quadratic"
        groups.append((m, batman.TransitModel(p, t[m], supersample_factor=ss, exp_time=c), p))
    return groups


def model(theta, groups, n):
    T0, P, k, b, rho, q1, q2, f0 = theta
    a = ars_from(rho, P)
    inc = np.degrees(np.arccos(b / a))
    u1, u2 = 2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)
    out = np.empty(n)
    for m, tm, p in groups:
        p.t0, p.per, p.rp, p.a, p.inc, p.u = T0, P, k, a, inc, [u1, u2]
        out[m] = tm.light_curve(p)
    return out * f0


def main():
    c = pd.read_csv(sys.argv[1])
    st = pd.read_csv(sys.argv[2]).set_index("tic")
    names = sys.argv[3:]
    for r in c.to_dict("records"):
        if names and r["name"] not in names:
            continue
        s = st.loc[r["tic"]]
        z = np.load(ROOT / f"lc_{r['name']}.npz")
        t, f, e, cad = z["t"], z["f"], z["e"], z["cad"]
        ph = ((t - r["T0_btjd"] + 0.5 * r["P"]) % r["P"]) - 0.5 * r["P"]
        m = np.abs(ph) < 2.0 * r["T14_d"]
        t, f, e, cad = t[m], f[m], e[m], cad[m]
        groups = setup(t, cad, r["T0_btjd"], r["P"])
        rho0, erho = float(s["rho"]), float(s["e_rho"]) if np.isfinite(s["e_rho"]) else 0.3 * float(s["rho"])
        erho = max(erho, 0.15 * rho0)

        def lnprob(th):
            T0, P, k, b, rho, q1, q2, f0 = th
            if not (0.001 < k < 0.3 and 0 <= b < 1 + k and 0.01 < rho < 50 and 0 < q1 < 1 and 0 < q2 < 1
                    and abs(T0 - r["T0_btjd"]) < 0.1 and abs(P / r["P"] - 1) < 1e-3):
                return -np.inf
            a = ars_from(rho, P)
            if b >= a:
                return -np.inf
            mod = model(th, groups, t.size)
            return -0.5 * np.sum(((f - mod) / e) ** 2) - 0.5 * ((rho - rho0) / erho) ** 2

        k0 = np.sqrt(max(r["depth"], 1e-5))
        p0 = np.array([r["T0_btjd"], r["P"], k0, 0.3, rho0, 0.36, 0.3, 1.0])
        sc = np.array([1e-3, r["P"] * 2e-6, 0.1 * k0, 0.1, 0.1 * rho0, 0.05, 0.05, 2e-5])
        start = p0 + sc * np.random.default_rng(1).normal(size=(NW, 8))
        start[:, 3] = np.abs(start[:, 3])
        sampler = emcee.EnsembleSampler(NW, 8, lnprob)
        sampler.run_mcmc(start, NSTEP, progress=False)
        ch = sampler.get_chain(discard=NBURN, flat=True)
        lp = sampler.get_log_prob(discard=NBURN, flat=True)
        try:
            tau = float(np.max(sampler.get_autocorr_time(discard=NBURN, quiet=True)))
        except Exception:
            tau = np.nan
        T0, P, k, b, rho, q1, q2, f0 = ch.T
        a = ars_from(rho, P)
        inc = np.degrees(np.arccos(b / a))
        arg = np.sqrt(np.clip((1 + k) ** 2 - b ** 2, 0, None)) / (a * np.sin(np.radians(inc)))
        T14 = P / np.pi * np.arcsin(np.clip(arg, 0, 1)) * 24
        # depth: model minimum on a fine grid for a subsample of the chain
        sub = ch[np.random.default_rng(2).integers(0, len(ch), 400)]
        tt = np.linspace(-0.01, 0.01, 41)
        dep = []
        for th in sub:
            p = batman.TransitParams()
            aa = ars_from(th[4], th[1])
            p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = 0, th[1], th[2], aa, np.degrees(np.arccos(th[3] / aa)), 0, 90
            p.u, p.limb_dark = [2 * np.sqrt(th[5]) * th[6], np.sqrt(th[5]) * (1 - 2 * th[6])], "quadratic"
            dep.append(1 - batman.TransitModel(p, tt).light_curve(p).min())
        dep = np.array(dep) * 1e6
        Rs, eRs = float(s["rad"]), float(s["e_rad"]) if np.isfinite(s["e_rad"]) else 0.07 * float(s["rad"])
        dil = np.sqrt(1 + (float(s["contratio"]) if np.isfinite(s["contratio"]) else 0.0))
        Rp = k * dil * (Rs + eRs * np.random.default_rng(3).normal(size=k.size)) * 109.076

        def q(x):
            lo, md, hi = np.percentile(x, [15.865, 50, 84.135])
            return [float(md), float(md - lo), float(hi - md)]
        res = dict(name=r["name"], tic=int(r["tic"]), n_points=int(t.size), tau_max=tau, n_eff=float(len(ch) / tau) if tau else np.nan,
                   acc_frac=float(np.mean(sampler.acceptance_fraction)),
                   T0_BJD=[v + 2457000.0 if i == 0 else v for i, v in enumerate(q(T0))], P=q(P), RpRs=q(k), b=q(b),
                   rho_star=q(rho), rho_prior=[rho0, erho], a_Rs=q(a), inc=q(inc), T14_hr=q(T14), depth_ppm=q(dep),
                   Rp_Re=q(Rp), q1=q(q1), q2=q(q2), dilution_factor=float(dil ** 2), chi2_best=float(-2 * lp.max()))
        (ROOT / f"fit_{r['name']}.json").write_text(json.dumps(res, indent=1))
        print({k_: (v if not isinstance(v, list) else [round(x, 7) for x in v]) for k_, v in res.items()}, flush=True)
        # plot folded data + median model
        best = ch[np.argmax(lp)]
        phs = ((t - best[0] + 0.5 * best[1]) % best[1]) - 0.5 * best[1]
        o = np.argsort(phs)
        mod = model(best, groups, t.size)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        edges = np.linspace(phs.min(), phs.max(), 60)
        idx = np.digitize(phs, edges) - 1
        xb = [phs[idx == i].mean() for i in range(59) if (idx == i).sum() > 3]
        yb = [np.mean(f[idx == i]) for i in range(59) if (idx == i).sum() > 3]
        ebb = [np.std(f[idx == i]) / np.sqrt((idx == i).sum()) for i in range(59) if (idx == i).sum() > 3]
        ax.plot(phs * 24, (f - 1) * 1e6, ".", ms=1, color="0.75")
        ax.errorbar(np.array(xb) * 24, (np.array(yb) - 1) * 1e6, np.array(ebb) * 1e6, fmt="o", ms=3, color="b")
        mb = [np.mean(mod[idx == i]) for i in range(59) if (idx == i).sum() > 3]
        ax.plot(np.array(xb) * 24, (np.array(mb) - 1) * 1e6, "r-")
        ax.set_ylim(-2.5 * np.median(dep), 1.5 * np.median(dep))
        ax.set_xlabel("hours from mid-transit")
        ax.set_ylabel("ppm")
        ax.set_title(f"{r['name']}: Rp/Rs={res['RpRs'][0]:.4f}, b={res['b'][0]:.2f}, depth={res['depth_ppm'][0]:.0f} ppm, "
                     f"Rp={res['Rp_Re'][0]:.2f} Re", fontsize=9)
        fig.tight_layout()
        fig.savefig(ROOT / f"fit_{r['name']}.png", dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    main()
