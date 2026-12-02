"""Collect every number the paper uses into paper_out/ (numbers.json, candidates.csv, gradeB.csv).
Runs on the compute server in .venv_vet.  Nothing here is typed by hand: each value is read from a pipeline output file.
usage: python collect_paper.py"""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/path/to/work")
RES, PV, META, OUT = ROOT / "results", ROOT / "pixvet", ROOT / "meta", ROOT / "paper_out"
OUT.mkdir(exist_ok=True)
num = {}

# --- target selection funnel (select_final.py) and known-signal catalogues (catalogs.py)
for line in (META / "selection_funnel.txt").read_text().splitlines():
    m = re.match(r"\s*(.*?)\s{2,}(\d+)\s*$", line)
    if m:
        num.setdefault("selection", []).append([m.group(1).strip(), int(m.group(2))])
known = pd.read_csv(ROOT / "catalogs/known.csv")
num["n_toi_rows"] = int((known.source == "TOI").sum())
num["n_toi_tic"] = int(known[known.source == "TOI"].tic.nunique())
num["n_ctoi_rows"] = int((known.source == "CTOI").sum())
num["n_ctoi_tic"] = int(known[known.source == "CTOI"].tic.nunique())
num["n_eb_incat"] = int(((known.source == "EB") & (known.disp == "incat")).sum())

# --- sample properties
tg = pd.read_csv(META / "targets.csv")
num["n_targets"] = len(tg)
num["tmag_min"], num["tmag_max"], num["tmag_med"] = float(tg.Tmag.min()), float(tg.Tmag.max()), float(tg.Tmag.median())
num["teff_min"], num["teff_max"] = float(tg.Teff.min()), float(tg.Teff.max())
num["rad_min"], num["rad_max"], num["rad_med"] = float(tg.rad.min()), float(tg.rad.max()), float(tg.rad.median())
num["nsec_min"], num["nsec_max"], num["nsec_med"] = int(tg.nsec.min()), int(tg.nsec.max()), float(tg.nsec.median())
num["last_sector_max"] = int(tg["last"].max())
num["dec_min"], num["dec_max"] = float(tg.dec.min()), float(tg.dec.max())

# --- search funnel (vet.py, full run) and search statistics
for line in (RES / "funnel.txt").read_text().splitlines():
    m = re.match(r"\s*(.*?)\s{2,}(\d+)\s*$", line)
    if m:
        num.setdefault("funnel", []).append([m.group(1).strip(), int(m.group(2))])
sj = [json.loads(l) for l in open(RES / "search.jsonl")]
st = pd.DataFrame(sj)
num["n_searched"] = int(st[st.status.isin(["sig", "nosig", "single"])].tic.nunique())
sig = st[st.status == "sig"]
num["baseline_med_d"] = float(sig.groupby("tic").baseline.first().median())
num["nper_med"] = float(sig.groupby("tic").nper.first().median())
num["npts_med"] = float(sig.groupby("tic").npts.first().median())
rt = st.runtime.dropna()
num["runtime_med_s"] = float(rt.median())

# --- grades of all vetted signals (grade_full.py)
gf = pd.read_csv(RES / "graded_full.csv")
num["grades"] = {k: int(v) for k, v in gf.grade.value_counts().items()}
num["n_vetted"] = len(gf)
num["n_spoc5_consistent"] = int(((gf.spoc_snr >= 5) & gf.spoc_consistent).sum())

# --- candidates: fits, localisation, TRICERATOPS, grades
c = pd.read_csv(PV / "cands_paper.csv")
stl = pd.read_csv(PV / "stellar.csv").set_index("tic")
tri = pd.read_csv(PV / "tri_summary.csv")
tri = tri[tri.FPP.notna() & ~tri.gaia_background.astype(str).isin(["None", "nan"])]
verdict = json.loads((PV / "paper_verdicts.json").read_text())
rows = []
for r in c.to_dict("records"):
    nm = r["name"]
    g = gf[(gf.tic == r["tic"]) & (np.abs(gf.P / r["P"] - 1) < 2e-3)].iloc[0]
    L = json.loads((PV / f"locate_{nm}.json").read_text())
    t = tri[tri.name == nm]
    s = stl.loc[r["tic"]]
    row = dict(name=nm, tic=int(r["tic"]), grade=g.grade, snr=float(g.snr_pink), sde=float(g.sde), ntr=int(g.ntr),
               depth_bls_ppm=float(g.depth * 1e6), P_bls=float(g.P), spoc_snr=float(g.spoc_snr),
               spoc_depth_ppm=float(g.spoc_depth * 1e6), spoc_err_ppm=float(g.spoc_err * 1e6),
               oe_sig=float(g.oe_sig), sec_sig=float(g.sec_sig), qlp_year_chi2=float(g.qlp_year_chi2),
               tmag=float(s.Tmag), teff=float(s.Teff), rstar=float(s.rad), e_rstar=float(s.e_rad),
               mstar=float(s.mass), contratio=float(s.contratio), dist_pc=float(s.d),
               off_arcsec=L["offset_from_target_arcsec"], off_sig_boot=L["offset_sigma_boot"],
               off_sig_chi2=L["sigma_chi2_target"], loc_err_arcsec=float(np.hypot(L["boot_sigma_xi"], L["boot_sigma_eta"])),
               nsec_pix=L["nsec"],
               FPP=float(t.FPP.mean()), FPP_sd=float(t.FPP.std()) if len(t) > 1 else np.nan,
               NFPP=float(t.NFPP.mean()), NFPP_sd=float(t.NFPP.std()) if len(t) > 1 else np.nan, n_tri=len(t),
               verdict=verdict[nm]["verdict"], note=verdict[nm].get("note", ""))
    near = [x for x in L["stars"] if not x["is_target"]][:1]
    if near:
        row.update(nn_tic=near[0]["source_id"], nn_tmag=near[0]["g"], nn_sep=near[0]["sep_target"],
                   nn_dist_best=near[0]["dist_best"])
    fj = PV / f"fit_{nm}.json"
    if fj.exists():
        f = json.loads(fj.read_text())
        for k in ("T0_BJD", "P", "RpRs", "b", "a_Rs", "inc", "T14_hr", "depth_ppm", "Rp_Re", "rho_star"):
            row[k], row[k + "_lo"], row[k + "_hi"] = f[k]
        row["fit_neff"], row["fit_tau"] = f["n_eff"], f["tau_max"]
    rows.append(row)
cand = pd.DataFrame(rows)
cand.to_csv(OUT / "candidates.csv", index=False)
gb = gf[(gf.grade == "B") & (gf.spoc_snr >= 5) & gf.spoc_consistent]
gb[["tic", "P", "t0", "dur", "depth", "snr_pink", "sde", "ntr", "rp_re", "tmag", "teff", "R", "spoc_snr",
    "spoc_depth", "spoc_err", "qlp_year_chi2", "spoc_year_chi2"]].to_csv(OUT / "gradeB.csv", index=False)
num["n_gradeB_spoc5"] = len(gb)

# --- localisation calibration (known planets)
cal = pd.read_csv(PV / "locate_summary_calib.csv")
num["calib"] = cal[["name", "offset_from_target_arcsec", "offset_sigma_boot", "sigma_chi2_target"]].to_dict("records")

# --- injection-recovery
inj = RES / "injections.jsonl"
if inj.exists():
    ij = pd.DataFrame([json.loads(l) for l in open(inj)])
    ij = ij[ij.status == "ok"]
    num["n_inj"] = len(ij)
    num["inj_rec_frac"] = float(ij.recovered.mean())
    ij.to_csv(OUT / "injections.csv", index=False)
(OUT / "numbers.json").write_text(json.dumps(num, indent=1, default=float))
print(json.dumps({k: v for k, v in num.items() if k not in ("calib",)}, indent=1, default=float)[:3000])
print(cand[["name", "grade", "verdict", "FPP", "NFPP", "off_arcsec", "off_sig_boot"]].to_string())
