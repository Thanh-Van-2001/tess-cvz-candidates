"""Assemble the vetting table and ExoFOP CTOI bulk-upload rows (template: exofop.ipac.caltech.edu/tess/templates/
params_planet_YYYYMMDD_001.txt, fetched 2 Dec 2026 -> meta/exofop_templates/).

usage: python make_ctoi.py verdicts.json
verdicts.json: {name: {"verdict": "CTOI"|"needs follow-up"|"reject", "target": "TIC....01", "note": "<=120 chars"}}
writes results/vetting_table_20261202.csv, results/ctoi_ready_20261202.csv (template column order, comma separated)
and results/params_planet_20261202_001.txt (pipe-delimited, as ExoFOP ingests it).  Nothing is uploaded.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/path/to/work")
PV = ROOT / "pixvet"
COLS = ("target|flag|disp|discovery|candname|period|period_unc|epoch|epoch_unc|depth|depth_unc|duration|duration_unc|"
        "inc|inc_unc|imp|imp_unc|r_planet|r_planet_err|ar_star|ar_star_err|radius|radius_unc|mass|mass_unc|temp|"
        "temp_unc|insol|insol_unc|dens|dens_unc|sma|sma_unc|ecc|ecc_unc|arg_peri|arg_peri_err|time_peri|"
        "time_peri_unc|vsa|vsa_unc|tag|group|prop_period|paper|notes").split("|")


def sym(v):
    return 0.5 * (v[1] + v[2])


def main():
    verd = json.loads(Path(sys.argv[1]).read_text())
    c = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else PV / "cands.csv")
    loc = pd.read_csv(PV / "locate_summary.csv").set_index("name") if (PV / "locate_summary.csv").exists() else None
    tri = pd.read_csv(PV / "tri_summary.csv") if (PV / "tri_summary.csv").exists() else pd.DataFrame(columns=["name"])
    tri = tri[pd.to_numeric(tri.get("FPP"), errors="coerce").notna() & ~tri.gaia_background.astype(str).isin(["None", "nan"])] if len(tri) else tri  # runs with the Gaia field population only
    rows, ctoi = [], []
    for r in c.to_dict("records"):
        nm = r["name"]
        v = verd.get(nm, {})
        fj = PV / f"fit_{nm}.json"
        fit = json.loads(fj.read_text()) if fj.exists() else None
        tr = tri[tri.name == nm]
        row = dict(name=nm, tic=r["tic"], P=r["P"], depth_ppm_qlp=round(r["depth"] * 1e6),
                   offset_arcsec=loc.loc[nm, "offset_from_target_arcsec"] if loc is not None and nm in loc.index else np.nan,
                   offset_sigma=loc.loc[nm, "sigma_chi2_target"] if loc is not None and nm in loc.index else np.nan,
                   offset_sigma_boot=loc.loc[nm, "offset_sigma_boot"] if loc is not None and nm in loc.index else np.nan,
                   loc_boot_err_arcsec=float(np.hypot(loc.loc[nm, "boot_sigma_xi"], loc.loc[nm, "boot_sigma_eta"])) if loc is not None and nm in loc.index else np.nan,
                   FPP_mean=tr.FPP.astype(float).mean() if len(tr) else np.nan,
                   FPP_std=tr.FPP.astype(float).std() if len(tr) > 1 else np.nan,
                   NFPP_mean=tr.NFPP.astype(float).mean() if len(tr) else np.nan,
                   NFPP_std=tr.NFPP.astype(float).std() if len(tr) > 1 else np.nan, n_tri_runs=len(tr),
                   verdict=v.get("verdict", "?"))
        if fit:
            row.update(Rp_Re=fit["Rp_Re"][0], Rp_err=sym(fit["Rp_Re"]), depth_fit_ppm=fit["depth_ppm"][0],
                       b=fit["b"][0], T14_hr=fit["T14_hr"][0])
        rows.append(row)
        if v.get("verdict") == "CTOI" and fit:
            d = {k: "" for k in COLS}
            d.update(target=v["target"], flag="newctoi", disp="PC", discovery="", candname="",
                     period=f"{fit['P'][0]:.7f}", period_unc=f"{sym(fit['P']):.7f}",
                     epoch=f"{fit['T0_BJD'][0]:.5f}", epoch_unc=f"{sym(fit['T0_BJD']):.5f}",
                     depth=f"{fit['depth_ppm'][0]:.0f}", depth_unc=f"{sym(fit['depth_ppm']):.0f}",
                     duration=f"{fit['T14_hr'][0]:.3f}", duration_unc=f"{sym(fit['T14_hr']):.3f}",
                     inc=f"{fit['inc'][0]:.2f}", inc_unc=f"{sym(fit['inc']):.2f}",
                     imp=f"{fit['b'][0]:.2f}", imp_unc=f"{sym(fit['b']):.2f}",
                     r_planet=f"{fit['RpRs'][0]:.5f}", r_planet_err=f"{sym(fit['RpRs']):.5f}",
                     ar_star=f"{fit['a_Rs'][0]:.2f}", ar_star_err=f"{sym(fit['a_Rs']):.2f}",
                     radius=f"{fit['Rp_Re'][0]:.2f}", radius_unc=f"{sym(fit['Rp_Re']):.2f}",
                     tag="YYYYMMDD_username_description_nnnnn", group="", prop_period="0",
                     paper="", notes=v.get("note", "")[:120])
            ctoi.append(d)
    pd.DataFrame(rows).to_csv(ROOT / "results/vetting_table_20261202.csv", index=False)
    out = pd.DataFrame(ctoi, columns=COLS)
    out.to_csv(ROOT / "results/ctoi_ready_20261202.csv", index=False)
    with open(ROOT / "results/params_planet_20261202_001.txt", "w") as fh:
        fh.write("|".join(COLS) + "\n")
        for d in ctoi:
            fh.write("|".join(str(d[k]) for k in COLS) + "\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print(out[["target", "period", "epoch", "depth", "duration", "radius", "notes"]].to_string(index=False))


if __name__ == "__main__":
    main()
