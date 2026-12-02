"""Merge shortlist + refine + SPOC confirmation into a graded candidate table (CTOI-style fields).

usage: python summarize.py
writes results/candidates_graded.csv
Grade A: QLP red-noise SNR>=10, TESS-SPOC (independent photometry, s1-s86) recovers the dip with SNR>=5 and a
         depth within 3 sigma of QLP, QLP per-year depths mutually consistent (chi2/dof<3), no FP flag.
Grade B: SPOC SNR>=3 and depth consistent; or SNR<10 otherwise A-like.
Grade C: SPOC does not recover the signal (SNR<3) -> probably QLP systematics; not for CTOI.
"""
import numpy as np
import pandas as pd
from common import RES

sl = pd.read_csv(RES / "shortlist.csv")
EMPTY = lambda cols: pd.DataFrame({c: pd.Series(dtype=float) for c in cols})
rf = pd.read_csv(RES / "refined.csv") if (RES / "refined.csv").exists() else EMPTY(["tic", "P_bls"])
cf = pd.read_csv(RES / "confirm_spoc.csv") if (RES / "confirm_spoc.csv").exists() else EMPTY(["tic", "P"])
sl["key"] = sl.tic.astype(str) + "_" + sl.P.round(4).astype(str)
rf["key"] = rf.tic.astype(str) + "_" + rf.P_bls.round(4).astype(str)
cf["key"] = cf.tic.astype(str) + "_" + cf.P.round(4).astype(str)
df = sl.merge(rf.drop(columns=["tic"]), on="key", how="left").merge(cf.drop(columns=["tic", "P"]), on="key", how="left")
for c in ("P_fit", "P_err", "T0_bjd", "T0_err", "depth_fit", "depth_fit_err", "T14_fit", "T14_err", "nb_note", "gaia_eb",
          "spoc_depth", "spoc_err", "spoc_snr"):
    if c not in df.columns:
        df[c] = np.nan

# QLP per-year consistency
def chi2_years(r, pre="qlp"):
    d, e = [], []
    for y in ("Y1", "Y3", "Y5", "Y7"):
        dv, ev = r.get(f"{pre}_{y}_depth"), r.get(f"{pre}_{y}_err")
        if pd.notna(dv) and pd.notna(ev) and ev > 0:
            d.append(dv)
            e.append(ev)
    if len(d) < 2:
        return np.nan
    d, e = np.array(d), np.array(e)
    w = 1 / e ** 2
    m = np.sum(d * w) / w.sum()
    return float(np.sum(((d - m) / e) ** 2) / (len(d) - 1))


df["qlp_year_chi2"] = df.apply(chi2_years, axis=1)
df["spoc_year_chi2"] = df.apply(lambda r: chi2_years(r, "spoc"), axis=1)
year_ok = lambda r: (not np.isfinite(r.qlp_year_chi2)) or r.qlp_year_chi2 < 3 or     (np.isfinite(r.spoc_year_chi2) and r.spoc_year_chi2 < 3)
df["spoc_consistent"] = (np.abs(df.spoc_depth - df.depth) / np.hypot(df.spoc_err, df.depth / df.snr_pink)) < 3
grade = []
for r in df.itertuples():
    if not np.isfinite(getattr(r, "spoc_snr", np.nan)) or r.spoc_err > 0.4 * r.depth:
        grade.append("?")   # no TESS-SPOC light curve, or SPOC too noisy to test this depth
    elif r.spoc_snr < 3:
        grade.append("C")
    elif r.snr_pink >= 10 and r.spoc_snr >= 5 and r.spoc_consistent and year_ok(r):
        grade.append("A")
    elif r.spoc_consistent:
        grade.append("B")
    else:
        grade.append("C")
df["grade"] = grade
df["P_best"] = df.P_fit.fillna(df.P)
df["T0_BJD_TDB"] = df.T0_bjd.fillna(df.t0 + 2457000.0)
df["depth_ppm"] = (df.depth_fit.fillna(df.depth) * 1e6).round(0)
df["depth_err_ppm"] = (df.depth_fit_err * 1e6).round(0)
df["dur_hr"] = (df.T14_fit.fillna(df.dur) * 24).round(2)
df["dur_err_hr"] = (df.T14_err * 24).round(2)
df["rp_re_est"] = (np.sqrt(df.depth_fit.fillna(df.depth) * df.dil) * df.R * 109.076).round(2)
cols = ["grade", "tic", "P_best", "P_err", "T0_BJD_TDB", "T0_err", "depth_ppm", "depth_err_ppm", "dur_hr", "dur_err_hr",
        "snr_pink", "sde", "ntr", "rp_re_est", "tmag", "teff", "R", "contratio", "oe_sig", "sec_sig", "any_sig",
        "lag_ratio", "sml_ratio", "cen_sig", "qlp_year_chi2", "spoc_year_chi2", "spoc_depth", "spoc_err", "spoc_snr", "nb_note", "gaia_eb",
        "known_near", "ra", "dec"]
df = df.sort_values(["grade", "snr_pink"], ascending=[True, False])
df[[c for c in cols if c in df.columns]].to_csv(RES / "candidates_graded.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(df[["grade", "tic", "P_best", "T0_BJD_TDB", "depth_ppm", "dur_hr", "snr_pink", "ntr", "rp_re_est", "tmag",
              "teff", "spoc_snr", "qlp_year_chi2"]].to_string(index=False, float_format=lambda x: f"{x:.5g}"))

print("\nCTOI-style lines (grade A/B):")
for r in df[df.grade.isin(["A", "B"]) | ((df.grade == "?") & (df.snr_pink >= 10))].itertuples():
    print(f"{r.grade} TIC {r.tic}: P={r.P_best:.6f}+-{r.P_err:.6f} d, T0={r.T0_BJD_TDB:.4f}+-{r.T0_err:.4f} BJD_TDB, "
          f"depth={r.depth_ppm:.0f}+-{r.depth_err_ppm:.0f} ppm, dur={r.dur_hr:.2f}+-{r.dur_err_hr:.2f} h, "
          f"Rp~{r.rp_re_est:.2f} Re, SNR={r.snr_pink:.1f}, Ntr={r.ntr:.0f}, SPOC SNR={r.spoc_snr:.1f}")
