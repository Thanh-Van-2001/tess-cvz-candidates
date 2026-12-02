"""Grade every signal that survived automated vetting (results/shortlist.csv) with the TESS-SPOC check
(results/confirm_spoc_part*.csv).  Same rules as summarize.py:
  ?  no TESS-SPOC light curve, or SPOC error > 0.4 x depth (test not informative)
  C  SPOC SNR < 3
  A  QLP red-noise SNR >= 10, SPOC SNR >= 5, SPOC depth within 3 sigma of QLP, per-year depths consistent
     (QLP or SPOC per-year chi2/dof < 3)
  B  otherwise SPOC-consistent
writes results/graded_full.csv and prints the grade counts and grade-A list."""
import numpy as np
import pandas as pd
from common import RES

sl = pd.read_csv(RES / "shortlist.csv")
cf = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("confirm_spoc_part*.csv"))], ignore_index=True)
sl["key"] = sl.tic.astype(str) + "_" + sl.P.round(5).astype(str)
cf["key"] = cf.tic.astype(str) + "_" + cf.P.round(5).astype(str)
df = sl.merge(cf.drop(columns=["tic", "P"]), on="key", how="left")


def chi2y(r, pre):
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


df["qlp_year_chi2"] = df.apply(lambda r: chi2y(r, "qlp"), axis=1)
df["spoc_year_chi2"] = df.apply(lambda r: chi2y(r, "spoc"), axis=1)
df["spoc_consistent"] = (np.abs(df.spoc_depth - df.depth) / np.hypot(df.spoc_err, df.depth / df.snr_pink)) < 3
g = []
for r in df.itertuples():
    yr_ok = (not np.isfinite(r.qlp_year_chi2)) or r.qlp_year_chi2 < 3 or (np.isfinite(r.spoc_year_chi2) and r.spoc_year_chi2 < 3)
    if not np.isfinite(r.spoc_snr) or r.spoc_err > 0.4 * r.depth:
        g.append("?")
    elif r.spoc_snr < 3:
        g.append("C")
    elif r.snr_pink >= 10 and r.spoc_snr >= 5 and r.spoc_consistent and yr_ok:
        g.append("A")
    elif r.spoc_consistent:
        g.append("B")
    else:
        g.append("C")
df["grade"] = g
df.drop(columns=["tmid", "tdep"], errors="ignore").to_csv(RES / "graded_full.csv", index=False)
print(df.grade.value_counts().to_dict(), "of", len(df))
print("SPOC SNR>=5 & consistent:", int(((df.spoc_snr >= 5) & df.spoc_consistent).sum()))
cols = ["tic", "P", "depth", "snr_pink", "ntr", "rp_re", "tmag", "teff", "spoc_snr", "qlp_year_chi2", "spoc_year_chi2"]
print(df[df.grade == "A"][cols].sort_values("snr_pink", ascending=False).to_string(index=False))
print(df[(df.grade == "B") & (df.spoc_snr >= 5)][cols].sort_values("snr_pink", ascending=False).to_string(index=False))
