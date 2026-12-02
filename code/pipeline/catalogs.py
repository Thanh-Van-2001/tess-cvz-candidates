"""Parse TOI / CTOI / TESS-EB lists into one known-signal table (catalogs/known.csv).

Columns: source, name, tic, ra, dec, period, epoch_btjd, depth_ppm, dur_hr, disp
"""
import re
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u
from common import CAT, atomic_write_df


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def load_toi():
    df = pd.read_csv(CAT / "toi.csv", low_memory=False)
    c = SkyCoord(df["RA"].astype(str), df["Dec"].astype(str), unit=(u.hourangle, u.deg))
    ep = _num(df["Epoch (BJD)"])
    return pd.DataFrame(dict(
        source="TOI", name="TOI-" + df["TOI"].astype(str), tic=_num(df["TIC ID"]).astype("Int64"),
        ra=c.ra.deg, dec=c.dec.deg, period=_num(df["Period (days)"]),
        epoch_btjd=ep - 2457000.0, depth_ppm=_num(df["Depth (ppm)"]),
        dur_hr=_num(df["Duration (hours)"]),
        disp=df["TFOPWG Disposition"].fillna("").astype(str) + "/" + df["TESS Disposition"].fillna("").astype(str)))


def load_ctoi():
    df = pd.read_csv(CAT / "ctoi.csv", low_memory=False)
    ep = _num(df["Transit Epoch (BJD)"])
    return pd.DataFrame(dict(
        source="CTOI", name="CTOI-" + df["CTOI"].astype(str), tic=_num(df["TIC ID"]).astype("Int64"),
        ra=_num(df["RA"]), dec=_num(df["Dec"]), period=_num(df["Period (days)"]),
        epoch_btjd=np.where(ep > 2400000, ep - 2457000.0, ep), depth_ppm=_num(df["Depth ppm"]),
        dur_hr=_num(df["Duration (hrs)"]),
        disp=df["User Disposition"].fillna("").astype(str) + "/" + df["TFOPWG Disposition"].fillna("").astype(str)))


def load_ebs():
    """Villanova live TESS EB catalogue (Prsa+2022 and later); search_results csv is HTML with <br> rows."""
    txt = (CAT / "tess_ebs_villanova_all.csv").read_text(errors="ignore")
    body = re.sub(r"<[^>]+>", "\n", txt.replace("<br>", "\nROWSEP\n"))
    rows, cur = [], []
    for line in body.split("\n"):
        line = line.strip()
        if line == "ROWSEP":
            if cur:
                rows.append(cur)
            cur = []
            continue
        if "," in line:          # one field per line, trailing comma
            cur.append(line.split(",")[0].strip())
    out = []
    for r in rows:
        r = [x for x in r]
        if len(r) < 9 or r[0] not in ("True", "False"):
            continue
        # in_catalog, tic, sectors, ra, dec, Tmag, bjd0, period, morph (trailing empties)
        incat, tic, sec, ra, dec, tmag, bjd0, per, morph = r[:9]
        try:
            out.append(dict(source="EB", name="EB-" + str(int(tic)), tic=int(tic), ra=float(ra), dec=float(dec),
                            period=float(per) if per else np.nan,
                            epoch_btjd=(float(bjd0) - 2457000.0 if bjd0 and float(bjd0) > 2400000 else
                                        (float(bjd0) if bjd0 else np.nan)),
                            depth_ppm=np.nan, dur_hr=np.nan, disp=("incat" if incat == "True" else "notincat"),
                            morph=float(morph) if morph else np.nan))
        except ValueError:
            continue
    return pd.DataFrame(out)


if __name__ == "__main__":
    toi, ctoi, eb = load_toi(), load_ctoi(), load_ebs()
    print("TOI rows", len(toi), "unique TIC", toi.tic.nunique())
    print("CTOI rows", len(ctoi), "unique TIC", ctoi.tic.nunique())
    print("EB rows", len(eb), "in-catalog", (eb.disp == "incat").sum(), "with period", eb.period.notna().sum())
    known = pd.concat([toi, ctoi, eb], ignore_index=True)
    atomic_write_df(known, CAT / "known.csv")
    print("wrote", CAT / "known.csv", len(known))
