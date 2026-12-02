"""Build triceratops Gaia field-population files (GAVO Heidelberg gaia.dr3lite mirror; AIP/ESA were saturated).
usage: python gaia_bg.py TIC:RA:DEC ..."""
import io, sys, time, os
import requests
from astropy.io.votable import parse_single_table
import astroquery.gaia
os.chdir("/path/to/work/pixvet")
class J:
    def __init__(s, a): s.a = a
    def get_results(s):
        for k in range(40):
            try:
                # GAVO (Heidelberg) Gaia DR3 lite mirror: same rows, parallax_over_error computed
                q = s.a.replace("parallax_over_error FROM gaiadr3.gaia_source",
                                "parallax/parallax_error AS parallax_over_error FROM gaia.dr3lite")
                r = requests.post("https://dc.zah.uni-heidelberg.de/tap/sync", data=dict(REQUEST="doQuery", LANG="ADQL",
                                  QUERY=q, MAXREC=200000), timeout=600)
                if r.status_code == 200 and r.content.lstrip().startswith(b"<?xml"):
                    return parse_single_table(io.BytesIO(r.content)).to_table()
                print("retry", r.status_code, r.content[:50], flush=True)
            except Exception as e:
                print("retry exc", repr(e)[:80], flush=True)
            time.sleep(30)
        raise RuntimeError("gave up")
class G:
    ROW_LIMIT = -1
    def launch_job(s, a, verbose=False): return J(a)
    launch_job_async = launch_job
astroquery.gaia.Gaia = G()
from triceratops.funcs import query_gaia_background
for arg in sys.argv[1:]:
    tic, ra, dec = arg.split(":")
    print(tic, query_gaia_background(float(ra), float(dec), int(tic), verbose=1), flush=True)
