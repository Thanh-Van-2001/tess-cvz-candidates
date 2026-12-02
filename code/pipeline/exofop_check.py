"""Live ExoFOP check (read-only JSON) for candidate TICs: existing TOIs/CTOIs/observations.
usage: python exofop_check.py TIC [TIC ...]
"""
import sys
import time
import requests

for tic in sys.argv[1:]:
    for k in range(3):
        try:
            d = requests.get(f"https://exofop.ipac.caltech.edu/tess/target.php?id={tic}&json", timeout=90).json()
            break
        except Exception as e:  # noqa: BLE001
            d = {"error": repr(e)[:80]}
            time.sleep(10)
    n = {k: len(d.get(k) or []) for k in ("tois", "ctois", "imaging", "spectroscopy", "time_series",
                                            "stellar_companions", "files")}
    print(tic, n, d.get("error", ""), flush=True)
