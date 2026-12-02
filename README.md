# Small-planet candidates from seven years of TESS QLP photometry (southern CVZ)

Code and results of a transit search in the TESS Quick-Look Pipeline (QLP) full-frame-image light curves of
2,400 dwarf stars in the southern continuous viewing zone, sectors 1 to 98. The stars searched were never
2-minute SPOC targets in sectors 1 to 56. The search keeps 7 small-planet **candidates**: 1.25 to 2.7 Earth
radii, periods from 2.9 to 16.1 days, false-positive probabilities (TRICERATOPS) from 0.04 to 0.14. Another
2 signals need follow-up, and 3 were rejected as eclipsing binaries.

These are candidates, not validated or confirmed planets: there is no high-resolution imaging and no
radial-velocity data. None is a TOI or CTOI on ExoFOP, and none is in a published vetted candidate list
(checked December 2026). A paper describing the work is in preparation.

## Candidates

`data/candidates.csv` has one row per signal that reached the pixel-level tests, with the transit fit
(period, epoch, Rp/Rs, impact parameter, a/Rs, with 1-sigma limits), the difference-image offset, the
TRICERATOPS FPP and NFPP, and the verdict. `data/ctoi_ready_20261202.csv` and
`data/params_planet_20261202_001.txt` hold the same candidates in the ExoFOP CTOI upload format.

## Method in brief

1. **Search:** QLP light curves of every available sector, detrended with `wotan`, searched with a box
   least-squares search; single-event-dominated peaks are masked and the search repeated.
2. **Automated vetting:** red-noise SNR, single-event dominance, systematics (period clustering, coincident
   events across stars, spacecraft periods), odd/even depth, secondary eclipse, size, shape and duration,
   aperture stability and centroid shift. The counts of each step are in `data/funnel.txt`.
3. **Independent photometry:** every grade-A signal is detected again in TESS-SPOC light curves.
4. **Pixel tests:** in-transit minus out-of-transit difference images from FFI cutouts, located against
   Gaia DR3 neighbours; the method recovers TOI-700 b, TOI-700 c and WASP-62 b within 1 to 4 arcsec.
5. **False-positive probabilities:** TRICERATOPS, averaged over 2 to 3 runs.
6. **Fits:** `batman` transit model sampled with `emcee`.
7. **Completeness:** 600 injected planets (`data/injections.csv`).

## Files

| Path | Content |
|---|---|
| `code/pipeline/` | search, vetting, TESS-SPOC confirmation, pixel tests, TRICERATOPS, fits, figures |
| `code/paper/` | `make_macros.py` (every number of the paper from `data/`), `prior_xmatch.py` (cross-match with earlier catalogues) |
| `data/` | targets, graded signals, candidates, funnel counts, injections, known-planet recovery, figures |

The scripts expect a working directory `/path/to/work` (set `ROOT` in `code/pipeline/common.py` and the
paths in the shell scripts). `code/pipeline/run_pipeline.sh` runs the search; `collect_paper.py` and
`make_figs.py` produce `data/`.

The cross-match in `prior_xmatch.py` reads two external catalogues that are not redistributed here:
RAVEN (Zenodo record 19661443) and the candidate tables of doi:10.7910/DVN/CWEUGW. Download them into
`data/external/raven/` and `data/external/t16/`.

## Data credits

This work uses data collected by the TESS mission, obtained from the Mikulski Archive for Space Telescopes
(MAST): QLP light curves (doi:10.17909/t9-r086-e880), TESS-SPOC light curves (doi:10.17909/t9-wpz1-8s54) and
calibrated full-frame images (doi:10.17909/0cp4-2j79). It uses the ExoFOP TOI and CTOI lists
(doi:10.26134/ExoFOP5) and Gaia DR3 (ESA/DPAC).

## Author and AI use

Thanh Van Nguyen, Tsinghua Shenzhen International Graduate School, Tsinghua University.

The code and a first draft of the paper were written with the assistance of Claude (Anthropic). The
analysis was validated by recovering known planets, by injection and recovery, and by independent
detection in TESS-SPOC photometry; the author reviewed the results.

## Licence

Code: MIT. Data tables and figures: CC BY 4.0. See `LICENSE`.
