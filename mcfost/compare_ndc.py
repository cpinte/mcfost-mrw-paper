"""Runs at tau = 1e6, 1e9 packets (runs_nodark_c5.txt): final MRW without dark zone (ndc_c5abs), MRW + PDA
(ndc_dc5abs) and pure MC + PDA (ndc_dstd) against pure Monte Carlo down to the mid-plane. Reference: ndc_std_t1e6_N1e9
(1e9) if present, else ndrand_std_t1e6_n8 (1.28e8, binary ba5768ee). Also lists the run times.
Usage: python3 compare_ndc.py   (writes results/compare_ndc.txt)
"""
import glob
import os
import re
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))


def load(lab, fname="Temperature.fits.gz"):
    """Temperatures of all seeds; PDA runs: Temperature_DA.fits.gz (dark zone from the diffusion approximation)."""
    fs = sorted(f for f in glob.glob(f"{HERE}/runs/{lab}_s*/seed=*/data_th/{fname}")
                if re.search(rf"runs/{lab}_s\d+/", f))
    return np.array([fits.getdata(f).astype(float) for f in fs])


def _hours(txt):
    """'1h 2m 3s', '2m 3s' or '38.98s' -> hours."""
    h = re.search(r"(\d+)h", txt); m = re.search(r"(\d+)m", txt); sec = re.search(r"([\d.]+)s", txt)
    return (int(h.group(1)) if h else 0) + (int(m.group(1)) if m else 0) / 60 + (float(sec.group(1)) if sec else 0) / 3600


# Elapsed times from sacct (10/12/2026): the mcfost wall-clock timer wraps every 59.65 h
# (32-bit system_clock, review_tracker X123), so the logs of the ndc_std runs report the time modulo 59.65 h
SACCT_HOURS = {"ndc_std_t1e6_N1e9": [76 + 28/60 + 22/3600, 69 + 28/60 + 28/3600, 74 + 11/60 + 2/3600,
                                     75 + 3/60 + 41/3600, 72 + 19/60 + 25/3600]}


def times(lab):
    """Wall (temperature calculation) and CPU times [h] from the run logs (sacct for the runs longer than 59.65 h)."""
    if lab in SACCT_HOURS:
        return np.array(SACCT_HOURS[lab]), np.array([np.nan])
    w, c = [], []
    for f in sorted(glob.glob(f"{HERE}/runs/{lab}_s*.log")):
        s = open(f).read()
        m = re.findall(r"Temperature calculation complete in\s+([^\n]+)", s)
        n = re.findall(r"CPU time used\s+([^\n]+)", s)
        if m:
            w.append(_hours(m[-1]))
        if n:
            c.append(_hours(n[-1]))
    return np.array(w), np.array(c)


def stat(a, ref, sel):
    b = np.array([100 * (t / ref - 1)[sel].mean() for t in a])
    return b.mean(), (b.std(ddof=1) / np.sqrt(len(b)) if len(b) > 1 else np.nan)


if __name__ == "__main__":
    mc = load("ndc_std_t1e6_N1e9")
    refname = "pure MC 1e9 packets (ndc_std)"
    if len(mc) == 0:
        mc, refname = load("ndrand_std_t1e6_n8"), "pure MC 1.28e8 (ndrand_std_n8)"
    ref = mc.mean(0)
    cases = [("final c5", load("ndc_c5abs_t1e6_N1e9")), ("g2 after absorption", load("ndc_g2absE_t1e6_N1e9")),
             ("g2 any interaction", load("ndc_g2scattE_t1e6_N1e9")), ("g2 original MRW", load("ndc_g2min_t1e6_N1e9")),
             ("MRW+PDA c5", load("ndc_dc5abs_t1e6_N1e9", "Temperature_DA.fits.gz")),
             ("PDA", load("ndc_dstd_t1e6_N1e9", "Temperature_DA.fits.gz"))]
    cases = [(n, a) for n, a in cases if len(a)]
    dark = fits.getdata(f"{HERE}/runs/stdZ5_t1e6_s1/seed=1/data_th/Temperature.fits.gz") <= 1.5   # dark zone of the paper runs (threshold 5000)
    band = np.zeros_like(dark)
    band[0:3, 15:21] = True
    lit = ~dark
    out = open(f"{HERE}/results/compare_ndc.txt", "w")

    def log(s=""):
        print(s)
        out.write(s + "\n")

    log(f"# tau 1e6; reference: {refname}, {len(mc)} seeds; d = T / ref - 1 [%], mean +- error of the mean over seeds")
    log("# " + ", ".join(f"{n}: {len(a)} seeds" for n, a in cases))
    log(f"{'ir':>3s} {'ref':>6s} {'hd%':>5s} " + " ".join(f"{n:>22s}" for n, _ in cases))
    for i in range(13, 27):
        row = f"{i:3d} {ref[0, i]:6.0f} {50 * abs(mc[0, 0, i] - mc[1, 0, i]) / ref[0, i]:5.1f} "
        for _, a in cases:
            d = 100 * (a[:, 0, i] / ref[0, i] - 1)
            row += f"{d.mean():+15.1f} +- {(d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan):4.1f}"
        log(row)
    for name, sel in (("rows 0-2, ir 15-20", band), ("former dark zone", dark), ("outside dark zone", lit)):
        log(f"# {name}: ref half-difference {50 * np.mean(np.abs(mc[0] - mc[1])[sel] / ref[sel]):.2f}%; " +
            "; ".join(f"{n} {m:+.2f} +- {e:.2f}%" for n, a in cases for m, e in [stat(a, ref, sel)]))
    log("# max |d| of the seed mean over all cells: " +
        "; ".join(f"{n} {np.max(np.abs(100 * (a.mean(0) / ref - 1))):.1f}%" for n, a in cases))
    log("# run times, 32 threads: wall [h] mean (min-max), CPU [h] mean")
    for lab in ("ndc_std_t1e6_N1e9", "ndc_c5abs_t1e6_N1e9", "ndc_dc5abs_t1e6_N1e9", "ndc_dstd_t1e6_N1e9"):
        w, c = times(lab)
        if len(w):
            log(f"#   {lab:22s} n={len(w)} wall {w.mean():.2f} ({w.min():.2f}-{w.max():.2f}), CPU {c.mean():.1f}")
        else:
            log(f"#   {lab:22s} not finished")
