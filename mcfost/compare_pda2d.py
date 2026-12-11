"""2D PDA runs of run_pda2d.sh (tau 1e6, 1.28e7 packets) against pure Monte Carlo without dark zone
(ndc_std_t1e6_N1e9 if present, else ndrand_std_t1e6_n8). Over the tau-1500 dark zone of std_t1e6_s1: mean, rms and
max of T / ref - 1 [%] (seed mean), means behind the rim (ir 13-21) and beyond (ir 22-31, 32+); over the 5 rows above
the tau-1500 dark zone (where the reflecting dark-zone edge biases the Monte Carlo temperatures at tau_dz = 1500), means at
ir 13-21 and ir 22+; run times.
Usage: python3 compare_pda2d.py   (writes results/compare_pda2d.txt)
"""
import os
import numpy as np
from astropy.io import fits
from compare_ndc import load, times

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    mc = load("ndc_std_t1e6_N1e9")
    refname = "pure MC 1e9 (ndc_std)"
    if len(mc) == 0:
        mc, refname = load("ndrand_std_t1e6_n8"), "pure MC 1.28e8 (ndrand_std_n8)"
    ref = mc.mean(0)
    dark = fits.getdata(f"{HERE}/runs/stdZ5_t1e6_s1/seed=1/data_th/Temperature.fits.gz") <= 1.5   # dark zone of the paper runs (threshold 5000)
    cols = np.arange(dark.shape[1])[None, :] * np.ones(dark.shape[0], int)[:, None]
    above = np.zeros_like(dark)
    for i in range(dark.shape[1]):
        t = np.where(dark[:, i])[0]
        if len(t):
            above[t.max() + 1:t.max() + 6, i] = True
    regions = {"ir13-21": dark & (cols <= 21), "ir22-31": dark & (cols >= 22) & (cols <= 31), "ir32+": dark & (cols >= 32),
               "ab13-21": above & (cols <= 21), "ab22+": above & (cols >= 22)}
    out = open(f"{HERE}/results/compare_pda2d.txt", "w")

    def log(s=""):
        print(s)
        out.write(s + "\n")

    log(f"# tau 1e6, 1.28e7 packets; reference: {refname}, {len(mc)} seeds; d = T / ref - 1 [%] over the tau-1500 dark zone")
    log(f"# {'case':22s} {'n':>2s} {'mean':>6s} {'+-':>5s} {'rms':>5s} {'max':>5s} " + " ".join(f"{k:>8s}" for k in regions)
        + f" {'wall[s]':>8s} {'CPU[s]':>8s}")
    labels = [f"pda2d_{s}_tz{t}" for s in ("c5", "std") for t in (1500, 5000, 15000)] + ["pda2d_c5_nodark"]
    labels = [(l, "t1e6") for l in labels] + [(f"pda2d_c5_tz{t}", "t1e6_n8") for t in (1500, 5000, 15000)]
    # corrected 2D PDA (Rosseland D, flared-grid fluxes), 1.28e8: tau_dz 1500 (post_pda2d.sh) and 5000 (run_pda5000.sh)
    labels += [(l, "t1e6_n8") for l in ("dc5absP2", "pda5_c5", "dstdP2", "pda5_std", "dg2oldP2", "pda5_g2oldP2")]
    # Runs, 1e9 packets, 2D PDA applied afterwards (post_pda2d.sh), tau_dz 1500
    labels += [(l, "t1e6_N1e9") for l in ("ndc_dc5absP2", "ndc_dstdP2")]
    # Runs, 1e9 packets, binary pda-2d (2D PDA by default, tau_dz 5000, Temperature.fits.gz with DIFF_APPROX)
    labels += [(l, "t1e6_N1e9") for l in ("ndc5_dc5abs", "ndc5_dstd")]
    for lab, tt in labels:
        fname = "Temperature.fits.gz" if (lab.endswith("nodark") or lab.startswith("ndc5_")) else "Temperature_DA.fits.gz"
        a = load(f"{lab}_{tt}", fname)
        lab = lab + {"t1e6": "", "t1e6_n8": " 1.28e8", "t1e6_N1e9": " 1e9"}[tt]
        if len(a) == 0:
            log(f"  {lab:22s} missing")
            continue
        d = 100 * (a / ref - 1)
        per_seed = np.array([x[dark].mean() for x in d])
        dm = d.mean(0)
        w, c = times(f"{lab.split()[0]}_{tt}")
        log(f"  {lab:22s} {len(a):2d} {per_seed.mean():+6.2f} {(per_seed.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.nan):5.2f} "
            f"{np.sqrt((dm[dark] ** 2).mean()):5.2f} {np.abs(dm[dark]).max():5.1f} "
            + " ".join(f"{dm[m].mean():+8.2f}" for m in regions.values())
            + f" {3600 * w.mean():8.0f} {3600 * c.mean():8.0f}")
