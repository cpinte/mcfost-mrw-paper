"""Grid resolution test (paper runs, 07/11/2026): MRW temperature bias on the half (r05: 50 x 35)
and double (r2: 200 x 140) grids, compared with the reference grid (100 x 70).

Band of analyse.py defined physically so that it covers the same region on every grid:
  vertical: the lowest rows up to the top of row 3 of the reference grid (z / z_max < 3/70; for r05 the
    lowest 2 rows, z / z_max < 4/70, the closest available),
  radial: the lit cells with r - r_in above the inner face of the band of the reference grid (the 6 cells
    inside the dark-zone edge, or of its first cell at tau 1e9, where the edge is at the 4th cell), up to the dark zone.
Dark zone: cells at T_min (<= 1.5 K) in the first standard run of each grid. Reference: mean of the
standard runs of the same grid. Run times of the temperature step are also given (median over seeds).

Usage: python3 analyse_res.py [tau ...]   (default 1e6 1e9; writes results/res.txt)
       Z=Z5 python3 analyse_res.py   runs with dark-zone threshold 5000 (labels + Z5; writes results/res_Z5.txt)
Grids from mcfost -disk_struct, cached in grids/.
"""
import glob
import os
import re
import subprocess
import sys
import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
MCFOST = os.environ.get("MCFOST", os.path.join(os.environ.get("MCFOST_DIR", os.path.expanduser("~/mcfost")), "src", "mcfost"))
TAUS = sys.argv[1:] or ["1e6", "1e9"]
GRIDS = ["_r05", "", "_r2"]
Z = os.environ.get("Z", "")
LABELS = os.environ.get("LABELS", "g2abs g5abs g2scatt g5scatt g2old g5old c5abs").split()


def grid(tau, g):
    """Cell-centre r and z [au], and z_max per radius."""
    d = os.path.join(HERE, "grids", f"p{tau}{g}")
    f = f"{d}/data_disk/grid.fits.gz"
    if not os.path.exists(f):
        subprocess.run([MCFOST, os.path.join(HERE, f"p{tau}{g}.para"), "-disk_struct", "-root_dir", d],
                       check=True, capture_output=True)
    x = fits.getdata(f)
    return x[0, 0], x[1, 0]


def runs(label, tau, g):
    out = []
    for r in sorted(glob.glob(os.path.join(HERE, f"runs/{label}_t{tau}{g}_s[0-9]*"))):
        seed = r.rsplit("_s", 1)[1]
        if not (os.path.isdir(r) and seed.isdigit()):
            continue
        T = fits.getdata(f"{r}/seed={seed}/data_th/Temperature.fits.gz").astype(float)
        m = re.search(r"Temperature calculation complete in\s+(?:(\d+)h\s+(\d+)m\s+(\d+)s|([\d.]+)s)",
                      open(f"{r}.log").read())
        t = (int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3])) if m and m[1] else (float(m[4]) if m else np.nan)
        out.append((T, t))
    return out


def band(tau, g, dark, xlo=None):
    """Lit cells of the lowest rows with r - r_in between xlo (the inner face of the band of the reference
    grid: 6 cells inside the dark-zone edge, or all the lit cells at tau 1e9) and the dark-zone edge of this grid."""
    r, z = grid(tau, g)
    nz = r.shape[0]
    rin = float(re.search(r"^\s*([\d.eE+-]+)\s+[\d.eE+-]+\s+[\d.eE+-]+\s+[\d.eE+-]+\s+Rin",
                          open(os.path.join(HERE, f"p{tau}{g}.para")).read(), re.M)[1])
    x = r[0] - rin
    ir0 = int(np.argmax(dark[0]))
    if xlo is None:   # reference grid
        i = max(ir0 - 6, 0)   # inner face of the first cell extrapolated geometrically
        xlo = np.sqrt(x[i - 1] * x[i]) if i > 0 else x[0] * np.sqrt(x[0] / x[1])
    nrow = 2 if nz == 35 else int(round(3 * nz / 70))
    b = np.zeros_like(dark)
    b[:nrow, (x > xlo) & (np.arange(len(x)) < ir0)] = True
    return b & ~dark, xlo, x[ir0], nrow


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = open(os.path.join(HERE, f"results/res{'_' + Z if Z else ''}.txt"), "w")

    def log(s=""):
        print(s)
        out.write(s + "\n")

    log("# Grid resolution: band mean of (T - T_std) / T_std [%] per seed, mean +- error; run time of the temperature step")
    for tau in TAUS:
        xlo = None
        for g in ["", "_r05", "_r2"]:   # reference grid first: it sets the band width
            refs = runs("std" + Z, tau, g)
            if not refs:
                log(f"\ntau {tau}{g}: no standard run")
                continue
            ref = np.mean([T for T, _ in refs], axis=0)
            dark = refs[0][0] <= 1.5
            b, xlo, xedge, nrow = band(tau, g, dark, xlo)
            tstd = np.median([t for _, t in refs])
            log(f"\ntau {tau}, grid {ref.shape[1]} x {ref.shape[0]}: first dark cell at r - r_in = {xedge:.2e} au"
                f" ({dark.sum()} dark cells), band {b.sum()} cells ({nrow} rows, r - r_in > {xlo:.2e} au); std {len(refs)} seeds, {tstd:.0f} s")
            if len(refs) >= 2:
                hd = (refs[1][0] - refs[0][0]) / (2 * ref)
                log(f"  reference noise (half-difference): band mean {100 * hd[b].mean():+.2f}%")
            err_ref = np.nan
            if len(refs) >= 3:   # as analyse.py: leave-one-out scatter of one standard seed, error of the mean
                n = len(refs)
                loo = [100 * ((T - (ref * n - T) / (n - 1)) / ref)[b].mean() for T, _ in refs]
                sig = np.std(loo, ddof=1) * (n - 1) / n
                err_ref = sig / np.sqrt(n)
                log(f"  band mean of one standard seed: sigma {sig:.2f}%; error of the reference mean {err_ref:.2f}%")
            for lab in LABELS:
                rr = runs(lab + Z, tau, g)
                if not rr:
                    continue
                x = [100 * ((T - ref) / ref)[b].mean() for T, _ in rr]
                s = f"  {lab:8s} " + ", ".join(f"{v:+.2f}" for v in x)
                if len(x) > 1:
                    s += f"  -> {np.mean(x):+.2f} +- {np.std(x, ddof=1) / np.sqrt(len(x)):.2f}"
                    if np.isfinite(err_ref):
                        s += f" (+- {np.hypot(np.std(x, ddof=1) / np.sqrt(len(x)), err_ref):.2f} with the reference)"
                t = np.median([t for _, t in rr])
                s += f" | {t:.0f} s, speed-up {tstd / t:.1f}"
                log(s)
    out.close()
