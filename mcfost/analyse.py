"""Temperature differences between MRW runs and standard Monte Carlo.

Metric ("band"): mean relative difference over the 18 cells of the 3 lowest rows and the
6 radial cells just inside the inner edge of the dark zone (cells at T_min = 1 K in the
standard run), where the MRW bias is largest. Also over all cells outside the dark zone,
and over the dark zone itself when -diff_approx was used (Temperature_DA.fits.gz).
Without a dark zone (tau <= 1e4): band = the 3 lowest rows and the radial cells 10-15 (the band of
tau 1e5), and the mean / max over the 3 lowest rows ("mid-plane") are also given.

Reference: mean of the standard runs (several seeds). The half-difference of two seeds gives
the reference noise.

Usage: python3 analyse.py <tau> <reference label> <label> [<label> ...] [--da]
  e.g. python3 analyse.py 1e6 std g5old g5new g2new
       python3 analyse.py 1e6 dstd dg5old dg5new --da
Runs are found as runs/<label>_t<tau>_s<seed>; all available seeds of a label are used. Several run sets with
the same temperature set-up can be pooled: <label>[:<tau>],<label>[:<tau>],...
  e.g. python3 analyse.py 1e9 std,obs_std:1e9_sed g2abs,obs_g2new:1e9_sed
"""
import glob
import os
import sys
import numpy as np
from astropy.io import fits

args = [a for a in sys.argv[1:] if not a.startswith("--")]
da = "--da" in sys.argv
tau, ref_label, labels = args[0], args[1], args[2:]
fname = "Temperature_DA.fits.gz" if da else "Temperature.fits.gz"


def paths(label):
    # seed suffix only digits: runs/<label>_t1e5_s* must not match runs/<label>_t1e5_small_s*
    runs = []
    for lt in label.split(","):
        lab, t = (lt.split(":") + [tau])[:2]
        runs += sorted(glob.glob(f"runs/{lab}_t{t}_s[0-9]*"))
    return [r for r in runs if os.path.isdir(r) and r.rsplit("_s", 1)[1].isdigit()]


def load(label):
    runs = paths(label)
    out = []
    for r in runs:
        seed = r.rsplit("_s", 1)[1]
        out.append(fits.getdata(f"{r}/seed={seed}/data_th/{fname}").astype(float))
    return out


refs = load(ref_label)
if not refs:
    sys.exit(f"no run runs/{ref_label}_t{tau}_s*")
ref = np.mean(refs, axis=0)
# dark zone: from the Monte Carlo temperature of the first reference run (T_min = 1 K)
r0 = paths(ref_label)[0]
s0 = r0.rsplit("_s", 1)[1]
dark = fits.getdata(f"{r0}/seed={s0}/data_th/Temperature.fits.gz") <= 1.5
ir0 = int(np.argmax(dark[0]))
no_dark = not dark.any()
if no_dark:
    ir0 = 16
band = np.zeros_like(dark)
band[0:3, max(ir0 - 6, 0):ir0] = True
band &= ~dark
mid = np.zeros_like(dark)
mid[0:3, :] = True

print(f"tau = {tau}, {fname}: {len(refs)} reference run(s), dark zone {dark.sum()} cells from radial index {ir0}, band {band.sum()} cells"
      + (" (no dark zone: radial cells 10-15 of the 3 lowest rows)" if no_dark else ""))
if len(refs) >= 2:
    hd = (refs[1] - refs[0]) / (2 * ref)
    print(f"  reference noise (half-difference of 2 seeds): band mean {100 * hd[band].mean():+.2f}%, "
          f"rms per cell {100 * np.sqrt((hd[band] ** 2).mean()):.2f}%")
    lit = ~dark
    sd = [100 * np.sqrt((((T - ref) / ref)[lit] ** 2).mean()) for T in refs]
    print(f"  whole grid: rms of (T_std - ref) / ref over the {lit.sum()} lit cells, per standard seed: "
          + ", ".join(f"{x:.2f}%" for x in sd) + " (biased low: each seed is part of the reference)")
# reference uncertainty: scatter of the band mean of one standard seed about the mean of the others
if len(refs) >= 3:
    loo = [100 * ((T - (ref * len(refs) - T) / (len(refs) - 1)) / ref)[band].mean() for T in refs]
    sig_std = np.std(loo, ddof=1) * (len(refs) - 1) / len(refs)   # leave-one-out -> one seed vs the true mean
    err_ref = sig_std / np.sqrt(len(refs))
    print(f"  band mean of one standard seed: sigma {sig_std:.2f}%; error of the reference mean {err_ref:.2f}%")
else:
    err_ref = np.nan
for label in labels:
    runs = load(label)
    if not runs:
        print(f"  {label}: no run")
        continue
    b = [100 * ((T - ref) / ref)[band].mean() for T in runs]
    line = f"  {label:12s} band mean per seed: " + ", ".join(f"{x:+.2f}%" for x in b)
    if len(b) > 1:
        e = np.std(b, ddof=1) / np.sqrt(len(b))
        line += f"  -> {np.mean(b):+.2f} +- {e:.2f}%" + (f" (+- {np.hypot(e, err_ref):.2f}% with the reference)"
                                                          if np.isfinite(err_ref) else "")
    d = (runs[0] - ref) / ref
    line += f" | outside dark zone: median|dT| {100 * np.median(abs(d[~dark])):.3f}%, cells>3% {(abs(d[~dark]) > 0.03).sum()}"
    line += f", rms {np.mean([100 * np.sqrt((((T - ref) / ref)[~dark] ** 2).mean()) for T in runs]):.2f}%"
    if no_dark:
        m = [100 * ((T - ref) / ref)[mid].mean() for T in runs]
        line += f" | mid-plane mean {np.mean(m):+.2f}%, max|dT| {100 * abs(d[mid]).max():.2f}%"
    if da:   # dark-zone mean per seed (paper Sect. 5.5), with the leave-one-out error of the reference
        dz = [100 * ((T - ref) / ref)[dark].mean() for T in runs]
        line += " | dark zone: mean per seed " + ", ".join(f"{x:+.2f}%" for x in dz)
        if len(refs) >= 2:
            loo_dz = [100 * ((T - (ref * len(refs) - T) / (len(refs) - 1)) / ref)[dark].mean() for T in refs]
            err_dz = np.std(loo_dz, ddof=1) * (len(refs) - 1) / len(refs) / np.sqrt(len(refs))
        else:
            err_dz = np.nan
        e_dz = np.std(dz, ddof=1) / np.sqrt(len(dz)) if len(dz) > 1 else 0.0
        line += f" -> {np.mean(dz):+.2f} +- {np.hypot(e_dz, err_dz) if np.isfinite(err_dz) else e_dz:.2f}%"
        line += f" (reference error {err_dz:.2f}%), median|dT| {100 * np.median(abs(d[dark])):.2f}%"
    print(line)
