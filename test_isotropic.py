"""Isotropic scattering (g = 0, albedo = 1): exact walk vs MRW, with and without the
extrapolation length. Reproduces the tables of Sect. 3 of mrw_bias_study_2026-11.md.

Usage: python3 test_isotropic.py [n_walk]   (writes results/isotropic.txt)
"""
import os
import sys
import numpy as np
from exact_walk import exact_walk, mrw_path, mrw_mean_path, fitted_z0, Z0_HOPF, p_lambert, p_eddington

n_walk = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
os.makedirs("results", exist_ok=True)
out = open("results/isotropic.txt", "w")


def log(s=""):
    print(s)
    out.write(s + "\n")


log(f"# Exact walk vs MRW, isotropic conservative scattering, {n_walk} walks per gamma")
log("# path in mean free paths; z0 fitted from <path> = (gamma + z0)^2 / 2")
log(f"{'gamma':>6} {'<path> exact':>13} {'+-':>6} {'MRW z0=0':>9} {'ratio':>6} {'z0 fit':>7} {'+-':>6} "
    f"{'MRW z0=0.71':>12} {'<mu> exact':>11} {'<n_int>':>8}")
walks = {}
for gamma in (1, 2, 3, 5, 10, 20):
    path, mu, n_int = exact_walk(float(gamma), n_walk=n_walk if gamma <= 10 else n_walk // 4, seed=gamma)
    walks[gamma] = (path, mu)
    m, e = path.mean(), path.std() / np.sqrt(path.size)
    z0, ez0 = fitted_z0(m, gamma), e / np.sqrt(2.0 * m)
    log(f"{gamma:6d} {m:13.3f} {e:6.3f} {mrw_mean_path(gamma):9.3f} {m / mrw_mean_path(gamma):6.3f} "
        f"{z0:7.3f} {ez0:6.3f} {mrw_mean_path(gamma, Z0_HOPF):12.3f} {mu.mean():11.3f} {n_int.mean():8.1f}")

log()
log("# Path distributions (percentiles)")
q = [10, 25, 50, 75, 90]
log(f"{'gamma':>6} {'model':>14} {'mean':>8} " + " ".join(f"{'p' + str(x):>7}" for x in q))
for gamma in (2, 5, 10):
    for lab, s in (("exact", walks[gamma][0]), ("MRW R0", mrw_path(gamma)),
                   ("MRW R0+z0", mrw_path(gamma, Z0_HOPF))):
        log(f"{gamma:6d} {lab:>14} {s.mean():8.2f} " + " ".join(f"{v:7.2f}" for v in np.percentile(s, q)))

log()
log("# Exit direction p(mu), 10 bins")
edges = np.linspace(0, 1, 11)
c = 0.5 * (edges[1:] + edges[:-1])
log(f"{'mu':>16} " + " ".join(f"{x:5.2f}" for x in c))
log(f"{'Lambert 2mu':>16} " + " ".join(f"{x:5.2f}" for x in p_lambert(c)))
log(f"{'mu(1+1.5mu)':>16} " + " ".join(f"{x:5.2f}" for x in p_eddington(c)))
for gamma in (2, 5, 10):
    h, _ = np.histogram(walks[gamma][1], edges, density=True)
    log(f"{'exact g=' + str(gamma):>16} " + " ".join(f"{x:5.2f}" for x in h)
        + f"   <mu> = {walks[gamma][1].mean():.3f}")
out.close()
