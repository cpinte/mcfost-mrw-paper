"""Extrapolation length z0 and exit direction of the MRW on a full (g, albedo) grid.

Extends test_g_albedo.py (z0, 5 x 4 points) and test_exit_aniso.py (exit direction, 3 x 3 points): g = 0-0.95 and
albedo = 0-1 in steps of 0.05 (Henyey-Greenstein scattering, isotropic re-emission after absorption), gamma = 2, 3,
5 and 10 transport mean free paths. Both quantities come from the same exact walks (exact_walk.py, from the centre
of the sphere), n_walk per point:
  - z0 fitted from the mean path, <path> = (gamma + z0)^2 / (2 chi_tr), and the error of the MRW mean path
    with z0 = 0.7104 (err_071);
  - <mu>, <mu^2> of the exit direction against the exact exit law for isotropic scattering (Eq. exit of the
    paper, MRW.f90 sample_exit_direction, MRW_exit_table.f90 from src/mrw_exit_law.py), the maximum distance
    between the cumulative distributions (KS), the fraction leaving without interaction.

Usage: python3 test_grid_g_albedo.py [n_walk] [n_proc]   (default 200000 walks, 12 processes)
Writes results/grid_g_albedo.txt (one line per point) and results/grid_g_albedo.npz (arrays [g, albedo, gamma]
and exit-direction histograms, for the figure / appendix table).
"""
import os
import sys
import time
import warnings
from functools import lru_cache
import numpy as np
from multiprocessing import Pool
from exact_walk import exact_walk, mrw_mean_path, fitted_z0, Z0_HOPF

sys.path.insert(0, os.path.join(os.environ.get("MCFOST_DIR", os.path.expanduser("~/mcfost")), "src"))
warnings.filterwarnings("ignore")
import mrw_exit_law  # noqa: E402

G = np.round(np.arange(0.0, 0.951, 0.05), 2)
ALBEDO = np.round(np.arange(0.0, 1.001, 0.05), 2)
GAMMA = np.array([2.0, 3.0, 5.0, 10.0])
MU_GRID = np.linspace(0.0, 1.0, 201)[:-1]
N_BINS = 50


@lru_cache(maxsize=None)
def exit_law(gamma):
    """Exact exit law at gamma (computed once per process): mu(xi) of the packets that interact, on a fine
    grid of the cumulative probability xi, and <mu>, <mu^2> including the ballistic escapes (mu = 1, e^-gamma)."""
    xi = np.linspace(0.0, 1.0, 20001)
    mu_xi = mrw_exit_law.inverse_cdf(gamma)(xi)
    mus = mrw_exit_law.inverse_cdf(gamma)(0.5 * (xi[1:] + xi[:-1]))
    pb = np.exp(-gamma)
    return xi, mu_xi, pb + (1 - pb) * mus.mean(), pb + (1 - pb) * (mus ** 2).mean()


def eq_exit_cdf(mu, gamma):
    """P(mu' <= mu) for Eq. (exit) (mu < 1; the ballistic part is a jump at mu = 1)."""
    xi, mu_xi, _, _ = exit_law(gamma)
    return (1.0 - np.exp(-gamma)) * np.interp(mu, mu_xi, xi)


def eq_exit_moments(gamma):
    return exit_law(gamma)[2:]


def point(args):
    ig, ia, iG, n_walk = args
    g, albedo, gamma = G[ig], ALBEDO[ia], GAMMA[iG]
    t0 = time.time()
    seed = 100000 * ig + 1000 * ia + 10 * iG + 11
    path, mu, n_int = exact_walk(gamma, g=g, albedo=albedo, n_walk=n_walk, seed=seed)
    mu = np.clip(mu, 0.0, 1.0)  # ballistic escapes can round to slightly above 1 (outside the histogram)
    m, e = path.mean(), path.std() / np.sqrt(path.size)
    chi_tr = 1.0 - albedo * g
    z0 = fitted_z0(m, gamma, g, albedo)
    ez0 = chi_tr * e / np.sqrt(2.0 * chi_tr * m)
    err = (mrw_mean_path(gamma, Z0_HOPF, g, albedo) - m) / m
    m1, m2 = eq_exit_moments(float(gamma))
    cdf = np.searchsorted(np.sort(mu), MU_GRID, side="right") / mu.size
    ks = np.max(abs(cdf - eq_exit_cdf(MU_GRID, float(gamma))))
    hist = np.histogram(mu, bins=N_BINS, range=(0, 1))[0]
    return (ig, ia, iG, dict(path=m, path_err=e, z0=z0, z0_err=ez0, err_071=err, mu=mu.mean(), mu_eq=m1,
                             mu2=(mu ** 2).mean(), mu2_eq=m2, ks=ks, p0=(n_int == 0).mean(), n_int=n_int.mean(),
                             t=time.time() - t0), hist)


if __name__ == "__main__":
    n_walk = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    n_proc = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(f"{here}/results", exist_ok=True)
    shape = (G.size, ALBEDO.size, GAMMA.size)
    keys = ["path", "path_err", "z0", "z0_err", "err_071", "mu", "mu_eq", "mu2", "mu2_eq", "ks", "p0", "n_int", "t"]
    res = {k: np.full(shape, np.nan) for k in keys}
    hists = np.zeros(shape + (N_BINS,), dtype=np.int64)
    # slowest points (high g and albedo, large gamma) first, for a better load balance
    tasks = sorted(((ig, ia, iG, n_walk) for ig in range(G.size) for ia in range(ALBEDO.size)
                    for iG in range(GAMMA.size)),
                   key=lambda a: -GAMMA[a[2]] ** 2 / (1.0 - ALBEDO[a[1]] * G[a[0]] + 1e-3))
    t0 = time.time()
    with Pool(n_proc) as pool:
        for k, (ig, ia, iG, r, h) in enumerate(pool.imap_unordered(point, tasks)):
            for key in keys:
                res[key][ig, ia, iG] = r[key]
            hists[ig, ia, iG] = h
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(tasks)} points, {time.time() - t0:.0f} s", flush=True)
    np.savez(f"{here}/results/grid_g_albedo.npz", g=G, albedo=ALBEDO, gamma=GAMMA, n_walk=n_walk,
             hist=hists, **res)
    with open(f"{here}/results/grid_g_albedo.txt", "w") as out:
        out.write(f"# z0 and exit direction on a (g, albedo) grid, Henyey-Greenstein scattering, {n_walk} exact walks "
                  f"per point (test_grid_g_albedo.py)\n")
        out.write("# path in extinction mean free paths; z0 fitted from <path> = (gamma + z0)^2 / (2 chi_tr);"
                  " err_071 = (MRW(z0 = 0.7104) - exact) / exact; mu: exit cosine, exact vs Eq. (exit); KS: max |CDF"
                  " difference|; P0: fraction with no interaction\n")
        out.write(f"{'g':>5} {'albedo':>6} {'gamma':>5} {'<path>':>10} {'+-':>7} {'z0':>6} {'+-':>6} {'err_071':>8} "
                  f"{'<mu>':>6} {'Eq':>6} {'<mu2>':>6} {'Eq':>6} {'KS':>6} {'P0':>7} {'<n_int>':>9} {'t[s]':>6}\n")
        for ig in range(G.size):
            for ia in range(ALBEDO.size):
                for iG in range(GAMMA.size):
                    r = {k: res[k][ig, ia, iG] for k in keys}
                    out.write(f"{G[ig]:5.2f} {ALBEDO[ia]:6.2f} {GAMMA[iG]:5.1f} {r['path']:10.3f} {r['path_err']:7.3f} "
                              f"{r['z0']:6.3f} {r['z0_err']:6.3f} {100 * r['err_071']:7.2f}% {r['mu']:6.3f} "
                              f"{r['mu_eq']:6.3f} {r['mu2']:6.3f} {r['mu2_eq']:6.3f} {r['ks']:6.3f} {r['p0']:7.4f} "
                              f"{r['n_int']:9.1f} {r['t']:6.1f}\n")
    print(f"done: {len(tasks)} points in {time.time() - t0:.0f} s")
