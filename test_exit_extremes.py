"""Exit law and extrapolation length of the MRW at the edges of the (g, albedo) space.

The exit law of MCFOST (MRW_exit_table.f90, src/mrw_exit_law.py) is exact for isotropic scattering; the walk
uses the transport extinction chi_tr = kappa + (1 - g) sigma. This script checks how far it holds:
  A. the grid of test_grid_g_albedo.py (g = 0-0.95, albedo = 0-1, gamma = 2, 3, 5, 10, 2e5 walks per point),
     re-scored against the exact law (that grid stored <mu^2> and KS against the earlier fitted law): <mu>,
     <mu^2> and the maximum distance between the cumulative distributions, from the saved samples (moments) and
     histograms (KS at the 50 bin edges);
  B. new points outside the grid: strongly forward scattering (g = 0.98, 0.99) and backward scattering
     (g = -0.5), albedo 0.5 and 1, gamma = 2, 5, 10: z0, mean-path error with z0 = 0.7104, exit moments, KS.
Albedo 0 (absorption and isotropic re-emission) is isotropic scattering for the geometry of the walk, so the
relevant parameter is albedo x g.
Usage: python3 test_exit_extremes.py [n_walk] [n_proc]   (default 200000, 12; writes results/exit_extremes.txt)
"""
import os
import sys
import time
import warnings
import numpy as np
from multiprocessing import Pool
from exact_walk import exact_walk, mrw_mean_path, fitted_z0, Z0_HOPF

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ.get("MCFOST_DIR", os.path.expanduser("~/mcfost")), "src"))
warnings.filterwarnings("ignore")
import mrw_exit_law  # noqa: E402

XI = np.linspace(0.0, 1.0, 20001)


class Law:
    """Exact exit law at gamma: ballistic escapes (mu = 1, probability e^-gamma) and p_s."""

    def __init__(self, gamma):
        self.pb = np.exp(-gamma)
        self.mu_xi = mrw_exit_law.inverse_cdf(gamma)(XI)          # mu(xi) of p_s
        xm = 0.5 * (XI[1:] + XI[:-1])
        mus = mrw_exit_law.inverse_cdf(gamma)(xm)
        self.m1 = self.pb + (1 - self.pb) * mus.mean()
        self.m2 = self.pb + (1 - self.pb) * (mus ** 2).mean()

    def cdf(self, mu):
        """P(mu' <= mu) for mu < 1."""
        return (1 - self.pb) * np.interp(mu, self.mu_xi, XI)


def ks_hist(hist, law, n_walk):
    """KS at the bin edges. Normalised by n_walk: in grid_g_albedo.npz, ballistic packets whose mu rounds to
    slightly above 1 fall outside the histogram range (0, 1)."""
    edges = np.linspace(0.0, 1.0, hist.size + 1)[1:-1]
    emp = np.cumsum(hist)[:-1] / n_walk
    return np.max(np.abs(emp - law.cdf(edges)))


def point(args):
    g, albedo, gamma, n_walk = args
    t0 = time.time()
    seed = int(1000 * (g + 1)) * 10000 + int(100 * albedo) * 100 + int(gamma)
    path, mu, n_int = exact_walk(gamma, g=g, albedo=albedo, n_walk=n_walk, seed=seed)
    m, e = path.mean(), path.std() / np.sqrt(path.size)
    z0 = fitted_z0(m, gamma, g, albedo)
    chi_tr = 1.0 - albedo * g
    ez0 = chi_tr * e / np.sqrt(2.0 * chi_tr * m)
    err = (mrw_mean_path(gamma, Z0_HOPF, g, albedo) - m) / m
    hist = np.histogram(np.clip(mu, 0.0, 1.0), bins=200, range=(0, 1))[0]
    return g, albedo, gamma, dict(z0=z0, ez0=ez0, err=err, mu=mu.mean(), mu2=(mu ** 2).mean(), hist=hist,
                                  n_int=n_int.mean(), t=time.time() - t0)


if __name__ == "__main__":
    n_walk = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    n_proc = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    out = open(os.path.join(HERE, "results", "exit_extremes.txt"), "w")

    def log(s=""):
        print(s, flush=True)
        out.write(s + "\n")

    laws = {}
    for gamma in (2.0, 3.0, 5.0, 10.0):
        laws[gamma] = Law(gamma)

    # A. grid re-scored against the exact law
    d = np.load(os.path.join(HERE, "results", "grid_g_albedo.npz"))
    G, A, GAM = d["g"], d["albedo"], d["gamma"]
    ag = G[:, None] * A[None, :]
    log("# A. Grid of test_grid_g_albedo.py (g = 0-0.95, albedo = 0-1, 2e5 walks per point) against the exact")
    log("#    exit law (MRW_exit_table.f90): exact walks minus law; KS at the 50 histogram bin edges")
    log("#    (statistical noise: KS ~ 0.003, <mu> ~ 0.001)")
    log(f"{'gamma':>5} {'albedo x g':>10} {'n':>4} {'d<mu> mean':>10} {'d<mu> min':>9} {'d<mu2> min':>10} "
        f"{'KS max':>7}")
    for k, gamma in enumerate(GAM):
        law = laws[float(gamma)]
        dmu = d["mu"][:, :, k] - law.m1
        dmu2 = d["mu2"][:, :, k] - law.m2
        ks = np.array([[ks_hist(d["hist"][i, j, k], law, int(d["n_walk"])) for j in range(A.size)] for i in range(G.size)])
        for lo, hi in ((0.0, 0.05), (0.05, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 0.96)):
            m = (ag >= lo - 1e-9) & (ag < hi - 1e-9)
            log(f"{gamma:5.0f} {lo:4.2f}-{hi:4.2f}  {m.sum():4d} {dmu[m].mean():+10.4f} {dmu[m].min():+9.4f} "
                f"{dmu2[m].min():+10.4f} {ks[m].max():7.3f}")

    # B. points outside the grid
    tasks = [(g, a, gam, n_walk) for g in (-0.5, 0.98, 0.99) for a in (0.5, 1.0) for gam in (2.0, 5.0, 10.0)]
    tasks.sort(key=lambda t: -t[2] ** 2 / (1.0 - t[0] * t[1]))
    res = []
    t0 = time.time()
    with Pool(n_proc) as pool:
        for r in pool.imap_unordered(point, tasks):
            res.append(r)
    res.sort(key=lambda r: (r[0], r[1], r[2]))
    log()
    log(f"# B. Outside the grid: {n_walk} exact walks per point ({time.time() - t0:.0f} s); path error of the MRW")
    log("#    with z0 = 0.7104; exit moments of the exact walks and of the law; KS on 200 bins")
    log(f"{'g':>5} {'albedo':>6} {'gamma':>5} {'albedo x g':>10} {'z0':>6} {'+-':>5} {'err_071':>8} {'<mu>':>6} "
        f"{'law':>6} {'<mu2>':>6} {'law':>6} {'KS':>6} {'<n_int>':>8}")
    for g, a, gamma, r in res:
        law = laws[gamma]
        edges = np.linspace(0.0, 1.0, 201)[1:-1]
        emp = np.cumsum(r["hist"])[:-1] / r["hist"].sum()
        ks = np.max(np.abs(emp - law.cdf(edges)))
        log(f"{g:5.2f} {a:6.2f} {gamma:5.0f} {a * g:10.3f} {r['z0']:6.3f} {r['ez0']:5.3f} {100 * r['err']:+7.2f}% "
            f"{r['mu']:6.3f} {law.m1:6.3f} {r['mu2']:6.3f} {law.m2:6.3f} {ks:6.3f} {r['n_int']:8.1f}")
