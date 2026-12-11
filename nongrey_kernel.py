"""Non-grey corrections of the MRW kernel, tabulated from exact sphere walks
(test_sphere_nongrey.exact_sphere) on a grid of temperatures and sphere sizes:
  A(T, gamma): absorptions of the exact walk / kappa_ref (gamma + z0)^2 / 2 (MRW estimate);
  exit CDF(T, gamma, lambda): wavelength distribution of the packets leaving the sphere;
  exit samples (lambda index, mu) of the exact walks, for a joint draw of the exit state.
Walk start: centre of the sphere, just after a re-emission (kappa_abs dB/dT, isotropic).
Tables cached in results/kernel_T<...>.npz.

Also the analytic escaping spectrum of the diffusion approximation, dB/dT / chi_tr (integrand
of the Rosseland mean).
"""
import os
import numpy as np
import test_slab_nongrey as ng
from test_sphere_nongrey import exact_sphere
from exact_walk import Z0_HOPF

G_KER = np.array([2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0])


class Kernel:
    def __init__(self, T_list, n_walk=20000, cache=True):
        self.T = np.array(T_list, dtype=float)
        fn = f"results/kernel{ng.DUST_TAG}_T{'_'.join(f'{t:.0f}' for t in self.T)}_n{n_walk}.npz"
        if cache and os.path.exists(fn) and "il" in np.load(fn):
            d = np.load(fn)
            self.A, self.cdf, self.il, self.mu = d["A"], d["cdf"], d["il"], d["mu"]
        else:
            self.A = np.zeros((self.T.size, G_KER.size))
            self.cdf = np.zeros((self.T.size, G_KER.size, ng.lam.size))
            self.il = np.zeros((self.T.size, G_KER.size, n_walk), dtype=np.int16)
            self.mu = np.zeros((self.T.size, G_KER.size, n_walk), dtype=np.float32)
            for i, T in enumerate(self.T):
                w = ng.dplanck_dT(T) * ng.dlam
                w /= w.sum()
                chi_r = 1.0 / (w / ng.ktr).sum()
                kref = (w * ng.kabs).sum() / chi_r
                for j, g in enumerate(G_KER):
                    na, il, mu = exact_sphere(g, T, n_walk, seed=1000 * i + j)
                    self.il[i, j], self.mu[i, j] = il, mu
                    self.A[i, j] = na.mean() / (kref * (g + Z0_HOPF) ** 2 / 2.0)
                    h = np.bincount(il, minlength=ng.lam.size).astype(float)
                    self.cdf[i, j] = np.cumsum(h) / h.sum()
            if cache:
                os.makedirs("results", exist_ok=True)
                np.savez(fn, A=self.A, cdf=self.cdf, il=self.il, mu=self.mu, T=self.T, gamma=G_KER)
        # analytic escaping spectrum dB/dT / chi_tr
        self.cdf_ross = np.zeros((self.T.size, ng.lam.size))
        for i, T in enumerate(self.T):
            c = np.cumsum(ng.dplanck_dT(T) * ng.dlam / ng.ktr)
            self.cdf_ross[i] = c / c[-1]

    def _iT(self, T):
        return np.abs(np.log(np.atleast_1d(T)[:, None] / self.T[None, :])).argmin(axis=1)

    def factor(self, T, gam):
        """A(T, gamma): nearest tabulated T, linear in gamma (constant outside the grid)."""
        iT = self._iT(T)
        gam = np.atleast_1d(gam)
        return np.array([np.interp(g, G_KER, self.A[i]) for i, g in zip(iT, gam)])

    def draw_exit(self, T, gam, rng, analytic=False):
        iT = self._iT(T)
        gam = np.atleast_1d(gam)
        if analytic:
            c = self.cdf_ross[iT]
        else:
            ig = np.abs(np.log(gam[:, None] / G_KER[None, :])).argmin(axis=1)
            c = self.cdf[iT, ig]
        return np.minimum((c < rng.random(gam.size)[:, None]).sum(1), ng.lam.size - 1)

    def draw_joint(self, T, gam, rng):
        """Exit (lambda index, mu) drawn together from the exact walks of the nearest T and gamma."""
        iT = self._iT(T)
        gam = np.atleast_1d(gam)
        ig = np.abs(np.log(gam[:, None] / G_KER[None, :])).argmin(axis=1)
        k = rng.integers(0, self.il.shape[2], gam.size)
        return self.il[iT, ig, k].astype(int), self.mu[iT, ig, k].astype(float)
