"""Exit direction of the exact walk out of a sphere (isotropic scattering, start at the centre):
residual after removing the ballistic escapes and the exact Milne law mu H(mu) / alpha_1.

Writes results/exit_residuals.npz: gammas, mu bin edges, p_s (exit-direction pdf of the packets
that interacted at least once), n_ball (fraction with no interaction), moments.
"""
import sys
import numpy as np
from exact_walk import exact_walk

gammas = [2, 2.5, 3, 4, 5, 7, 10, 14, 20, 30]
n_walk = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
edges = np.linspace(0.0, 1.0, 51)
P, frac0, m1, m2, nn = [], [], [], [], []
for k, gam in enumerate(gammas):
    mus, n0, ntot = [], 0, 0
    for chunk in range(n_walk // 200_000):
        _, mu, nint = exact_walk(gam, n_walk=200_000, seed=1000 * k + chunk + 1)
        mus.append(mu[nint > 0]); n0 += (nint == 0).sum(); ntot += mu.size
    mu = np.concatenate(mus)
    h, _ = np.histogram(mu, bins=edges, density=True)
    P.append(h); frac0.append(n0 / ntot); m1.append(mu.mean()); m2.append((mu ** 2).mean()); nn.append(mu.size)
    print(f"gamma {gam:5.1f}: ballistic {n0/ntot:.5f} (e^-g {np.exp(-gam):.5f}), scattered <mu> {mu.mean():.4f} <mu2> {(mu**2).mean():.4f}", flush=True)
np.savez("results/exit_residuals.npz", gammas=gammas, edges=edges, p_s=np.array(P), frac0=frac0,
         mu1=m1, mu2=m2, n=nn)
