"""Exact exit law p_s(mu, gamma) (packets that interacted at least once) on a fine grid, from
exit_exact.Sphere; residual to the Milne law. Writes results/exit_exact_grid.npz."""
import time, warnings
import numpy as np
from exit_exact import Sphere
from hfunc import p_milne
warnings.filterwarnings("ignore")

gammas = [2, 2.5, 3, 4, 5, 7, 10, 14, 20, 30, 50, 100]
mu = np.concatenate([np.linspace(0.0025, 0.9, 180), 1 - np.geomspace(0.1, 1e-5, 60)])
P, L = [], []
for G in gammas:
    t = time.time()
    s = Sphere(G, 600 if G <= 30 else 900)
    p = mu * np.array([s.I(m) for m in mu])
    # normalisation on [0, 1] with the log-spaced end: trapezoid in mu, plus the analytic end (p finite)
    norm = np.trapz(np.concatenate([[0], p]), np.concatenate([[0], mu])) + p[-1] * (1 - mu[-1])
    P.append(p / norm); L.append(norm * 2 * np.pi * 4 * np.pi * G ** 2 / (4 * np.pi))
    print(f"gamma {G}: escaping luminosity (collided) {L[-1]:.5f} vs 1 - e^-g {1-np.exp(-G):.5f}  ({time.time()-t:.0f} s)", flush=True)
P = np.array(P)
np.savez("results/exit_exact_grid.npz", gammas=gammas, mu=mu, p_s=P, milne=p_milne(mu), lum=L)
